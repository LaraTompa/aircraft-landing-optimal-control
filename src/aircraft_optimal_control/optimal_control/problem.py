
import casadi as ca
import numpy as np

from aircraft_optimal_control.numerical_integration.solvers import configure_solver
from aircraft_optimal_control.numerical_integration.integrators import get_integrator

from aircraft_optimal_control.optimal_control.objectives import (
    build_objectives,
)

from aircraft_optimal_control.optimal_control.constraints import (
    add_landing_constraints,
    add_minimax_clearance_constraint,
)

from aircraft_optimal_control.optimal_control.transcription import (
    add_multiple_shooting_constraints,
    add_hermite_simpson_constraints,
)


class LandingOptimalControlProblem:
    """
    Aircraft optimal control problem supporting the legacy landing and
    paper minimax abort-landing formulations.

    State and control dimensions and semantic indices come from the selected
    aircraft model, so legacy and angle-of-attack models share this builder.
    """

    # Dimensionless continuation weights. The sequence always ends at zero,
    # so the returned solution optimizes the unregularized paper objective.
    CONTROL_HOMOTOPY_EPSILONS = (
        0.1, 0.03, 0.01, 0.003, 0.001, 0.0003, 0.0001, 0.0
    )

    def __init__(
        self,
        aircraft_model,
        problem_config,
        integrator,
        objective_names,
        solver_name="ipopt",
        solver_options=None,
        transcription_method="multiple_shooting",
        control_homotopy=False,
        phase_decomposition=None,
        tail_regularization=None,
    ):
        self.tail_regularization = tail_regularization
        self.aircraft_model = aircraft_model
        self.aircraft_state_dim = aircraft_model.STATE_DIM
        self.STATE_INDICES = dict(aircraft_model.STATE_INDICES)
        self.CONTROL_INDICES = aircraft_model.CONTROL_INDICES
        self.config = problem_config
        self.integrator = integrator

        self.objective_names = list(objective_names)
        self.transcription_method = transcription_method.lower()

        if len(self.objective_names) not in {1, 2}:
            raise ValueError(
                "Configure one objective or a two-objective comparison."
            )

        for name in self.objective_names:
            if name not in self.config.objectives:
                raise ValueError(f"Unknown objective: {name}")

        selected_definitions = [
            self.config.objectives[name] for name in self.objective_names
        ]
        minimax_definitions = [
            definition for definition in selected_definitions
            if definition.type == "minimax_clearance"
        ]
        if minimax_definitions and (
            len(self.objective_names) != 1 or len(minimax_definitions) != 1
        ):
            raise ValueError("The minimax clearance objective must be selected alone.")
        self.minimax_definition = minimax_definitions[0] if minimax_definitions else None
        self.has_zeta = self.minimax_definition is not None
        if self.has_zeta:
            if "angle_of_attack" not in self.STATE_INDICES:
                raise ValueError("Minimax clearance requires the paper point-mass model.")
            self.STATE_INDICES["zeta"] = self.aircraft_state_dim
        self.state_dim = self.aircraft_state_dim + int(self.has_zeta)

        if self.transcription_method not in {
            "multiple_shooting",
            "collocation",
        }:
            raise ValueError(
                f"Unsupported transcription method: "
                f"{self.transcription_method}"
            )

        if (
            self.transcription_method == "multiple_shooting"
            and self.integrator is None
        ):
            raise ValueError(
                "Multiple shooting requires an integrator."
            )

        self.solver_name = solver_name
        self.solver_options = dict(solver_options or {})
        self.control_homotopy = bool(control_homotopy)
        self.phase_decomposition = phase_decomposition
        self.phase_enabled = bool(
            phase_decomposition is not None and phase_decomposition.enabled
        )
        self.homotopy_history = []
        if self.phase_enabled:
            if not self.has_zeta:
                raise ValueError("Phase decomposition currently supports minimax_clearance only.")
            if self.transcription_method != "multiple_shooting":
                raise ValueError("Phase decomposition requires multiple_shooting.")
            if self.control_homotopy:
                raise ValueError("Disable control_homotopy for phase-decomposition experiments.")

        if self.control_homotopy and not self.has_zeta:
            raise ValueError(
                "Control homotopy is available only for the minimax clearance problem."
            )

        self._build()

    # ========================================================
    # Build optimization problem
    # ========================================================

    def _build(self):

        self.opti = ca.Opti()

        # Time discretization
        self.t0 = self.config.time.initial
        self.tf = self.config.time.final
        self.N = self.config.time.intervals
        self.dt = self.config.time.dt

        # Decision variables
        self.X = self.opti.variable(self.state_dim, self.N + 1)
        self.U = self.opti.variable(self.aircraft_model.CONTROL_DIM, self.N)

        if self.phase_enabled:
            self._build_phase_time_grid()
        else:
            self.interval_dt = [self.dt] * self.N
            self.interval_start_times = [self.t0 + k * self.dt for k in range(self.N)]
            self.time_nodes = [self.t0 + k * self.dt for k in range(self.N + 1)]

        # ----------------------------------------------------
        # Dynamic constraints
        # ----------------------------------------------------

        if self.transcription_method == "multiple_shooting":
            if self.phase_enabled:
                for k in range(self.N):
                    x_next = self.integrator(
                        self._dynamics,
                        self.X[:, k],
                        self.U[:, k],
                        self.interval_start_times[k],
                        self.interval_dt[k],
                    )
                    self.opti.subject_to(self.X[:, k + 1] == x_next)
            else:
                add_multiple_shooting_constraints(
                    opti=self.opti,
                    X=self.X,
                    U=self.U,
                    dynamics=self._dynamics,
                    integrator=self.integrator,
                    dt=self.dt,
                    N=self.N,
                    t0=self.t0,
                )

        elif self.transcription_method == "collocation":

            add_hermite_simpson_constraints(
                opti=self.opti,
                X=self.X,
                U=self.U,
                dynamics=self._dynamics,
                dt=self.dt,
                N=self.N,
                t0=self.t0,
            )

        # ----------------------------------------------------
        # Objective functions
        # ----------------------------------------------------

        selected_definitions = {
            name: self.config.objectives[name]
            for name in self.objective_names
        }

        if self.has_zeta:
            minimax_objective = (
                self.minimax_definition.theta
                * self.X[self.STATE_INDICES["zeta"], -1]
            )
            if self.control_homotopy:
                control_name = "angle_of_attack_rate"
                control_index = self.CONTROL_INDICES[control_name]
                bounds = self.config.control_constraints
                u_min = bounds.angle_of_attack_rate_min
                u_max = bounds.angle_of_attack_rate_max
                u_scale = max(abs(float(u_min)), abs(float(u_max)))
                if not np.isfinite(u_scale) or u_scale <= 0:
                    raise ValueError(
                        "Control homotopy requires a finite, nonzero angle-of-attack-rate bound."
                    )
                objective_scale = max(
                    1.0,
                    abs(float(self.minimax_definition.runway_height)),
                    abs(float(self.config.initial_state.altitude)),
                )
                epsilon = self.opti.parameter()
                # Dimensionless average effort keeps epsilon interpretable:
                # epsilon=1 adds at most half an objective scale when |u|=u_max.
                normalized_effort = (
                    self.dt / (self.tf - self.t0)
                    * ca.sum1(ca.sum2((self.U[control_index, :] / u_scale) ** 2))
                )
                minimax_objective += (
                    epsilon * objective_scale * 0.5 * normalized_effort
                )
                self.control_homotopy_epsilon = epsilon
            if self.tail_regularization:
                minimax_objective += self._tail_regularization_term()
            self.objectives = {self.objective_names[0]: minimax_objective}
        else:
            self.objectives = build_objectives(
                U=self.U,
                dt=self.dt,
                objective_definitions=selected_definitions,
                control_indices=self.CONTROL_INDICES,
            )


        # ----------------------------------------------------
        # Boundary, state and control constraints
        # ----------------------------------------------------

        state_constraints = self.config.state_constraints
        control_constraints = self.config.control_constraints

        state_bounds = {
            "altitude": (
                state_constraints.altitude_min,
                state_constraints.altitude_max,
            ),
            "airspeed": (
                state_constraints.airspeed_min,
                state_constraints.airspeed_max,
            ),
            "flight_path_angle": (
                state_constraints.flight_path_angle_min,
                state_constraints.flight_path_angle_max,
            ),
        }
        if (
            state_constraints.horizontal_position_min is not None
            or state_constraints.horizontal_position_max is not None
        ):
            state_bounds["horizontal_position"] = (
                state_constraints.horizontal_position_min,
                state_constraints.horizontal_position_max,
            )
        if "angle_of_attack" in self.STATE_INDICES:
            alpha_max = state_constraints.angle_of_attack_max
            if alpha_max is None:
                alpha_max = self.aircraft_model.aircraft.aerodynamics.alpha_max
            state_bounds["angle_of_attack"] = (
                state_constraints.angle_of_attack_min,
                alpha_max,
            )
        if "angle_of_attack_rate" in self.CONTROL_INDICES:
            control_bounds = {
                "angle_of_attack_rate": (
                    control_constraints.angle_of_attack_rate_min,
                    control_constraints.angle_of_attack_rate_max,
                )
            }
        else:
            control_bounds = {
                "thrust": (
                    control_constraints.thrust_min,
                    control_constraints.thrust_max,
                ),
                "lift_coefficient": (
                    control_constraints.lift_coefficient_min,
                    control_constraints.lift_coefficient_max,
                ),
            }

        add_landing_constraints(
            opti=self.opti,
            X=self.X,
            U=self.U,
            initial_state=self._boundary_values(self.config.initial_state),
            terminal_state=self._boundary_values(self.config.terminal_state),
            state_indices=self.STATE_INDICES,
            control_indices=self.CONTROL_INDICES,
            state_bounds=state_bounds,
            control_bounds=control_bounds,
        )

        if self.has_zeta:
            add_minimax_clearance_constraint(
                opti=self.opti,
                X=self.X,
                altitude_index=self.STATE_INDICES["altitude"],
                zeta_index=self.STATE_INDICES["zeta"],
                runway_height=self.minimax_definition.runway_height,
            )
            self._add_minimax_intermediate_constraints()

        # ----------------------------------------------------
        # Objective selection
        # ----------------------------------------------------

        if len(self.objective_names) == 1:
            self.opti.minimize(
                self.objectives[self.objective_names[0]]
            )
        else:
            self.alpha = self.opti.parameter()
            first_objective = self.objectives[self.objective_names[0]]
            second_objective = self.objectives[self.objective_names[1]]
            self.opti.minimize(
                self.alpha * first_objective
                + (1.0 - self.alpha) * second_objective
            )

        # ----------------------------------------------------
        # Initial guess
        # ----------------------------------------------------

        self.set_initial_guess()

        # ----------------------------------------------------
        # Solver
        # ----------------------------------------------------

        configure_solver(
            self.opti,
            self.solver_name,
            self.solver_options,
        )

    def _tail_regularization_term(self):
        """Tie-break for the tail after the last touch point.

        The minimax cost is flat there, so the tail is non-unique. A small linear cost on
        (alpha_max - alpha) selects the paper's structure: alpha stays at alpha_max as long
        as the final flight-path-angle condition allows, then decreases at the maximum rate.
        Tail intervals are chosen from the nominal mesh times.
        """
        if "angle_of_attack" not in self.STATE_INDICES:
            raise ValueError("tail_regularization requires an angle-of-attack state.")
        alpha_max = self.config.state_constraints.angle_of_attack_max
        if alpha_max is None:
            alpha_max = self.aircraft_model.aircraft.aerodynamics.alpha_max
        alpha_index = self.STATE_INDICES["angle_of_attack"]
        start_time = self.tail_regularization["start_time"]
        weight = self.tail_regularization["weight"]

        if self.phase_enabled:
            nominal_dt = []
            for count, duration in zip(
                self.phase_decomposition.intervals_per_phase,
                self.phase_decomposition.initial_durations,
            ):
                nominal_dt += [duration / count] * count
        else:
            nominal_dt = [self.dt] * self.N
        nominal_start = self.t0 + np.concatenate(([0.0], np.cumsum(nominal_dt)[:-1]))

        total = 0
        for k in range(self.N):
            if nominal_start[k] >= start_time:
                total += self.interval_dt[k] * (alpha_max - self.X[alpha_index, k])
        return weight * total / (alpha_max * (self.tf - self.t0))

    def _build_phase_time_grid(self):
        """Create free phase durations and a global-time mesh."""
        phase = self.phase_decomposition
        counts = tuple(phase.intervals_per_phase)
        self.phase_durations = self.opti.variable(len(counts))
        self.opti.subject_to(
            ca.sum1(self.phase_durations) == self.tf - self.t0
        )
        self.opti.subject_to(
            self.phase_durations >= phase.minimum_phase_duration
        )
        self.opti.set_initial(
            self.phase_durations,
            np.asarray(phase.initial_durations, dtype=float),
        )

        self.phase_node_indices = []
        cumulative = 0
        for count in counts:
            cumulative += count
            self.phase_node_indices.append(cumulative)

        self.interval_dt = []
        self.interval_start_times = []
        self.time_nodes = [self.t0]
        current_time = self.t0
        interval = 0
        for phase_index, count in enumerate(counts):
            dt_phase = self.phase_durations[phase_index] / count
            for _ in range(count):
                self.interval_dt.append(dt_phase)
                self.interval_start_times.append(current_time)
                current_time = current_time + dt_phase
                self.time_nodes.append(current_time)
                interval += 1

        x_index = self.STATE_INDICES["horizontal_position"]
        for node_index, boundary in zip(
            self.phase_node_indices, phase.boundaries_m
        ):
            self.opti.subject_to(
                self.X[x_index, node_index] == boundary
            )

    # ========================================================
    # State conversion
    # ========================================================

    def _boundary_values(self, state):
        values = {
            "horizontal_position": state.horizontal_position,
            "altitude": state.altitude,
            "airspeed": state.airspeed,
            "flight_path_angle": state.flight_path_angle,
        }
        if "angle_of_attack" in self.STATE_INDICES:
            values["angle_of_attack"] = state.angle_of_attack
        if self.has_zeta:
            values["zeta"] = None
        return {
            self.STATE_INDICES[name]: value
            for name, value in values.items()
        }

    def _dynamics(self, x, u, t):
        aircraft_rhs = self.aircraft_model.dynamics(
            x[:self.aircraft_state_dim], u, t
        )
        if self.has_zeta:
            return ca.vertcat(aircraft_rhs, 0.0)
        return aircraft_rhs


    # ========================================================
    # Initial guess
    # ========================================================

    def set_initial_guess(self):

        if self.has_zeta:
            self._set_minimax_initial_guess()
            return

        initial = self._boundary_values(self.config.initial_state)
        terminal = self._boundary_values(self.config.terminal_state)

        for name, i in self.STATE_INDICES.items():
            x0 = initial[i]
            xf = terminal[i]
            if name == "zeta":
                guess_value = (
                    self.minimax_definition.runway_height
                    - self.config.initial_state.altitude
                )
                guess = np.full(self.N + 1, guess_value)
            else:
                if x0 is None and xf is None:
                    guess = np.zeros(self.N + 1)
                else:
                    if x0 is None:
                        x0 = xf
                    if xf is None:
                        xf = x0
                    guess = np.linspace(
                        float(x0), float(xf), self.N + 1
                    )

            self.opti.set_initial(
                self.X[i, :],
                guess,
            )

        initial_guess = self.config.initial_guess

        guess_values = {
            "thrust": initial_guess.thrust,
            "lift_coefficient": initial_guess.lift_coefficient,
            "angle_of_attack_rate": initial_guess.angle_of_attack_rate,
        }
        for name, index in self.CONTROL_INDICES.items():
            self.opti.set_initial(
                self.U[index, :],
                guess_values[name],
            )

    def _set_minimax_initial_guess(self):
        """Propagate the initial state under the configured control guess.

        A dynamically consistent path is a much better starting point for
        the minimax multiple-shooting NLP than a constant-state guess.
        """
        initial = self.config.initial_state
        x0 = np.zeros(self.aircraft_state_dim)
        boundary = {
            "horizontal_position": initial.horizontal_position,
            "altitude": initial.altitude,
            "airspeed": initial.airspeed,
            "flight_path_angle": initial.flight_path_angle,
            "angle_of_attack": initial.angle_of_attack,
        }
        for name, index in self.aircraft_model.STATE_INDICES.items():
            x0[index] = boundary[name]

        alpha_rate = self.config.initial_guess.angle_of_attack_rate
        control = ca.DM([alpha_rate])
        guess_integrator = self.integrator or get_integrator("RK4")
        x = ca.DM(np.concatenate((x0, [0.0])))
        path = [np.asarray(x, dtype=float).reshape(-1)]
        interior_altitudes = []
        numeric_dt = (
            [
                duration / count
                for duration, count in zip(
                    self.phase_decomposition.initial_durations,
                    self.phase_decomposition.intervals_per_phase,
                )
                for _ in range(count)
            ]
            if self.phase_enabled else [self.dt] * self.N
        )
        current_time = self.t0
        for k, dt_k in enumerate(numeric_dt):
            for j in range(1, 8):
                interior = guess_integrator(
                    self._dynamics,
                    x,
                    control,
                    current_time,
                    (j / 8.0) * dt_k,
                )
                interior_altitudes.append(
                    float(interior[self.STATE_INDICES["altitude"]])
                )
            x = guess_integrator(
                self._dynamics,
                x,
                control,
                current_time,
                dt_k,
            )
            current_time += dt_k
            path.append(np.asarray(x, dtype=float).reshape(-1))

        path = np.asarray(path).T
        altitude_index = self.STATE_INDICES["altitude"]
        zeta_index = self.STATE_INDICES["zeta"]
        zeta_guess = float(np.max(
            self.minimax_definition.runway_height - np.concatenate((
                path[altitude_index, :],
                np.asarray(interior_altitudes),
            ))
        ))
        path[zeta_index, :] = zeta_guess

        self.opti.set_initial(self.X, path)
        self.opti.set_initial(self.U, alpha_rate)

    def _add_minimax_intermediate_constraints(self):
        """Enforce clearance at eight uniform points per shooting interval."""
        altitude_index = self.STATE_INDICES["altitude"]
        zeta_index = self.STATE_INDICES["zeta"]
        runway_height = self.minimax_definition.runway_height

        for k in range(self.N):
            x_k = self.X[:, k]
            u_k = self.U[:, k]
            t_k = self.interval_start_times[k]
            dt_k = self.interval_dt[k]

            if self.transcription_method == "multiple_shooting":
                for j in range(1, 8):
                    sample = self.integrator(
                        self._dynamics,
                        x_k,
                        u_k,
                        t_k,
                        (j / 8.0) * dt_k,
                    )
                    self.opti.subject_to(
                        runway_height
                        - sample[altitude_index]
                        - sample[zeta_index]
                        <= 0
                    )
            else:
                f_k = self._dynamics(x_k, u_k, t_k)
                f_next = self._dynamics(
                    self.X[:, k + 1],
                    u_k,
                    t_k + self.dt,
                )
                for j in range(1, 8):
                    tau = j / 8.0
                    tau2, tau3 = tau * tau, tau * tau * tau
                    sample = (
                        (2 * tau3 - 3 * tau2 + 1) * x_k
                        + (tau3 - 2 * tau2 + tau) * dt_k * f_k
                        + (-2 * tau3 + 3 * tau2) * self.X[:, k + 1]
                        + (tau3 - tau2) * dt_k * f_next
                    )
                    self.opti.subject_to(
                        runway_height
                        - sample[altitude_index]
                        - sample[zeta_index]
                        <= 0
                    )

    # ========================================================
    # Objective selection
    # ========================================================

    def select_objective(self, objective_name):

        if len(self.objective_names) == 1:
            if objective_name != self.objective_names[0]:
                raise ValueError(
                    f"Objective '{objective_name}' is not configured."
                )
            return

        if objective_name == self.objective_names[0]:
            self.opti.set_value(self.alpha, 1.0)

        elif objective_name == self.objective_names[1]:
            self.opti.set_value(self.alpha, 0.0)

        else:
            raise ValueError(
                f"Objective '{objective_name}' is not configured."
            )

    # ========================================================
    # Warm start
    # ========================================================

    def set_warm_start(self, X_solution, U_solution):

        self.opti.set_initial(self.X, X_solution)
        self.opti.set_initial(self.U, U_solution)

    # ========================================================
    # Solve
    # ========================================================

    def solve(self, objective_name):

        self.select_objective(objective_name)

        if self.control_homotopy:
            self.homotopy_history = []
            solution = None
            for epsilon in self.CONTROL_HOMOTOPY_EPSILONS:
                self.opti.set_value(
                    self.control_homotopy_epsilon,
                    epsilon,
                )
                solution = self.opti.solve()
                stats = solution.stats()
                objective_value = float(
                    solution.value(self.objectives[objective_name])
                )
                self.homotopy_history.append({
                    "epsilon": float(epsilon),
                    "objective": objective_value,
                    "iterations": int(stats.get("iter_count", 0)),
                    "status": str(
                        stats.get("return_status", "unknown")
                    ),
                })
                print(
                    "Control homotopy: "
                    f"epsilon={epsilon:g}, "
                    f"objective={objective_value:.8f}, "
                    f"iterations={stats.get('iter_count', 0)}"
                )
                self.set_warm_start(
                    solution.value(self.X),
                    solution.value(self.U),
                )
            return solution

        return self.opti.solve()

    # ========================================================
    # Extract numerical solution
    # ========================================================

    def extract_solution(self, solution):

        return {
            "X": solution.value(self.X),

            "U": np.asarray(
                solution.value(self.U)
            ),

            "objectives": {
                name: solution.value(expression)
                for name, expression in self.objectives.items()
            },

            "time": np.asarray(
                [
                    float(solution.value(t))
                    for t in self.time_nodes
                ],
                dtype=float,
            ),

            "control_time": np.asarray(
                [
                    float(solution.value(t))
                    for t in self.interval_start_times
                ],
                dtype=float,
            ),

            **({
                "phase_durations": np.asarray(
                    solution.value(self.phase_durations),
                    dtype=float,
                ).reshape(-1),
                "phase_boundaries_m": list(
                    self.phase_decomposition.boundaries_m
                ),
            } if self.phase_enabled else {}),
        }
