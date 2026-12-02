"""Two-scenario robust minimax landing OCP.

Two copies of the paper point-mass aircraft dynamics (same aircraft
physics, identical initial condition) each fly through their own wind
model, driven by one shared control trajectory u(t) = alpha_dot(t):

    max_u min_t (h_1(t) + h_2(t))
    subject to h_i(t) >= fraction_of_h0 * h0,  i = 1, 2

This mirrors the single-scenario minimax-clearance epigraph trick already
used by ``LandingOptimalControlProblem``
(see :mod:`aircraft_optimal_control.optimal_control.constraints`): a
scalar epigraph variable ``zeta`` bounded above by ``h1(t) + h2(t)`` at
every node, so the largest feasible ``zeta`` equals ``min_t (h1(t)+h2(t))``,
and minimizing ``-zeta`` maximizes it.

This is a deliberately standalone module (not an extension of
``LandingOptimalControlProblem``) so the existing single-scenario pipeline
(control homotopy, phase decomposition, tail regularization, costate
analysis) remains completely unaffected.
"""

import casadi as ca
import numpy as np

from aircraft_optimal_control.numerical_integration.solvers import configure_solver
from aircraft_optimal_control.optimal_control.transcription import (
    add_multiple_shooting_constraints,
)


def _apply_bounds(opti, variable, bounds):
    """Apply lower and upper bounds, allowing either bound to be None."""
    lower, upper = bounds
    if lower is not None:
        opti.subject_to(variable >= lower)
    if upper is not None:
        opti.subject_to(variable <= upper)


class TwoScenarioLandingOCP:
    """Shared-control, dual-wind-intensity robust minimax landing problem.

    Parameters
    ----------
    aircraft_model_1, aircraft_model_2 :
        Two ``PointMassAircraft`` instances sharing the same aircraft
        configuration but wrapping different wind models (e.g. nu_1=1.0
        and nu_2=0.9).
    problem_config :
        A ``TwoScenarioProblemConfig`` (see
        :mod:`aircraft_optimal_control.config.loader`).
    integrator :
        Numerical integration function, e.g. ``rk4_step``.
    """

    def __init__(
        self,
        aircraft_model_1,
        aircraft_model_2,
        problem_config,
        integrator,
        solver_name="ipopt",
        solver_options=None,
    ):
        if aircraft_model_1.STATE_INDICES != aircraft_model_2.STATE_INDICES:
            raise ValueError(
                "Both scenarios must share the same aircraft state layout."
            )
        if "angle_of_attack" not in aircraft_model_1.STATE_INDICES:
            raise ValueError(
                "The two-scenario problem requires the paper point-mass model."
            )

        self.aircraft_model_1 = aircraft_model_1
        self.aircraft_model_2 = aircraft_model_2
        self.STATE_INDICES = dict(aircraft_model_1.STATE_INDICES)
        self.CONTROL_INDICES = aircraft_model_1.CONTROL_INDICES
        self.state_dim = aircraft_model_1.STATE_DIM
        self.config = problem_config
        self.integrator = integrator
        self.solver_name = solver_name
        self.solver_options = dict(solver_options or {})

        self._build()

    # ========================================================
    # Build optimization problem
    # ========================================================

    def _build(self):

        self.opti = ca.Opti()

        self.t0 = self.config.time.initial
        self.tf = self.config.time.final
        self.N = self.config.time.intervals
        self.dt = self.config.time.dt

        self.time_nodes = [self.t0 + k * self.dt for k in range(self.N + 1)]
        self.interval_start_times = [self.t0 + k * self.dt for k in range(self.N)]

        # Decision variables: two state trajectories, one shared control,
        # and the scalar epigraph variable for min_t (h1(t) + h2(t)).
        self.X1 = self.opti.variable(self.state_dim, self.N + 1)
        self.X2 = self.opti.variable(self.state_dim, self.N + 1)
        self.U = self.opti.variable(self.aircraft_model_1.CONTROL_DIM, self.N)
        self.zeta = self.opti.variable()

        # ----------------------------------------------------
        # Dynamic constraints (same shared U applied to both scenarios)
        # ----------------------------------------------------

        add_multiple_shooting_constraints(
            opti=self.opti,
            X=self.X1,
            U=self.U,
            dynamics=self.aircraft_model_1.dynamics,
            integrator=self.integrator,
            dt=self.dt,
            N=self.N,
            t0=self.t0,
        )
        add_multiple_shooting_constraints(
            opti=self.opti,
            X=self.X2,
            U=self.U,
            dynamics=self.aircraft_model_2.dynamics,
            integrator=self.integrator,
            dt=self.dt,
            N=self.N,
            t0=self.t0,
        )

        # ----------------------------------------------------
        # Identical initial conditions
        # ----------------------------------------------------

        x0 = self._initial_state_vector()
        self.opti.subject_to(self.X1[:, 0] == x0)
        self.opti.subject_to(self.X2[:, 0] == x0)

        # ----------------------------------------------------
        # State and control bounds (shared by both scenarios)
        # ----------------------------------------------------

        altitude_index = self.STATE_INDICES["altitude"]
        airspeed_index = self.STATE_INDICES["airspeed"]
        alpha_index = self.STATE_INDICES["angle_of_attack"]

        state_constraints = self.config.state_constraints
        alpha_max = state_constraints.angle_of_attack_max
        if alpha_max is None:
            alpha_max = self.aircraft_model_1.aircraft.aerodynamics.alpha_max

        for X in (self.X1, self.X2):
            _apply_bounds(
                self.opti,
                X[airspeed_index, :],
                (state_constraints.airspeed_min, state_constraints.airspeed_max),
            )
            _apply_bounds(
                self.opti,
                X[alpha_index, :],
                (state_constraints.angle_of_attack_min, alpha_max),
            )

        control_constraints = self.config.control_constraints
        _apply_bounds(
            self.opti,
            self.U[self.CONTROL_INDICES["angle_of_attack_rate"], :],
            (
                control_constraints.angle_of_attack_rate_min,
                control_constraints.angle_of_attack_rate_max,
            ),
        )

        # ----------------------------------------------------
        # Individual path constraints: h_i(t) >= fraction_of_h0 * h0
        # ----------------------------------------------------

        path_clearance = self.config.path_clearance
        self.altitude_floor = path_clearance.fraction * path_clearance.h0
        self.opti.subject_to(self.X1[altitude_index, :] >= self.altitude_floor)
        self.opti.subject_to(self.X2[altitude_index, :] >= self.altitude_floor)

        # ----------------------------------------------------
        # Minimax-sum epigraph objective: max_u min_t (h1(t) + h2(t))
        # ----------------------------------------------------

        combined_altitude = (
            self.X1[altitude_index, :] + self.X2[altitude_index, :]
        )
        self.opti.subject_to(self.zeta <= combined_altitude)
        self.opti.minimize(-self.zeta)

        # ----------------------------------------------------
        # Initial guess
        # ----------------------------------------------------

        self.set_initial_guess()

        # ----------------------------------------------------
        # Solver
        # ----------------------------------------------------

        configure_solver(self.opti, self.solver_name, self.solver_options)

    # ========================================================
    # State conversion
    # ========================================================

    def _initial_state_vector(self):
        initial = self.config.initial_state
        boundary = {
            "horizontal_position": initial.horizontal_position,
            "altitude": initial.altitude,
            "airspeed": initial.airspeed,
            "flight_path_angle": initial.flight_path_angle,
            "angle_of_attack": initial.angle_of_attack,
        }
        x0 = np.zeros(self.state_dim)
        for name, index in self.STATE_INDICES.items():
            x0[index] = boundary[name]
        return x0

    # ========================================================
    # Initial guess
    # ========================================================

    def set_initial_guess(self):
        """Propagate the shared initial state under the control guess.

        A dynamically consistent path (one per scenario, since the two
        wind models differ) is a much better starting point for the
        multiple-shooting NLP than a constant-state guess.
        """

        x0 = self._initial_state_vector()
        alpha_rate = self.config.initial_guess.angle_of_attack_rate
        control = ca.DM([alpha_rate])
        altitude_index = self.STATE_INDICES["altitude"]

        altitude_paths = []
        for X, dynamics in (
            (self.X1, self.aircraft_model_1.dynamics),
            (self.X2, self.aircraft_model_2.dynamics),
        ):
            x = ca.DM(x0)
            path = [np.asarray(x, dtype=float).reshape(-1)]
            current_time = self.t0
            for _ in range(self.N):
                x = self.integrator(dynamics, x, control, current_time, self.dt)
                current_time += self.dt
                path.append(np.asarray(x, dtype=float).reshape(-1))
            path = np.asarray(path).T
            self.opti.set_initial(X, path)
            altitude_paths.append(path[altitude_index, :])

        self.opti.set_initial(
            self.U[self.CONTROL_INDICES["angle_of_attack_rate"], :],
            alpha_rate,
        )

        combined_guess = altitude_paths[0] + altitude_paths[1]
        self.opti.set_initial(self.zeta, float(np.min(combined_guess)))

    # ========================================================
    # Solve
    # ========================================================

    def solve(self):
        return self.opti.solve()

    # ========================================================
    # Extract numerical solution
    # ========================================================

    def extract_solution(self, solution):
        return {
            "X1": solution.value(self.X1),
            "X2": solution.value(self.X2),
            "U": np.asarray(solution.value(self.U)).reshape(
                self.aircraft_model_1.CONTROL_DIM, -1
            ),
            # min_t (h1(t) + h2(t)) achieved at the optimum.
            "min_combined_altitude": float(solution.value(self.zeta)),
            "altitude_floor": float(self.altitude_floor),
            "altitude_index": self.STATE_INDICES["altitude"],
            "time": np.asarray(self.time_nodes, dtype=float),
            "control_time": np.asarray(self.interval_start_times, dtype=float),
        }
