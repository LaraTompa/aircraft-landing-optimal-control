"""Pontryagin conditions for the Bulirsch--Montrone--Pesch abort-landing OCP.

This module is deliberately independent of the direct OCP transcription.  It
constructs continuous-time Hamiltonian and adjoint expressions from a
``PointMassAircraft`` model, then evaluates necessary-condition residuals on
user-supplied state, control, and *continuous* costate trajectories.

Sign convention (the one used here and in the paper): minimize
``H = lambda.T @ f``; hence ``lambda_dot = -H_y`` and, since
``H`` contains ``lambda_alpha * alpha_dot``, the switching function is
``phi=lambda_alpha``.  Thus ``u=+u_max`` for ``phi<0`` and ``u=-u_max`` for
``phi>0``.

The minimax clearance constraint is ``S=h_R-h-zeta <= 0`` and has relative
degree three for the paper's model.  Its boundary Hamiltonian is
``H + mu_3 * S^(3)``.  The angle-of-attack upper bound has relative degree
one, with boundary Hamiltonian ``H + mu_alpha * S_alpha_dot``.  Junction
costate jumps are represented in the measure form
``lambda_plus-lambda_minus + sum_j sigma_j grad(S^(j)) = 0``; callers supply
the signed atom coefficients, whose signs depend on the junction type and
orientation in the paper's state-constraint theorem.

The evaluator does not interpret IPOPT dual variables as continuous
costates. A conversion helper below is provided only for the repository's
multiple-shooting defect orientation and stated scaling convention; its
outputs are discrete node adjoints and still require mesh-refinement checks.
It does not apply to the Hermite--Simpson defect duals.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import casadi as ca
import numpy as np


STATE_NAMES = ("x", "h", "V", "gamma", "alpha", "zeta")
STATE_INDEX = {name: i for i, name in enumerate(STATE_NAMES)}


@dataclass(frozen=True)
class OptimalityResiduals:
    """Numerical samples of the continuous necessary-condition residuals."""

    dynamics: np.ndarray
    hamiltonian: np.ndarray
    costate: np.ndarray
    switching: np.ndarray
    switching_derivative: np.ndarray
    switching_second_derivative: np.ndarray
    singular_control_order: np.ndarray
    singular_affinity: np.ndarray
    path_constraint: np.ndarray
    path_violation: np.ndarray
    complementarity: np.ndarray
    multiplier_violation: np.ndarray
    alpha_path_constraint: np.ndarray
    alpha_path_violation: np.ndarray
    alpha_complementarity: np.ndarray
    alpha_multiplier_violation: np.ndarray
    control_bound_violation: np.ndarray
    bang_control: np.ndarray
    singular: np.ndarray
    singular_control: np.ndarray
    singular_legendre_violation: np.ndarray
    alpha_boundary: np.ndarray
    clearance_boundary: np.ndarray
    clearance_boundary_signs: np.ndarray
    clearance_boundary_stationarity: np.ndarray
    initial_transversality: Mapping[str, float]
    terminal_transversality: Mapping[str, float]

    def max_abs_residuals(self) -> dict[str, float]:
        """Summarize populated condition residuals, excluding raw diagnostics."""
        result = {}
        residual_names = {
            "dynamics", "costate", "path_violation", "complementarity",
            "multiplier_violation", "alpha_path_violation",
            "alpha_complementarity", "alpha_multiplier_violation",
            "control_bound_violation", "bang_control", "singular",
            "singular_control", "singular_legendre_violation",
            "alpha_boundary", "clearance_boundary",
            "clearance_boundary_signs", "clearance_boundary_stationarity",
        }
        for name, value in self.__dict__.items():
            if name not in residual_names and name not in {
                "initial_transversality", "terminal_transversality"
            }:
                continue
            if isinstance(value, Mapping):
                for key, item in value.items():
                    result[f"{name}.{key}"] = abs(float(item))
            else:
                array = np.asarray(value, dtype=float)
                finite = np.abs(array[np.isfinite(array)])
                if finite.size:
                    result[name] = float(np.max(finite))
        return result


class PontryaginConditions:
    """Build and evaluate PMP conditions for the current five-state model.

    Parameters
    ----------
    aircraft_model:
        A ``PointMassAircraft``-compatible model with ``dynamics(x,u,t)``.
    runway_height:
        ``h_R`` in the same units as model altitude.
    theta:
        Positive terminal weight in ``Theta*zeta(t_f)``.
    alpha_max, u_max:
        Upper alpha bound and symmetric rate limit, in radians and radians/s.
        If omitted, they are inferred from ``aircraft_model.aircraft`` where
        possible; ``u_max`` must otherwise be provided for bang residuals.
    terminal_gamma:
        Prescribed terminal flight-path angle, radians. If omitted, the
        terminal state residual is not reported.
    """

    def __init__(
        self,
        aircraft_model,
        runway_height: float,
        theta: float = 1.0,
        alpha_max: float | None = None,
        u_max: float | None = None,
        terminal_gamma: float | None = None,
    ):
        if getattr(aircraft_model, "STATE_DIM", None) != 5:
            raise ValueError("PontryaginConditions requires a five-state aircraft model.")
        if theta <= 0:
            raise ValueError("theta must be positive for the minimax objective.")
        self.aircraft_model = aircraft_model
        self.runway_height = float(runway_height)
        self.theta = float(theta)
        self.terminal_gamma = terminal_gamma
        if alpha_max is None:
            alpha_max = getattr(
                getattr(getattr(aircraft_model, "aircraft", None), "aerodynamics", None),
                "alpha_max", None,
            )
        self.alpha_max = None if alpha_max is None else float(alpha_max)
        if u_max is None:
            bounds = getattr(getattr(aircraft_model, "problem_config", None), "control_constraints", None)
            if bounds is not None:
                u_max = max(abs(bounds.angle_of_attack_rate_min), abs(bounds.angle_of_attack_rate_max))
        self.u_max = None if u_max is None else float(u_max)
        if self.u_max is not None and self.u_max <= 0:
            raise ValueError("u_max must be positive.")
        self._build_symbolics()

    def _build_symbolics(self):
        x = ca.MX.sym("state", 6)
        lam = ca.MX.sym("costate", 6)
        u = ca.MX.sym("alpha_rate")
        t = ca.MX.sym("time")
        mu_alpha = ca.MX.sym("mu_alpha")
        mu_clearance = ca.MX.sym("mu_clearance")
        y = x[:5]
        f_aircraft = self.aircraft_model.dynamics(y, ca.vertcat(u), t)
        f = ca.vertcat(f_aircraft, 0.0)
        H = ca.dot(lam, f)
        lambda_dot = -ca.gradient(H, x)

        # Switching function and derivatives along the canonical equations.
        phi = ca.jacobian(H, u)
        canonical = ca.vertcat(x, lam)
        canonical_rhs = ca.vertcat(f, lambda_dot)
        phi_dot = ca.jacobian(phi, canonical) @ canonical_rhs + ca.jacobian(phi, t)
        phi_ddot = (
            ca.jacobian(phi_dot, canonical) @ canonical_rhs
            + ca.jacobian(phi_dot, t)
        )
        singular_a = ca.substitute(phi_ddot, u, 0.0)
        singular_b = ca.jacobian(phi_ddot, u)
        phi_u = ca.jacobian(phi, u)
        phi_dot_u = ca.jacobian(phi_dot, u)
        phi_ddot_uu = ca.jacobian(singular_b, u)
        singular_control = ca.if_else(
            ca.fabs(singular_b) > 1e-12,
            -singular_a / ca.if_else(ca.fabs(singular_b) > 1e-12, singular_b, 1.0),
            float("nan"),
        )

        # Lie derivatives of S=h_R-h-zeta along the primal dynamics.
        S = self.runway_height - x[1] - x[5]
        S1 = ca.jacobian(S, x) @ f + ca.jacobian(S, t)
        S2 = ca.jacobian(S1, x) @ f + ca.jacobian(S1, t)
        S3 = ca.jacobian(S2, x) @ f + ca.jacobian(S2, t)
        clearance_a = ca.substitute(S3, u, 0.0)
        clearance_b = ca.jacobian(S3, u)
        clearance_control = ca.if_else(
            ca.fabs(clearance_b) > 1e-12,
            -clearance_a / ca.if_else(ca.fabs(clearance_b) > 1e-12, clearance_b, 1.0),
            float("nan"),
        )

        if self.alpha_max is None:
            Sa = ca.MX(float("nan"))
            Sa1 = ca.MX(float("nan"))
        else:
            Sa = x[4] - self.alpha_max
            Sa1 = ca.jacobian(Sa, x) @ f + ca.jacobian(Sa, t)

        # Paper state-boundary Hamiltonians. State-constraint multipliers are
        # densities on active boundary arcs; atoms at junctions are handled
        # explicitly by state_constraint_jump_residual below.
        H_alpha_boundary = H + mu_alpha * Sa1
        H_clearance_boundary = H + mu_clearance * S3
        lambda_dot_alpha_boundary = -ca.gradient(H_alpha_boundary, x)
        lambda_dot_clearance_boundary = -ca.gradient(H_clearance_boundary, x)

        self.symbolic = {
            "state": x, "costate": lam, "control": u, "time": t,
            "multiplier_alpha": mu_alpha, "multiplier_clearance": mu_clearance,
            "dynamics": f, "hamiltonian": H, "costate_rhs": lambda_dot,
            "switching": phi, "switching_dot": phi_dot,
            "switching_ddot": phi_ddot, "singular_a": singular_a,
            "singular_b": singular_b, "singular_control": singular_control,
            "switching_u": phi_u, "switching_dot_u": phi_dot_u,
            "switching_ddot_uu": phi_ddot_uu,
            "clearance": S, "clearance_d1": S1, "clearance_d2": S2,
            "clearance_d3": S3, "clearance_a": clearance_a,
            "clearance_b": clearance_b, "clearance_control": clearance_control,
            "alpha_constraint": Sa, "alpha_constraint_d1": Sa1,
            "hamiltonian_alpha_boundary": H_alpha_boundary,
            "hamiltonian_clearance_boundary": H_clearance_boundary,
            "costate_rhs_alpha_boundary": lambda_dot_alpha_boundary,
            "costate_rhs_clearance_boundary": lambda_dot_clearance_boundary,
        }
        args = [x, lam, u, t, mu_alpha, mu_clearance]
        outputs = [f, H, lambda_dot, phi, phi_dot, phi_ddot,
                   singular_a, singular_b, singular_control,
                   S, S1, S2, S3, clearance_a, clearance_b, clearance_control,
                   Sa, Sa1, H_alpha_boundary, H_clearance_boundary,
                   lambda_dot_alpha_boundary, lambda_dot_clearance_boundary,
                   phi_u, phi_dot_u, singular_b, phi_ddot_uu,
                   ca.jacobian(H_clearance_boundary, u)]
        self._function = ca.Function("bmp_pmp_conditions", args, outputs)

    @property
    def hamiltonian(self):
        """Return the free-arc Hamiltonian expression (CasADi MX)."""
        return self.symbolic["hamiltonian"]

    @property
    def costate_rhs(self):
        """Return ``-H_y`` on arcs away from state-constraint measures."""
        return self.symbolic["costate_rhs"]

    @property
    def switching_function(self):
        return self.symbolic["switching"]

    def evaluate(self, times, states, controls, costates, *,
                 clearance_multipliers=None,
                 alpha_multipliers=None,
                 clearance_multiplier_derivatives=None,
                 arcs=None, initial_state=None, terminal_state=None,
                 state_derivatives=None, costate_derivatives=None) -> OptimalityResiduals:
        """Evaluate necessary-condition residuals along sampled trajectories.

        ``states`` and ``costates`` may be ``(samples, 6)`` or ``(6, samples)``;
        controls may be ``(samples,)`` or ``(1, samples)``. Controls/costates
        must be continuous PMP candidates, not raw NLP duals. If derivatives
        are omitted, finite differences are taken within each contiguous arc;
        junction/touch samples are excluded. Supply arc labels at switches and
        state-constraint junctions. ``arcs`` accepts ``free``, ``bang``, ``singular``,
        ``alpha_boundary`` or ``clearance_boundary`` labels.
        """
        times = np.asarray(times, dtype=float).reshape(-1)
        X = self._samples(states, 6, "states")
        L = self._samples(costates, 6, "costates")
        U = np.asarray(controls, dtype=float).reshape(-1)
        n = len(times)
        if X.shape[1] != n or L.shape[1] != n or U.size != n:
            raise ValueError("times, states, controls, and costates must have equal sample counts.")
        if n < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("times must contain at least two strictly increasing samples.")
        # On a clearance boundary, mu_3 multiplies S^(3) in the paper's
        # boundary Hamiltonian. The same state-constraint multiplier obeys
        # mu_3*S=0; touch-point atoms are checked by the junction helper.
        mu_c = self._sample_vector(clearance_multipliers, n, default=0.0)
        mu_a = self._sample_vector(alpha_multipliers, n, default=0.0)
        if arcs is None:
            arcs = ["free"] * n
        if len(arcs) != n:
            raise ValueError("arcs must have one label per trajectory sample.")

        values = [self._function(X[:, i], L[:, i], U[i], times[i], mu_a[i], mu_c[i])
                  for i in range(n)]
        def arr(k):
            columns = [np.asarray(value[k], dtype=float).reshape(-1) for value in values]
            return np.column_stack(columns)
        f, H_free_values, lam_rhs = arr(0), arr(1).ravel(), arr(2)
        phi, phi_dot, phi_ddot = arr(3).ravel(), arr(4).ravel(), arr(5).ravel()
        sing_a, sing_b, sing_u = arr(6).ravel(), arr(7).ravel(), arr(8).ravel()
        singular_order = np.vstack((arr(22).ravel(), arr(23).ravel(), arr(24).ravel()))
        singular_affinity = arr(25).ravel()
        clearance_stationarity_values = arr(26).ravel()
        S, S1, S2, S3 = (arr(k).ravel() for k in (9, 10, 11, 12))
        clear_a, clear_b, clear_u = (arr(k).ravel() for k in (13, 14, 15))
        Sa, Sa1 = arr(16).ravel(), arr(17).ravel()
        H_alpha_values, H_clearance_values = arr(18).ravel(), arr(19).ravel()
        alpha_rhs, clearance_rhs = arr(20), arr(21)
        H_values = H_free_values.copy()

        Xdot = (
            self._segmented_derivative(times, X, arcs)
            if state_derivatives is None
            else self._samples(state_derivatives, 6, "state_derivatives")
        )
        Ldot = (
            self._segmented_derivative(times, L, arcs)
            if costate_derivatives is None
            else self._samples(costate_derivatives, 6, "costate_derivatives")
        )
        dyn_resid = Xdot - f
        costate_resid = Ldot - lam_rhs
        for i, arc in enumerate(arcs):
            arc = str(arc).lower()
            if arc == "alpha_boundary":
                H_values[i] = H_alpha_values[i]
                costate_resid[:, i] = Ldot[:, i] - alpha_rhs[:, i]
            elif arc == "clearance_boundary":
                H_values[i] = H_clearance_values[i]
                costate_resid[:, i] = Ldot[:, i] - clearance_rhs[:, i]

        path_violation = np.maximum(S, 0.0)
        comp = mu_c * S
        mu_violation = np.maximum(-mu_c, 0.0)
        if self.alpha_max is None:
            alpha_violation = alpha_comp = alpha_mu_violation = np.full(n, np.nan)
        else:
            alpha_violation = np.maximum(Sa, 0.0)
            alpha_comp = mu_a * Sa
            alpha_mu_violation = np.maximum(-mu_a, 0.0)

        if self.u_max is None:
            control_violation = np.full(n, np.nan)
        else:
            control_violation = np.maximum(np.abs(U) - self.u_max, 0.0)

        bang_resid = np.full(n, np.nan)
        singular_resid = np.full((3, n), np.nan)
        singular_control_resid = np.full(n, np.nan)
        singular_legendre_violation = np.full(n, np.nan)
        alpha_boundary_resid = np.full((3, n), np.nan)
        clearance_boundary_resid = np.full((5, n), np.nan)
        clearance_boundary_signs = np.full((4, n), np.nan)
        clearance_stationarity = np.full(n, np.nan)
        multiplier_derivs = self._multiplier_derivatives(
            times, mu_c, clearance_multiplier_derivatives, arcs
        )
        for i, arc in enumerate(arcs):
            arc = str(arc).lower()
            if arc == "bang":
                if self.u_max is None:
                    raise ValueError("u_max is required to evaluate bang arcs.")
                if phi[i] < 0:
                    bang_resid[i] = U[i] - self.u_max
                elif phi[i] > 0:
                    bang_resid[i] = U[i] + self.u_max
            elif arc == "singular":
                singular_resid[:, i] = (phi[i], phi_dot[i], phi_ddot[i])
                singular_control_resid[i] = U[i] - sing_u[i]
                # BMP equation (22), with B_sing = d(phi_ddot)/du.
                singular_legendre_violation[i] = max(sing_b[i], 0.0)
            elif arc == "alpha_boundary":
                alpha_boundary_resid[:, i] = (Sa[i], U[i], mu_a[i] + L[4, i])
            elif arc == "clearance_boundary":
                # H_b = H + mu_3*(A+B*u); minimization on the boundary
                # requires H_{b,u}=lambda_alpha + mu_3*B=0.
                clearance_boundary_resid[:, i] = (
                    S[i], S1[i], S2[i], U[i] - clear_u[i],
                    clearance_stationarity_values[i],
                )
                clearance_stationarity[i] = clearance_stationarity_values[i]
                mu_d1, mu_d2, mu_d3 = (multiplier_derivs[k][i] for k in (1, 2, 3))
                # BMP (66): sigma_0,sigma_1,sigma_2>0 and
                # mu>0, mu_dot<0, mu_ddot>=0, mu^(3)<0.
                clearance_boundary_signs[:, i] = (
                    max(-mu_c[i], 0.0), max(mu_d1, 0.0),
                    max(-mu_d2, 0.0), max(mu_d3, 0.0),
                )
            elif arc not in {"free", "junction", "touch"}:
                raise ValueError(f"Unknown arc label: {arc}")

        initial_trans = {}
        if not (initial_state and initial_state.get("zeta") is not None):
            initial_trans["zeta_costate"] = float(L[5, 0])
        if initial_state:
            for name, idx in STATE_INDEX.items():
                if name in initial_state and initial_state[name] is not None:
                    initial_trans[f"state_{name}"] = float(X[idx, 0] - initial_state[name])
        terminal_fixed = {
            name for name, value in (terminal_state or {}).items()
            if value is not None
        }
        terminal_trans = {
            name: float(L[idx, -1]) for name, idx in STATE_INDEX.items()
            if name in {"x", "h", "V", "alpha"}
            and name not in terminal_fixed
        }
        if "zeta" not in terminal_fixed:
            terminal_trans["zeta_costate_minus_theta"] = float(L[5, -1] - self.theta)
        if self.terminal_gamma is not None:
            terminal_trans["gamma_state"] = float(X[3, -1] - self.terminal_gamma)
        if terminal_state:
            for name, idx in STATE_INDEX.items():
                if name in terminal_state and terminal_state[name] is not None:
                    terminal_trans[f"state_{name}"] = float(X[idx, -1] - terminal_state[name])

        return OptimalityResiduals(
            dynamics=dyn_resid, hamiltonian=H_values,
            costate=costate_resid,
            switching=phi, switching_derivative=phi_dot,
            switching_second_derivative=phi_ddot,
            singular_control_order=singular_order,
            singular_affinity=singular_affinity,
            path_constraint=S, path_violation=path_violation,
            complementarity=comp, multiplier_violation=mu_violation,
            alpha_path_constraint=Sa, alpha_path_violation=alpha_violation,
            alpha_complementarity=alpha_comp,
            alpha_multiplier_violation=alpha_mu_violation,
            control_bound_violation=control_violation,
            bang_control=bang_resid, singular=singular_resid,
            singular_control=singular_control_resid,
            singular_legendre_violation=singular_legendre_violation,
            alpha_boundary=alpha_boundary_resid,
            clearance_boundary=clearance_boundary_resid,
            clearance_boundary_signs=clearance_boundary_signs,
            clearance_boundary_stationarity=clearance_stationarity,
            initial_transversality=initial_trans,
            terminal_transversality=terminal_trans,
        )

    def state_constraint_jump_residual(self, costate_minus, costate_plus,
                                       state, control, time, *,
                                       atoms: Mapping[int, float],
                                       constraint="clearance"):
        """Residual for a paper-form state-constraint junction jump.

        For ``constraint='clearance'``, ``atoms[j]`` multiplies
        ``grad(S^(j))`` for j=0,1,2. For ``constraint='alpha'`` only j=0 is
        valid. The returned expression is ``lambda_plus-lambda_minus +
        sum sigma_j grad(S^(j))``. Atom sign conditions are junction-specific
        and must be supplied/checked according to the entry, exit, or touch
        case (the minimax touch atom in the paper is positive).
        """
        x = ca.MX.sym("jump_state", 6)
        u = ca.MX.sym("jump_control")
        t = ca.MX.sym("jump_time")
        f = ca.vertcat(self.aircraft_model.dynamics(x[:5], ca.vertcat(u), t), 0.0)
        if constraint == "clearance":
            S = self.runway_height - x[1] - x[5]
            derivatives = [S]
            for _ in range(2):
                derivatives.append(ca.jacobian(derivatives[-1], x) @ f + ca.jacobian(derivatives[-1], t))
            max_order = 2
        elif constraint == "alpha":
            if self.alpha_max is None:
                raise ValueError("alpha_max is needed for alpha-state junction conditions.")
            derivatives = [x[4] - self.alpha_max]
            max_order = 0
        else:
            raise ValueError("constraint must be 'clearance' or 'alpha'.")
        if any(int(j) < 0 or int(j) > max_order for j in atoms):
            raise ValueError(f"Atom derivative order must be between 0 and {max_order}.")
        jump = ca.MX.zeros(6, 1)
        for j, sigma in atoms.items():
            jump += float(sigma) * ca.gradient(derivatives[int(j)], x)
        expr = jump
        fn = ca.Function("bmp_state_constraint_jump", [x, u, t], [expr])
        return (np.asarray(costate_plus, dtype=float).reshape(6)
                - np.asarray(costate_minus, dtype=float).reshape(6)
                + np.asarray(fn(np.asarray(state, dtype=float).reshape(6), float(control), float(time))).reshape(6))

    @staticmethod
    def multiple_shooting_defect_duals_to_costates(defect_duals, *,
                                                   objective_scale=1.0,
                                                   defect_scale=1.0):
        """Convert multiple-shooting equality duals to discrete adjoints.

        The repository imposes ``g_k = X[k+1] - F_k(X[k], U[k]) = 0``.
        With Lagrangian ``J + sum(pi_k.T @ g_k)``, KKT stationarity gives
        ``lambda[k+1] = -pi_k`` for an unscaled physical objective and defect.
        More generally, if the NLP uses ``J_hat=J/objective_scale`` and
        ``g_hat=g/defect_scale``, this returns
        ``lambda[k+1] = -objective_scale * pi_hat / defect_scale``.

        ``defect_duals`` must have shape ``(intervals, states)``; the returned
        array contains right-endpoint adjoints for nodes 1..N and does not
        infer the initial costate. These are discrete adjoints, not exact
        continuous costates. Do not use this conversion for collocation, a
        differently signed defect, or undocumented IPOPT internal scaling.
        """
        pi = np.asarray(defect_duals, dtype=float)
        if pi.ndim != 2:
            raise ValueError("defect_duals must have shape (intervals, states).")
        scale = np.asarray(defect_scale, dtype=float)
        if np.any(scale == 0):
            raise ValueError("defect_scale entries must be nonzero.")
        try:
            return -float(objective_scale) * pi / scale
        except ValueError as exc:
            raise ValueError("defect_scale must be scalar or one value per state.") from exc

    @staticmethod
    def hamiltonian_jump_residual(hamiltonian_minus, hamiltonian_plus):
        """Free-junction residual ``H(t+) - H(t-)``.

        Both paper state constraints have no explicit time dependence, so the
        Hamiltonian is continuous at an unconstrained-time entry/exit point
        (with no junction cost). Fixed-endpoint transversality is separate.
        """
        return float(hamiltonian_plus) - float(hamiltonian_minus)

    @staticmethod
    def interior_data_junction_residual(costate_minus, costate_plus,
                                        hamiltonian_minus, hamiltonian_plus,
                                        multiplier, normal_state,
                                        normal_time=0.0, point_residual=0.0):
        """BMP interior-point jump conditions, Eqs. (24)--(26).

        ``normal_state`` and ``normal_time`` are the derivatives of a known
        matching condition ``N(y,t)=0``. The paper convention is
        ``lambda_plus=lambda_minus-multiplier*N_y`` and
        ``H_minus=H_plus+multiplier*N_t``. For a spatial wind-profile match,
        for example, ``N=x-x_match``, ``N_y=e_x`` and ``N_t=0``.
        """
        ny = np.asarray(normal_state, dtype=float).reshape(6)
        lm = np.asarray(costate_minus, dtype=float).reshape(6)
        lp = np.asarray(costate_plus, dtype=float).reshape(6)
        sigma = float(multiplier)
        return {
            "point_condition": float(point_residual),
            "costate_jump": lp - lm + sigma * ny,
            "hamiltonian_jump": (
                float(hamiltonian_plus) - float(hamiltonian_minus)
                + sigma * float(normal_time)
            ),
        }

    def clearance_touch_conditions(self, costate_minus, costate_plus, state,
                                   control, time, *,
                                   hamiltonian_minus=None,
                                   hamiltonian_plus=None):
        """Paper's isolated minimax-touch conditions.

        At the interior touch point the constraint has third order, so the
        first two tangencies ``S=0`` and ``S_dot=0`` hold. The point multiplier
        is ``delta=Theta>0``; the costate jump uses the paper convention
        ``lambda_plus=lambda_minus-delta*grad(S)``. If both Hamiltonian values
        are provided, their free-junction continuity residual is included.
        """
        x = ca.MX.sym("touch_state", 6)
        u = ca.MX.sym("touch_control")
        t = ca.MX.sym("touch_time")
        f = ca.vertcat(self.aircraft_model.dynamics(x[:5], ca.vertcat(u), t), 0.0)
        S = self.runway_height - x[1] - x[5]
        S1 = ca.jacobian(S, x) @ f + ca.jacobian(S, t)
        tangency_fn = ca.Function("bmp_clearance_touch", [x, u, t], [S, S1])
        tangency = np.asarray(tangency_fn(
            np.asarray(state, dtype=float).reshape(6), float(control), float(time)
        ), dtype=float).reshape(2)
        result = {
            "point_multiplier": self.theta,
            "point_multiplier_sign_violation": max(-self.theta, 0.0),
            "tangency": tangency,
            "costate_jump": self.state_constraint_jump_residual(
                costate_minus, costate_plus, state, control, time,
                atoms={0: self.theta}, constraint="clearance",
            ),
        }
        if hamiltonian_minus is not None and hamiltonian_plus is not None:
            result["hamiltonian_jump"] = self.hamiltonian_jump_residual(
                hamiltonian_minus, hamiltonian_plus
            )
        return result

    def alpha_boundary_junction(self, costate_minus, costate_plus, state,
                                *, entry, atom=0.0, boundary_control=0.0):
        """First-order alpha-bound junction with the paper's entry sign.

        At entry, ``lambda_alpha(+) = lambda_alpha(-) - a0`` with ``a0>=0``.
        The exit costate is continuous. The returned state residual checks the
        active face ``alpha=alpha_max``; the caller supplies the one-sided
        atom ``a0`` when applying the entry formula.
        """
        if self.alpha_max is None:
            raise ValueError("alpha_max is needed for alpha-bound junction conditions.")
        cm = np.asarray(costate_minus, dtype=float).reshape(6)
        cp = np.asarray(costate_plus, dtype=float).reshape(6)
        x = np.asarray(state, dtype=float).reshape(6)
        if entry:
            jump = self.state_constraint_jump_residual(
                cm, cp, x, 0.0, 0.0, atoms={0: float(atom)}, constraint="alpha"
            )
            sign_violation = max(-float(atom), 0.0)
        else:
            jump = cp - cm
            sign_violation = 0.0
        return {
            "active_face": float(x[4] - self.alpha_max),
            "boundary_control": float(boundary_control),
            "costate_jump": jump,
            "atom": float(atom) if entry else 0.0,
            "atom_sign_violation": sign_violation,
        }

    def clearance_boundary_entry(self, costate_minus, costate_plus, state,
                                control, time, *, atoms: Mapping[int, float],
                                hamiltonian_minus=None,
                                hamiltonian_plus=None,
                                alpha_costate_minus=None,
                                control_minus=None,
                                control_plus=None):
        """Third-order clearance boundary entry conditions.

        Checks entry tangency ``S=S_dot=S_ddot=0``, the costate jump generated
        by the supplied ``sigma_0,sigma_1,sigma_2`` coefficients, their BMP
        positive-sign condition, and (when supplied) Hamiltonian continuity
        and the paper's alpha corner product condition.
        """
        if {int(j) for j in atoms} != {0, 1, 2}:
            raise ValueError("Clearance entry requires atoms sigma_0, sigma_1, and sigma_2.")
        x = ca.MX.sym("clearance_entry_state", 6)
        u = ca.MX.sym("clearance_entry_control")
        t = ca.MX.sym("clearance_entry_time")
        f = ca.vertcat(self.aircraft_model.dynamics(x[:5], ca.vertcat(u), t), 0.0)
        derivs = [self.runway_height - x[1] - x[5]]
        for _ in range(2):
            derivs.append(ca.jacobian(derivs[-1], x) @ f + ca.jacobian(derivs[-1], t))
        fn = ca.Function("bmp_clearance_entry_tangency", [x, u, t], [*derivs])
        tangent = np.asarray(fn(np.asarray(state, dtype=float).reshape(6),
                                float(control), float(time)), dtype=float).reshape(3)
        jump = self.state_constraint_jump_residual(
            costate_minus, costate_plus, state, control, time,
            atoms=atoms, constraint="clearance",
        )
        result = {
            "tangency": tangent,
            "costate_jump": jump,
            "atom_sign_violations": {
                int(j): max(-float(value), 0.0) for j, value in atoms.items()
            },
        }
        if hamiltonian_minus is not None and hamiltonian_plus is not None:
            result["hamiltonian_jump"] = self.hamiltonian_jump_residual(
                hamiltonian_minus, hamiltonian_plus
            )
        if all(value is not None for value in
               (alpha_costate_minus, control_minus, control_plus)):
            result["alpha_corner_product"] = float(alpha_costate_minus) * (
                float(control_minus) - float(control_plus)
            )
        return result

    def clearance_boundary_exit(self, costate_minus, costate_plus, state,
                               control, time, *, atoms: Mapping[int, float],
                               hamiltonian_minus=None,
                               hamiltonian_plus=None,
                               alpha_costate_minus=None,
                               alpha_costate_plus=None,
                               control_minus=None,
                               control_plus=None,
                               multiplier_exit=None,
                               multiplier_dot_exit=None):
        """Third-order clearance boundary exit conditions and jump residual.

        The user supplies the signed jump coefficients for the orientation in
        the paper's exit formula. This avoids silently reusing the entry sign
        when relating the free and constrained adjoint branches. The method
        checks the three boundary tangencies, Hamiltonian continuity, the
        alpha corner product (BMP (65)), and the order-three endpoint
        conditions ``mu_3(t_exit)=mu_dot_3(t_exit)=0`` when provided.
        """
        if {int(j) for j in atoms} != {0, 1, 2}:
            raise ValueError("Clearance exit requires atoms sigma_0, sigma_1, and sigma_2.")
        x = ca.MX.sym("clearance_exit_state", 6)
        u = ca.MX.sym("clearance_exit_control")
        t = ca.MX.sym("clearance_exit_time")
        f = ca.vertcat(self.aircraft_model.dynamics(x[:5], ca.vertcat(u), t), 0.0)
        derivs = [self.runway_height - x[1] - x[5]]
        for _ in range(2):
            derivs.append(ca.jacobian(derivs[-1], x) @ f + ca.jacobian(derivs[-1], t))
        fn = ca.Function("bmp_clearance_exit_tangency", [x, u, t], [*derivs])
        tangent = np.asarray(fn(np.asarray(state, dtype=float).reshape(6),
                                float(control), float(time)), dtype=float).reshape(3)
        jump = self.state_constraint_jump_residual(
            costate_minus, costate_plus, state, control, time,
            atoms=atoms, constraint="clearance",
        )
        result = {
            "tangency": tangent,
            "costate_jump": jump,
            "atom_values": {int(j): float(v) for j, v in atoms.items()},
        }
        if hamiltonian_minus is not None and hamiltonian_plus is not None:
            result["hamiltonian_jump"] = self.hamiltonian_jump_residual(
                hamiltonian_minus, hamiltonian_plus
            )
        if all(value is not None for value in
               (alpha_costate_minus, alpha_costate_plus,
                control_minus, control_plus)):
            result["alpha_corner_product"] = (
                float(alpha_costate_minus) * float(control_minus)
                - float(alpha_costate_plus) * float(control_plus)
            )
        if multiplier_exit is not None:
            result["multiplier_exit"] = float(multiplier_exit)
        if multiplier_dot_exit is not None:
            result["multiplier_dot_exit"] = float(multiplier_dot_exit)
        return result

    def boundary_arc_values(self, state, costate, control, time, *,
                            multiplier_alpha=0.0, multiplier_clearance=0.0):
        """Return boundary Hamiltonians and boundary costate RHS values."""
        result = self._function(state, costate, control, time,
                                multiplier_alpha, multiplier_clearance)
        names = ("H_alpha_boundary", "H_clearance_boundary",
                 "costate_rhs_alpha_boundary", "costate_rhs_clearance_boundary")
        return {name: np.asarray(result[index], dtype=float)
                for name, index in zip(names, (18, 19, 20, 21))}

    @staticmethod
    def _samples(values, dim, name):
        a = np.asarray(values, dtype=float)
        if a.ndim == 1 and dim == 1:
            a = a.reshape(1, -1)
        if a.ndim != 2:
            raise ValueError(f"{name} must be a two-dimensional array.")
        if a.shape[0] == dim:
            return a
        if a.shape[1] == dim:
            return a.T
        raise ValueError(f"{name} must have one dimension equal to {dim}.")

    @staticmethod
    def _sample_vector(values, n, default):
        if values is None:
            return np.full(n, default, dtype=float)
        a = np.asarray(values, dtype=float).reshape(-1)
        if a.size == 1:
            return np.full(n, float(a[0]), dtype=float)
        if a.size != n:
            raise ValueError("Each multiplier must be scalar or have one value per sample.")
        return a

    @staticmethod
    def _multiplier_derivatives(times, multiplier, supplied, arcs):
        """First three sampled time derivatives of a boundary multiplier."""
        if supplied is None:
            derivatives = [np.asarray(multiplier, dtype=float)]
            for _ in range(3):
                derivatives.append(PontryaginConditions._segmented_derivative(
                    times, derivatives[-1].reshape(1, -1), arcs,
                    selected_arc="clearance_boundary",
                ).reshape(-1))
            return derivatives
        result = [np.asarray(multiplier, dtype=float)]
        for order in (1, 2, 3):
            if order not in supplied:
                raise ValueError("clearance_multiplier_derivatives must provide keys 1, 2, and 3.")
            result.append(np.asarray(supplied[order], dtype=float).reshape(-1))
            if result[-1].size != len(times):
                raise ValueError("Each supplied multiplier derivative must match the sample count.")
        return result

    @staticmethod
    def _segmented_derivative(times, trajectory, arcs, selected_arc=None):
        """Differentiate within smooth arc runs, never across a junction."""
        labels = [str(arc).lower() for arc in arcs]
        out = np.full_like(trajectory, np.nan, dtype=float)
        eligible = np.array([
            label not in {"junction", "touch"}
            and (selected_arc is None or label == selected_arc)
            for label in labels
        ])
        start = 0
        while start < len(times):
            if not eligible[start]:
                start += 1
                continue
            label = labels[start]
            stop = start + 1
            while (stop < len(times) and eligible[stop]
                   and labels[stop] == label):
                stop += 1
            if stop - start >= 2:
                segment_times = times[start:stop]
                edge_order = 2 if stop - start >= 3 else 1
                out[:, start:stop] = np.gradient(
                    trajectory[:, start:stop], segment_times,
                    axis=1, edge_order=edge_order,
                )
            start = stop
        return out


def build_pontryagin_conditions(aircraft_model, runway_height, **kwargs):
    """Convenience constructor for :class:`PontryaginConditions`."""
    return PontryaginConditions(aircraft_model, runway_height, **kwargs)

