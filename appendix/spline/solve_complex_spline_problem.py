from pathlib import Path
import csv

import casadi as ca
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import brentq
from scipy.integrate import quad

# ============================================================
# 1. Configuration
# ============================================================

T = 1.0
N = 200                 # Must be even: t = 0.5 must be a mesh node
L = 0.05                # State constraint y(t) <= L
# The best solution touches y = L only for L < ~0.019 (dip) and ~1.04 < L < ~1.12 (arch)
L_VALUES = (0.01, 0.015, 0.05, 0.5, 1.0, 1.03, 1.04, 1.05, 1.06, 1.08, 1.1, 1.5, 2.0)
C = 2.5
initial_a_values = [-21.2823, 13.8801, -15.0, -30.0, -40.0]
IPOPT_TOL = 1e-10

# Contact-point homotopy: at the left/right contact times the state is pinned
# to y = L - delta and delta is continued from 0 up to CONTACT_GAP_MAX.
CONTACT_TOL = 1e-6      # A point touches the boundary if y >= L - CONTACT_TOL
CONTACT_GAP_MAX = 0.05
N_CONTACT_GAPS = 11

# Interior points at which the state constraint is enforced
PATH_SAMPLES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
PLOT_DIR = Path(__file__).resolve().parents[2] / "data" / "spline"
ARC_QUAD_NODES, ARC_QUAD_WEIGHTS = np.polynomial.legendre.leggauss(5)

# ============================================================
# 3. Trajectory reconstruction
# ============================================================

def reconstruct_trajectory(solution, points_per_interval=100):
    """
    Reconstruct the trajectory using the exact state polynomial
    for piecewise-constant acceleration.
    """
    t_nodes = solution["t"]
    y_nodes, v_nodes = solution["X"]
    u = solution["U"]

    dense_t = []
    dense_y = []

    for k in range(len(t_nodes) - 1):
        h = t_nodes[k + 1] - t_nodes[k]

        tau = np.linspace(
            0.0, h,
            points_per_interval,
            endpoint=False
        )

        y = (
            y_nodes[k]
            + v_nodes[k] * tau
            + 0.5 * u[k] * tau**2
        )

        dense_t.extend(t_nodes[k] + tau)
        dense_y.extend(y)

    dense_t.append(t_nodes[-1])
    dense_y.append(y_nodes[-1])

    return np.asarray(dense_t), np.asarray(dense_y)


def trajectory_symmetry_error(solution):
    """Return max_t |y(t) - y(T-t)| for the reconstructed ZOH trajectory.

    On each mesh interval both terms are quadratic, so check the interval
    endpoints and any interior stationary point of their difference.
    """
    t_nodes = np.asarray(solution["t"], dtype=float)
    y_nodes, v_nodes = np.asarray(solution["X"], dtype=float)
    u = np.asarray(solution["U"], dtype=float)

    if not np.allclose(t_nodes, T - t_nodes[::-1], atol=1e-12, rtol=0.0):
        raise ValueError("The mesh must be symmetric around T/2.")

    max_error = 0.0
    for k in range(len(t_nodes) - 1):
        j = len(u) - 1 - k
        h = t_nodes[k + 1] - t_nodes[k]

        # With reflected intervals, the mirrored local time is h - tau.
        # The difference is d(tau) = A*tau**2 + B*tau + C.
        A = 0.5 * (u[k] - u[j])
        B = v_nodes[k] + v_nodes[j] + u[j] * h
        C0 = y_nodes[k] - y_nodes[j] - v_nodes[j] * h - 0.5 * u[j] * h**2

        candidates = [0.0, h]
        if abs(A) > 1e-14:
            tau_stationary = -B / (2.0 * A)
            if 0.0 < tau_stationary < h:
                candidates.append(tau_stationary)

        for tau in candidates:
            difference = A * tau**2 + B * tau + C0
            max_error = max(max_error, abs(float(difference)))

    return max_error


def independent_feasibility_check(solution, L):
    """Recheck endpoint, dynamics, arc length, and path feasibility."""
    t = np.asarray(solution["t"], dtype=float)
    X = np.asarray(solution["X"], dtype=float)
    u = np.asarray(solution["U"], dtype=float)
    y, v = X

    endpoint_residuals = np.array([
        y[0], v[0] - 1.0, y[-1], v[-1] + 1.0
    ])
    h = np.diff(t)
    y_next = y[:-1] + h * v[:-1] + 0.5 * h**2 * u
    v_next = v[:-1] + h * u
    dynamics_residual = max(
        float(np.max(np.abs(y[1:] - y_next))),
        float(np.max(np.abs(v[1:] - v_next)))
    )

    # Integrate each linear-velocity segment adaptively, independently of
    # the trapezoidal arc-length equality used by the NLP.
    fine_arc_length = sum(
        quad(
            lambda tau, vk=v[k], uk=u[k]: np.sqrt(1.0 + (vk + uk * tau)**2),
            0.0,
            h[k],
            epsabs=1e-12,
            epsrel=1e-12
        )[0]
        for k in range(len(u))
    )

    # A fine dense sample is reported, and the exact segment maxima provide
    # the conservative continuous-time obstacle check.
    _, dense_y = reconstruct_trajectory(solution, points_per_interval=1000)
    exact_max_y = -np.inf
    for k, hk in enumerate(h):
        candidates = [0.0, float(hk)]
        if abs(u[k]) > 1e-14:
            tau_star = -v[k] / u[k]
            if 0.0 < tau_star < hk:
                candidates.append(float(tau_star))
        exact_max_y = max(
            exact_max_y,
            *(y[k] + v[k] * tau + 0.5 * u[k] * tau**2 for tau in candidates)
        )

    return {
        "endpoint_residual_inf": float(np.max(np.abs(endpoint_residuals))),
        "endpoint_residuals": endpoint_residuals,
        "dynamics_residual_inf": dynamics_residual,
        "fine_arc_length": float(fine_arc_length),
        "arc_length_residual": float(fine_arc_length - C),
        "dense_max_y": float(np.max(dense_y)),
        "exact_max_y": float(exact_max_y),
        "exact_obstacle_violation": max(0.0, float(exact_max_y - L))
    }

# ============================================================
# 4. Direct multiple-shooting solver
# ============================================================

def solve_ocp(
    L,
    contact_times=None,
    contact_gap=None,
    previous_solution=None,
    initial_a=None
):
    """
    Solve

        min 1/2 integral_0^1 u(t)^2 dt

    subject to

        y' = v
        v' = u
        y(t) <= L
        integral_0^1 sqrt(1+v^2) dt = C

        y(0) = 0
        v(0) = 1
        y(1) = 0
        v(1) = -1

    Optionally add the parametric equalities

        y(t_c) = L - contact_gap   for every t_c in contact_times.

    The control u is piecewise constant on each interval.
    """

    if N % 2 != 0:
        raise ValueError("N must be even.")

    if L <= 0:
        raise ValueError("L must be strictly positive.")

    contact_times = [] if contact_times is None else [float(t_c) for t_c in contact_times]
    if contact_times:
        if contact_gap is None or contact_gap < 0:
            raise ValueError("contact_gap must be provided and nonnegative.")
        if min(contact_times) < 0.0 or max(contact_times) > T:
            raise ValueError("contact_times must lie in [0, T].")

    h = T / N
    t = np.linspace(0.0, T, N + 1)

    # --------------------------------------------------------
    # Decision variables
    # --------------------------------------------------------

    X = ca.MX.sym("X", 2, N + 1)
    U = ca.MX.sym("U", N)

    # --------------------------------------------------------
    # Objective
    # --------------------------------------------------------

    objective = 0.5 * h * ca.sumsqr(U)

    # --------------------------------------------------------
    # Exact zero-order-hold dynamics
    # --------------------------------------------------------

    defects = []

    for k in range(N):
        y_next = (
            X[0, k]
            + h * X[1, k]
            + 0.5 * h**2 * U[k]
        )
        v_next = X[1, k] + h * U[k]

        defects.append(
            X[:, k + 1] - ca.vertcat(y_next, v_next)
        )

    dynamics = ca.vertcat(*defects)


    # --------------------------------------------------------
    # Boundary conditions
    # --------------------------------------------------------

    boundary = ca.vertcat(
        X[0, 0],
        X[1, 0] - 1.0,
        X[0, N],
        X[1, N] + 1.0
    )


    # --------------------------------------------------------
    # Fixed arc-length constraint (5-point Gauss-Legendre per segment).
    # This integrates the actual linear velocity profile induced by each
    # piecewise-constant control, unlike trapezoidal integration at nodes.
    # --------------------------------------------------------

    arc_length = 0
    for k in range(N):
        for node, weight in zip(ARC_QUAD_NODES, ARC_QUAD_WEIGHTS):
            tau = 0.5 * h * (float(node) + 1.0)
            v_tau = X[1, k] + tau * U[k]
            arc_length += 0.5 * h * float(weight) * ca.sqrt(1 + v_tau**2)

    length_constraint = arc_length - C


    # --------------------------------------------------------
    # Collect equality constraints
    # --------------------------------------------------------

    equalities = [
        boundary,
        dynamics,
        length_constraint
    ]

    # --------------------------------------------------------
    # Optional contact-point equalities y(t_c) = L - contact_gap.
    # y(t_c) is evaluated on the quadratic of the interval containing t_c.
    # --------------------------------------------------------

    for t_c in contact_times:
        k = min(int(np.floor(t_c / h + 1e-9)), N - 1)
        tau = t_c - k * h
        y_c = X[0, k] + tau * X[1, k] + 0.5 * tau**2 * U[k]
        equalities.append(y_c - (L - float(contact_gap)))

    equality_constraints = ca.vertcat(*equalities)

    # --------------------------------------------------------
    # State constraint at nodes and interior points
    # --------------------------------------------------------

    path_constraints = []

    for k in range(N):
        for s in PATH_SAMPLES:
            tau = s * h

            y_s = (
                X[0, k]
                + tau * X[1, k]
                + 0.5 * tau**2 * U[k]
            )

            path_constraints.append(y_s)

    path = ca.vertcat(
        X[0, :].T,
        ca.vertcat(*path_constraints)
    )

    g = ca.vertcat(equality_constraints, path)

    n_equalities = int(equality_constraints.numel())
    n_path = int(path.numel())

    lbg = np.concatenate((
        np.zeros(n_equalities),
        np.full(n_path, -np.inf)
    ))

    ubg = np.concatenate((
        np.zeros(n_equalities),
        np.full(n_path, L)
    ))

    # --------------------------------------------------------
    # NLP
    # --------------------------------------------------------

    z = ca.vertcat(ca.vec(X), U)

    nlp = {
        "x": z,
        "f": objective,
        "g": g
    }

    options = {
        "ipopt.print_level": 0,
        "ipopt.tol": IPOPT_TOL,
        "ipopt.acceptable_tol": 1e-9,
        "ipopt.max_iter": 3000,
        "ipopt.bound_relax_factor": 0.0,
        "print_time": False
    }

    solver = ca.nlpsol(
        "solver",
        "ipopt",
        nlp,
        options
    )
    kkt_function = ca.Function(
        f"kkt_eval_{id(X)}",
        [z],
        [ca.gradient(objective, z), ca.jacobian(g, z)]
    )

    # --------------------------------------------------------
    # Initial guess / warm start
    # --------------------------------------------------------

    if previous_solution is None:

    # --------------------------------------------------------
    # Initial guess satisfying the endpoint velocities and targeting
    # the prescribed arc length for the smooth seed trajectory.
    # --------------------------------------------------------

        def initial_guess_v(tau, a):
            return (
                1.0 - 2.0 * tau
                + 2.0 * a * tau * (1.0 - tau) * (1.0 - 2.0 * tau)
            )

        def arc_length_for_a(a):
            return quad(
                lambda tau: np.sqrt(1.0 + initial_guess_v(tau, a)**2),
                0.0, 1.0
            )[0]

        if initial_a is None:
            # Automatically find an arc-length-matched seed. There can be
            # multiple roots; the first bracketed one is the negative branch.
            residual = lambda a: arc_length_for_a(a) - C
            bracket = None
            scan = np.linspace(-100.0, 100.0, 401)
            previous_a = float(scan[0])
            previous_residual = residual(previous_a)
            for candidate in scan[1:]:
                candidate = float(candidate)
                candidate_residual = residual(candidate)
                if previous_residual == 0.0:
                    bracket = (previous_a, previous_a)
                    break
                if previous_residual * candidate_residual < 0.0:
                    bracket = (previous_a, candidate)
                    break
                previous_a, previous_residual = candidate, candidate_residual
            if bracket is None:
                raise ValueError(
                    f"Could not bracket an initial-guess arc-length root for C={C}."
                )
            a = (
                bracket[0] if bracket[0] == bracket[1]
                else brentq(residual, *bracket)
            )
        else:
            a = float(initial_a)

        # Make the velocity dynamics exactly consistent at mesh nodes and
        # roll y forward with the same zero-order-hold dynamics as the NLP.
        v_guess = initial_guess_v(t, a)
        u_guess = np.diff(v_guess) / h
        y_guess = np.empty_like(t)
        y_guess[0] = 0.0
        for k in range(N):
            y_guess[k + 1] = (
                y_guess[k] + h * v_guess[k] + 0.5 * h**2 * u_guess[k]
            )

    else:

        # --------------------------------------------------------
        # Warm start from previous solution
        # --------------------------------------------------------

        y_guess = previous_solution["X"][0].copy()
        v_guess = previous_solution["X"][1].copy()
        u_guess = previous_solution["U"].copy()

    X_guess = np.vstack((y_guess, v_guess))

    z0 = np.concatenate((
        X_guess.reshape(-1, order="F"),
        u_guess
        ))

    # --------------------------------------------------------
    # Solve
    # --------------------------------------------------------

    result = solver(
        x0=z0,
        lbg=lbg,
        ubg=ubg
    )

    stats = solver.stats()

    if not stats["success"]:
        raise RuntimeError(
            f"IPOPT failed: {stats.get('return_status')}"
        )

    # --------------------------------------------------------
    # Extract solution
    # --------------------------------------------------------

    z_opt = np.asarray(result["x"]).ravel()
    g_opt = np.asarray(result["g"]).ravel()
    lam_g = np.asarray(result["lam_g"]).ravel()
    lam_x = np.asarray(result["lam_x"]).ravel()
    grad_f_opt, jac_g_opt = kkt_function(z_opt)
    stationarity = (
        np.asarray(grad_f_opt).ravel()
        + np.asarray(jac_g_opt).T @ lam_g
        + lam_x
    )
    eq_residual = float(np.max(np.abs(g_opt[:n_equalities])))
    ineq_g = g_opt[n_equalities:]
    ineq_lb = lbg[n_equalities:]
    ineq_ub = ubg[n_equalities:]
    ineq_lam = lam_g[n_equalities:]
    primal_ineq = max(
        float(np.max(np.maximum(ineq_lb - ineq_g, 0.0))),
        float(np.max(np.maximum(ineq_g - ineq_ub, 0.0)))
    )
    dual_sign = float(np.max(np.maximum(-ineq_lam, 0.0)))
    complementarity = float(np.max(np.abs(ineq_lam * (ineq_ub - ineq_g))))
    kkt_stationarity = float(np.max(np.abs(stationarity)))
    kkt_inf = max(
        eq_residual,
        primal_ineq,
        dual_sign,
        complementarity,
        kkt_stationarity
    )

    n_x = 2 * (N + 1)

    X_opt = z_opt[:n_x].reshape(
        (2, N + 1),
        order="F"
    )

    U_opt = z_opt[n_x:]

    solution = {
        "t": t,
        "X": X_opt,
        "U": U_opt,
        "objective": float(result["f"]),
        "L": float(L),
        "contact_times": contact_times,
        "contact_gap": None if not contact_times else float(contact_gap),
        "initial_a": initial_a,
        "iterations": stats.get("iter_count", -1),
        "status": stats.get("return_status", "unknown"),
        "kkt_stationarity_inf": kkt_stationarity,
        "kkt_primal_eq_inf": eq_residual,
        "kkt_primal_ineq_inf": primal_ineq,
        "kkt_dual_sign_inf": dual_sign,
        "kkt_complementarity_inf": complementarity,
        "kkt_inf": kkt_inf
    }

    # --------------------------------------------------------
    # Dense feasibility check
    # --------------------------------------------------------

    td, yd = reconstruct_trajectory(solution)

    achieved_midpoint = float(X_opt[0, N // 2])
    exact_segment_max = -np.inf

    # On each interval, y(t) is quadratic because u is constant.
    # Check its endpoints and, when it lies inside the interval,
    # its stationary point tau = -v_k/u_k.
    for k in range(N):
        h_k = t[k + 1] - t[k]
        y0 = X_opt[0, k]
        v0 = X_opt[1, k]
        u0 = U_opt[k]

        candidates = [0.0, h_k]
        if abs(u0) > 1e-14:
            tau_star = -v0 / u0
            if 0.0 < tau_star < h_k:
                candidates.append(tau_star)

        values = [
            y0 + v0 * tau + 0.5 * u0 * tau**2
            for tau in candidates
        ]
        exact_segment_max = max(exact_segment_max, max(values))

    solution["achieved_midpoint"] = achieved_midpoint
    solution["max_reconstructed_y"] = float(exact_segment_max)
    solution["max_path_violation"] = max(
        0.0,
        float(exact_segment_max - L)
    )
    solution["symmetry_error"] = trajectory_symmetry_error(solution)
    solution["independent_check"] = independent_feasibility_check(solution, L)
    checks = solution["independent_check"]
    # The NLP enforces y <= L only at PATH_SAMPLES per interval, so the exact
    # peak between samples may overshoot slightly; 1e-6 bounds that overshoot.
    solution["independently_feasible"] = (
        checks["endpoint_residual_inf"] < 1e-7
        and checks["dynamics_residual_inf"] < 1e-7
        and abs(checks["arc_length_residual"]) < 1e-7
        and checks["exact_obstacle_violation"] < 1e-6
    )
    solution["kkt_pass"] = solution["kkt_inf"] < 1e-6

    solution["feasible"] = solution["max_path_violation"] < 1e-5

    return solution


# ============================================================
# 5. Contact-point homotopy and final unpinned solve
# ============================================================

def find_contact_times(solution, L, tol=CONTACT_TOL):
    """
    Return the outermost times at which the trajectory touches y = L.

    On each interval y(t) is quadratic, so its maxima are at the mesh nodes
    or at the stationary point tau = -v/u of a concave interval. Over a
    boundary arc the first and last contact times are returned. A single
    touch gives one time and no contact gives an empty list.
    """
    t_nodes = np.asarray(solution["t"], dtype=float)
    y_nodes, v_nodes = np.asarray(solution["X"], dtype=float)
    u = np.asarray(solution["U"], dtype=float)

    candidates = [(float(t_nodes[-1]), float(y_nodes[-1]))]
    for k in range(len(u)):
        h_k = t_nodes[k + 1] - t_nodes[k]
        candidates.append((float(t_nodes[k]), float(y_nodes[k])))
        if u[k] < -1e-14:
            tau = -v_nodes[k] / u[k]
            if 0.0 < tau < h_k:
                candidates.append((
                    float(t_nodes[k] + tau),
                    float(y_nodes[k] + v_nodes[k] * tau + 0.5 * u[k] * tau**2)
                ))

    contacts = sorted(c for c in candidates if c[1] >= L - tol)
    if not contacts:
        return []

    t_left, t_right = contacts[0][0], contacts[-1][0]
    if t_right - t_left < 2.0 * (t_nodes[1] - t_nodes[0]):
        return [max(contacts, key=lambda c: c[1])[0]]
    return [t_left, t_right]


def print_solution_report(title, solution):
    checks = solution["independent_check"]
    print(f"\n{title}")
    print("-" * len(title))
    print(f"L                        = {solution['L']:.6f}")
    print(f"Objective                = {solution['objective']:.10f}")
    print(f"y(0.5)                   = {solution['achieved_midpoint']:.10f}")
    print(f"Maximum reconstructed y  = {solution['max_reconstructed_y']:.10f}")
    print(f"Symmetry error           = {solution['symmetry_error']:.3e}")
    print(f"Fine quadrature length   = {checks['fine_arc_length']:.12f}")
    print(f"Arc-length residual      = {checks['arc_length_residual']:+.3e}")
    print(f"Endpoint residual (inf)  = {checks['endpoint_residual_inf']:.3e}")
    print(f"Dynamics residual (inf)  = {checks['dynamics_residual_inf']:.3e}")
    print(f"Exact obstacle violation = {checks['exact_obstacle_violation']:.3e}")
    print(f"KKT residual (inf)       = {solution['kkt_inf']:.3e}")
    print(f"Independently feasible   = {solution['independently_feasible']}")


def run_contact_homotopy(
    L,
    original,
    n_gaps=N_CONTACT_GAPS,
    max_gap=CONTACT_GAP_MAX
):
    """
    Homotopy in the left and right contact points of a solution.

    The state at the contact times of `original` is pinned to y = L - delta
    and delta is continued from 0 to max_gap, warm-starting every solve from
    the previous one. Every solve retains the fixed arc-length constraint.
    The lowest-cost feasible pinned solution seeds the final solve without
    the pinning equalities.

    Returns None if `original` does not touch y = L, otherwise
    (contact_times, history, final_solution).
    """

    if not original.get("feasible", False):
        raise ValueError("The starting solution must be feasible.")

    contact_times = find_contact_times(original, L)
    if not contact_times:
        return None

    print(
        "\nContact-point homotopy at t = "
        + ", ".join(f"{t:.5f}" for t in contact_times)
    )
    print("-----------------------------------------")

    history = []
    previous = original

    for gap in np.linspace(0.0, max_gap, n_gaps):
        try:
            solution = solve_ocp(
                L,
                contact_times=contact_times,
                contact_gap=float(gap),
                previous_solution=previous
            )
        except RuntimeError as exc:
            print(f"delta = {gap:.5f} | FAILED: {exc}")
            continue

        previous = solution
        feasible = solution["feasible"] and solution["independently_feasible"]
        history.append({
            "gap": float(gap),
            "objective": solution["objective"],
            "solution": solution,
            "feasible": feasible
        })
        print(
            f"delta = {gap:.5f} | J = {solution['objective']:.10f} | "
            f"max y = {solution['max_reconstructed_y']:.8f} | "
            f"feasible = {feasible}"
        )

    valid = [item for item in history if item["feasible"]]
    if valid:
        best = min(valid, key=lambda item: item["objective"])
        warm_start = best["solution"]
        print(f"\nReleasing the pinned points from delta = {best['gap']:.5f}")
    else:
        warm_start = original
        print("\nNo feasible pinned solution; releasing from the original solution.")

    final_solution = solve_ocp(L, previous_solution=warm_start)

    return contact_times, history, final_solution



# ============================================================
# 6. Plots
# ============================================================

def plot_trajectories(solutions):
    """Plot the final spline trajectory y(t) for every L with the obstacle y = L."""

    ncols = 4
    nrows = (len(solutions) + ncols - 1) // ncols
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(4.2 * ncols, 3.2 * nrows),
        squeeze=False
    )
    axes = axes.ravel()

    for ax, solution in zip(axes, solutions):
        L = solution["L"]
        t, y = reconstruct_trajectory(solution, points_per_interval=5)
        ax.plot(t, y, color="tab:blue", linewidth=2.0)
        ax.axhline(L, color="red", linestyle=":", linewidth=1.0)
        contacts = find_contact_times(solution, L)
        ax.plot(
            contacts, np.full(len(contacts), L),
            "o", color="red", markersize=4, zorder=3
        )
        low, high = float(np.min(y)), max(L, float(np.max(y)))
        pad = 0.08 * (high - low)
        ax.set_ylim(low - pad, high + pad)
        ax.set_title(
            f"$L={L:g}$, $J={solution['objective']:.2f}$\n"
            f"$y(0.5)={solution['achieved_midpoint']:.4f}$"
        )
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, alpha=0.3)

    for ax in axes[len(solutions):]:
        ax.set_visible(False)
    for ax in axes[max(0, len(solutions) - ncols):len(solutions)]:
        ax.set_xlabel("Time $t$")
    for ax in axes[::ncols]:
        ax.set_ylabel("Spline trajectory $y(t)$")

    fig.suptitle("Spline trajectories (dotted: obstacle $y=L$, red dots: contact points)")
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.96))

    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(
            PLOT_DIR / f"spline_trajectories_complex_L.{extension}",
            bbox_inches="tight"
        )
    plt.close(fig)
    print(f"\nSaved trajectories to: {PLOT_DIR / 'spline_trajectories_complex_L.png'}")


# ============================================================
# 7. Main
# ============================================================

def main():

    print("STATE-CONSTRAINED SPLINE: FIXED LENGTH + CONTACT-POINT HOMOTOPY")
    print("=" * 70)

    summaries = []
    final_solutions = []
    for L_case in L_VALUES:
        print(f"\n\n{'=' * 24} L = {L_case:g}, N = {N} {'=' * 24}")

        initial_solutions = []
        for a in initial_a_values:
            try:
                solution = solve_ocp(L=L_case, initial_a=a)
            except RuntimeError as exc:
                print(f"Initial guess a={a:g} failed: {exc}")
                continue

            initial_solutions.append(solution)
            checks = solution["independent_check"]
            print(
                f"Initial a={a: .6f} | J={solution['objective']:.9f} | "
                f"sym={solution['symmetry_error']:.2e} | "
                f"arc err={checks['arc_length_residual']:+.2e} | "
                f"max y={checks['exact_max_y']:.8f} | "
                f"KKT={solution['kkt_inf']:.2e} | "
                f"feasible={solution['feasible'] and solution['independently_feasible']}"
            )

        feasible_starts = [
            s for s in initial_solutions
            if s["feasible"] and s["independently_feasible"]
        ]
        if not feasible_starts:
            print(f"No independently feasible initial solve found for L={L_case:g}; skipping.")
            continue

        best_start = min(feasible_starts, key=lambda s: s["objective"])
        print(f"\nBest direct solve: a={best_start['initial_a']:g}")

        homotopy = run_contact_homotopy(L_case, best_start)
        if homotopy is None:
            print("The best direct solve does not touch y = L; skipping the homotopy.")
            final_solution = best_start
        else:
            _, _, final_solution = homotopy
        print_solution_report("Final solution", final_solution)
        final_solutions.append(final_solution)

        contact_times = find_contact_times(final_solution, L_case)
        checks = final_solution["independent_check"]
        summaries.append({
            "L": L_case,
            "N": N,
            "initial_a": best_start["initial_a"],
            "objective": final_solution["objective"],
            "midpoint": final_solution["achieved_midpoint"],
            "contact_t_left": contact_times[0] if contact_times else "",
            "contact_t_right": contact_times[-1] if contact_times else "",
            "symmetry_error": final_solution["symmetry_error"],
            "fine_arc_length": checks["fine_arc_length"],
            "arc_length_residual": checks["arc_length_residual"],
            "endpoint_residual_inf": checks["endpoint_residual_inf"],
            "endpoint_y0": checks["endpoint_residuals"][0],
            "endpoint_v0": checks["endpoint_residuals"][1],
            "endpoint_yT": checks["endpoint_residuals"][2],
            "endpoint_vT": checks["endpoint_residuals"][3],
            "dynamics_residual_inf": checks["dynamics_residual_inf"],
            "dense_max_y": checks["dense_max_y"],
            "exact_max_y": checks["exact_max_y"],
            "obstacle_violation": checks["exact_obstacle_violation"],
            "kkt_stationarity_inf": final_solution["kkt_stationarity_inf"],
            "kkt_primal_eq_inf": final_solution["kkt_primal_eq_inf"],
            "kkt_primal_ineq_inf": final_solution["kkt_primal_ineq_inf"],
            "kkt_dual_sign_inf": final_solution["kkt_dual_sign_inf"],
            "kkt_complementarity_inf": final_solution["kkt_complementarity_inf"],
            "kkt_inf": final_solution["kkt_inf"],
            "kkt_pass_1e-6": final_solution["kkt_pass"],
            "independently_feasible": final_solution["independently_feasible"]
        })

    if final_solutions:
        plot_trajectories(final_solutions)

    if summaries:
        PLOT_DIR.mkdir(parents=True, exist_ok=True)
        summary_path = PLOT_DIR / "complex_spline_verification_N200.csv"
        with summary_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
            writer.writeheader()
            writer.writerows(summaries)
        print(f"\nSaved verification summary to: {summary_path}")


if __name__ == "__main__":
    main()
