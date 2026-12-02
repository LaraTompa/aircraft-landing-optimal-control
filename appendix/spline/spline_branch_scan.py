"""Branch tracking for the fixed-length, state-constrained spline problem.

The arc-length equality makes the problem nonconvex, so several local
solutions coexist for the same L. Two families are tracked over
L = 0.05 ... 2.0 by continuation in L:

* "dip":  the curve rises to ~0.019 and then dives to y ~ -1.06. The state
          constraint is inactive for every L >= 0.019.
* "arch": the curve stays y >= 0 and peaks at ~1.12. It is inactive for
          L >= 1.12 and is clipped (constraint active) below that value.

Run from the repository root:

    python -m appendix.spline.spline_branch_scan
"""

import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from appendix.spline import solve_complex_spline_problem as base

L_MIN, L_MAX = 0.05, 2.0
DIP_SEED_A = -21.2823
ARCH_SEED_A = 13.8801
ARCH_STEP = 0.01
MIN_STEP = 1e-3
MAX_MIDPOINT_JUMP = 0.15   # larger jumps mean the solver left the branch
MAX_RELATIVE_COST_JUMP = 0.1
OBSTACLE_TOL = 1e-5        # sampled path constraint, same as `feasible`
TRAJECTORY_L = (0.05, 0.5, 0.75, 1.0, 1.05, 1.1, 1.5, 2.0)
OUT_DIR = base.PLOT_DIR / "branches"


def is_valid(solution):
    """Independent re-check with the obstacle tolerance of the NLP sampling."""
    c = solution["independent_check"]
    return (
        c["endpoint_residual_inf"] < 1e-7
        and c["dynamics_residual_inf"] < 1e-7
        and abs(c["arc_length_residual"]) < 1e-7
        and c["exact_obstacle_violation"] < OBSTACLE_TOL
        and solution["kkt_inf"] < 1e-6
    )


def record(branch, solution):
    c = solution["independent_check"]
    L = solution["L"]
    return {
        "branch": branch,
        "L": L,
        "J": solution["objective"],
        "y_mid": solution["achieved_midpoint"],
        "y_max": c["exact_max_y"],
        "y_min": float(solution["X"][0].min()),
        "constraint_active": bool(c["exact_max_y"] > L - 1e-6),
        "symmetry_error": solution["symmetry_error"],
        "arc_length_residual": c["arc_length_residual"],
        "obstacle_violation": c["exact_obstacle_violation"],
        "kkt_inf": solution["kkt_inf"],
        "solution": solution,
    }


def track_dip():
    rows = []
    for L in np.round(np.arange(L_MIN, L_MAX + 1e-9, 0.05), 6):
        solution = base.solve_ocp(float(L), initial_a=DIP_SEED_A)
        if is_valid(solution):
            rows.append(record("dip", solution))
    return rows


def track_arch():
    """Continue the arch from L = L_MAX downward until it can't be followed."""
    start = base.solve_ocp(L_MAX, initial_a=ARCH_SEED_A)
    if not is_valid(start):
        raise RuntimeError("Could not compute the arch solution at L_MAX.")

    rows = [record("arch", start)]
    previous = start
    L = L_MAX
    # Large coarse steps while the obstacle is inactive, fine ones afterwards.
    step = 0.05
    while L > L_MIN + 1e-9:
        L_next = round(max(L - step, L_MIN), 6)
        try:
            candidate = base.solve_ocp(L_next, previous_solution=previous)
            on_branch = (
                is_valid(candidate)
                and abs(candidate["achieved_midpoint"]
                        - previous["achieved_midpoint"]) < MAX_MIDPOINT_JUMP
                and abs(candidate["objective"] / previous["objective"] - 1.0)
                < MAX_RELATIVE_COST_JUMP
                and abs(candidate["X"][0].min() - previous["X"][0].min())
                < MAX_MIDPOINT_JUMP
            )
        except RuntimeError:
            on_branch = False

        if on_branch:
            rows.append(record("arch", candidate))
            previous, L = candidate, L_next
            if L <= rows[0]["y_max"] + 0.1:
                step = ARCH_STEP
        else:
            if step <= MIN_STEP + 1e-12:
                print(f"Arch branch ends near L = {L:.4f}")
                break
            step = max(step / 2.0, MIN_STEP)
    return rows


def crossover(arch_rows, J_dip):
    """Linear interpolation of L where the clipped arch reaches the dip cost."""
    pts = sorted(arch_rows, key=lambda r: r["L"])
    for lo, hi in zip(pts[:-1], pts[1:]):
        if lo["J"] >= J_dip >= hi["J"] and lo["L"] < hi["L"]:
            w = (lo["J"] - J_dip) / (lo["J"] - hi["J"])
            return lo["L"] + w * (hi["L"] - lo["L"])
    return None


def save_csv(rows, path):
    fields = [k for k in rows[0] if k != "solution"]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row[k] for k in fields})


def nearest(rows, L):
    return min(rows, key=lambda r: abs(r["L"] - L))


def plot_costs(dip, arch, L_cross):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    for rows, color, label in ((dip, "tab:blue", "dip branch"),
                               (arch, "tab:orange", "arch branch")):
        rows = sorted(rows, key=lambda r: r["L"])
        L = np.array([r["L"] for r in rows])
        J = np.array([r["J"] for r in rows])
        active = np.array([r["constraint_active"] for r in rows])
        ax.plot(L, J, "-", color=color, label=label)
        ax.plot(L[active], J[active], "o", color=color, ms=4,
                label=f"{label}: y <= L active")
    if L_cross is not None:
        ax.axvline(L_cross, color="gray", ls=":",
                   label=f"cost crossover, L = {L_cross:.3f}")
    ax.set_yscale("log")
    ax.set_xlabel("L")
    ax.set_ylabel("Objective J")
    ax.set_title("Cost of each solution branch (C = 2.5)")
    ax.grid(True, alpha=0.3, which="both")
    ax.legend()

    ax = axes[1]
    for rows, color, label in ((dip, "tab:blue", "dip branch"),
                               (arch, "tab:orange", "arch branch")):
        rows = sorted(rows, key=lambda r: r["L"])
        ax.plot([r["L"] for r in rows], [r["y_max"] for r in rows],
                color=color, label=f"max y, {label}")
    Ls = np.array([L_MIN, L_MAX])
    ax.plot(Ls, Ls, "r:", label="y = L (constraint limit)")
    ax.set_xlabel("L")
    ax.set_ylabel("max y(t)")
    ax.set_title("Constraint activity")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()
    path = OUT_DIR / "spline_branch_costs.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trajectories(dip, arch):
    n = len(TRAJECTORY_L)
    cols = 4
    fig, axes = plt.subplots(
        (n + cols - 1) // cols, cols, figsize=(16, 7), sharex=True
    )
    for ax, L in zip(axes.ravel(), TRAJECTORY_L):
        for rows, color, label in ((dip, "tab:blue", "dip"),
                                   (arch, "tab:orange", "arch")):
            row = nearest(rows, L)
            if abs(row["L"] - L) > 1e-6:
                continue
            t, y = base.reconstruct_trajectory(row["solution"])
            ax.plot(t, y, color=color, label=f"{label}, J = {row['J']:.1f}")
        ax.axhline(L, color="red", ls=":")
        ax.set_title(f"L = {L:g}")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    for ax in axes[-1]:
        ax.set_xlabel("t")
    for ax in axes[:, 0]:
        ax.set_ylabel("y(t)")
    fig.suptitle("Solution branches for the fixed-length spline (C = 2.5)")
    fig.tight_layout()
    path = OUT_DIR / "spline_branch_trajectories.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_arch_family(arch):
    fig, ax = plt.subplots(figsize=(8, 5))
    rows = sorted(arch, key=lambda r: r["L"])
    shown = [r for r in rows if r["constraint_active"]][::max(1, len(rows) // 12)]
    cmap = plt.get_cmap("viridis")
    for i, row in enumerate(shown):
        t, y = base.reconstruct_trajectory(row["solution"])
        ax.plot(t, y, color=cmap(i / max(1, len(shown) - 1)),
                label=f"L = {row['L']:.2f}")
    ax.set_xlabel("t")
    ax.set_ylabel("y(t)")
    ax.set_title("Arch branch with active state constraint")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7, ncol=2)
    path = OUT_DIR / "spline_arch_active_family.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dip = track_dip()
    arch = track_arch()
    J_dip = float(np.median([r["J"] for r in dip]))
    L_cross = crossover(arch, J_dip)

    print(f"\nDip branch:  {len(dip)} points, J = {J_dip:.6f}, "
          f"constraint active for any L: "
          f"{any(r['constraint_active'] for r in dip)}")
    print(f"Arch branch: {len(arch)} points, "
          f"L in [{min(r['L'] for r in arch):.3f}, "
          f"{max(r['L'] for r in arch):.3f}]")
    print(f"Arch peak without obstacle = {arch[0]['y_max']:.6f}")
    if L_cross is not None:
        print(f"Arch becomes cheaper than the dip for L > {L_cross:.4f}")

    save_csv(dip + arch, OUT_DIR / "spline_branches.csv")
    for path in (
        plot_costs(dip, arch, L_cross),
        plot_trajectories(dip, arch),
        plot_arch_family(arch),
    ):
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
