"""Explore midpoint-constrained branches at L=0.5.

Run: python -m appendix.spline.spline_midpoint_scan_l05 --mesh 100

The multiplier uses the constraint y(0.5) - c = 0, so a zero is a
stationary candidate for the original problem, not a proof of a minimum.
"""

import argparse
import csv

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import brentq

from appendix.spline import solve_complex_spline_problem as base


L = 0.5
MIDPOINTS = np.round(np.arange(0.4, -1.101, -0.1), 8)
PATH_TOL = 1e-5
JUMP_TOL = 0.3
OUTPUT_DIR = base.PLOT_DIR / "midpoint_scan_L0p5"


def oscillating_guess():
    t = np.linspace(0.0, base.T, base.N + 1)
    a, b = 0.8, -0.5
    y = t * (1 - t) + a * np.sin(2 * np.pi * t) ** 2 + b * np.sin(np.pi * t) ** 2
    v = (
        1 - 2 * t
        + 2 * a * np.pi * np.sin(4 * np.pi * t)
        + b * np.pi * np.sin(2 * np.pi * t)
    )
    return {"X": np.array([y, v]), "U": np.diff(v) / (base.T / base.N)}


def valid(solution):
    check = solution["independent_check"]
    return (
        solution["feasible"]
        and solution["kkt_pass"]
        and check["endpoint_residual_inf"] < 1e-7
        and check["dynamics_residual_inf"] < 1e-7
        and abs(check["arc_length_residual"]) < 1e-7
        and check["exact_obstacle_violation"] < PATH_TOL
    )


def distance(a, b):
    return float(np.max(np.abs(a["X"][0] - b["X"][0])))


def follow(name, start, midpoints):
    rows = []
    previous = start
    for midpoint in midpoints:
        try:
            solution = base.solve_ocp(L, midpoint_value=float(midpoint), previous_solution=previous)
        except RuntimeError as exc:
            print(f"{name}: c={midpoint:.3f}: {exc}", flush=True)
            break
        if not valid(solution):
            print(f"{name}: c={midpoint:.3f}: failed feasibility/KKT checks", flush=True)
            break
        jump = distance(previous, solution) if rows else 0.0
        row = {"branch": name, "solution": solution, "jump": jump}
        rows.append(row)
        previous = solution
        print(
            f"{name}: c={midpoint: .3f}, J={solution['objective']: .4f}, "
            f"lambda={solution['midpoint_multiplier']: .4f}, "
            f"sym={solution['symmetry_error']:.3f}, jump={jump:.3f}",
            flush=True,
        )
    return rows


def refine_crossing(left, right):
    """Refine a multiplier sign change while checking trajectory continuity."""
    cache = {left["midpoint_value"]: left, right["midpoint_value"]: right}

    def multiplier(midpoint):
        if midpoint in cache:
            return cache[midpoint]["midpoint_multiplier"]
        nearest = min(cache, key=lambda value: abs(value - midpoint))
        solution = base.solve_ocp(L, midpoint_value=midpoint, previous_solution=cache[nearest])
        if not valid(solution) or distance(solution, cache[nearest]) > JUMP_TOL:
            raise RuntimeError("root refinement left the tracked branch or failed validation")
        cache[midpoint] = solution
        return solution["midpoint_multiplier"]

    root = brentq(multiplier, left["midpoint_value"], right["midpoint_value"], xtol=1e-8)
    solution = cache[root]
    if abs(solution["midpoint_multiplier"]) > 1e-4:
        raise RuntimeError("multiplier did not converge to zero; bracket may contain a branch jump")
    return solution


def candidates(rows):
    found = []
    for first, second in zip(rows, rows[1:]):
        a, b = first["solution"], second["solution"]
        if second["jump"] > JUMP_TOL:
            print(f"{first['branch']}: branch jump; skipping root bracket", flush=True)
            continue
        if a["midpoint_multiplier"] * b["midpoint_multiplier"] > 0:
            continue
        try:
            if a["midpoint_multiplier"] == 0:
                candidate = a
            elif b["midpoint_multiplier"] == 0:
                candidate = b
            else:
                candidate = refine_crossing(a, b)
            released = base.solve_ocp(L, previous_solution=candidate)
        except RuntimeError as exc:
            print(f"{first['branch']}: root/release failed: {exc}", flush=True)
            continue
        found.append((first["branch"], candidate, released))
        print(
            f"{first['branch']}: candidate c={candidate['achieved_midpoint']:.9f}, "
            f"lambda={candidate['midpoint_multiplier']:.3g}; "
            f"released J={released['objective']:.6f}, "
            f"trajectory change={distance(candidate, released):.3g}, "
            f"valid={valid(released)}",
            flush=True,
        )
    return found


def save_results(rows):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUT_DIR / f"midpoint_scan_N{base.N}.csv"
    fields = (
        "branch", "midpoint", "objective", "midpoint_multiplier", "symmetry_error",
        "y_min", "y_max", "arc_length_residual", "obstacle_violation", "kkt_inf", "jump",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            s = row["solution"]
            check = s["independent_check"]
            writer.writerow({
                "branch": row["branch"], "midpoint": s["achieved_midpoint"],
                "objective": s["objective"], "midpoint_multiplier": s["midpoint_multiplier"],
                "symmetry_error": s["symmetry_error"], "y_min": np.min(s["X"][0]),
                "y_max": check["exact_max_y"], "arc_length_residual": check["arc_length_residual"],
                "obstacle_violation": check["exact_obstacle_violation"],
                "kkt_inf": s["kkt_inf"], "jump": row["jump"],
            })
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for branch in dict.fromkeys(row["branch"] for row in rows):
        solutions = [r["solution"] for r in rows if r["branch"] == branch]
        c = [s["achieved_midpoint"] for s in solutions]
        axes[0].plot(c, [s["objective"] for s in solutions], ".-", label=branch)
        axes[1].plot(c, [s["midpoint_multiplier"] for s in solutions], ".-", label=branch)
    axes[1].axhline(0, color="black", linewidth=0.8)
    for ax, ylabel in zip(axes, ("Objective", "Midpoint multiplier")):
        ax.set_xlabel("Midpoint c")
        ax.set_ylabel(ylabel)
        ax.grid(True, alpha=0.3)
        ax.legend()
    fig.suptitle(f"L = {L}, N = {base.N}")
    fig.tight_layout()
    figure = OUTPUT_DIR / f"midpoint_scan_N{base.N}.png"
    fig.savefig(figure, dpi=180)
    plt.close(fig)
    print(f"Saved {path} and {figure}", flush=True)


def save_candidates(found):
    path = OUTPUT_DIR / f"stationary_candidates_N{base.N}.csv"
    fields = (
        "branch", "midpoint", "objective", "midpoint_multiplier", "kkt_inf",
        "obstacle_violation", "released_objective", "released_kkt_inf",
        "released_valid", "trajectory_change",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for branch, candidate, released in found:
            writer.writerow({
                "branch": branch, "midpoint": candidate["achieved_midpoint"],
                "objective": candidate["objective"],
                "midpoint_multiplier": candidate["midpoint_multiplier"],
                "kkt_inf": candidate["kkt_inf"],
                "obstacle_violation": candidate["independent_check"]["exact_obstacle_violation"],
                "released_objective": released["objective"],
                "released_kkt_inf": released["kkt_inf"], "released_valid": valid(released),
                "trajectory_change": distance(candidate, released),
            })
    print(f"Saved {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mesh", type=int, default=100, help="even number of control intervals")
    args = parser.parse_args()
    if args.mesh < 2 or args.mesh % 2:
        parser.error("--mesh must be a positive even number")
    base.N = args.mesh
    dip = base.solve_ocp(L, initial_a=-21.2823)
    if not valid(dip):
        raise RuntimeError("Dip starting solution failed feasibility/KKT checks")
    dip_rows = follow("dip-start", dip, MIDPOINTS[::-1])
    wave_rows = follow("wave-start", oscillating_guess(), MIDPOINTS)
    rows = dip_rows + wave_rows
    if not rows:
        raise RuntimeError("No midpoint-constrained solutions passed validation")
    save_results(rows)
    found = candidates(dip_rows) + candidates(wave_rows)
    save_candidates(found)
    if not found:
        print("No zero-multiplier brackets found; this scan does not exclude other branches.")


if __name__ == "__main__":
    main()
