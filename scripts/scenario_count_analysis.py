"""Compare control trajectories and individual altitude margins across scenario counts.

Run from the repository root with ``python scenario_count_analysis.py`` after
``multiple_scenario_problem.py --no-expand --counts 20 60 100 200`` has produced the results.
"""

import json
from pathlib import Path

import casadi as ca
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys

COUNTS = (20, 60, 100, 200)
ALTITUDE_INDEX = 1
ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "multiple_scenario_minimax_no_expand"
OUTPUT = RESULTS / "scenario_count_analysis"
sys.path.insert(0, str(ROOT / "src"))

from aircraft_optimal_control.config.loader import load_two_scenario_experiment
from aircraft_optimal_control.disturbance.paper_windshear import PaperWindshear
from aircraft_optimal_control.models.factory import create_aircraft_model
from aircraft_optimal_control.numerical_integration.integrators import get_integrator


def load(count):
    folder = RESULTS / f"n_{count}"
    with np.load(folder / "solutions.npz") as data:
        arrays = {key: data[key].copy() for key in ("X", "U", "time", "control_time")}
    with (folder / "metadata.json").open(encoding="utf-8") as file:
        arrays["meta"] = json.load(file)
    return arrays


VALIDATION_INTENSITIES = np.linspace(0.9, 1.0, 201)
SUBSTEPS = (1, 10, 50)


def make_interval_function(model, integrator, dt, substeps):
    """CasADi function: state at interval start -> altitudes at every substep node."""
    x0 = ca.SX.sym("x", model.STATE_DIM)
    u = ca.SX.sym("u", model.CONTROL_DIM)
    t0 = ca.SX.sym("t")
    h = dt / substeps
    x = x0
    altitudes = [x[ALTITUDE_INDEX]]
    for j in range(substeps):
        x = integrator(model.dynamics, x, u, t0 + j * h, h)
        altitudes.append(x[ALTITUDE_INDEX])
    return ca.Function("interval", [x0, u, t0], [x, ca.vertcat(*altitudes)])


def simulate_fixed_control(model, integrator, config, controls, substeps):
    """Propagate fixed piecewise-constant controls; return altitude on the dense time grid."""
    problem = config.problem
    dt = problem.time.dt
    t0 = problem.time.initial
    initial = problem.initial_state
    values = {
        "horizontal_position": initial.horizontal_position,
        "altitude": initial.altitude,
        "airspeed": initial.airspeed,
        "flight_path_angle": initial.flight_path_angle,
        "angle_of_attack": initial.angle_of_attack,
    }
    x = np.zeros(model.STATE_DIM)
    for name, index in model.STATE_INDICES.items():
        x[index] = values[name]
    step = make_interval_function(model, integrator, dt, substeps)
    altitude = [x[ALTITUDE_INDEX]]
    for k, control in enumerate(controls):
        x_next, interval_altitudes = step(x, [control], t0 + k * dt)
        altitude.extend(np.asarray(interval_altitudes).ravel()[1:])
        x = np.asarray(x_next).ravel()
    time = t0 + np.arange(len(altitude)) * dt / substeps
    return time, np.array(altitude)


def validate_between_scenarios_and_nodes(run, config):
    """Fixed-control replay for dense wind intensities and dense time grids."""
    integrator = get_integrator(config.transcription.integrator)
    floor = run["meta"]["altitude_floor"]
    controls = run["U"].ravel()
    models = [
        create_aircraft_model(
            model=config.dynamics.model, aircraft_config=config.aircraft,
            wind_model=PaperWindshear(nu=float(nu), units="si"),
            wind_aware=config.dynamics.wind_aware,
        )
        for nu in VALIDATION_INTENSITIES
    ]
    results = {}
    for substeps in SUBSTEPS:
        paths = []
        for model in models:
            time, altitude = simulate_fixed_control(model, integrator, config, controls, substeps)
            paths.append(altitude)
        paths = np.array(paths)
        j, k = np.unravel_index(np.argmin(paths), paths.shape)
        results[substeps] = {
            "time": time,
            "altitudes": paths,
            "h_min": float(paths[j, k]),
            "dh": float(paths[j, k] - floor),
            "nu": float(VALIDATION_INTENSITIES[j]),
            "t": float(time[k]),
            "worst_per_nu": paths.min(axis=1),
        }
    return results


def report_validation(validation, run):
    floor = run["meta"]["altitude_floor"]
    print(f"\nValidation of u_200 (fixed) on {len(VALIDATION_INTENSITIES)} wind intensities "
          f"in [0.9, 1.0]; floor = {floor:.5f} m")
    print(f"{'substeps':>8} {'dt_sim [s]':>10} {'h_min [m]':>11} {'dh [m]':>10} "
          f"{'nu*':>7} {'t* [s]':>8}")
    base_dt = run["time"][1] - run["time"][0]
    summary = []
    for substeps, r in validation.items():
        print(f"{substeps:>8} {base_dt / substeps:>10.4f} {r['h_min']:>11.5f} {r['dh']:>10.3e} "
              f"{r['nu']:>7.4f} {r['t']:>8.3f}")
        summary.append({k: r[k] for k in ("h_min", "dh", "nu", "t")} | {"substeps": substeps})
    nodes = validation[1]["worst_per_nu"]
    dense = validation[SUBSTEPS[-1]]["worst_per_nu"]
    print(f"Max drop of per-nu minimum between nodes and dense grid: "
          f"{np.max(nodes - dense):.3e} m")
    return summary


def plot_validation(validation, run):
    floor = run["meta"]["altitude_floor"]
    dense = validation[SUBSTEPS[-1]]
    fig, (ax, ax_zoom) = plt.subplots(1, 2, figsize=(12, 5))
    cmap = plt.get_cmap("viridis")
    norm = matplotlib.colors.Normalize(0.9, 1.0)
    for nu, altitude in zip(VALIDATION_INTENSITIES, dense["altitudes"]):
        for a in (ax, ax_zoom):
            a.plot(dense["time"], altitude, color=cmap(norm(nu)), lw=0.6)
    for a in (ax, ax_zoom):
        a.axhline(floor, color="red", ls="--", label="Altitude floor")
        a.set(xlabel="Time [s]", ylabel="Altitude [m]")
        a.grid(True)
    t_star = dense["t"]
    ax_zoom.set(xlim=(t_star - 3, t_star + 3), title="Zoom around minimum altitude")
    window = (dense["time"] > t_star - 3) & (dense["time"] < t_star + 3)
    ax_zoom.set_ylim(dense["altitudes"][:, window].min() - 1, dense["altitudes"][:, window].max() + 1)
    ax.set_title("Fixed $u_{200}$, 201 wind intensities")
    ax.legend()
    fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax_zoom, label="Wind intensity")
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_fixed_control.png", dpi=150)
    plt.close(fig)


def analyze_monotonicity(validation):
    """Check whether Q(nu)=min_t h(t;nu) is non-increasing in nu, on nodes and dense grids."""
    fig, (ax, ax_diff) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    stats = []
    for i, (substeps, r) in enumerate(validation.items()):
        q = r["worst_per_nu"]
        dq = np.diff(q)
        increases = np.flatnonzero(dq > 0)
        stats.append({
            "substeps": substeps,
            "monotone_nonincreasing": bool(len(increases) == 0),
            "violations": int(len(increases)),
            "max_increase": float(dq.max()),
            "Q_at_0.9": float(q[0]),
            "Q_at_1.0": float(q[-1]),
            "dQ_total": float(q[-1] - q[0]),
            "dQ_per_step_min": float(dq.min()),
            "dQ_per_step_max": float(dq.max()),
            "argmin_nu": float(VALIDATION_INTENSITIES[np.argmin(q)]),
        })
        ax.plot(VALIDATION_INTENSITIES, q, color=f"C{i}", lw=1.5, label=f"{substeps} substeps")
        ax_diff.plot(VALIDATION_INTENSITIES[1:], dq, color=f"C{i}", lw=1.2, label=f"{substeps} substeps")
    ax.set(ylabel=r"$Q(\nu)=\min_t h(t;\nu)$ [m]", title=r"Minimum altitude vs wind intensity, fixed $u_{200}$")
    ax_diff.axhline(0, color="k", lw=0.8)
    ax_diff.set(xlabel=r"Wind intensity $\nu$", ylabel=r"$Q(\nu_{j})-Q(\nu_{j-1})$ [m]")
    for a in (ax, ax_diff):
        a.grid(True)
        a.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "validation_Q_of_nu.png", dpi=150)
    plt.close(fig)
    print("\nMonotonicity of Q(nu) (non-increasing expected):")
    for s in stats:
        print(f"  substeps={s['substeps']:>2}: monotone={s['monotone_nonincreasing']}, "
              f"violations={s['violations']}, Q(0.9)={s['Q_at_0.9']:.5f}, Q(1.0)={s['Q_at_1.0']:.5f}, "
              f"dQ/step in [{s['dQ_per_step_min']:.3e}, {s['dQ_per_step_max']:.3e}], argmin nu={s['argmin_nu']}")
    return stats


def main():
    global SUBSTEPS
    if "--quick" in sys.argv:
        SUBSTEPS = (1, 10)
    runs = {n: load(n) for n in COUNTS}
    reference = runs[COUNTS[-1]]
    u_ref = reference["U"].ravel()
    t_u = reference["control_time"]
    for n, run in runs.items():
        if not np.allclose(run["control_time"], t_u):
            raise ValueError(f"Time grid for N={n} differs from the reference.")

    fig, (ax, ax_diff) = plt.subplots(2, 1, figsize=(9, 7), sharex=True)
    rows = []
    for i, (n, run) in enumerate(runs.items()):
        u = run["U"].ravel()
        ax.step(t_u, np.degrees(u), where="post", color=f"C{i}", lw=1.5, label=f"$N={n}$")
        if n != COUNTS[-1]:
            ax_diff.step(t_u, np.degrees(u - u_ref), where="post", color=f"C{i}", lw=1.2,
                         label=f"$N={n}$")
        altitudes = run["X"][:, ALTITUDE_INDEX, :]
        floor = run["meta"]["altitude_floor"]
        h_min = float(altitudes.min())
        worst = np.unravel_index(np.argmin(altitudes), altitudes.shape)
        rows.append({
            "N": n,
            "objective": run["meta"]["minimum_mean_altitude"],
            "E_N": float(np.linalg.norm(u - u_ref) / np.linalg.norm(u_ref)),
            "E_N_inf": float(np.max(np.abs(u - u_ref)) / np.max(np.abs(u_ref))),
            "h_min": h_min,
            "dh": h_min - floor,
            "worst_scenario": int(worst[0]),
            "worst_time": float(run["time"][worst[1]]),
            "active_nodes": int(np.sum(altitudes - floor < 1e-3)),
        })
    ax.set(ylabel=r"$u=\dot\alpha$ [deg/s]", title="Optimal shared control for different scenario counts")
    ax_diff.set(xlabel="Time [s]", ylabel=r"$u_N-u_{200}$ [deg/s]")
    for a in (ax, ax_diff):
        a.grid(True)
        a.legend()
    fig.tight_layout()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / "control_comparison_N.png", dpi=150)
    plt.close(fig)

    with (OUTPUT / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(rows, file, indent=2)
    header = (f"{'N':>4} {'mean-h obj [m]':>15} {'E_N (L2)':>10} {'E_N (max)':>10} "
              f"{'h_min [m]':>10} {'dh [m]':>9} {'worst nu-idx':>12} {'t [s]':>7} {'nodes<1mm':>9}")
    print(header)
    for r in rows:
        print(f"{r['N']:>4} {r['objective']:>15.6f} {r['E_N']:>10.3e} {r['E_N_inf']:>10.3e} "
              f"{r['h_min']:>10.5f} {r['dh']:>9.2e} {r['worst_scenario']:>12} "
              f"{r['worst_time']:>7.2f} {r['active_nodes']:>9}")
    config = load_two_scenario_experiment(
        ROOT / "configs" / "experiments" / "two_scenario_minimax.yaml"
    )
    validation = validate_between_scenarios_and_nodes(reference, config)
    validation_summary = report_validation(validation, reference)
    plot_validation(validation, reference)
    monotonicity = analyze_monotonicity(validation)
    with (OUTPUT / "monotonicity_summary.json").open("w", encoding="utf-8") as file:
        json.dump(monotonicity, file, indent=2)
    with (OUTPUT / "validation_summary.json").open("w", encoding="utf-8") as file:
        json.dump(validation_summary, file, indent=2)
    print(f"Saved to {OUTPUT}")


if __name__ == "__main__":
    main()
