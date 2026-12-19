"""Solve shared-control landing problems for several wind scenario counts.

Run from the repository root with ``python multiple_scenario_problem.py``.
The baseline minimax metadata and solution must already exist.
"""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import casadi as ca
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


SCENARIO_COUNTS = (5, 7, 9, 11)
WIND_INTENSITY_MIN = 0.9
WIND_INTENSITY_MAX = 1.0

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from aircraft_optimal_control.config.loader import load_two_scenario_experiment
from aircraft_optimal_control.disturbance.paper_windshear import PaperWindshear
from aircraft_optimal_control.models.factory import create_aircraft_model
from aircraft_optimal_control.numerical_integration.integrators import get_integrator
from aircraft_optimal_control.numerical_integration.solvers import configure_solver
from aircraft_optimal_control.optimal_control.transcription import (
    add_multiple_shooting_constraints,
)
from aircraft_optimal_control.optimal_control.two_scenario_problem import _apply_bounds


class MultipleScenarioLandingOCP:
    """Maximize the minimum mean altitude, with one control for all models."""

    def __init__(self, models, config, integrator, solver_name="ipopt", solver_options=None):
        self.models = list(models)
        if not self.models:
            raise ValueError("At least one scenario is required.")
        first = self.models[0]
        if "angle_of_attack" not in first.STATE_INDICES:
            raise ValueError("The paper point-mass model is required.")
        if any(
            model.STATE_INDICES != first.STATE_INDICES
            or model.CONTROL_INDICES != first.CONTROL_INDICES
            or model.STATE_DIM != first.STATE_DIM
            or model.CONTROL_DIM != first.CONTROL_DIM
            for model in self.models
        ):
            raise ValueError("All scenarios must share the same state and control layout.")

        self.config = config
        self.integrator = integrator
        self.state_indices = first.STATE_INDICES
        self.t0 = config.time.initial
        self.intervals = config.time.intervals
        self.dt = config.time.dt
        self.time = self.t0 + np.arange(self.intervals + 1) * self.dt
        self.altitude_floor = config.path_clearance.fraction * config.path_clearance.h0
        self.opti = ca.Opti()
        self.steps = [self._make_step(model) for model in self.models]
        self.X = [
            self.opti.variable(first.STATE_DIM, self.intervals + 1)
            for _ in self.models
        ]
        self.U = self.opti.variable(first.CONTROL_DIM, self.intervals)
        self.zeta = self.opti.variable()

        initial = config.initial_state
        initial_values = {
            "horizontal_position": initial.horizontal_position,
            "altitude": initial.altitude,
            "airspeed": initial.airspeed,
            "flight_path_angle": initial.flight_path_angle,
            "angle_of_attack": initial.angle_of_attack,
        }
        self.initial_state = np.zeros(first.STATE_DIM)
        for name, index in self.state_indices.items():
            self.initial_state[index] = initial_values[name]

        state_bounds = config.state_constraints
        alpha_max = state_bounds.angle_of_attack_max
        if alpha_max is None:
            alpha_max = first.aircraft.aerodynamics.alpha_max
        altitude = self.state_indices["altitude"]
        for model, X, step in zip(self.models, self.X, self.steps):
            add_multiple_shooting_constraints(
                self.opti, X, self.U, model.dynamics,
                lambda dynamics, x, u, t, dt: step(x, u, t),
                self.dt, self.intervals, self.t0,
            )
            self.opti.subject_to(X[:, 0] == self.initial_state)
            _apply_bounds(self.opti, X[self.state_indices["airspeed"], :],
                          (state_bounds.airspeed_min, state_bounds.airspeed_max))
            _apply_bounds(self.opti, X[self.state_indices["angle_of_attack"], :],
                          (state_bounds.angle_of_attack_min, alpha_max))
            self.opti.subject_to(X[altitude, :] >= self.altitude_floor)

        control_bounds = config.control_constraints
        _apply_bounds(
            self.opti, self.U[first.CONTROL_INDICES["angle_of_attack_rate"], :],
            (control_bounds.angle_of_attack_rate_min, control_bounds.angle_of_attack_rate_max),
        )
        mean_altitude = sum(X[altitude, :] for X in self.X) / len(self.X)
        self.opti.subject_to(self.zeta <= mean_altitude)
        self.opti.minimize(-self.zeta)
        configure_solver(self.opti, solver_name, solver_options)

    def _make_step(self, model):
        x = ca.SX.sym("x", model.STATE_DIM)
        u = ca.SX.sym("u", model.CONTROL_DIM)
        t = ca.SX.sym("t")
        return ca.Function("step", [x, u, t], [
            self.integrator(model.dynamics, x, u, t, self.dt)
        ])

    def propagate(self, model, controls):
        """Integrate one scenario with the same piecewise-constant controls as the NLP."""
        controls = np.asarray(controls, dtype=float).reshape(-1)
        if controls.size != self.intervals:
            raise ValueError("The control must have one value per time interval.")
        step = self.steps[self.models.index(model)]
        path = np.empty((model.STATE_DIM, self.intervals + 1))
        path[:, 0] = self.initial_state
        for k, control in enumerate(controls):
            path[:, k + 1] = np.asarray(step(path[:, k], [control], self.time[k])).ravel()
        return path

    def set_initial_guess(self, controls):
        controls = np.asarray(controls, dtype=float).reshape(1, -1)
        paths = np.array([self.propagate(model, controls) for model in self.models])
        for X, path in zip(self.X, paths):
            self.opti.set_initial(X, path)
        self.opti.set_initial(self.U, controls)
        self.opti.set_initial(
            self.zeta, np.min(paths[:, self.state_indices["altitude"], :].mean(axis=0))
        )

    def solve(self):
        started = perf_counter()
        solution = self.opti.solve()
        self.solve_wall_seconds = perf_counter() - started
        paths = np.stack([np.asarray(solution.value(X)) for X in self.X])
        controls = np.asarray(solution.value(self.U)).reshape(1, self.intervals)
        objective = float(solution.value(self.zeta))
        altitudes = paths[:, self.state_indices["altitude"], :]
        if not np.all(np.isfinite(paths)) or not np.all(np.isfinite(controls)):
            raise ValueError("Solver returned non-finite states or controls.")
        if np.min(altitudes) < self.altitude_floor - 1e-4:
            raise ValueError("Solver solution violates an altitude floor at a node.")
        if not np.isclose(objective, np.min(altitudes.mean(axis=0)), rtol=0, atol=1e-4):
            raise ValueError("Solver objective does not match the minimum mean altitude.")
        return paths, controls, objective


def save_plots(output, time, intensities, paths, baseline_paths, altitude_index, floor):
    altitudes = paths[:, altitude_index, :]
    baseline_altitudes = baseline_paths[:, altitude_index, :]
    fig, ax = plt.subplots(figsize=(9, 5))
    if len(intensities) > 11:
        norm = matplotlib.colors.Normalize(vmin=float(min(intensities)),
                                           vmax=float(max(intensities)))
        cmap = plt.get_cmap("viridis")
        for intensity, altitude in zip(intensities, altitudes):
            ax.plot(time, altitude, color=cmap(norm(intensity)), linewidth=1)
        fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax,
                     label="Wind intensity")
    else:
        for intensity, altitude in zip(intensities, altitudes):
            ax.plot(time, altitude, label=f"nu = {intensity:.3f}")
    ax.plot(time, altitudes.mean(axis=0), color="black", linewidth=2.5,
            label="Mean altitude")
    ax.axhline(floor, color="red", linestyle="--", label="Altitude floor")
    ax.set(xlabel="Time [s]", ylabel="Altitude [m]",
           title=f"Shared-control altitudes: {len(intensities)} scenarios")
    ax.grid(True)
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(output / "multiple_scenario_altitudes.png", dpi=150)
    plt.close(fig)

    columns = 1 if len(intensities) <= 11 else 3
    rows = (len(intensities) + columns - 1) // columns
    fig, axes = plt.subplots(rows, columns, figsize=(5 * columns, 2.5 * rows),
                             sharex=True, squeeze=False)
    for ax, intensity, shared, baseline in zip(
        axes.flat, intensities, altitudes, baseline_altitudes
    ):
        ax.plot(time, shared, label="Shared-control solution")
        ax.plot(time, baseline, "--", label="Single-scenario control")
        ax.axhline(floor, color="red", linestyle=":", label="Altitude floor")
        ax.set_ylabel("Altitude [m]")
        ax.set_title(f"nu = {intensity:.3f}")
        ax.grid(True)
    for ax in list(axes.flat)[len(intensities):]:
        ax.set_visible(False)
    axes[0, 0].legend()
    fig.supxlabel("Time [s]")
    fig.tight_layout()
    fig.savefig(output / "control_comparison.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--counts", type=int, nargs="+", default=SCENARIO_COUNTS,
                        help="Scenario counts (default: SCENARIO_COUNTS).")
    parser.add_argument("--no-expand", action="store_true",
                        help="Keep the solver graph unexpanded to reduce memory use.")
    args = parser.parse_args()
    counts = args.counts
    if any(not isinstance(n, int) or isinstance(n, bool) or n < 2 for n in counts):
        raise ValueError("Scenario counts must be integers of at least two.")
    if not 0 <= WIND_INTENSITY_MIN <= WIND_INTENSITY_MAX:
        raise ValueError("Wind intensity bounds must be nonnegative and ordered.")
    config = load_two_scenario_experiment(
        ROOT / "configs" / "experiments" / "two_scenario_minimax.yaml"
    )
    integrator = get_integrator(config.transcription.integrator)
    solver_options = dict(config.solver.options)
    if args.no_expand:
        solver_options["expand"] = False
    baseline_file = config.problem.path_clearance.source.metadata_path.parent / "solutions.npz"
    with np.load(baseline_file) as data:
        baseline_time = data["minimax_clearance_time"].copy()
        baseline_controls = data["minimax_clearance_U"].reshape(-1).copy()
        baseline_initial = data["minimax_clearance_X"][:5, 0].copy()

    for count in counts:
        case_start = perf_counter()
        intensities = np.linspace(WIND_INTENSITY_MIN, WIND_INTENSITY_MAX, count)
        models = [
            create_aircraft_model(
                model=config.dynamics.model, aircraft_config=config.aircraft,
                wind_model=PaperWindshear(nu=float(nu), units="si"),
                wind_aware=config.dynamics.wind_aware,
            )
            for nu in intensities
        ]
        print(f"Solving {count} scenarios...", flush=True)
        problem = MultipleScenarioLandingOCP(
            models, config.problem, integrator, config.solver.name, solver_options
        )
        build_seconds = perf_counter() - case_start
        if baseline_time.shape != problem.time.shape or not np.allclose(
            baseline_time, problem.time, rtol=0, atol=1e-12
        ):
            raise ValueError("Baseline and multiple-scenario time grids differ.")
        if not np.allclose(baseline_initial, problem.initial_state, rtol=0, atol=1e-7):
            raise ValueError("Baseline and multiple-scenario initial states differ.")
        baseline_paths = np.array([
            problem.propagate(model, baseline_controls) for model in models
        ])
        problem.set_initial_guess(baseline_controls)
        initialization_seconds = perf_counter() - case_start - build_seconds
        paths, controls, objective = problem.solve()
        solve_and_extract_seconds = perf_counter() - case_start - build_seconds - initialization_seconds
        output_name = "multiple_scenario_minimax_no_expand" if args.no_expand else "multiple_scenario_minimax"
        output = ROOT / "results" / output_name / f"n_{count}"
        output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            output / "solutions.npz", X=paths, U=controls, time=problem.time,
            control_time=problem.time[:-1], intensities=intensities,
            baseline_X=baseline_paths, baseline_U=baseline_controls,
        )
        save_plots(output, problem.time, intensities, paths, baseline_paths,
                   problem.state_indices["altitude"], problem.altitude_floor)
        timings = {
            "model_and_problem_build_seconds": build_seconds,
            "baseline_and_initial_guess_seconds": initialization_seconds,
            "solve_and_extraction_seconds": solve_and_extract_seconds,
            "solve_call_seconds": problem.solve_wall_seconds,
            "ipopt_seconds": problem.opti.stats()["t_wall_total"],
            "output_seconds": perf_counter() - case_start - build_seconds
                              - initialization_seconds - solve_and_extract_seconds,
            "total_seconds": perf_counter() - case_start,
        }
        with (output / "metadata.json").open("w", encoding="utf-8") as file:
            json.dump({
                "scenario_count": count,
                "wind_intensities": intensities.tolist(),
                "h0": config.problem.path_clearance.h0,
                "altitude_floor": problem.altitude_floor,
                "minimum_mean_altitude": objective,
                "solver_status": problem.opti.stats()["return_status"],
                "solver_options": solver_options,
                "timings": timings,
            }, file, indent=2)
        print(f"N={count}: minimum mean altitude = {objective:.6f} m; saved to {output}",
              flush=True)
        print(f"Timings [s]: {timings}", flush=True)


if __name__ == "__main__":
    main()
