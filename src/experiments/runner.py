
from pathlib import Path
import json

import numpy as np

from aircraft_optimal_control.optimal_control.problem import (
    LandingOptimalControlProblem,
)
from aircraft_optimal_control.optimal_control.two_scenario_problem import (
    TwoScenarioLandingOCP,
)
from aircraft_optimal_control.numerical_integration.integrators import get_integrator
from aircraft_optimal_control.disturbance.paper_windshear import PaperWindshear
from aircraft_optimal_control.models.factory import create_aircraft_model


def build_ocp(config, aircraft_model):
    """
    Build the landing optimal control problem from the experiment config.
    """

    if config.transcription.method == "multiple_shooting":
        integrator = get_integrator(config.transcription.integrator)

    elif config.transcription.method == "collocation":
        integrator = None

    else:
        raise ValueError(
            f"Unsupported transcription method: "
            f"{config.transcription.method}"
        )

    objective_names = config.experiment.objectives

    problem = LandingOptimalControlProblem(
        aircraft_model=aircraft_model,
        problem_config=config.problem,
        integrator=integrator,
        objective_names=objective_names,
        solver_name=config.solver.name,
        solver_options=config.solver.options,
        transcription_method=config.transcription.method,
        control_homotopy=config.experiment.control_homotopy,
        tail_regularization=config.experiment.tail_regularization,
        phase_decomposition=config.transcription.phase_decomposition,
    )

    return problem


def run_comparison(config, aircraft_model, results_dir=None):
    """
    Solve one configured objective or compare two configured objectives.

    The first objective is solved from the problem's initial guess.
    If warm_start is enabled in a comparison, the first solution initializes
    the second solve.
    """

    objective_names = config.experiment.objectives

    if len(objective_names) not in {1, 2}:
        raise ValueError(
            "Configure one objective or a two-objective comparison."
        )

    problem = build_ocp(config, aircraft_model)

    results = {}

    for index, objective_name in enumerate(objective_names):
        print("\n" + "=" * 60)
        print(f"Solving objective: {objective_name}")
        print("=" * 60)

        solution = problem.solve(objective_name)
        extracted = problem.extract_solution(solution)
        if config.experiment.control_homotopy:
            extracted["control_homotopy"] = list(problem.homotopy_history)

        results[objective_name] = extracted

        print(f"Objective value: {extracted['objectives'][objective_name]:.8f}")

        if (
            len(objective_names) == 2
            and index == 0
            and config.experiment.warm_start
        ):
            print("Using the first solution as a warm start.")
            problem.set_warm_start(
                extracted["X"],
                extracted["U"],
            )

    if results_dir is not None:
        results_dir = Path(results_dir)
        save_results(results, config, results_dir)

    if (
        config.visualization.plots
        or config.visualization.wind_field
        or config.visualization.animation
    ):
        if results_dir is None:
            results_dir = Path("results") / config.name

        run_visualizations(
            results=results,
            config=config,
            aircraft_model=aircraft_model,
            results_dir=Path(results_dir),
        )

    return results


def run_wind_homotopy(config, results_dir=None):
    """
    Solve the paper minimax problem by gradually increasing
    the PaperWindshear intensity from zero to one.

    Each stage uses a fresh aircraft model and OCP.
    The previous solution initializes the next stage.
    """

    if config.wind.type != "paper_windshear":
        raise ValueError(
            "Wind homotopy requires wind.type = 'paper_windshear'."
        )

    if config.dynamics.model != "point_mass":
        raise ValueError(
            "Wind homotopy currently supports the paper point-mass model."
        )

    if len(config.experiment.objectives) != 1:
        raise ValueError(
            "Wind homotopy requires exactly one objective."
        )

    if config.experiment.control_homotopy:
        raise ValueError(
            "Disable control_homotopy initially to isolate wind continuation."
        )

    # Continuation schedule
    intensity_schedule = [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]

    objective_name = config.experiment.objectives[0]
    results_dir = Path(results_dir or Path("results") / config.name)
    stages_dir = results_dir / "wind_homotopy"
    stages_dir.mkdir(parents=True, exist_ok=True)

    previous_X = None
    previous_U = None

    stage_results = {}
    history = []

    for stage, nu in enumerate(intensity_schedule):

        print("\n" + "=" * 65)
        print(f"WIND HOMOTOPY STAGE {stage + 1}/{len(intensity_schedule)}")
        print(f"Wind intensity nu = {nu:.2f}")
        print("=" * 65)

        # 1. Construct the wind field at the current intensity
        wind_model = PaperWindshear(nu=nu, units="si")

        # 2. Construct a fresh aircraft model
        aircraft_model = create_aircraft_model(
            model=config.dynamics.model,
            aircraft_config=config.aircraft,
            wind_model=wind_model,
            wind_aware=config.dynamics.wind_aware,
        )

        # 3. Build a fresh OCP with unchanged problem constraints
        problem = build_ocp(config, aircraft_model)

        # 4. Warm-start from the preceding wind intensity
        if previous_X is not None:
            problem.set_warm_start(previous_X, previous_U)
            print("Warm-starting from previous wind intensity.")

        # 5. Solve
        try:
            solution = problem.solve(objective_name)
        except RuntimeError as error:
            history.append({
                "nu": float(nu),
                "status": "Solve_Failed",
                "error": str(error),
            })
            print(f"Stage failed at nu={nu:.2f}: {error}")
            break

        stats = solution.stats()
        status = str(stats.get("return_status", "unknown"))

        if status not in {
            "Solve_Succeeded",
            "Solved_To_Acceptable_Level",
        }:
            history.append({
                "nu": float(nu),
                "status": status,
                "iterations": int(stats.get("iter_count", 0)),
            })
            print(f"Stopping continuation: solver status = {status}")
            break

        # 6. Extract and save this stage
        extracted = problem.extract_solution(solution)

        X = np.asarray(extracted["X"], dtype=float)
        U = np.asarray(extracted["U"], dtype=float)

        altitude_index = problem.STATE_INDICES["altitude"]
        minimum_altitude = float(np.min(X[altitude_index, :]))
        objective_value = float(
            extracted["objectives"][objective_name]
        )

        stage_name = f"nu_{nu:.2f}".replace(".", "_")
        stage_dir = stages_dir / stage_name
        stage_dir.mkdir(parents=True, exist_ok=True)

        np.savez_compressed(
            stage_dir / "solution.npz",
            X=X,
            U=U,
            time=extracted["time"],
            control_time=extracted["control_time"],
        )

        stage_metadata = {
            "wind_intensity": float(nu),
            "objective": objective_value,
            "minimum_altitude_m": minimum_altitude,
            "iterations": int(stats.get("iter_count", 0)),
            "status": status,
        }

        with open(
            stage_dir / "metadata.json", "w", encoding="utf-8"
        ) as file:
            json.dump(stage_metadata, file, indent=4)

        history.append(stage_metadata)
        stage_results[nu] = extracted

        print(f"Objective: {objective_value:.8f}")
        print(f"Minimum altitude: {minimum_altitude:.3f} m")
        print(f"Iterations: {stats.get('iter_count', 0)}")
        print(f"Status: {status}")

        # 7. Use this solution as the next stage's initial guess
        previous_X = X.copy()
        previous_U = U.copy()

    # Save continuation summary
    summary = {
        "experiment": config.name,
        "method": "paper_windshear_intensity_homotopy",
        "intensity_schedule": intensity_schedule,
        "stages": history,
    }

    with open(
        stages_dir / "homotopy_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print(f"\nWind homotopy results saved to: {stages_dir}")

    # Plot the final successful solution using the existing plotting pipeline
    if stage_results and (
        config.visualization.plots
        or config.visualization.wind_field
        or config.visualization.animation
    ):
        final_nu = max(stage_results.keys())

        final_wind_model = PaperWindshear(
            nu=final_nu, units="si"
        )
        final_aircraft_model = create_aircraft_model(
            model=config.dynamics.model,
            aircraft_config=config.aircraft,
            wind_model=final_wind_model,
            wind_aware=config.dynamics.wind_aware,
        )

        run_visualizations(
            results={objective_name: stage_results[final_nu]},
            config=config,
            aircraft_model=final_aircraft_model,
            results_dir=stages_dir / f"nu_{final_nu:.2f}".replace(".", "_"),
        )

    return stage_results


def save_results(results, config, results_dir):
    """
    Save numerical solutions and experiment metadata.
    """

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    arrays = {}

    metadata = {
        "experiment": config.name,
        "objectives": {},
        "control_homotopy": {
            "enabled": bool(config.experiment.control_homotopy),
            "epsilon_schedule": (
                list(LandingOptimalControlProblem.CONTROL_HOMOTOPY_EPSILONS)
                if config.experiment.control_homotopy
                else []
            ),
            "stages_by_objective": {
                name: solution.get("control_homotopy", [])
                for name, solution in results.items()
            },
        },
    }

    for objective_name, solution in results.items():
        arrays[f"{objective_name}_X"] = solution["X"]
        arrays[f"{objective_name}_U"] = solution["U"]
        arrays[f"{objective_name}_time"] = solution["time"]
        arrays[f"{objective_name}_control_time"] = solution["control_time"]

        metadata["objectives"][objective_name] = {
            name: float(value)
            for name, value in solution["objectives"].items()
        }

        if "phase_durations" in solution:
            metadata["phase_decomposition"] = {
                "enabled": True,
                "phase_durations_s": [
                    float(v) for v in solution["phase_durations"]
                ],
                "boundaries_m": [
                    float(v) for v in solution["phase_boundaries_m"]
                ],
            }

    np.savez_compressed(
        results_dir / "solutions.npz",
        **arrays,
    )

    with open(results_dir / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nResults saved to: {results_dir}")


def run_visualizations(results, config, aircraft_model, results_dir):
    """
    Generate the plots, wind-field visualization, and aircraft animation
    enabled in the experiment configuration.
    """

    import matplotlib.pyplot as plt

    from aircraft_optimal_control.visualization.aircraft_plots import (
        plot_solution,
    )
    from aircraft_optimal_control.visualization.wind_plots import (
        plot_wind_field,
    )
    from aircraft_optimal_control.visualization.airplane_animator import (
        animate_solution,
    )

    results_dir = Path(results_dir)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    wind_model = getattr(aircraft_model, "wind_model", None)

    # ---------------------------------------------------------
    # Solution plots
    # ---------------------------------------------------------

    if config.visualization.plots:
        for objective_name, solution in results.items():
            plot_solution(
                solution=solution,
                objective_name=objective_name,
                wind_model=wind_model,
                aircraft_model=aircraft_model,
                output_path=plots_dir / f"{objective_name}_solution.png",
                show=False,
            )

    # ---------------------------------------------------------
    # Wind-field plot
    # ---------------------------------------------------------

    if config.visualization.wind_field and wind_model is not None:
        first_objective = config.experiment.objectives[0]
        solution = results[first_objective]

        X = np.asarray(solution["X"])

        s_min, s_max = np.min(X[0, :]), np.max(X[0, :])
        h_min, h_max = np.min(X[1, :]), np.max(X[1, :])

        s_padding = max(100.0, 0.05 * (s_max - s_min))
        h_padding = max(50.0, 0.15 * (h_max - h_min))

        plot_wind_field(
            wind_model=wind_model,
            s_bounds=(s_min - s_padding, s_max + s_padding),
            h_bounds=(max(0.0, h_min - h_padding), h_max + h_padding),
            trajectory=solution,
            t=config.problem.time.initial,
            output_path=plots_dir / "wind_field.png",
            show=False,
        )

    # ---------------------------------------------------------
    # Aircraft animation
    # ---------------------------------------------------------

    animation = None

    if config.visualization.animation:
        settings = config.visualization.animation_settings
        objective_name = settings.solution

        if objective_name not in results:
            raise ValueError(
                f"Animation solution '{objective_name}' was not computed. "
                f"Available solutions: {list(results.keys())}"
            )

        playback_speed = max(float(settings.playback_speed), 1e-6)
        interval = max(1, round(settings.interval / playback_speed))

        animation = animate_solution(
            solution=results[objective_name],
            target=config.problem.terminal_state.horizontal_position,
            scale=2.5,
            interval=interval,
            follow=True,
            title=f"Aircraft landing: {objective_name}",
        )

    # Display generated figures and keep the animation alive while shown.
    if (
        config.visualization.plots
        or (
            config.visualization.wind_field
            and wind_model is not None
        )
        or config.visualization.animation
    ):
        plt.show()

    return animation


def build_two_scenario_ocp(config, aircraft_model_1, aircraft_model_2):
    """
    Build the two-scenario robust minimax landing problem from its config.
    """

    if config.transcription.method != "multiple_shooting":
        raise ValueError(
            "Two-scenario experiments currently support multiple_shooting only."
        )

    integrator = get_integrator(config.transcription.integrator)

    return TwoScenarioLandingOCP(
        aircraft_model_1=aircraft_model_1,
        aircraft_model_2=aircraft_model_2,
        problem_config=config.problem,
        integrator=integrator,
        solver_name=config.solver.name,
        solver_options=config.solver.options,
    )


def run_two_scenario(config, aircraft_model_1, aircraft_model_2, results_dir=None):
    """
    Solve the shared-control, dual-wind-intensity robust minimax problem:
    max_u min_t (h1(t) + h2(t)), subject to h_i(t) >= fraction_of_h0 * h0.
    """

    print("\n" + "=" * 60)
    print(f"Solving two-scenario minimax problem: {config.name}")
    print("=" * 60)

    problem = build_two_scenario_ocp(config, aircraft_model_1, aircraft_model_2)
    solution = problem.solve()
    result = problem.extract_solution(solution)

    print(
        "min_t (h1(t) + h2(t)) = "
        f"{result['min_combined_altitude']:.4f} m "
        f"(path floor per scenario: {result['altitude_floor']:.4f} m)"
    )

    if results_dir is not None:
        results_dir = Path(results_dir)
        save_two_scenario_results(result, config, results_dir)

    if config.visualization.plots:
        if results_dir is None:
            results_dir = Path("results") / config.name
        plot_two_scenario_results(result, config, Path(results_dir))

    return result


def save_two_scenario_results(result, config, results_dir):
    """
    Save the two-scenario solution's numerical arrays and objective summary.
    """

    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    np.savez_compressed(
        results_dir / "solutions.npz",
        X1=result["X1"],
        X2=result["X2"],
        U=result["U"],
        time=result["time"],
        control_time=result["control_time"],
    )

    metadata = {
        "experiment": config.name,
        "objective": {
            "min_combined_altitude": result["min_combined_altitude"],
            "altitude_floor": result["altitude_floor"],
        },
    }

    with open(results_dir / "metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print(f"\nResults saved to: {results_dir}")


def plot_two_scenario_results(result, config, results_dir):
    """
    Save one overlay plot of h1(t), h2(t), h1(t)+h2(t), and the shared
    0.9*h0 path-constraint floor.
    """

    import matplotlib.pyplot as plt

    altitude_index = result["altitude_index"]
    time = result["time"]
    h1 = result["X1"][altitude_index, :]
    h2 = result["X2"][altitude_index, :]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(time, h1, label="h1(t)  (scenario 1)")
    ax.plot(time, h2, label="h2(t)  (scenario 2)")
    ax.plot(time, h1 + h2, label="h1(t) + h2(t)", linewidth=2)
    ax.axhline(
        result["altitude_floor"],
        color="red",
        linestyle="--",
        label="fraction_of_h0 * h0 floor (per scenario)",
    )
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("Altitude [m]")
    ax.set_title(f"Two-scenario robust minimax clearance: {config.name}")
    ax.legend()
    ax.grid(True)

    results_dir = Path(results_dir)
    plots_dir = results_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    fig_path = plots_dir / "two_scenario_altitudes.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Plot saved to: {fig_path}")
