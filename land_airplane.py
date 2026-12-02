from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from src.aircraft_optimal_control.config.loader import (
    load_experiment,
    load_two_scenario_experiment,
    load_yaml,
)
from src.aircraft_optimal_control.models.factory import create_aircraft_model as make_aircraft_model
from src.aircraft_optimal_control.disturbance.gaussian_downdraft import GaussianWindField
from src.aircraft_optimal_control.disturbance.no_wind import NoWindField
from src.aircraft_optimal_control.disturbance.paper_windshear import PaperWindshear
from src.aircraft_optimal_control.disturbance.microburst import (
    MicroburstWindField,
)

from src.experiments.runner import (
    run_comparison,
    run_wind_homotopy,
    run_two_scenario,
)


def create_wind_model(wind_config):

    if wind_config.type == "gaussian":
        return GaussianWindField(wind_config)

    elif wind_config.type == "microburst":
        return MicroburstWindField(wind_config)

    elif wind_config.type == "none":
        return NoWindField(wind_config)

    elif wind_config.type == "paper_windshear":
        return PaperWindshear(
            nu=wind_config.intensity,
            units="si",
        )

    else:
        raise ValueError(
            f"Unsupported wind type: {wind_config.type}"
        )


def create_aircraft_model(config):

    wind_model = create_wind_model(config.wind)

    return make_aircraft_model(
        model=config.dynamics.model,
        aircraft_config=config.aircraft,
        wind_model=wind_model,
        wind_aware=config.dynamics.wind_aware,
    )


def create_two_scenario_aircraft_models(config):
    """Build the two scenarios' aircraft models: same aircraft/dynamics,
    one wind model per scenario (wind_1, wind_2)."""

    aircraft_model_1 = make_aircraft_model(
        model=config.dynamics.model,
        aircraft_config=config.aircraft,
        wind_model=create_wind_model(config.wind_1),
        wind_aware=config.dynamics.wind_aware,
    )
    aircraft_model_2 = make_aircraft_model(
        model=config.dynamics.model,
        aircraft_config=config.aircraft,
        wind_model=create_wind_model(config.wind_2),
        wind_aware=config.dynamics.wind_aware,
    )
    return aircraft_model_1, aircraft_model_2

def main():

    experiment_file = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "baseline_pointmass_simple.yaml"
    )

    config_path = (
        PROJECT_ROOT
        / "configs"
        / "experiments"
        / experiment_file
    )

    # Two-scenario experiments use a different YAML shape (wind_1/wind_2
    # instead of wind), so their type is checked before the regular loader
    # validates the single-scenario schema.
    raw_experiment_type = load_yaml(config_path).get("experiment", {}).get("type")

    if raw_experiment_type == "two_scenario_minimax":
        config = load_two_scenario_experiment(config_path)
        results_dir = PROJECT_ROOT / "results" / config.name

        aircraft_model_1, aircraft_model_2 = create_two_scenario_aircraft_models(config)

        run_two_scenario(
            config=config,
            aircraft_model_1=aircraft_model_1,
            aircraft_model_2=aircraft_model_2,
            results_dir=results_dir,
        )
        return

    config = load_experiment(config_path)
    results_dir = PROJECT_ROOT / "results" / config.name

    if config.experiment.type == "wind_homotopy":
        run_wind_homotopy(
            config=config,
            results_dir=results_dir,
        )

    else:
        aircraft_model = create_aircraft_model(config)

        run_comparison(
            config=config,
            aircraft_model=aircraft_model,
            results_dir=results_dir,
        )


if __name__ == "__main__":
    main()

