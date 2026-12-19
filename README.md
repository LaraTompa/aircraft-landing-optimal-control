# aircraft-landing-optimal-control
Optimal control and uncertainty quantification for aircraft landing under uncertain wind disturbances.

## Setup (for conda)
conda create --name aircraft-oc python=3.11
conda activate aircraft-oc 
pip install -r requirements.txt

## Repository structure

```text
.
├── configs/
│   ├── aircraft/        # Aircraft parameter sets
│   ├── experiments/     # Top-level experiment configurations
│   ├── problems/        # States, constraints, and objectives
│   └── wind/            # Wind-field configurations
├── examples/
│   └── toy_problem.py   # Small standalone optimal-control example
├── appendix/
│   ├── README.md        # Reproduction steps and expected outputs
│   └── spline/
│       ├── solve_spline_problem.py
│       └── solve_complex_spline_problem.py
├── src/
│   ├── aircraft_optimal_control/
│   │   ├── config/      # YAML loading and validation
│   │   ├── disturbance/ # Wind-field models
│   │   ├── models/      # Aircraft dynamics and aerodynamics
│   │   ├── numerical_integration/
│   │   ├── optimal_control/
│   │   └── visualization/
│   └── experiments/     # OCP assembly, solving, and result writing
├── data/                # Generated spline-example outputs
├── results/             # Generated experiment outputs (git-ignored)
├── land_airplane.py     # Aircraft-landing entry point
└── requirements.txt
```

Run commands from the repository root. The aircraft experiment combines the YAML files referenced by `configs/experiments/baseline_pointmass_simple.yaml` and writes outputs to `results/<experiment-name>/`. Thesis appendix commands and their generated files are documented in [appendix/README.md](appendix/README.md); spline outputs go under `data/spline/`.

## Toy problem

```bash
python examples/toy_problem.py      # Solve, plot, and animate the toy problem
```

## State-constrained spline problem

Minimize $\frac12\int_0^1 \ddot y(t)^2\,dt$ subject to $y(t)\le L$, $y(0)=y(1)=0$, $\dot y(0)=1$, $\dot y(1)=-1$.
With $x_1=y$, $x_2=\dot y$, $u=\ddot y$ this is a 2-state, 1-control problem: $\dot x_1=x_2$, $\dot x_2=u$, $J=\frac12\int_0^1 u^2\,dt$.

```bash
python -m appendix.spline.solve_spline_problem  # Solve and show direct and homotopy comparisons
```

Run commands from the repository root. See [appendix/README.md](appendix/README.md) for the complex solver and figure-generation workflow. Generated spline outputs are written under `data/spline/`.


## Airplane model

Side-view Airbus A320 (true proportions in metres, gear down, flaps extended) for animating the landing trajectory.

```bash
python land_airplane.py       # Solve both objectives, save results, and show plots/animation
```

Use `animate_airplane(x, y, theta, target=None, scale=1.0)` with the main wheel contact point `(x, y)` in metres and pitch angle `theta` [rad, nose up > 0]; use `scale` > 1 to enlarge the plane for visibility; `make_airplane` / `set_pose` give lower-level access to the patches.

The landing problem uses a fixed 65-second duration, an initial airspeed of 95 m/s and a touchdown airspeed of 80 m/s. Thrust and lift coefficient are piecewise-constant controls; the lift coefficient is bounded between 0.8 and 1.8 and the airspeed between 55 and 95 m/s. These parameters and bounds are illustrative, not validated aircraft limits. State constraints are enforced at the discretization nodes, not continuously between them.

The landing script reads `configs/experiments/baseline_pointmass_simple.yaml`, solves the squared-thrust and linear-thrust objectives on the same 100-interval problem, and warm-starts the second solve from the first. It writes `solutions.npz`, `metadata.json`, and three PNGs under `results/baseline_point_mass_gaussian/`; the PNGs are named `squared_thrust_solution.png`, `linear_thrust_solution.png`, and `wind_field.png`. It also opens the solution plots and a following-view animation at approximately 5x real time. The animation uses the optimized flight-path angle as its pitch approximation. The point-mass model does not calculate aircraft pitch or wheel position, so these are visualization assumptions, not optimized aircraft attitudes or validated gear geometry.

For a like-for-like Gaussian-wind minimax case using the Airbus point-mass model and the abort-landing problem, run `python land_airplane.py gaussian_minimax_pointmass.yaml`. This writes the minimax solution and wind-field plots under `results/gaussian_minimax_pointmass/`.

### Angle-of-attack aircraft model (adaptation from [2])

`PointMassAircraft` implements the five-state model `[x, h, V, gamma, alpha]` with scalar control `alpha_dot`. It uses the configured quadratic thrust polynomial and power ramp, quadratic drag polar, and piecewise lift polar. The original four-state/two-control dynamics remain available as `LegacyPointMassAircraft` (`dynamics.model: legacy_point_mass`) for the existing baseline experiment. The OCP builder takes dimensions, state/control indices, bounds and initial guesses from the selected model/problem config. Select with `create_aircraft_model("point_mass", ...)` or `create_aircraft_model("legacy_point_mass", ...)`; configure the paper model with `PointMassAircraftConfig` loaded by `load_point_mass_aircraft_config(...)`.

The schema in `configs/aircraft/airbus_point_mass.yaml` intentionally contains aircraft parameters.

The new dynamics use the existing wind interface unchanged. A paper-model landing problem must provide angle-of-attack boundary values and bounds, angle-of-attack-rate control bounds and an initial control guess. Problem YAML expresses angle and rate values in degrees and degrees/second; the loader converts them to radians and radians/second. Objectives can refer to `angle_of_attack_rate`. The existing baseline config explicitly selects the legacy four-state/two-control model so its previous thrust/CL optimization remains runnable while Airbus coefficients are identified.

`PaperWindshear(nu=1.0)` implements the steady Bulirsch–Montrone–Pesch profile. Its default `units="si"` adapts the paper's feet and ft/s equations to the point-mass model's metre, m/s interface; use `units="ft"` to query the equations directly in paper units. The Gaussian downdraft remains available as a separate wind model.

The optional multiphase abort-landing experiment uses five spatial phases with boundaries at 500, 2300, 4100, and 4600 ft. This adapts the phase splitting to the existing B–M–P wind profile while keeping the configured Airbus dynamics; it is not a full reproduction of the separate Boeing DAE model in reference [3].

The configurable microburst is a stationary analytical field combining a Gaussian downdraft and a horizontally divergent outflow. With \(\Delta s=s-s_c\), \(\Delta h=h-h_c\), and \(\Delta h_o=h-h_o\), its wind is
\[
w_h=-W_d\exp\!\left[-\frac12\left(\frac{\Delta s^2}{\sigma_s^2}+\frac{\Delta h^2}{\sigma_h^2}\right)\right],\qquad
w_s=W_o\tanh\!\left(\frac{\Delta s}{L}\right)\,
\exp\!\left[-\left(\frac{\Delta s}{E_s}\right)^2-\left(\frac{\Delta h_o}{E_h}\right)^2\right].
\]
Here \(\sigma_s,\sigma_h\) are the configured standard deviations; \(W_d\) and \(W_o\) are the maximum vertical and horizontal wind magnitudes, and \(L,E_s,E_h\) describe the outflow shape. The wind acceleration passed to the aircraft equations is the stationary material derivative \(\dot{\mathbf w}=\nabla\mathbf w\,[\dot s,\dot h]^T\).

### Comparison with the paper (Bulirsch–Montrone–Pesch, 1990, Part 2)

`configs/aircraft/boeing727_point_mass.yaml` holds the paper's Boeing 727 data (Table 1 of Part 1, converted to SI), so the minimax problem can be compared with the paper like for like. The Airbus configs are not expected to reproduce the paper's numbers.

```bash
python land_airplane.py baseline_pointmass_boeing727.yaml             # Boeing 727, single phase
python land_airplane.py baseline_pointmass_boeing727_multiphase.yaml  # Boeing 727, five-phase
python scripts/compare_with_paper.py [paper_boeing727.yaml]           # Error table, overlay plots, error plots
```

The comparison config (`configs/comparisons/*.yaml`) lists the experiments to compare (and optionally a forward-simulation check per run); outputs go to `results/<name>/` as `paper_vs_ours.png`, `paper_vs_ours_error.png` and `comparison_summary.json`. Scalars come from Table 1 of Part 2; the curves (Figs. 37, 38, 39, 41) are digitized from the scan in `scripts/paper_reference/montrone1990_minimax_digitized.csv` (accuracy roughly 0.1–1 ft/s, 0.2° and 1 ft). The forward check integrates the model with the paper's control structure (α at α_max until 37.647 s, then α̇ = −u_max).

After the last touch point (t ≈ 26 s) the minimax cost is flat, so the tail is non-unique. The Boeing experiments set `experiment.tail_regularization` (`start_time`, `weight` in metres) to add a tiny cost on `α_max − α` there, which selects the paper's structure (α = α_max, then a maximum-rate ramp-down to meet γ_f).

### Two-scenario robust problem and validation

`python land_airplane.py two_scenario_minimax.yaml` solves two copies of the point-mass dynamics (wind `paper_windshear.yaml` with ν=1.0 and `paper_windshear_nu0_9.yaml` with ν=0.9). Both start from the same initial state and share one control u(t). It maximises min_t (h₁+h₂) subject to hᵢ ≥ 0.9·h₀, where h₀ = 114.449 m is the worst-case altitude of the single-scenario minimax run `baseline_pointmass.yaml`, read from its `metadata.json`. Run that baseline first. The single-scenario experiments are unchanged.

After running both the baseline and two-scenario experiments, run `python scripts/analyze_two_scenario.py` to propagate their saved controls through both wind fields and solve a four-point altitude-floor sensitivity study. Outputs, including node-wise summaries, sensitivity trajectories, and plots, are written to `results/two_scenario_analysis/`. The baseline and two-scenario optimization problems have different terminal constraints; the control comparison does not isolate sharing control from that difference.

For the multiple-scenario extension, run `python multiple_scenario_problem.py` after producing the single-scenario minimax baseline metadata and solution. Edit `SCENARIO_COUNTS` at the start of the script to choose the scenario counts (default 5, 7, 9, 11), or override them with, for example, `python multiple_scenario_problem.py --counts 20 40 60`. Each case uses equally weighted, evenly spaced wind intensities from 0.9 to 1.0, one shared control, and maximizes the minimum **mean** altitude subject to the 0.9·h₀ floor for each scenario. This is a deterministic discretization of the uniform intensity range, not a random-sampling uncertainty analysis. The objective and floor are enforced at shooting nodes, not continuously between nodes. Solutions, timing metadata, altitude overlays and comparisons against the baseline control are saved under `results/multiple_scenario_minimax/n_<count>/`. Per-case total wall time covers model/problem construction, initialization, solving, solution extraction and output generation; it excludes shared configuration loading and the final metadata write. As above, the baseline and shared-control problems have different terminal constraints.

For larger cases, `--no-expand` keeps the CasADi solver graph unexpanded to reduce memory requirements; results are saved separately under `results/multiple_scenario_minimax_no_expand/`. Compare timings only between runs using the same solver settings.

| Experiment | Mesh | Result |
|---|---|---|
| `two_scenario_minimax.yaml` | 100 intervals | min(h₁+h₂) = 249.2828 m |
| `two_scenario_minimax_n200.yaml` | 200 intervals | 249.3115 m (+0.012 %) |
| `microburst_pointmass.yaml` | 100 intervals | minimax clearance 124.02875 m |
| `microburst_pointmass_n200.yaml` | 200 intervals | 124.02878 m (+2e-5 %) |

Refining the mesh barely changes the objective, so the 100-interval results are mesh-converged.

`python scripts/check_wind_derivatives.py` compares the analytical `material_acceleration` of the microburst and `PaperWindshear` models with central finite differences of `velocity` (500 random points each, windshear breakpoints excluded). The maximum absolute errors are 3e-10 and 4e-10 m/s² (relative 8e-10 and 5e-8), so the analytical derivatives are correct. Output: `results/wind_derivative_check/summary.json`.

### Dependencies
| Package | Purpose |
|---|---|
| [CasADi](https://web.casadi.org/) | Symbolic expressions, automatic differentiation, and nonlinear optimization / optimal control |
| [NumPy](https://numpy.org/) | Numerical arrays and general numerical computations |
| [SciPy](https://scipy.org/) | Scientific computing and supporting numerical methods |
| [Matplotlib](https://matplotlib.org/) | Plotting trajectories, controls, convergence, and other results |
| [PyYAML](https://pyyaml.org/) | Reading aircraft, wind, problem, and experiment configuration files |

### References
[1] Standardized Geometry Formats for Aircraft Conceptual Design and Phisics-based Aerodynamics and Structural Analysis, Liana Coellen, 2021

[2] Abort Landing in the Presence of a Windshear as a Minmax Optimal Control Problem, R. Bulirsch, F. Montrone, H.J. Pesch, 1991

[3] A new optimization-based approach for aircraft landing in the presence of windshear, Paweł Drag, Krystyn Styczen, 2017
