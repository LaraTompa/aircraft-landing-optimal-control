# Thesis appendix: spline studies

This folder contains the independent spline optimal-control pipeline used for the thesis appendix. Run commands from the repository root after installing the packages in `requirements.txt`.

## Reproduce the studies

```bash
python -m appendix.spline.solve_spline_problem
python -m appendix.spline.solve_complex_spline_problem
python -m appendix.spline.spline_plots
python -m appendix.spline.spline_branch_scan
python -m appendix.spline.spline_midpoint_scan_l05 --mesh 100
```

The first script runs the state-constrained spline problem and shows its midpoint-continuation plots. The complex solver studies a fixed arc length and midpoint continuation, saving a verification CSV and PNG plots. `spline_plots` reads that CSV and generates the thesis figures.

Solver outputs and thesis figures go under `data/spline/`, with thesis-ready PNG and PDF files under `data/spline/thesis_figures/`. These outputs are generated locally and are not source inputs.

## Files

- `spline/solve_spline_problem.py`: state-constrained spline problem and midpoint continuation.
- `spline/solve_complex_spline_problem.py`: fixed arc-length variant, continuation, and verification.
- `spline/spline_plots.py`: thesis figures based on the complex-solver verification output.
- `spline/spline_branch_scan.py`: tracks the coexisting solution branches of the fixed-length problem (downward "dip" and upward "arch") over L by continuation. It writes `spline_branches.csv` and the branch plots to `data/spline/branches/`.
- `spline/spline_midpoint_scan_l05.py`: scans midpoint-constrained solutions at L=0.5 from dip and oscillating starts, including the midpoint multiplier. It checks sign changes for stationary candidates and writes CSV and plots to `data/spline/midpoint_scan_L0p5/`. This exploratory scan can jump branches or miss stationary solutions. Use `--mesh 200` for the main solver's mesh.
