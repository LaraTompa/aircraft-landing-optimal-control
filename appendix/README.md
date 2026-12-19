# Thesis appendix: spline studies

This folder contains the independent spline optimal-control pipeline used for the thesis appendix. Run commands from the repository root after installing the packages in `requirements.txt`.

## Reproduce the studies

```bash
python -m appendix.spline.solve_spline_problem
python -m appendix.spline.solve_complex_spline_problem
python -m appendix.spline.spline_branch_scan
```

The first script runs the state-constrained spline problem and shows its midpoint-continuation plots. The complex solver studies a fixed arc length. For every tested L it solves directly from several initial guesses and keeps the best verified solution. If that solution touches the obstacle y=L, it pins the left and right contact points to y=L-delta, continues delta from 0 to 0.05, and releases the pins for a final solve. The best solution touches y=L at two points only for L below about 0.019 (dip) and for L between about 1.04 and 1.12 (arch, with an M-shaped dip between the two contact peaks below L≈1.055); otherwise the obstacle is inactive and the homotopy is skipped. It then saves one figure of the final spline trajectories (contact points marked) and a verification CSV.

Solver outputs go under `data/spline/`. These outputs are generated locally and are not source inputs.

## Files

- `spline/solve_spline_problem.py`: state-constrained spline problem and midpoint continuation.
- `spline/solve_complex_spline_problem.py`: fixed arc-length variant with contact-point homotopy, verification, and the trajectory figure (`spline_trajectories_complex_L.png/.pdf`).
- `spline/spline_branch_scan.py`: tracks the coexisting solution branches of the fixed-length problem (downward "dip" and upward "arch") over L by continuation. It writes `spline_branches.csv` and the branch plots to `data/spline/branches/`.
