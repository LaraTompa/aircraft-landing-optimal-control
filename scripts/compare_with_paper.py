"""Compare repository minimax abort-landing solutions with Bulirsch-Montrone-Pesch (1990, Part 2).

Reference data:
  * Scalars are transcribed from Table 1 (Appendix, Part 2) of the report.
  * Curves (Figs. 37, 38, 39, 41) are digitized from the scan; see
    ``paper_reference/montrone1990_minimax_digitized.csv``.

Usage (repository root):
    python scripts/compare_with_paper.py [comparison.yaml] [--show]

``comparison.yaml`` is looked up in ``configs/comparisons/`` (default
``paper_boeing727.yaml``) and lists the experiments to compare, e.g.::

    name: paper_comparison_boeing727
    runs:
      - label: Ours, Boeing 727 (5-phase)
        experiment: baseline_pointmass_boeing727_multiphase.yaml
        forward_check: true    # optional: also integrate the model with the paper's tail

Each experiment must already be solved (``python land_airplane.py <experiment>``). Outputs
``paper_vs_ours.png``, ``paper_vs_ours_error.png`` and ``comparison_summary.json`` go to
``results/<name>/``.
"""

import argparse
import json
import sys
from pathlib import Path

import casadi as ca
import matplotlib
import numpy as np
import yaml
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aircraft_optimal_control.config.loader import load_experiment  # noqa: E402
from aircraft_optimal_control.disturbance.paper_windshear import PaperWindshear  # noqa: E402
from aircraft_optimal_control.models.factory import create_aircraft_model  # noqa: E402

REFERENCE_CSV = Path(__file__).with_name("paper_reference") / "montrone1990_minimax_digitized.csv"
COMPARISON_DIR = ROOT / "configs" / "comparisons"
DEFAULT_COMPARISON = "paper_boeing727.yaml"
FT = 0.3048

PALETTE = ["tab:blue", "tab:orange", "tab:red", "tab:purple", "tab:brown", "tab:pink"]

# Table 1 (Part 2): minimax solution, lengths in ft, angles in rad, times in s.
PAPER = {
    "h_min [ft]": 502.156278289792,
    "x_f [ft]": 8826.48839138210,
    "h_f [ft]": 852.212489111992,
    "V_f [ft/s]": 172.876210461477,
    "gamma_f [deg]": float(np.degrees(0.1297)),
    "alpha_f [deg]": float(np.degrees(0.177009104642462)),
    "alpha-bound arc entry [s]": 16.0919796213379,
    "alpha-bound arc exit [s]": 37.6472327089850,
    "h-bound arc entry [s]": 11.5111953522414,
    "h-bound arc exit [s]": 14.4322225252124,
    "h touch point [s]": 25.9973280587326,
}
ALPHA_MAX_DEG = 17.2


def load_reference():
    series = {}
    for line in REFERENCE_CSV.read_text().splitlines()[1:]:
        name, x, y = line.split(",")
        series.setdefault(name, []).append((float(x), float(y)))
    return {k: np.array(v) for k, v in series.items()}


def load_run(path):
    data = np.load(path / "solutions.npz", allow_pickle=True)
    X = data["minimax_clearance_X"]
    t = data["minimax_clearance_time"]
    return {
        "t": t,
        "x_ft": X[0] / FT,
        "h_ft": X[1] / FT,
        "V_fts": X[2] / FT,
        "gamma_deg": np.degrees(X[3]),
        "alpha_deg": np.degrees(X[4]),
    }


def forward_check(run, experiment_path):
    """Integrate the model with the paper's control structure.

    The angle of attack follows our optimized history until it reaches alpha_max, then
    the paper's structure: alpha = alpha_max until the exit time of Table 1, followed by
    alpha_dot = -u_max. This tests the model, data and wind field independently of the
    optimizer, because the minimax cost is insensitive to the tail after the last touch point.
    """
    config = load_experiment(experiment_path)
    model = create_aircraft_model(
        model="point_mass", aircraft_config=config.aircraft,
        wind_model=PaperWindshear(nu=1.0, units="si"), wind_aware=True,
    )
    x_sym, u_sym, t_sym = ca.SX.sym("x", 5), ca.SX.sym("u", 1), ca.SX.sym("t")
    rhs_fn = ca.Function("rhs", [x_sym, u_sym, t_sym], [model.dynamics(x_sym, u_sym, t_sym)])

    t_ours, alpha_ours = run["t"], np.radians(run["alpha_deg"])
    alpha_max = np.radians(ALPHA_MAX_DEG)
    t_plateau = float(t_ours[np.argmax(run["alpha_deg"] >= ALPHA_MAX_DEG - 0.02)])
    t_exit = PAPER["alpha-bound arc exit [s]"]
    u_max = np.radians(3.0)

    def alpha(t):
        if t <= t_plateau:
            return float(np.interp(t, t_ours, alpha_ours))
        return min(alpha_max, alpha_max - u_max * (t - t_exit))

    def rhs(t, y):
        return np.array(rhs_fn(np.r_[y, alpha(t)], 0.0, t)).ravel()[:4]

    y0 = [0.0, run["h_ft"][0] * FT, run["V_fts"][0] * FT, np.radians(run["gamma_deg"][0])]
    t = np.linspace(0.0, 40.0, 401)
    sol = solve_ivp(rhs, (0.0, 40.0), y0, t_eval=t, rtol=1e-9, atol=1e-9, max_step=0.05)
    return {
        "t": t,
        "x_ft": sol.y[0] / FT,
        "h_ft": sol.y[1] / FT,
        "V_fts": sol.y[2] / FT,
        "gamma_deg": np.degrees(sol.y[3]),
        "alpha_deg": np.degrees([alpha(ti) for ti in t]),
    }


def first_last(t, mask):
    idx = np.where(mask)[0]
    return (float(t[idx[0]]), float(t[idx[-1]])) if len(idx) else (np.nan, np.nan)


def scalar_metrics(run):
    t, h, alpha = run["t"], run["h_ft"], run["alpha_deg"]
    h_min = float(h.min())
    alpha_in = first_last(t, alpha >= ALPHA_MAX_DEG - 0.02)
    # h-constraint boundary arc: first stretch within 0.1 ft of the minimum before t = 20 s.
    early = t < 20.0
    h_arc = first_last(t, early & (h <= h_min + 0.1))
    late = (t >= 20.0) & (t <= 32.0)
    touch = float(t[late][np.argmin(h[late])])
    return {
        "h_min [ft]": h_min,
        "x_f [ft]": float(run["x_ft"][-1]),
        "h_f [ft]": float(h[-1]),
        "V_f [ft/s]": float(run["V_fts"][-1]),
        "gamma_f [deg]": float(run["gamma_deg"][-1]),
        "alpha_f [deg]": float(alpha[-1]),
        "alpha-bound arc entry [s]": alpha_in[0],
        "alpha-bound arc exit [s]": alpha_in[1],
        "h-bound arc entry [s]": h_arc[0],
        "h-bound arc exit [s]": h_arc[1],
        "h touch point [s]": touch,
    }


def curve_errors(run, ref, t_max=None):
    """Pointwise error (ours - paper) on the digitized abscissae, optionally for t <= t_max."""
    out = {}
    for name, xkey in (("V_fts", "t"), ("gamma_deg", "t"), ("alpha_deg", "t"), ("h_ft_vs_x_ft", "x_ft")):
        yk = "h_ft" if name == "h_ft_vs_x_ft" else name
        x_ours, y_ours = run[xkey], run[yk]
        r = ref[name]
        lo, hi = max(r[0, 0], x_ours[0]), min(r[-1, 0], x_ours[-1])
        if t_max is not None:
            hi = min(hi, t_max if xkey == "t" else float(np.interp(t_max, run["t"], run["x_ft"])))
        keep = (r[:, 0] >= lo) & (r[:, 0] <= hi)
        xs, paper = r[keep, 0], r[keep, 1]
        ours = PchipInterpolator(x_ours, y_ours)(xs)
        err = ours - paper
        out[name] = {
            "x": xs, "paper": paper, "ours": ours, "error": err,
            "rmse": float(np.sqrt(np.mean(err**2))),
            "max_abs": float(np.abs(err).max()),
            "mean_abs": float(np.abs(err).mean()),
            "rmse_pct_of_range": float(100 * np.sqrt(np.mean(err**2)) / np.ptp(paper)),
        }
    return out


def digitization_check(ref):
    """Compare digitized curve end/start values with exact Table 1 / model-data values."""
    exact = {
        "V_fts": ("end", PAPER["V_f [ft/s]"]),
        "gamma_deg": ("end", PAPER["gamma_f [deg]"]),
        "alpha_deg": ("end", PAPER["alpha_f [deg]"]),
        "h_ft_vs_x_ft": ("end", PAPER["h_f [ft]"]),
    }
    res = {}
    for name, (where, val) in exact.items():
        got = float(ref[name][-1, 1])
        res[name] = {"digitized": got, "table": val, "diff": got - val}
    res["alpha_plateau_deg"] = {"digitized": float(ref["alpha_deg"][:, 1].max()), "table": ALPHA_MAX_DEG,
                                "diff": float(ref["alpha_deg"][:, 1].max()) - ALPHA_MAX_DEG}
    res["h_min_ft"] = {"digitized": float(ref["h_ft_vs_x_ft"][:, 1].min()), "table": PAPER["h_min [ft]"],
                       "diff": float(ref["h_ft_vs_x_ft"][:, 1].min()) - PAPER["h_min [ft]"]}
    return res


LABELS = {
    "V_fts": ("V [ft/s]", "t [s]"),
    "gamma_deg": ("gamma [deg]", "t [s]"),
    "alpha_deg": ("alpha [deg]", "t [s]"),
    "h_ft_vs_x_ft": ("altitude h [ft]", "horizontal distance x [ft]"),
}
TITLES = {
    "V_fts": "Velocity (paper Fig. 37)",
    "gamma_deg": "Path inclination (paper Fig. 38)",
    "alpha_deg": "Angle of attack (paper Fig. 39)",
    "h_ft_vs_x_ft": "Altitude vs distance (paper Fig. 41)",
}


def plot_overlay(ref, runs, path, plt):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, name in zip(axes.ravel(), LABELS):
        ax.plot(ref[name][:, 0], ref[name][:, 1], "k--", lw=2, label="Paper (digitized)")
        for label, run in runs.items():
            xk = "x_ft" if name == "h_ft_vs_x_ft" else "t"
            yk = "h_ft" if name == "h_ft_vs_x_ft" else name
            ax.plot(run[xk], run[yk], color=COLORS[label], lw=1.6, label=label)
        ax.set_title(TITLES[name])
        ax.set_ylabel(LABELS[name][0])
        ax.set_xlabel(LABELS[name][1])
        ax.grid(alpha=0.3)
    axes[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return fig


def plot_errors(errors, path, plt):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, name in zip(axes.ravel(), LABELS):
        for i, (label, errs) in enumerate(errors.items()):
            e = errs[name]
            ax.plot(e["x"], e["error"], color=COLORS[label], lw=2.6 - 0.4 * i,
                    ls=STYLES[i % len(STYLES)], label=f"{label} (RMSE {e['rmse']:.2f})")
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{TITLES[name]}: ours - paper")
        ax.set_ylabel("error in " + LABELS[name][0])
        ax.set_xlabel(LABELS[name][1])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    return fig


COLORS = {}
STYLES = ["-", "--", ":", "-."]


def zoomed_runs(errors):
    """Runs within 3x of the best V RMSE, so near-identical curves are not dwarfed by outliers."""
    best = min(e["V_fts"]["rmse"] for e in errors.values())
    return {k: e for k, e in errors.items() if e["V_fts"]["rmse"] <= 3 * best}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("comparison", nargs="?", default=DEFAULT_COMPARISON,
                        help="Comparison config in configs/comparisons/ (or a path).")
    parser.add_argument("--show", action="store_true", help="Open the figures after saving them.")
    args = parser.parse_args()
    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    comparison_path = Path(args.comparison)
    if not comparison_path.exists():
        comparison_path = COMPARISON_DIR / args.comparison
    spec = yaml.safe_load(comparison_path.read_text())
    output_dir = ROOT / "results" / spec["name"]

    ref = load_reference()
    runs = {}
    for i, entry in enumerate(spec["runs"]):
        experiment_path = ROOT / "configs" / "experiments" / entry["experiment"]
        result_dir = ROOT / "results" / load_experiment(experiment_path).name
        if not (result_dir / "solutions.npz").exists():
            sys.exit(f"No solution in {result_dir}; run: python land_airplane.py {entry['experiment']}")
        label = entry["label"]
        runs[label] = load_run(result_dir)
        COLORS[label] = PALETTE[i % len(PALETTE)]
        if entry.get("forward_check"):
            fwd_label = f"{label}: forward sim, paper tail"
            runs[fwd_label] = forward_check(runs[label], experiment_path)
            COLORS[fwd_label] = "tab:green"
    output_dir.mkdir(parents=True, exist_ok=True)

    scalars = {label: scalar_metrics(run) for label, run in runs.items()}
    errors = {label: curve_errors(run, ref) for label, run in runs.items()}
    t_touch = PAPER["h touch point [s]"]
    windows = {
        "full horizon (0-40 s)": errors,
        f"up to last touch point (t <= {t_touch:.0f} s)": {
            label: curve_errors(run, ref, t_max=t_touch) for label, run in runs.items()
        },
    }

    print(f"{'Quantity':28s}{'Paper':>10s}" + "".join(f"{l:>38s}" for l in runs))
    summary = {"scalars": {}, "curves": {}, "digitization_check": digitization_check(ref)}
    for key, paper in PAPER.items():
        row = f"{key:28s}{paper:10.3f}"
        summary["scalars"][key] = {"paper": paper}
        for label in runs:
            ours = scalars[label][key]
            diff = ours - paper
            row += f"{ours:20.3f} ({diff:+10.3f})  "
            summary["scalars"][key][label] = {"ours": ours, "error": diff,
                                              "rel_error_pct": 100 * diff / paper}
        print(row)

    for window, window_errors in windows.items():
        print(f"\nCurve errors (ours - paper, digitized), {window}:")
        summary["curves"][window] = {}
        for label, errs in window_errors.items():
            summary["curves"][window][label] = {}
            for name, e in errs.items():
                unit = LABELS[name][0].split("[")[-1].rstrip("]")
                print(f"  {label:36s} {name:14s} RMSE {e['rmse']:7.3f} {unit}  max|e| {e['max_abs']:7.3f}  "
                      f"RMSE/range {e['rmse_pct_of_range']:5.2f} %")
                summary["curves"][window][label][name] = {
                    k: e[k] for k in ("rmse", "max_abs", "mean_abs", "rmse_pct_of_range")
                }

    print("\nDigitization self-check against exact paper values:")
    for key, v in summary["digitization_check"].items():
        print(f"  {key:16s} digitized {v['digitized']:9.3f}  table {v['table']:9.3f}  diff {v['diff']:+7.3f}")

    summary = json.loads(json.dumps(summary, default=float).replace("NaN", "null"))
    (output_dir / "comparison_summary.json").write_text(json.dumps(summary, indent=2))
    plot_overlay(ref, runs, output_dir / "paper_vs_ours.png", plt)
    plot_errors(errors, output_dir / "paper_vs_ours_error.png", plt)
    close = zoomed_runs(errors)
    if len(close) < len(errors):
        plot_errors(close, output_dir / "paper_vs_ours_error_zoom.png", plt)
    print(f"\nSaved results to {output_dir}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
