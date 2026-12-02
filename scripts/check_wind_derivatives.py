"""Compare analytical material_acceleration with central finite differences.

Usage: python scripts/check_wind_derivatives.py
Writes results/wind_derivative_check/summary.json.
"""
import json
import sys
from pathlib import Path

import casadi as ca
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aircraft_optimal_control.config.loader import load_wind_config
from aircraft_optimal_control.disturbance.microburst import MicroburstWindField
from aircraft_optimal_control.disturbance.paper_windshear import PaperWindshear

FT = 0.3048
STEP = 1e-3  # metres; central-difference step
SAMPLES = 500


def numeric(wind, s, h, vel):
    def w(ss, hh):
        return np.array(wind.velocity(ss, hh, 0.0)).astype(float).reshape(-1)

    dw_ds = (w(s + STEP, h) - w(s - STEP, h)) / (2 * STEP)
    dw_dh = (w(s, h + STEP) - w(s, h - STEP)) / (2 * STEP)
    return dw_ds * vel[0] + dw_dh * vel[1]


def analytic(wind, s, h, vel):
    return np.array(wind.material_acceleration(s, h, ca.DM(vel), 0.0)).astype(float).reshape(-1)


def check(name, wind, s_range, h_range, rng, avoid=()):
    errs, scale = [], []
    while len(errs) < SAMPLES:
        s = rng.uniform(*s_range)
        h = rng.uniform(*h_range)
        if any(abs(s - b) < 10 * STEP for b in avoid):
            continue
        vel = rng.uniform([60, -10], [90, 10])
        a, n = analytic(wind, s, h, vel), numeric(wind, s, h, vel)
        errs.append(np.max(np.abs(a - n)))
        scale.append(max(np.max(np.abs(n)), 1e-12))
    errs, scale = np.array(errs), np.array(scale)
    out = {
        "samples": SAMPLES,
        "max_abs_error": float(errs.max()),
        "max_rel_error": float((errs / np.maximum(scale, 1e-6)).max()),
        "max_abs_acceleration": float(scale.max()),
    }
    print(f"{name}: {out}")
    return out


def main():
    rng = np.random.default_rng(0)
    cfg = yaml.safe_load((ROOT / "configs/wind/microburst.yaml").read_text())
    microburst = MicroburstWindField(load_wind_config(cfg))
    # Windshear breakpoints at 500, 4100, 4600 ft are excluded.
    breakpoints = [b * FT for b in (500.0, 4100.0, 4600.0)]
    results = {
        "microburst": check("microburst", microburst, (0, 3000), (0, 300), rng),
        "paper_windshear": check(
            "paper_windshear", PaperWindshear(), (0, 5000 * FT), (10, 500), rng, breakpoints
        ),
    }
    out = ROOT / "results" / "wind_derivative_check"
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
