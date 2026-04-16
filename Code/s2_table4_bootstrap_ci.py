#!/usr/bin/env python3
"""
User-level cluster bootstrap for Pearson r(S2, benchmark) — same logic as the
unified report (resample users, induced edge mask). One loop computes all
contrasts per replicate for speed.

Writes docs/s2_calibration/table4_bootstrap_ci.json

Usage:
  python scripts/s2_table4_bootstrap_ci.py --reps 200 --seed 42
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
CAL_DIR = REPO_ROOT / "docs" / "s2_calibration"
JSONL_PATH = CAL_DIR / "s2_full_calibration.jsonl"
OUT_JSON = CAL_DIR / "table4_bootstrap_ci.json"


def round3_half_up(x: float) -> float:
    """Three decimals, half-up for positive correlations (stable manuscript rounding)."""
    return math.floor(float(x) * 1000 + 0.5) / 1000


def fmt_apa_leading_dot(x: float) -> str:
    """e.g. 0.850 -> '.850' for APA-style correlation tables."""
    r = round3_half_up(x)
    s = f"{r:.3f}"
    return s[1:] if s.startswith("0.") else s


def pearson_r_safe(x: np.ndarray, y: np.ndarray, min_n: int = 500) -> float:
    if len(x) != len(y):
        return float("nan")
    m = np.isfinite(x) & np.isfinite(y)
    if int(m.sum()) < min_n:
        return float("nan")
    xv, yv = x[m], y[m]
    if np.std(xv) < 1e-15 or np.std(yv) < 1e-15:
        return float("nan")
    with np.errstate(invalid="ignore"):
        c = np.corrcoef(xv, yv)[0, 1]
    return float(c) if np.isfinite(c) else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    from generate_s2_full_calibration_report import _maybe_enrich_rbo_tau_ap

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    print("Loading JSONL...", flush=True)
    with open(JSONL_PATH, "r", encoding="utf-8") as f:
        df = pd.read_json(f, lines=True)
    _maybe_enrich_rbo_tau_ap(df)

    ia = df["idx_a"].to_numpy()
    ib = df["idx_b"].to_numpy()
    sw = df["s2_weighted"].to_numpy(dtype=np.float64)
    user_ids_arr = np.unique(np.concatenate([ia, ib]))
    u_size = int(len(user_ids_arr))
    umax = int(max(np.max(ia), np.max(ib)))
    mem = np.zeros(umax + 1, dtype=np.bool_)

    cols = [
        ("spearman_rho", "Spearman ρ (on V*)"),
        ("kendall_tau", "Kendall τ (on V*)"),
        ("rbo_p090", "RBO, p = .90"),
        ("rbo_p095", "RBO, p = .95"),
        ("rbo_p098", "RBO, p = .98"),
        ("tau_ap_yilmaz", "τ_ap"),
        ("s2_naive", "S2 naive"),
        ("s2_minrank", "S2 min-rank"),
        ("jaccard_top8", "Jaccard top-8"),
        ("jaccard_top16", "Jaccard top-16"),
        ("s2_bt", "Bradley–Terry–derived"),
    ]

    yvars = {}
    for c, _ in cols:
        if c not in df.columns:
            print(f"skip missing column {c}", flush=True)
            continue
        yvars[c] = df[c].to_numpy(dtype=np.float64)

    rng = np.random.default_rng(args.seed)
    R = args.reps
    out_rs = {c: np.empty(R) for c in yvars}

    print(f"Bootstrap {R} reps, {u_size} users...", flush=True)
    for b in range(R):
        draw = rng.choice(user_ids_arr, size=u_size, replace=True)
        s = np.unique(draw)
        mem.fill(False)
        mem[s] = True
        m = mem[ia] & mem[ib]
        if int(m.sum()) < 500:
            for c in yvars:
                out_rs[c][b] = float("nan")
            continue
        xv = sw[m]
        for c, yv in yvars.items():
            out_rs[c][b] = pearson_r_safe(xv, yv[m], min_n=500)

    rows = []
    for c, label in cols:
        if c not in out_rs:
            continue
        rs = out_rs[c]
        valid = np.isfinite(rs)
        r_full = pearson_r_safe(sw, df[c].to_numpy(dtype=np.float64), min_n=1000)
        lo = float(np.nanpercentile(rs, 2.5)) if valid.any() else float("nan")
        hi = float(np.nanpercentile(rs, 97.5)) if valid.any() else float("nan")
        row = {
            "column": c,
            "label": label,
            "r_full": round(r_full, 6),
            "ci95_low": round(lo, 4) if valid.any() else None,
            "ci95_high": round(hi, 4) if valid.any() else None,
            "frac_valid": round(float(np.mean(valid)), 4),
        }
        if valid.any() and math.isfinite(lo) and math.isfinite(hi) and math.isfinite(r_full):
            row["manuscript"] = {
                "r": fmt_apa_leading_dot(r_full),
                "ci95_low": fmt_apa_leading_dot(lo),
                "ci95_high": fmt_apa_leading_dot(hi),
            }
        rows.append(row)

    payload = {
        "n_boot": R,
        "seed": args.seed,
        "n_users_resampled": u_size,
        "rows": rows,
        "note": "Cluster bootstrap: resample users with replacement, keep edges with both endpoints in drawn set; Pearson r on masked dyads.",
        "manuscript_note": "When present, each row's manuscript.{r,ci95_low,ci95_high} is three decimals (half-up); use for Table 4 in BRM_manuscript_objectives_and_method.html.",
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}", flush=True)
    for r in rows:
        print(r)


if __name__ == "__main__":
    main()
