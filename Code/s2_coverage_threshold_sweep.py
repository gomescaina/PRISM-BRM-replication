#!/usr/bin/env python3
"""
One pass over all user pairs: for each coverage threshold, aggregate N, mean/SD S2,
Pearson r(S2, BT scalar), Pearson r(S2 Var B, S2 Var A), mean |VarB−VarA|.
Uses frozen session cache only.
"""
from __future__ import annotations

import gzip
import json
import pickle
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from calibrate_s2_full_metrics import SESSION_CACHE_PATH, compute_pair_metrics  # noqa: E402

THRESHOLDS = [0.0, 0.70, 0.80, 0.90]


def main():
    if not SESSION_CACHE_PATH.exists():
        print("Missing:", SESSION_CACHE_PATH, file=sys.stderr)
        sys.exit(1)

    with gzip.open(SESSION_CACHE_PATH, "rb") as f:
        blob = pickle.load(f)
    user_ids = blob["user_ids"]
    cache = blob["cache"]

    bins = {
        t: {
            "s2": [],
            "vb": [],
            "va": [],
            "s2_bt": [],  # paired lists
        }
        for t in THRESHOLDS
    }

    n_pairs = 0
    for ua, ub in combinations(user_ids, 2):
        ca, cb = cache.get(ua), cache.get(ub)
        if not ca or not cb:
            continue
        m = compute_pair_metrics(ca, cb)
        if m is None:
            continue
        cp = float(m["coverage_pair"])
        n_pairs += 1
        for t in THRESHOLDS:
            if cp + 1e-12 < t:
                continue
            bins[t]["s2"].append(m["s2_weighted"])
            bins[t]["vb"].append(m["s2_weighted"])
            bins[t]["va"].append(m["s2_weighted_varA"])
            bt = m["s2_bt"]
            if bt is not None:
                bins[t]["s2_bt"].append((m["s2_weighted"], bt))
        if n_pairs % 100000 == 0:
            print(f"  ... scanned {n_pairs:,} eligible |V*|>=2 pairs", flush=True)

    out = []
    for t in THRESHOLDS:
        b = bins[t]
        s2 = np.array(b["s2"], dtype=float)
        va = np.array(b["va"], dtype=float)
        vb = np.array(b["vb"], dtype=float)
        row = {
            "coverage_min": t,
            "n_dyads": int(len(s2)),
            "mean_s2": float(np.mean(s2)) if len(s2) else None,
            "sd_s2": float(np.std(s2, ddof=1)) if len(s2) > 1 else None,
            "mean_abs_varB_minus_varA": float(np.mean(np.abs(vb - va)))
            if len(vb)
            else None,
        }
        pairs_bt = b["s2_bt"]
        if len(pairs_bt) > 10:
            xs = np.array([p[0] for p in pairs_bt])
            ys = np.array([p[1] for p in pairs_bt])
            r_bt, _ = pearsonr(xs, ys)
            row["r_s2_bt"] = float(r_bt)
        else:
            row["r_s2_bt"] = None
        if len(vb) > 10:
            r_ab, _ = pearsonr(vb, va)
            row["r_varB_varA"] = float(r_ab)
        else:
            row["r_varB_varA"] = None
        out.append(row)

    print(json.dumps(out, indent=2))
    outp = REPO_ROOT / "docs" / "s2_calibration" / "coverage_threshold_sweep.json"
    outp.parent.mkdir(parents=True, exist_ok=True)
    with open(outp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("Wrote", outp, file=sys.stderr)


if __name__ == "__main__":
    main()
