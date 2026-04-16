#!/usr/bin/env python3
"""
Recompute RBO (several p) and Yilmaz et al. (2008) τ_ap for every line in
s2_full_calibration.jsonl using the frozen session cache (no database).
Prints Pearson r(S2, ·); used to populate BRM Table 3 and RBO sensitivity note.
"""
from __future__ import annotations

import gzip
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from calibrate_s2_full_metrics import (  # noqa: E402
    JSONL_PATH,
    SESSION_CACHE_PATH,
    pair_rbo_ap_only,
)


def main():
    if not SESSION_CACHE_PATH.exists():
        print("Missing session cache:", SESSION_CACHE_PATH, file=sys.stderr)
        sys.exit(1)
    if not JSONL_PATH.exists():
        print("Missing JSONL:", JSONL_PATH, file=sys.stderr)
        sys.exit(1)

    with gzip.open(SESSION_CACHE_PATH, "rb") as f:
        blob = pickle.load(f)
    user_ids = blob["user_ids"]
    cache = blob["cache"]

    s2w = []
    r90, r95, r98 = [], [], []
    tap = []
    bt = []
    n = 0
    bad = 0
    with open(JSONL_PATH, "r", encoding="utf-8") as jf:
        for line in jf:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            try:
                ua = user_ids[rec["idx_a"]]
                ub = user_ids[rec["idx_b"]]
            except (IndexError, KeyError):
                bad += 1
                continue
            ca, cb = cache.get(ua), cache.get(ub)
            if not ca or not cb:
                bad += 1
                continue
            m = pair_rbo_ap_only(ca, cb)
            if m is None:
                bad += 1
                continue
            s2w.append(float(rec["s2_weighted"]))
            r90.append(m["rbo_p090"])
            r95.append(m["rbo_p095"])
            r98.append(m["rbo_p098"])
            tap.append(m["tau_ap_yilmaz"])
            b = rec.get("s2_bt")
            bt.append(float(b) if b is not None else float("nan"))
            n += 1
            if n % 100000 == 0:
                print(f"  ... {n:,} pairs", flush=True)

    s2w = np.array(s2w, dtype=float)
    r90 = np.array(r90, dtype=float)
    r95 = np.array(r95, dtype=float)
    r98 = np.array(r98, dtype=float)
    tap = np.array(tap, dtype=float)
    bt = np.array(bt, dtype=float)

    def pr(x, y, name):
        mask = np.isfinite(x) & np.isfinite(y)
        if mask.sum() < 3:
            print(f"{name}: insufficient data")
            return float("nan")
        r, _ = pearsonr(x[mask], y[mask])
        print(f"Pearson r (S2, {name}) = {r:.6f}  (N = {mask.sum():,})")
        return float(r)

    print(f"Pairs processed: {n:,}  skipped: {bad}")
    pr(s2w, r90, "RBO p=0.90")
    pr(s2w, r95, "RBO p=0.95")
    pr(s2w, r98, "RBO p=0.98")
    pr(s2w, tap, "tau_ap Yilmaz et al. 2008")
    mask_bt = np.isfinite(bt)
    if mask_bt.sum() > 3:
        print("--- same correlations restricted to dyads with valid s2_bt ---")
        pearsonr(s2w[mask_bt], r98[mask_bt])
        pr(s2w[mask_bt], r98[mask_bt], "RBO p=0.98 | BT valid")


if __name__ == "__main__":
    main()
