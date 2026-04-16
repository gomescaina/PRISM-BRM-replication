#!/usr/bin/env python3
"""
Monte Carlo recovery: correlate agreement metrics on *estimated* rankings with
a latent Spearman correlation between two simulated preference vectors.

Usage:
  python scripts/s2_recovery_simulation.py
  python scripts/s2_recovery_simulation.py --reps 400 --items 24 --duels 350 --seed 42

Writes docs/s2_calibration/s2_recovery_simulation.json for the BRM manuscript.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, spearmanr

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_JSON = REPO_ROOT / "docs" / "s2_calibration" / "s2_recovery_simulation.json"

# Import metrics from calibrate script (same definitions as production)
sys.path.insert(0, str(REPO_ROOT / "scripts"))
from calibrate_s2_full_metrics import (  # noqa: E402
    _rbo_webber_ext,
    _tau_ap_yilmaz,
)


def _s2_from_ranks(ri: np.ndarray, rj: np.ndarray, kappa: float = 3.76) -> float:
    n = len(ri)
    if n < 2:
        return 100.0
    ri = ri.astype(np.float64)
    rj = rj.astype(np.float64)
    d = np.abs(ri - rj) / (n - 1)
    t = ((ri + rj) / 2.0 - 1.0) / (n - 1)
    w = np.exp(-kappa * t)
    S = float(np.sum(w * d) / np.sum(w))
    return 100.0 * (1.0 - S)


def _order_best_first_from_ranks(n: int, ranks: np.ndarray) -> list[int]:
    """ranks[v] in 1..n for v=0..n-1; return item ids best-first."""
    return [int(v) for v in np.argsort(ranks)]


def _winrate_ranks_from_duels(n: int, wins: np.ndarray, losses: np.ndarray) -> np.ndarray:
    """Laplace-smoothed win rate -> strict ranks 1..n (1 = best)."""
    score = (wins + 1.0) / (wins + losses + 2.0)
    # higher score = better rank; argsort descending
    order = np.argsort(-score, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    for pos, v in enumerate(order):
        ranks[v] = float(pos + 1)
    return ranks


def simulate_session_rank(
    theta: np.ndarray, n_duels: int, rng: np.random.Generator
) -> np.ndarray:
    """Binary choices via Bradley–Terry–style logistic; return estimated ranks 1..n."""
    n = len(theta)
    wins = np.zeros(n, dtype=np.float64)
    losses = np.zeros(n, dtype=np.float64)
    for _ in range(n_duels):
        i, j = rng.integers(0, n, size=2)
        if i == j:
            continue
        p = 1.0 / (1.0 + np.exp(-(theta[i] - theta[j])))
        if rng.random() < p:
            wins[i] += 1
            losses[j] += 1
        else:
            wins[j] += 1
            losses[i] += 1
    return _winrate_ranks_from_duels(n, wins, losses)


def one_replication(
    n: int,
    rho_latent: float,
    n_duels: int,
    rng: np.random.Generator,
    kappa: float = 3.76,
) -> dict[str, float]:
    z_a = rng.standard_normal(n)
    z_b = rng.standard_normal(n)
    theta_b = rho_latent * z_a + math.sqrt(max(0.0, 1.0 - rho_latent**2)) * z_b
    theta_a = z_a.copy()

    true_ra = np.argsort(np.argsort(-theta_a)).astype(np.float64) + 1.0
    true_rb = np.argsort(np.argsort(-theta_b)).astype(np.float64) + 1.0
    true_align, _ = spearmanr(true_ra, true_rb)
    true_s2 = _s2_from_ranks(true_ra, true_rb, kappa=kappa)

    est_ra = simulate_session_rank(theta_a, n_duels, rng)
    est_rb = simulate_session_rank(theta_b, n_duels, rng)

    s2 = _s2_from_ranks(est_ra, est_rb, kappa=kappa)
    rho_est, _ = spearmanr(est_ra, est_rb)
    kt, _ = kendalltau(est_ra, est_rb)

    oa = _order_best_first_from_ranks(n, est_ra)
    ob = _order_best_first_from_ranks(n, est_rb)
    rbo = _rbo_webber_ext(oa, ob, 0.98)
    vals_sorted = list(range(n))
    rx = [int(est_ra[v]) for v in vals_sorted]
    ry = [int(est_rb[v]) for v in vals_sorted]
    tap = _tau_ap_yilmaz(rx, ry)

    return {
        "true_align": float(true_align),
        "true_s2": float(true_s2),
        "s2": float(s2),
        "spearman": float(rho_est),
        "kendall": float(kt) if not math.isnan(kt) else float("nan"),
        "rbo98": float(rbo),
        "tau_ap": float(tap),
    }


def recovery_corrs(rows: list[dict[str, float]], key: str) -> tuple[float, float]:
    x = np.array([r["true_align"] for r in rows])
    y = np.array([r[key] for r in rows])
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan"), float("nan")
    r, _ = spearmanr(x[m], y[m])
    return float(r), int(m.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--items", type=int, default=24)
    ap.add_argument("--duels", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rhos", type=str, default="0.2,0.5,0.8")
    args = ap.parse_args()
    rhos = [float(x) for x in args.rhos.split(",")]
    rng = np.random.default_rng(args.seed)

    by_rho: dict[str, list] = {}
    summary = []
    for rho in rhos:
        rows = []
        for _ in range(args.reps):
            rows.append(
                one_replication(args.items, rho, args.duels, rng, kappa=3.76)
            )
        by_rho[str(rho)] = rows
        entry = {"rho_latent": rho, "n_reps": len(rows)}
        for metric in ("s2", "spearman", "kendall", "rbo98", "tau_ap"):
            r_rec, n_used = recovery_corrs(rows, metric)
            entry[f"recovery_spearman_vs_true_align_{metric}"] = r_rec
            entry["n_finite"] = n_used
        for metric in ("s2", "spearman", "kendall", "rbo98", "tau_ap"):
            x = np.array([r["true_s2"] for r in rows])
            y = np.array([r[metric] for r in rows])
            m = np.isfinite(x) & np.isfinite(y)
            r_ts, _ = spearmanr(x[m], y[m]) if m.sum() >= 10 else (float("nan"), None)
            entry[f"recovery_spearman_vs_true_s2_{metric}"] = float(r_ts)
        summary.append(entry)

    payload = {
        "n_items": args.items,
        "n_duels_per_session": args.duels,
        "reps_per_rho": args.reps,
        "seed": args.seed,
        "kappa": 3.76,
        "summary": summary,
        "note": "recovery_spearman_vs_true_align_* = Spearman r between latent rank correlation and each estimated metric. recovery_spearman_vs_true_s2_* = Spearman r between true S2 (from latent ranks) and each noisy estimate — targets the gap-based agreement construct.",
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    for e in summary:
        print(e)


if __name__ == "__main__":
    main()
