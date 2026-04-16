#!/usr/bin/env python3
"""
Factorial Monte Carlo recovery: grid over conjoint list length n (same DGP as s2_recovery_simulation.py).

Writes docs/s2_calibration/s2_recovery_simulation_factorial.json (supplement to Appendix D).

Usage:
  python scripts/s2_recovery_simulation_factorial.py
  python scripts/s2_recovery_simulation_factorial.py --items-list 12,24,36,48 --reps 400 --duels 450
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
OUT_JSON = REPO_ROOT / "docs" / "s2_calibration" / "s2_recovery_simulation_factorial.json"

sys.path.insert(0, str(REPO_ROOT / "scripts"))
from calibrate_s2_full_metrics import _rbo_webber_ext, _tau_ap_yilmaz  # noqa: E402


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
    return [int(v) for v in np.argsort(ranks)]


def _winrate_ranks_from_duels(n: int, wins: np.ndarray, losses: np.ndarray) -> np.ndarray:
    score = (wins + 1.0) / (wins + losses + 2.0)
    order = np.argsort(-score, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    for pos, v in enumerate(order):
        ranks[v] = float(pos + 1)
    return ranks


def simulate_session_rank(
    theta: np.ndarray, n_duels: int, rng: np.random.Generator
) -> np.ndarray:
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


def recovery_corrs(rows: list[dict[str, float]], key: str) -> tuple[float, int]:
    x = np.array([r["true_align"] for r in rows])
    y = np.array([r[key] for r in rows])
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan"), int(m.sum())
    r, _ = spearmanr(x[m], y[m])
    return float(r), int(m.sum())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--duels", type=int, default=450)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rhos", type=str, default="0.2,0.5,0.8")
    ap.add_argument("--items-list", type=str, default="12,24,36,48")
    args = ap.parse_args()
    rhos = [float(x) for x in args.rhos.split(",")]
    n_items_list = [int(x.strip()) for x in args.items_list.split(",") if x.strip()]
    rng = np.random.default_rng(args.seed)

    grid: list[dict] = []
    for n_items in n_items_list:
        for rho in rhos:
            rows = []
            for _ in range(args.reps):
                rows.append(
                    one_replication(n_items, rho, args.duels, rng, kappa=3.76)
                )
            entry = {
                "n_items": n_items,
                "rho_latent": rho,
                "n_reps": len(rows),
            }
            for metric in ("s2", "spearman", "kendall", "rbo98", "tau_ap"):
                r_rec, n_used = recovery_corrs(rows, metric)
                entry[f"recovery_spearman_vs_true_align_{metric}"] = r_rec
                entry["n_finite_align_target"] = n_used
            for metric in ("s2", "spearman", "kendall", "rbo98", "tau_ap"):
                x = np.array([r["true_s2"] for r in rows])
                y = np.array([r[metric] for r in rows])
                m = np.isfinite(x) & np.isfinite(y)
                r_ts = (
                    float(spearmanr(x[m], y[m])[0]) if m.sum() >= 10 else float("nan")
                )
                entry[f"recovery_spearman_vs_true_s2_{metric}"] = r_ts
            grid.append(entry)

    payload = {
        "n_duels_per_session": args.duels,
        "reps_per_cell": args.reps,
        "seed": args.seed,
        "kappa": 3.76,
        "rhos": rhos,
        "n_items_list": n_items_list,
        "grid": grid,
        "note": (
            "Same estimands as s2_recovery_simulation.json: Spearman r across replicates between "
            "noisy metrics and latent Spearman (true_align) or latent PRISM (true_s2)."
        ),
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {OUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
