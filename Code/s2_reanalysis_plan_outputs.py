#!/usr/bin/env python3
"""
Reanalysis outputs for BRM manuscript (existing session cache only; no new collection).

Architecture
------------
- One pass over all unordered user pairs in fixed ``itertools.combinations`` order.
- For each pair with |V*| >= 2, ``compute_pair_metrics`` (same quality as full calibration).
- Eligible rows are appended to a JSONL sidecar so you can **pause** (Ctrl+C) and **resume**
  with ``--resume``; aggregation runs only when the scan is complete.

Duration (rough)
----------------
- ~ C(1359,2) ≈ 9.23e5 pair checks; ~9.23e5 calls to ``compute_pair_metrics`` on eligible pairs
  (same order of magnitude as eligible |V*|>=2 count).
- Expect on a typical laptop CPU about **25–55 minutes** wall-clock for the full scan if the
  machine stays out of swap. If runtime exceeds **~4 hours**, treat it as an anomaly (thermal
  throttle, antivirus scanning the pickle, or RAM pressure)—the checkpoint file lets you stop
  and retry later without redoing finished work.

Outputs
-------
- ``docs/s2_calibration/s2_reanalysis_pairwise.jsonl`` — one JSON object per eligible pair (checkpoint).
- ``docs/s2_calibration/_reanalysis_state.json`` — progress (pairs_iterated).
- ``docs/s2_calibration/s2_reanalysis_coverage_metrics.json`` — final table (after completion).

Usage:
  python scripts/s2_reanalysis_plan_outputs.py
  python scripts/s2_reanalysis_plan_outputs.py --resume
  python scripts/s2_reanalysis_plan_outputs.py --fresh   # discard JSONL + state, start over
  python scripts/s2_reanalysis_plan_outputs.py --aggregate-only  # read JSONL, write metrics JSON
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from datetime import datetime, timezone
from itertools import combinations, islice
from pathlib import Path

import numpy as np
from scipy.stats import pearsonr

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from calibrate_s2_full_metrics import (  # noqa: E402
    OUTPUT_DIR,
    SESSION_CACHE_PATH,
    compute_pair_metrics,
)

THRESHOLDS = [0.0, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

PAIRWISE_JSONL = OUTPUT_DIR / "s2_reanalysis_pairwise.jsonl"
STATE_PATH = OUTPUT_DIR / "_reanalysis_state.json"
OUT_METRICS = OUTPUT_DIR / "s2_reanalysis_coverage_metrics.json"
CHECKPOINT_EVERY = 25_000


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))
        self.r = [0] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.r[ra] < self.r[rb]:
            ra, rb = rb, ra
        self.p[rb] = ra
        if self.r[ra] == self.r[rb]:
            self.r[ra] += 1


def _components_count_edges(
    n_users: int, ei: np.ndarray, ej: np.ndarray
) -> tuple[int, int]:
    uf = UnionFind(n_users)
    for k in range(ei.shape[0]):
        uf.union(int(ei[k]), int(ej[k]))
    roots: dict[int, int] = {}
    for u in range(n_users):
        r = uf.find(u)
        roots[r] = roots.get(r, 0) + 1
    sizes = sorted(roots.values(), reverse=True)
    return len(sizes), sizes[0] if sizes else 0


def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    tmp.replace(path)


def _load_state() -> dict:
    if not STATE_PATH.is_file():
        return {"pairs_iterated": 0, "eligible_written": 0}
    return json.loads(STATE_PATH.read_text(encoding="utf-8"))


def _aggregate_from_jsonl(n_users: int, jsonl_path: Path) -> list[dict]:
    cp_list: list[float] = []
    s2_list: list[float] = []
    sp_list: list[float] = []
    rbo_list: list[float] = []
    bt_nan: list[bool] = []
    bt_val: list[float] = []
    nv_list: list[int] = []
    ia_list: list[int] = []
    ib_list: list[int] = []

    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            cp_list.append(float(o["coverage_pair"]))
            s2_list.append(float(o["s2_weighted"]))
            sp_list.append(float(o["spearman_rho"]))
            rbo_list.append(float(o["rbo_p098"]))
            b = o.get("s2_bt")
            bt_nan.append(b is None)
            bt_val.append(float(b) if b is not None else 0.0)
            nv_list.append(int(o["n_v_star"]))
            ia_list.append(int(o["idx_a"]))
            ib_list.append(int(o["idx_b"]))

    cp = np.array(cp_list, dtype=np.float64)
    s2 = np.array(s2_list, dtype=np.float64)
    sp = np.array(sp_list, dtype=np.float64)
    rbo = np.array(rbo_list, dtype=np.float64)
    nv = np.array(nv_list, dtype=np.float64)
    ia = np.array(ia_list, dtype=np.int32)
    ib = np.array(ib_list, dtype=np.int32)
    bt = np.array(bt_val, dtype=np.float64)
    bt[np.array(bt_nan, dtype=bool)] = np.nan

    out_rows = []
    eps = 1e-12
    for t in THRESHOLDS:
        mask = cp + eps >= t
        n_keep = int(mask.sum())
        entry: dict = {"min_coverage": t, "n_dyads": n_keep}
        if n_keep == 0:
            entry["n_components"] = n_users
            entry["largest_component_order"] = 1
            out_rows.append(entry)
            continue

        n_comp, largest = _components_count_edges(n_users, ia[mask], ib[mask])
        entry["n_components"] = n_comp
        entry["largest_component_order"] = largest

        s2m = s2[mask]
        spm = sp[mask]
        rbom = rbo[mask]
        nvm = nv[mask]

        entry["mean_prism"] = float(np.mean(s2m))
        entry["sd_prism"] = float(np.std(s2m, ddof=1)) if len(s2m) > 1 else None
        entry["mean_n_v_star"] = float(np.mean(nvm))
        entry["median_n_v_star"] = float(np.median(nvm))
        if len(s2m) > 10:
            entry["r_prism_spearman"] = float(pearsonr(s2m, spm)[0])
            entry["r_prism_rbo98"] = float(pearsonr(s2m, rbom)[0])
        else:
            entry["r_prism_spearman"] = None
            entry["r_prism_rbo98"] = None

        m_bt = mask & np.isfinite(bt)
        n_bt = int(m_bt.sum())
        if n_bt > 10:
            entry["r_prism_bt"] = float(pearsonr(s2[m_bt], bt[m_bt])[0])
            entry["n_dyads_bt_finite"] = n_bt
        else:
            entry["r_prism_bt"] = None
            entry["n_dyads_bt_finite"] = n_bt

        out_rows.append(entry)

    return out_rows


def run_scan(
    *,
    user_ids: list,
    cache: dict,
    resume: bool,
    fresh: bool,
) -> int:
    n_users = len(user_ids)
    n_total_pairs = n_users * (n_users - 1) // 2

    if fresh:
        if PAIRWISE_JSONL.exists():
            PAIRWISE_JSONL.unlink()
        if STATE_PATH.exists():
            STATE_PATH.unlink()

    if (
        not fresh
        and not resume
        and PAIRWISE_JSONL.exists()
        and PAIRWISE_JSONL.stat().st_size > 0
    ):
        raise SystemExit(
            f"{PAIRWISE_JSONL} already exists. Use --resume to continue or --fresh to restart."
        )

    start_idx = 0
    eligible_written = 0
    if resume and STATE_PATH.is_file() and PAIRWISE_JSONL.is_file():
        st = _load_state()
        start_idx = int(st.get("pairs_iterated", 0))
        eligible_written = int(st.get("eligible_written", 0))
        print(
            f"Resume: skipping first {start_idx:,} combination indices "
            f"(JSONL has {eligible_written:,} eligible rows)",
            flush=True,
        )
    elif resume and not PAIRWISE_JSONL.is_file():
        print("No JSONL to resume; starting fresh.", flush=True)
        start_idx = 0

    mode = "a" if start_idx > 0 and PAIRWISE_JSONL.exists() else "w"
    pairs = combinations(user_ids, 2)
    if start_idx > 0:
        pairs = islice(pairs, start_idx, None)

    processed = start_idx
    eligible = eligible_written

    with open(PAIRWISE_JSONL, mode, encoding="utf-8") as outf:
        try:
            for ua, ub in pairs:
                ca, cb = cache.get(ua), cache.get(ub)
                if ca and cb:
                    m = compute_pair_metrics(ca, cb)
                    if m is not None:
                        rec = {
                            "idx_a": m["idx_a"],
                            "idx_b": m["idx_b"],
                            "coverage_pair": m["coverage_pair"],
                            "s2_weighted": m["s2_weighted"],
                            "spearman_rho": m["spearman_rho"],
                            "rbo_p098": m["rbo_p098"],
                            "s2_bt": m["s2_bt"],
                            "n_v_star": m["n_v_star"],
                        }
                        outf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        eligible += 1

                processed += 1
                if processed % CHECKPOINT_EVERY == 0:
                    outf.flush()
                    _atomic_write_json(
                        STATE_PATH,
                        {
                            "pairs_iterated": processed,
                            "eligible_written": eligible,
                            "n_total_combinations": n_total_pairs,
                            "updated_at": datetime.now(timezone.utc).strftime(
                                "%Y-%m-%dT%H:%M:%SZ"
                            ),
                        },
                    )
                    pct = 100.0 * processed / n_total_pairs
                    print(
                        f"  checkpoint pairs_iterated={processed:,}/{n_total_pairs:,} "
                        f"({pct:.1f}%) eligible_rows={eligible:,}",
                        flush=True,
                    )
        except KeyboardInterrupt:
            outf.flush()
            _atomic_write_json(
                STATE_PATH,
                {
                    "pairs_iterated": processed,
                    "eligible_written": eligible,
                    "n_total_combinations": n_total_pairs,
                    "status": "interrupted",
                    "updated_at": datetime.now(timezone.utc).strftime(
                        "%Y-%m-%dT%H:%M:%SZ"
                    ),
                },
            )
            print(
                "\nInterrupted — progress saved. Re-run with --resume to continue.",
                file=sys.stderr,
            )
            return 130

    _atomic_write_json(
        STATE_PATH,
        {
            "pairs_iterated": processed,
            "eligible_written": eligible,
            "n_total_combinations": n_total_pairs,
            "status": "complete",
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        },
    )
    print(
        f"Scan complete: combinations={processed:,} eligible={eligible:,}",
        flush=True,
    )

    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Coverage-threshold reanalysis with pause/resume.")
    ap.add_argument("--resume", action="store_true", help="Continue pairwise scan from state file")
    ap.add_argument(
        "--fresh",
        action="store_true",
        help="Delete pairwise JSONL and state, run full scan from scratch",
    )
    ap.add_argument(
        "--aggregate-only",
        action="store_true",
        help="Build s2_reanalysis_coverage_metrics.json from existing pairwise JSONL",
    )
    args = ap.parse_args()

    if not SESSION_CACHE_PATH.exists():
        print("Missing:", SESSION_CACHE_PATH, file=sys.stderr)
        return 1

    with gzip.open(SESSION_CACHE_PATH, "rb") as f:
        blob = pickle.load(f)
    user_ids = list(blob["user_ids"])
    cache = blob["cache"]
    n_users = len(user_ids)

    if args.aggregate_only:
        if not PAIRWISE_JSONL.is_file():
            print("Missing:", PAIRWISE_JSONL, file=sys.stderr)
            return 1
        st = _load_state()
        if st.get("status") != "complete" and st.get("pairs_iterated", 0) < n_users * (
            n_users - 1
        ) // 2:
            print(
                "Warning: state does not mark complete; aggregating JSONL anyway.",
                file=sys.stderr,
            )
        out_rows = _aggregate_from_jsonl(n_users, PAIRWISE_JSONL)
        payload = {
            "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "session_cache": str(SESSION_CACHE_PATH),
            "n_users": n_users,
            "n_pairs_vstar_ge_2": sum(1 for _ in open(PAIRWISE_JSONL, encoding="utf-8")),
            "thresholds": THRESHOLDS,
            "pairwise_source": str(PAIRWISE_JSONL),
            "note": (
                "PRISM = s2_weighted at κ′=3.76. Pearson correlations on retained dyads at each "
                "coverage gate; BT uses pairs where both sessions converged."
            ),
            "by_threshold": out_rows,
        }
        OUT_METRICS.parent.mkdir(parents=True, exist_ok=True)
        OUT_METRICS.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        print(f"Wrote {OUT_METRICS}", flush=True)
        return 0

    rc = run_scan(
        user_ids=user_ids,
        cache=cache,
        resume=args.resume,
        fresh=args.fresh,
    )
    if rc != 0:
        return rc

    st = _load_state()
    if st.get("status") != "complete":
        print("Scan did not complete; skip final JSON.", file=sys.stderr)
        return 1

    out_rows = _aggregate_from_jsonl(n_users, PAIRWISE_JSONL)
    n_elig = sum(1 for _ in open(PAIRWISE_JSONL, encoding="utf-8"))
    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "session_cache": str(SESSION_CACHE_PATH),
        "n_users": n_users,
        "n_pairs_vstar_ge_2": n_elig,
        "thresholds": THRESHOLDS,
        "pairwise_source": str(PAIRWISE_JSONL),
        "note": (
            "PRISM = s2_weighted at κ′=3.76. Pearson correlations on retained dyads at each "
            "coverage gate; BT uses pairs where both sessions converged."
        ),
        "by_threshold": out_rows,
    }
    OUT_METRICS.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"Wrote {OUT_METRICS}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
