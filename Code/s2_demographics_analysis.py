#!/usr/bin/env python3
"""
Demographics (age, gender) for the S2 calibration cohort + S2 alignment summaries.

- Cohort = user_ids in docs/s2_calibration/_session_cache.pkl.gz (same as full calibration).
- Pulls user_demographics from Supabase (service role).
- Computes per-user mean S2 from s2_full_calibration.jsonl (streaming).
- Missingness check: Mann–Whitney / Welch t-test on mean S2 (with vs without demographics).
- By gender: Kruskal–Wallis on mean S2; dyad-level S2 for MM / FF / MF (binary buckets only).
- Age: Spearman correlation (age vs mean S2); optional age-band table.
- Multivariable OLS on per-user mean S2: mean_s2 ~ age + gender (Female reference);
  95% CIs from user-resampling bootstrap (default 2,000, seed 42); HC3 SE/p for comparison.
  Binary Male/Female-only sensitivity model.

Outputs (docs/s2_calibration/):
  s2_demographics_report.json
  figs/demographics_age_vs_mean_s2.png
  figs/demographics_mean_s2_by_gender.png
  figs/demographics_dyad_s2_mf_mm_ff.png

Usage:
  python scripts/s2_demographics_analysis.py
  python scripts/s2_demographics_analysis.py --jsonl path/to/s2_full_calibration.jsonl
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import pickle
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from dotenv import load_dotenv

load_dotenv(REPO_ROOT / ".env.local")

CAL_DIR = REPO_ROOT / "docs" / "s2_calibration"
SESSION_CACHE = CAL_DIR / "_session_cache.pkl.gz"
JSONL_DEFAULT = CAL_DIR / "s2_full_calibration.jsonl"
OUT_JSON = CAL_DIR / "s2_demographics_report.json"
FIG_DIR = CAL_DIR / "figs"

GENDER_LABEL_EN = {
    "masculino": "Male",
    "feminino": "Female",
    "nao_binario": "Non-binary",
    "prefiro_nao_informar": "Prefer not to say",
    "outro": "Other",
}


def _parse_demo_created_at(raw: object) -> float | None:
    """Return UTC epoch seconds for sorting, or None if missing."""
    if raw is None:
        return None
    s = str(raw).strip()
    if not s:
        return None
    s = s.replace("Z", "+00:00")
    try:
        from datetime import datetime

        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            return dt.timestamp()
        return dt.astimezone(tz=None).timestamp()
    except Exception:
        return None


def load_user_ids() -> list[str]:
    with gzip.open(SESSION_CACHE, "rb") as f:
        blob = pickle.load(f)
    uids = blob.get("user_ids")
    if not uids:
        raise SystemExit(f"No user_ids in {SESSION_CACHE}")
    return list(uids)


def fetch_demographics(user_ids: list[str]) -> list[dict]:
    from supabase import create_client

    url = os.getenv("NEXT_PUBLIC_SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_ROLE_KEY")
    if not url or not key:
        raise SystemExit("Set NEXT_PUBLIC_SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY in .env.local")

    sb = create_client(url, key)
    rows: list[dict] = []
    chunk = 100
    for i in range(0, len(user_ids), chunk):
        part = user_ids[i : i + chunk]
        resp = (
            sb.table("user_demographics")
            .select("user_id, age, gender, gender_other, created_at, updated_at")
            .in_("user_id", part)
            .execute()
        )
        if resp.data:
            rows.extend(resp.data)
    return rows


def stream_jsonl_edges(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            o = json.loads(line)
            yield int(o["idx_a"]), int(o["idx_b"]), float(o["s2_weighted"])


def aggregate_from_jsonl(
    jsonl_path: Path, n_users: int
) -> tuple[dict[int, float], dict[int, int], list[tuple[int, int, float]]]:
    sum_s2 = defaultdict(float)
    cnt = defaultdict(int)
    edges: list[tuple[int, int, float]] = []
    for ia, ib, s2 in stream_jsonl_edges(jsonl_path):
        if ia >= n_users or ib >= n_users:
            continue
        sum_s2[ia] += s2
        sum_s2[ib] += s2
        cnt[ia] += 1
        cnt[ib] += 1
        edges.append((ia, ib, s2))
    mean_s2 = {i: sum_s2[i] / cnt[i] for i in sum_s2 if cnt[i] > 0}
    return mean_s2, dict(cnt), edges


def gender_bucket(g: str | None) -> str | None:
    if not g:
        return None
    if g in ("masculino", "feminino"):
        return g
    return "other"  # nao_binario, prefiro_nao_informar, outro


def dyad_pair_label(ga: str | None, gb: str | None) -> str | None:
    """MM, FF, MF for binary buckets; None if either missing or non-binary bucket."""
    if ga is None or gb is None:
        return None
    if ga not in ("masculino", "feminino") or gb not in ("masculino", "feminino"):
        return None
    if ga == "masculino" and gb == "masculino":
        return "MM"
    if ga == "feminino" and gb == "feminino":
        return "FF"
    return "MF"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", type=Path, default=JSONL_DEFAULT)
    args = ap.parse_args()

    if not SESSION_CACHE.is_file():
        print(f"Missing {SESSION_CACHE}", file=sys.stderr)
        return 1
    if not args.jsonl.is_file():
        print(f"Missing {args.jsonl}", file=sys.stderr)
        return 1

    user_ids = load_user_ids()
    n_users = len(user_ids)
    idx_to_uid = {i: user_ids[i] for i in range(n_users)}

    print(f"Cohort users: {n_users}", flush=True)
    mean_s2_by_idx, degree_by_idx, edges = aggregate_from_jsonl(args.jsonl, n_users)
    print(f"Edges read: {len(edges):,}; users with mean S2: {len(mean_s2_by_idx)}", flush=True)

    try:
        demo_rows = fetch_demographics(user_ids)
    except SystemExit as e:
        print(e, file=sys.stderr)
        return 1
    except Exception as e:
        print(f"Supabase error: {e}", file=sys.stderr)
        return 1

    uid_to_demo: dict[str, dict] = {r["user_id"]: r for r in demo_rows if r.get("user_id")}
    n_with = len(uid_to_demo)
    n_without = n_users - n_with

    # Per-user arrays for tests
    has_demo = np.array([1 if idx_to_uid[i] in uid_to_demo else 0 for i in range(n_users)], dtype=np.int8)
    ms2 = np.array([mean_s2_by_idx.get(i, math.nan) for i in range(n_users)], dtype=np.float64)
    valid = ~np.isnan(ms2)
    ms2_demo = ms2[(has_demo == 1) & valid]
    ms2_nodemo = ms2[(has_demo == 0) & valid]

    from scipy import stats

    mw = stats.mannwhitneyu(ms2_demo, ms2_nodemo, alternative="two-sided")
    tt = stats.ttest_ind(ms2_demo, ms2_nodemo, equal_var=False)

    # Graph degree (incident retained dyads): balance check for rollout vs tenure
    deg = np.array(
        [float(degree_by_idx.get(i, 0)) for i in range(n_users)], dtype=np.float64
    )
    deg_demo = deg[(has_demo == 1) & valid]
    deg_nodemo = deg[(has_demo == 0) & valid]
    mw_deg = stats.mannwhitneyu(deg_demo, deg_nodemo, alternative="two-sided")
    tt_deg = stats.ttest_ind(deg_demo, deg_nodemo, equal_var=False)

    # Gender groups (mean S2) — Kruskal on masculino vs feminino vs other (collapsed)
    gender_groups: dict[str, list[float]] = defaultdict(list)
    ages: list[float] = []
    ages_ms2: list[float] = []
    for i in range(n_users):
        uid = idx_to_uid[i]
        if uid not in uid_to_demo:
            continue
        r = uid_to_demo[uid]
        g = r.get("gender")
        gb = gender_bucket(g)
        if gb is None:
            continue
        if i not in mean_s2_by_idx:
            continue
        key = "Male" if gb == "masculino" else "Female" if gb == "feminino" else "Other / NB / PNT"
        gender_groups[key].append(mean_s2_by_idx[i])
        a = r.get("age")
        if a is not None and isinstance(a, (int, float)):
            ages.append(float(a))
            ages_ms2.append(mean_s2_by_idx[i])

    kw_stat, kw_p = math.nan, math.nan
    group_keys = [k for k, v in gender_groups.items() if len(v) >= 3]
    gender_mean_s2: dict[str, dict] = {}
    for k, v in gender_groups.items():
        if not v:
            continue
        arr = np.array(v, dtype=np.float64)
        gender_mean_s2[k] = {
            "n": len(v),
            "M": float(np.mean(arr)),
            "SD": float(np.std(arr, ddof=1)) if len(v) > 1 else 0.0,
            "median": float(np.median(arr)),
        }

    # Rows for multivariable regression: must have age + gender bucket + mean S2
    reg_rows: list[dict] = []
    for i in range(n_users):
        uid = idx_to_uid[i]
        if uid not in uid_to_demo:
            continue
        r = uid_to_demo[uid]
        gb = gender_bucket(r.get("gender"))
        if gb is None or i not in mean_s2_by_idx:
            continue
        a = r.get("age")
        if a is None or not isinstance(a, (int, float)):
            continue
        gkey = "Male" if gb == "masculino" else "Female" if gb == "feminino" else "Other"
        reg_rows.append(
            {
                "mean_s2": float(mean_s2_by_idx[i]),
                "age": float(a),
                "gender_mrf": gkey,
            }
        )

    # Sensitivity: exclude earliest 25% of demographics row timestamps (rollout noise proxy)
    demo_ts: list[float] = []
    for r in uid_to_demo.values():
        ts = _parse_demo_created_at(r.get("created_at"))
        if ts is not None:
            demo_ts.append(ts)
    p25_ts = float(np.percentile(demo_ts, 25)) if len(demo_ts) >= 20 else None
    reg_rows_p25: list[dict] = []
    if p25_ts is not None:
        for i in range(n_users):
            uid = idx_to_uid[i]
            if uid not in uid_to_demo:
                continue
            r = uid_to_demo[uid]
            ts = _parse_demo_created_at(r.get("created_at"))
            if ts is None or ts < p25_ts:
                continue
            gb = gender_bucket(r.get("gender"))
            if gb is None or i not in mean_s2_by_idx:
                continue
            a = r.get("age")
            if a is None or not isinstance(a, (int, float)):
                continue
            gkey = "Male" if gb == "masculino" else "Female" if gb == "feminino" else "Other"
            reg_rows_p25.append(
                {
                    "mean_s2": float(mean_s2_by_idx[i]),
                    "age": float(a),
                    "gender_mrf": gkey,
                }
            )

    regression_block: dict = {}
    BOOT_N = 2000
    BOOT_SEED = 42

    def _bootstrap_ols_ci(
        df_rows: list[dict],
        formula: str,
        param_order: list[str],
        *,
        n_boot: int,
        seed: int,
    ) -> tuple[list[float], list[float]]:
        import pandas as pd
        import statsmodels.formula.api as smf

        rng = np.random.default_rng(seed)
        dfp = pd.DataFrame(df_rows)
        n = len(dfp)
        k = len(param_order)
        storage = np.full((n_boot, k), np.nan, dtype=np.float64)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            db = dfp.iloc[idx]
            try:
                rb = smf.ols(formula, data=db).fit()
                for j, nm in enumerate(param_order):
                    if nm in rb.params.index:
                        storage[b, j] = float(rb.params[nm])
            except Exception:
                continue
        ci_lo: list[float] = []
        ci_hi: list[float] = []
        for j in range(k):
            col = storage[:, j]
            col = col[~np.isnan(col)]
            if col.size < max(50, n_boot // 20):
                ci_lo.append(float("nan"))
                ci_hi.append(float("nan"))
            else:
                ci_lo.append(float(np.percentile(col, 2.5)))
                ci_hi.append(float(np.percentile(col, 97.5)))
        return ci_lo, ci_hi

    def _fit_ols_report(
        label: str,
        formula: str,
        df_rows: list[dict],
        *,
        joint_gender_wald_terms: tuple[str, ...] | None = None,
        n_boot: int = BOOT_N,
        boot_seed: int = BOOT_SEED,
    ) -> dict | None:
        try:
            import pandas as pd
            import statsmodels.formula.api as smf
        except ImportError:
            return None
        if len(df_rows) < 30:
            return None
        dfp = pd.DataFrame(df_rows)
        try:
            res = smf.ols(formula, data=dfp).fit(cov_type="HC3")
        except Exception as e:
            return {"error": str(e)}
        pnames = list(res.params.index)
        ci_lo, ci_hi = _bootstrap_ols_ci(
            df_rows, formula, pnames, n_boot=n_boot, seed=boot_seed
        )
        coefs = []
        for j, name in enumerate(pnames):
            coefs.append(
                {
                    "term": str(name),
                    "coef": float(res.params[name]),
                    "se_hc3": float(res.bse[name]),
                    "t": float(res.tvalues[name]),
                    "p_two_sided": float(res.pvalues[name]),
                    "ci95_boot_low": ci_lo[j],
                    "ci95_boot_high": ci_hi[j],
                }
            )
        out: dict = {
            "label": label,
            "formula": formula,
            "n": int(res.nobs),
            "r_squared": float(res.rsquared),
            "adj_r_squared": float(res.rsquared_adj),
            "bootstrap_replicates": int(n_boot),
            "bootstrap_seed": int(boot_seed),
            "coefficients": coefs,
        }
        if joint_gender_wald_terms:
            try:
                R = []
                for term_sub in joint_gender_wald_terms:
                    row = [0.0] * len(pnames)
                    hit = False
                    for jj, pn in enumerate(pnames):
                        if term_sub in pn:
                            row[jj] = 1.0
                            hit = True
                            break
                    if hit:
                        R.append(row)
                if R:
                    wald = res.wald_test(np.asarray(R), scalar=True)
                    stat = wald.statistic
                    st = float(stat[0][0]) if hasattr(stat, "shape") else float(stat)
                    out["wald_joint_gender_hc3"] = {
                        "statistic": st,
                        "p_value": float(wald.pvalue),
                    }
            except Exception:
                pass
        return out

    if reg_rows:
        full_formula = (
            "mean_s2 ~ age + C(gender_mrf, Treatment(reference='Female'))"
        )
        r_full = _fit_ols_report(
            "full_three_level_gender",
            full_formula,
            reg_rows,
            joint_gender_wald_terms=("[T.Male]", "[T.Other]"),
        )
        if r_full:
            regression_block["ols_per_user_mean_s2_full"] = r_full
        bin_rows = [r for r in reg_rows if r["gender_mrf"] in ("Female", "Male")]
        if len(bin_rows) >= 30:
            bin_formula = (
                "mean_s2 ~ age + C(gender_mrf, Treatment(reference='Female'))"
            )
            r_bin = _fit_ols_report(
                "male_female_only",
                bin_formula,
                bin_rows,
                joint_gender_wald_terms=("[T.Male]",),
            )
            if r_bin:
                regression_block["ols_per_user_mean_s2_male_female_only"] = r_bin
        regression_block["n_users_in_regression_sample"] = len(reg_rows)
        regression_block["note"] = (
            "Outcome is each user's mean dyadic S2 over retained edges. "
            "Inference for auxiliary OLS: 95% percentile intervals from "
            f"{BOOT_N} nonparametric bootstrap replicates resampling users with replacement "
            f"(seed {BOOT_SEED}); HC3 SE and Wald tests on the full-sample fit are retained for comparison. "
            "Female is reference for gender. Mean S2 per user is a summary of dependent dyads; "
            "bootstrap aligns the replication unit with the person, not a dyad-level hierarchical model."
        )
        if reg_rows_p25 and len(reg_rows_p25) >= 30:
            full_formula = (
                "mean_s2 ~ age + C(gender_mrf, Treatment(reference='Female'))"
            )
            r_p25 = _fit_ols_report(
                "after_demographics_created_at_p25",
                full_formula,
                reg_rows_p25,
                joint_gender_wald_terms=("[T.Male]", "[T.Other]"),
            )
            if r_p25:
                regression_block["ols_per_user_mean_s2_after_demo_row_p25"] = r_p25
                regression_block["subcohort_p25_note"] = (
                    "Users with user_demographics.created_at at or above the cohort 25th percentile "
                    "of that timestamp (excludes the earliest quarter of stored form submissions)."
                )

    if len(group_keys) >= 2:
        arrays = [np.array(gender_groups[k], dtype=np.float64) for k in group_keys]
        kw_stat, kw_p = stats.kruskal(*arrays)

    rho_age, p_age = math.nan, math.nan
    if len(ages) >= 10:
        rho_age, p_age = stats.spearmanr(ages, ages_ms2)

    # Dyad S2 by MM/FF/MF
    dyad_s2: dict[str, list[float]] = defaultdict(list)
    for ia, ib, s2 in edges:
        ua, ub = idx_to_uid[ia], idx_to_uid[ib]
        da, db = uid_to_demo.get(ua), uid_to_demo.get(ub)
        if not da or not db:
            continue
        ga, gb = da.get("gender"), db.get("gender")
        lab = dyad_pair_label(ga, gb)
        if lab:
            dyad_s2[lab].append(s2)

    dyad_summary = {}
    for lab in ("MM", "FF", "MF"):
        xs = dyad_s2.get(lab, [])
        if xs:
            dyad_summary[lab] = {
                "n_dyads": len(xs),
                "M": float(np.mean(xs)),
                "SD": float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0,
                "median": float(np.median(xs)),
            }
    kw_dyad_stat, kw_dyad_p = math.nan, math.nan
    if all(len(dyad_s2.get(k, [])) >= 20 for k in ("MM", "FF", "MF")):
        kw_dyad_stat, kw_dyad_p = stats.kruskal(
            np.array(dyad_s2["MM"], dtype=np.float64),
            np.array(dyad_s2["FF"], dtype=np.float64),
            np.array(dyad_s2["MF"], dtype=np.float64),
        )

    # Age bands (quartiles on observed ages)
    age_band_rows = []
    if len(ages) >= 20:
        a = np.array(ages, dtype=np.float64)
        m = np.array(ages_ms2, dtype=np.float64)
        q1, q2, q3 = np.quantile(a, [0.25, 0.5, 0.75])
        bounds = [(a.min(), q1), (q1, q2), (q2, q3), (q3, a.max())]
        labels = [
            f"{bounds[0][0]:.0f}–{bounds[0][1]:.0f}",
            f"{bounds[1][0]:.0f}–{bounds[1][1]:.0f}",
            f"{bounds[2][0]:.0f}–{bounds[2][1]:.0f}",
            f"{bounds[3][0]:.0f}–{bounds[3][1]:.0f}",
        ]
        for lo, hi, lab in zip(
            [bounds[0][0], bounds[1][0], bounds[2][0], bounds[3][0]],
            [bounds[0][1], bounds[1][1], bounds[2][1], bounds[3][1]],
            labels,
            strict=True,
        ):
            mask = (a >= lo) & (a <= hi + 1e-9)
            if mask.sum() < 5:
                continue
            age_band_rows.append(
                {
                    "band": lab,
                    "n_users": int(mask.sum()),
                    "mean_s2_M": float(np.mean(m[mask])),
                    "mean_s2_SD": float(np.std(m[mask], ddof=1)) if mask.sum() > 1 else 0.0,
                }
            )

    # Gender counts (raw)
    gender_counts = {k: len(v) for k, v in gender_groups.items()}

    report = {
        "cohort_n_users": n_users,
        "demographics_rows_in_supabase": n_with,
        "demographics_missing_n": n_without,
        "demographics_missing_pct": round(100.0 * n_without / n_users, 2),
        "country_note": "Users are treated as Brazilian (Portuguese-language product); nationality was not verified in-database.",
        "mean_s2_with_demographics": {
            "n": int(ms2_demo.size),
            "M": float(np.mean(ms2_demo)) if ms2_demo.size else None,
            "SD": float(np.std(ms2_demo, ddof=1)) if ms2_demo.size > 1 else None,
        },
        "mean_s2_without_demographics": {
            "n": int(ms2_nodemo.size),
            "M": float(np.mean(ms2_nodemo)) if ms2_nodemo.size else None,
            "SD": float(np.std(ms2_nodemo, ddof=1)) if ms2_nodemo.size > 1 else None,
        },
        "missingness_tests": {
            "mannwhitney_U": float(mw.statistic),
            "mannwhitney_p_two_sided": float(mw.pvalue),
            "welch_t": float(tt.statistic),
            "welch_p_two_sided": float(tt.pvalue),
        },
        "degree_incident_dyads_balance": {
            "mean_degree_with_demographics": float(np.mean(deg_demo)) if deg_demo.size else None,
            "mean_degree_without_demographics": float(np.mean(deg_nodemo))
            if deg_nodemo.size
            else None,
            "mannwhitney_U": float(mw_deg.statistic),
            "mannwhitney_p_two_sided": float(mw_deg.pvalue),
            "welch_t": float(tt_deg.statistic),
            "welch_p_two_sided": float(tt_deg.pvalue),
        },
        "demographics_row_timing": {
            "n_with_parseable_created_at": len(demo_ts),
            "created_at_p25_epoch_seconds": p25_ts,
            "n_users_in_p25_subcohort_regression": len(reg_rows_p25)
            if reg_rows_p25
            else 0,
        },
        "age_among_users_with_demographics": {
            "n": len(ages),
            "M": float(np.mean(ages)) if ages else None,
            "SD": float(np.std(ages, ddof=1)) if len(ages) > 1 else None,
            "min": float(np.min(ages)) if ages else None,
            "max": float(np.max(ages)) if ages else None,
        },
        "spearman_age_vs_mean_s2": {"rho": float(rho_age), "p_two_sided": float(p_age)},
        "age_bands_mean_s2": age_band_rows,
        "gender_counts_users_with_mean_s2": gender_counts,
        "gender_mean_s2_per_user": gender_mean_s2,
        "kruskal_mean_s2_by_gender_group": {"H": float(kw_stat), "p": float(kw_p), "groups": group_keys},
        "dyad_s2_binary_gender_pairs": dyad_summary,
        "kruskal_dyad_s2_mm_ff_mf": {"H": float(kw_dyad_stat), "p": float(kw_dyad_p)},
        "gender_labels_pt_to_en_table": GENDER_LABEL_EN,
        "multivariable_regression_per_user_mean_s2": regression_block,
    }

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib.pyplot as plt

        # Age vs mean S2 scatter
        if len(ages) >= 10:
            plt.figure(figsize=(6, 4))
            plt.scatter(ages, ages_ms2, alpha=0.25, s=8, c="0.2")
            plt.xlabel("Age (years)")
            plt.ylabel("Mean S2 (incident dyads)")
            plt.title("Age vs. per-user mean S2 (users with demographics)")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "demographics_age_vs_mean_s2.png", dpi=150)
            plt.close()

        # Box/mean by gender group
        if group_keys:
            plt.figure(figsize=(6, 4))
            data = [gender_groups[k] for k in group_keys]
            plt.boxplot(data, tick_labels=group_keys, showmeans=True)
            plt.ylabel("Mean S2 (per user)")
            plt.title("Per-user mean S2 by gender group")
            plt.xticks(rotation=15, ha="right")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "demographics_mean_s2_by_gender.png", dpi=150)
            plt.close()

        if dyad_summary:
            plt.figure(figsize=(5, 4))
            labs = [k for k in ("MM", "FF", "MF") if k in dyad_summary]
            means = [dyad_summary[k]["M"] for k in labs]
            ses = [
                dyad_summary[k]["SD"] / math.sqrt(dyad_summary[k]["n_dyads"]) if dyad_summary[k]["n_dyads"] > 1 else 0
                for k in labs
            ]
            x = np.arange(len(labs))
            plt.bar(x, means, yerr=ses, capsize=4, color="0.65", edgecolor="0.2")
            plt.xticks(x, labs)
            plt.ylabel("Mean dyadic S2")
            plt.title("Dyadic S2 by gender pair (both male/female reported)")
            plt.tight_layout()
            plt.savefig(FIG_DIR / "demographics_dyad_s2_mf_mm_ff.png", dpi=150)
            plt.close()
    except ImportError:
        report["figures_note"] = "matplotlib not installed; skipped PNG export"

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print(f"Wrote {OUT_JSON}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
