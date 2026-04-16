#!/usr/bin/env python3
"""
Gera relatório HTML unificado (full metrics + nível utilizador + bootstrap por cluster)
a partir de s2_full_calibration.jsonl e s2_percentile_population_v9.json.

Uso:
  python scripts/generate_s2_full_calibration_report.py
    (recomendado para submissão: jackknife + bootstrap 400 por defeito)
  python scripts/generate_s2_full_calibration_report.py --skip-jackknife --skip-bootstrap
    (rápido para figuras/tabelas descritivas; ICs inferenciais ficam omitidos)
  python scripts/generate_s2_full_calibration_report.py --bootstrap 800 --seed 7
"""

from __future__ import annotations

import json
import math
import re
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parent.parent
CAL_DIR = REPO_ROOT / "docs" / "s2_calibration"
JSONL_PATH = CAL_DIR / "s2_full_calibration.jsonl"
V9_PATH = CAL_DIR / "s2_percentile_population_v9.json"
V8_PATH = CAL_DIR / "s2_percentile_population.json"
FIG_DIR = CAL_DIR / "figs"
OUT_HTML = CAL_DIR / "RELATORIO_CALIBRAÇÃO_S2_FULL_METRICS.html"
OUT_USER_CSV = CAL_DIR / "user_level_s2_summary.csv"
PAIR_GRAPH_DIAGNOSIS_PATH = CAL_DIR / "s2_pair_graph_diagnosis.json"


def _fmt(x, d=4):
    if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))):
        return "—"
    if isinstance(x, (int, np.integer)):
        return f"{int(x):,}"
    return f"{float(x):.{d}f}"


def _percentile_sort_key(k: str) -> int:
    """Ordena p1, p5, p10, … (não ordem lexicográfica p1, p10, p25, p5)."""
    m = re.match(r"^p(\d+)$", str(k))
    return int(m.group(1)) if m else 9999


def _fmt_corr_cell(v: float) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return "—"
    # 5 dp: valores ~0,99995 não arredondam para 1,0000 como com 4 dp
    return f"{float(v):.5f}"


def _fmt_small_pos(v: float) -> str:
    """Formata quantis de |Δ| que podem ser ~0."""
    if v == 0 or (isinstance(v, float) and abs(v) < 1e-15):
        return "0"
    if abs(v) < 1e-4:
        return f"{v:.2e}"
    return f"{v:.6f}"


def _html_table(headers, rows, numeric_cols=None):
    numeric_cols = set(numeric_cols or [])
    h = "<thead><tr>" + "".join(f"<th>{c}</th>" for c in headers) + "</tr></thead>"
    b = "<tbody>"
    for row in rows:
        b += "<tr>"
        for i, c in enumerate(headers):
            v = row[i] if i < len(row) else ""
            cls = ' class="num"' if c in numeric_cols else ""
            b += f"<td{cls}>{v}</td>"
        b += "</tr>"
    b += "</tbody>"
    return f"<table>{h}{b}</table>"


def bland_altman(a: np.ndarray, b: np.ndarray):
    """Retorna média das diferenças, DP das diferenças, LoA inferior/superior (95%)."""
    d = a - b
    m = np.mean(d)
    s = np.std(d, ddof=1)
    lo = m - 1.96 * s
    hi = m + 1.96 * s
    return m, s, lo, hi


def jackknife_pearson_leave_user_out(
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_pairs: int = 1000,
) -> tuple[float, float, float, float, int]:
    """
    Para cada utilizador u, remove todos os pares em que u participa e recalcula r de Pearson.
    Erro padrão jackknife: sqrt((U-1)/U * sum((r_{-u} - mean(r_{-}))^2)).
    IC 95% aproximado: r_full ± 1,96·SE (adequado para relatório técnico; bootstrap por utilizador é alternativa).
    """
    if len(x) != len(y) or len(x) != len(idx_a) or len(x) != len(idx_b):
        raise ValueError("idx_a, idx_b, x, y devem ter o mesmo comprimento")
    users = np.unique(np.concatenate([idx_a, idx_b]))
    u_count = int(users.size)
    r_full = float(np.corrcoef(x, y)[0, 1])
    thetas = np.empty(u_count, dtype=np.float64)
    for i, u in enumerate(users):
        m = (idx_a != u) & (idx_b != u)
        if int(m.sum()) < min_pairs:
            thetas[i] = np.nan
        else:
            xv, yv = x[m], y[m]
            if np.std(xv) < 1e-15 or np.std(yv) < 1e-15:
                thetas[i] = np.nan
            else:
                with np.errstate(invalid="ignore"):
                    c = np.corrcoef(xv, yv)[0, 1]
                thetas[i] = float(c) if np.isfinite(c) else np.nan
    valid = np.isfinite(thetas)
    if int(valid.sum()) < 2:
        return r_full, float("nan"), float("nan"), float("nan"), u_count
    t = thetas[valid]
    u_eff = int(t.size)
    t_bar = float(np.mean(t))
    se = float(np.sqrt((u_eff - 1) / u_eff * np.sum((t - t_bar) ** 2)))
    return r_full, se, r_full - 1.96 * se, r_full + 1.96 * se, u_count


def pearson_r_safe(x: np.ndarray, y: np.ndarray, min_n: int = 100) -> float:
    if len(x) != len(y) or len(x) < min_n:
        return float("nan")
    if np.std(x) < 1e-15 or np.std(y) < 1e-15:
        return float("nan")
    with np.errstate(invalid="ignore"):
        c = np.corrcoef(x, y)[0, 1]
    return float(c) if np.isfinite(c) else float("nan")


def bootstrap_pearson_induced_subgraph(
    idx_a: np.ndarray,
    idx_b: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    user_ids: np.ndarray,
    *,
    n_boot: int,
    min_pairs: int = 500,
    rng: np.random.Generator | None = None,
) -> tuple[float, np.ndarray, dict[str, float]]:
    rng = rng or np.random.default_rng(0)
    u_size = int(user_ids.size)
    r_full = pearson_r_safe(x, y, min_n=10)
    umax = int(max(np.max(idx_a), np.max(idx_b)))
    mem = np.zeros(umax + 1, dtype=np.bool_)
    rs = np.empty(n_boot, dtype=np.float64)
    n_pairs_per_rep = np.empty(n_boot, dtype=np.int64)
    for b in range(n_boot):
        draw = rng.choice(user_ids, size=u_size, replace=True)
        s = np.unique(draw)
        mem.fill(False)
        mem[s] = True
        m = mem[idx_a] & mem[idx_b]
        n_pairs_per_rep[b] = int(m.sum())
        rs[b] = pearson_r_safe(x[m], y[m], min_pairs)
    valid = np.isfinite(rs)
    summary = {
        "r_full": r_full,
        "boot_mean": float(np.nanmean(rs)),
        "boot_median": float(np.nanmedian(rs)),
        "p2_5": float(np.nanpercentile(rs, 2.5)) if valid.any() else float("nan"),
        "p97_5": float(np.nanpercentile(rs, 97.5)) if valid.any() else float("nan"),
        "frac_valid": float(np.mean(valid)),
        "median_n_pairs_mask": float(np.median(n_pairs_per_rep)),
    }
    return r_full, rs, summary


def bootstrap_user_mean_of_means(
    user_means: np.ndarray,
    *,
    n_boot: int,
    rng: np.random.Generator | None = None,
) -> tuple[float, dict[str, float]]:
    rng = rng or np.random.default_rng(1)
    n_u = len(user_means)
    stat = float(np.mean(user_means))
    out = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n_u, size=n_u)
        out[b] = float(np.mean(user_means[idx]))
    return stat, {
        "mean": stat,
        "p2_5": float(np.percentile(out, 2.5)),
        "p97_5": float(np.percentile(out, 97.5)),
    }


def build_user_level_frame(df: pd.DataFrame) -> pd.DataFrame:
    ia = df["idx_a"].to_numpy()
    ib = df["idx_b"].to_numpy()
    users = np.unique(np.concatenate([ia, ib]))
    sw = df["s2_weighted"].to_numpy()
    rows = []
    for u in users:
        m = (ia == u) | (ib == u)
        n_p = int(m.sum())
        sub = sw[m]
        rows.append(
            {
                "user_idx": int(u),
                "n_pairs_incident": n_p,
                "s2_weighted_mean": float(np.mean(sub)),
                "s2_weighted_std": float(np.std(sub, ddof=1)) if n_p > 1 else 0.0,
                "s2_weighted_min": float(np.min(sub)),
                "s2_weighted_max": float(np.max(sub)),
            }
        )
    return pd.DataFrame(rows).sort_values("user_idx").reset_index(drop=True)


def _connected_components_from_edges(
    df: pd.DataFrame, all_user_idx: np.ndarray
) -> tuple[list[list[int]], list[tuple[int, int, int, bool]]]:
    """
    Componentes no grafo induzido pelas linhas do JSONL.
    Retorna (lista de componentes, linhas para tabela: n_users, n_edges, max_edges_clique, is_clique).
    """
    nodes = {int(x) for x in all_user_idx}
    adj: dict[int, set[int]] = defaultdict(set)
    for _, r in df.iterrows():
        a, b = int(r["idx_a"]), int(r["idx_b"])
        adj[a].add(b)
        adj[b].add(a)
    for u in nodes:
        adj.setdefault(u, set())

    seen: set[int] = set()
    comps: list[list[int]] = []
    for u in nodes:
        if u in seen:
            continue
        stack = [u]
        comp: list[int] = []
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            comp.append(v)
            for w in adj[v]:
                if w not in seen:
                    stack.append(w)
        comps.append(sorted(comp))

    comps.sort(key=len, reverse=True)
    rows = []
    for comp in comps:
        s = set(comp)
        m = len(s)
        e_cnt = sum(len(adj[a] & s) for a in comp) // 2
        max_e = m * (m - 1) // 2 if m > 1 else 0
        is_clique = m <= 1 or e_cnt == max_e
        rows.append((m, e_cnt, max_e, is_clique))
    return comps, rows


def _boot_table_row(label: str, pack: tuple[np.ndarray, dict] | None) -> str:
    if pack is None:
        return f"<tr><td>{label}</td><td colspan=\"5\" class=\"num\">—</td></tr>"
    _rs, s = pack
    return (
        f"<tr><td>{label}</td><td class=\"num\">{_fmt(s['r_full'], 6)}</td>"
        f"<td class=\"num\">{_fmt(s['boot_median'], 6)}</td>"
        f"<td class=\"num\">{_fmt(s['p2_5'], 6)}</td><td class=\"num\">{_fmt(s['p97_5'], 6)}</td>"
        f"<td class=\"num\">{_fmt(s['frac_valid'], 3)}</td></tr>"
    )


def _maybe_enrich_rbo_tau_ap(df: pd.DataFrame) -> None:
    """Add RBO (three p) and Yilmaz τ_ap if missing from JSONL, using _session_cache.pkl.gz."""
    if "tau_ap_yilmaz" in df.columns and "rbo_p098" in df.columns:
        return
    cache_path = CAL_DIR / "_session_cache.pkl.gz"
    if not cache_path.exists():
        print("AVISO: _session_cache.pkl.gz não encontrado — heatmap sem RBO/τ_ap.", flush=True)
        return
    scr = REPO_ROOT / "scripts"
    if str(scr) not in sys.path:
        sys.path.insert(0, str(scr))
    from calibrate_s2_full_metrics import pair_rbo_ap_only

    import gzip
    import pickle

    print("Enriquecendo RBO / τ_ap (uma passagem sobre o JSONL)...", flush=True)
    with gzip.open(cache_path, "rb") as f:
        blob = pickle.load(f)
    user_ids = blob["user_ids"]
    cache = blob["cache"]
    ia = df["idx_a"].to_numpy(dtype=np.int64, copy=False)
    ib = df["idx_b"].to_numpy(dtype=np.int64, copy=False)
    L = len(df)
    r90 = np.empty(L)
    r95 = np.empty(L)
    r98 = np.empty(L)
    tap = np.empty(L)
    for k in range(L):
        ua = user_ids[int(ia[k])]
        ub = user_ids[int(ib[k])]
        ca, cb = cache.get(ua), cache.get(ub)
        if not ca or not cb:
            r90[k] = r95[k] = r98[k] = tap[k] = np.nan
            continue
        m = pair_rbo_ap_only(ca, cb)
        if m is None:
            r90[k] = r95[k] = r98[k] = tap[k] = np.nan
            continue
        r90[k] = m["rbo_p090"]
        r95[k] = m["rbo_p095"]
        r98[k] = m["rbo_p098"]
        tap[k] = m["tau_ap_yilmaz"]
        if (k + 1) % 100000 == 0:
            print(f"  ... {k + 1:,}/{L:,}", flush=True)
    df["rbo_p090"] = r90
    df["rbo_p095"] = r95
    df["rbo_p098"] = r98
    df["tau_ap_yilmaz"] = tap
    print("Enriquecimento RBO/τ_ap concluído.", flush=True)


def _jk_table_row(label: str, jk: tuple[float, float, float, float, int] | None) -> str:
    if jk is None:
        return (
            f"<tr><td>{label}</td><td class=\"num\">—</td><td class=\"num\">—</td>"
            f"<td class=\"num\">—</td><td class=\"num\">—</td></tr>"
        )
    _rf, se, lo, hi, _uu = jk
    return (
        f"<tr><td>{label}</td><td class=\"num\">{_fmt(_rf, 6)}</td><td class=\"num\">{_fmt(se, 6)}</td>"
        f"<td class=\"num\">{_fmt(lo, 6)}</td><td class=\"num\">{_fmt(hi, 6)}</td></tr>"
    )


def main(
    skip_jackknife: bool = False,
    skip_bootstrap: bool = False,
    bootstrap_n: int = 400,
    seed: int = 42,
):
    # Avoid UnicodeEncodeError on Windows consoles defaulting to cp1252.
    for _stream in (sys.stdout, sys.stderr):
        if hasattr(_stream, "reconfigure"):
            try:
                _stream.reconfigure(encoding="utf-8")
            except Exception:
                pass

    if not JSONL_PATH.exists():
        print(f"ERRO: não encontrado {JSONL_PATH}", file=sys.stderr)
        sys.exit(1)

    FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("Carregando JSONL...", flush=True)
    # Pass a real file handle: on some Windows setups pd.read_json(Path, lines=True)
    # raises OSError 22 (invalid argument).
    with open(JSONL_PATH, "r", encoding="utf-8") as _jsonl_f:
        df = pd.read_json(_jsonl_f, lines=True)
    _maybe_enrich_rbo_tau_ap(df)
    n = len(df)

    with open(V9_PATH, "r", encoding="utf-8") as f:
        v9 = json.load(f)

    v8 = None
    if V8_PATH.exists():
        with open(V8_PATH, "r", encoding="utf-8") as f:
            v8 = json.load(f)

    # --- Descriptive stats (numeric columns) ---
    num_cols = [c for c in df.columns if df[c].dtype in (np.float64, np.int64)]
    desc_rows = []
    for col in num_cols:
        s = df[col]
        if col in ("s2_bt", "s2_bt_weighted"):
            s = s.dropna()
            if len(s) == 0:
                continue
        desc_rows.append(
            [
                col,
                _fmt(len(s)),
                _fmt(s.min(), 6),
                _fmt(s.max(), 6),
                _fmt(s.mean(), 6),
                _fmt(s.std(ddof=1), 6) if len(s) > 1 else "0",
                _fmt(s.median(), 6),
                _fmt(s.quantile(0.25), 6),
                _fmt(s.quantile(0.75), 6),
            ]
        )

    # --- S2 weighted deep stats ---
    sw = df["s2_weighted"].values
    skew_sw = float(stats.skew(sw))
    kurt_sw = float(stats.kurtosis(sw))  # excess kurtosis
    # Shapiro em subamostra (limite do teste)
    rng = np.random.default_rng(42)
    sub_n = min(5000, n)
    sub = rng.choice(sw, size=sub_n, replace=False)
    shapiro_w, shapiro_p = stats.shapiro(sub)
    # KS vs normal com parâmetros amostrais
    ks_stat, ks_p = stats.kstest(sw, lambda x: stats.norm.cdf(x, loc=np.mean(sw), scale=np.std(sw, ddof=1)))

    # --- Variant A vs B ---
    va = df["s2_weighted_varA"].values
    vb = sw
    diff_ab = vb - va
    ba_m, ba_s, ba_lo, ba_hi = bland_altman(vb, va)
    r_ab, _p_ab_unused = stats.pearsonr(vb, va)
    ia = df["idx_a"].to_numpy()
    ib = df["idx_b"].to_numpy()
    user_ids_arr = np.unique(np.concatenate([ia, ib]))
    n_users_idx = int(len(user_ids_arr))

    print("Agregados por utilizador...", flush=True)
    user_df = build_user_level_frame(df)
    user_df.to_csv(OUT_USER_CSV, index=False, encoding="utf-8")
    print(f"CSV utilizadores: {OUT_USER_CSV}", flush=True)
    user_means = user_df["s2_weighted_mean"].to_numpy()
    mean_of_user_means = float(np.mean(user_means))
    std_between_users = float(np.std(user_means, ddof=1))
    med_user_mean = float(np.median(user_means))
    min_um, max_um = float(np.min(user_means)), float(np.max(user_means))
    mean_pairs_per_user = float(user_df["n_pairs_incident"].mean())
    median_pairs_per_user = float(user_df["n_pairs_incident"].median())

    mad = float(np.mean(np.abs(diff_ab)))
    maxd = float(np.max(np.abs(diff_ab)))
    pct_within_0_5 = float(np.mean(np.abs(diff_ab) <= 0.5) * 100)
    pct_within_1 = float(np.mean(np.abs(diff_ab) <= 1.0) * 100)

    # --- Correlation matrix (selected) ---
    corr_cols = [
        "s2_weighted",
        "s2_weighted_varA",
        "s2_naive",
        "s2_minrank",
        "spearman_rho",
        "kendall_tau",
        "rbo_p090",
        "rbo_p095",
        "rbo_p098",
        "tau_ap_yilmaz",
        "jaccard_top8",
        "jaccard_top16",
        "delta_paradox",
        "tension_mass",
        "consistency_a",
    ]
    if df["s2_bt"].notna().sum() > 100:
        corr_cols.insert(8, "s2_bt")
    if df["s2_bt_weighted"].notna().sum() > 100:
        corr_cols.insert(9, "s2_bt_weighted")
    corr_cols = [c for c in corr_cols if c in df.columns]
    corr_df = df[corr_cols].corr(method="pearson", min_periods=1000)

    def _c(a, b):
        try:
            return float(corr_df.loc[a, b])
        except Exception:
            return float("nan")

    corr_highlights = [
        ("s2_weighted × s2_naive", _c("s2_weighted", "s2_naive")),
        ("s2_weighted × s2_minrank", _c("s2_weighted", "s2_minrank")),
        ("s2_weighted × spearman_rho", _c("s2_weighted", "spearman_rho")),
        ("s2_weighted × kendall_tau", _c("s2_weighted", "kendall_tau")),
        ("s2_weighted × rbo_p090", _c("s2_weighted", "rbo_p090")),
        ("s2_weighted × rbo_p095", _c("s2_weighted", "rbo_p095")),
        ("s2_weighted × rbo_p098", _c("s2_weighted", "rbo_p098")),
        ("s2_weighted × tau_ap_yilmaz", _c("s2_weighted", "tau_ap_yilmaz")),
        ("s2_weighted × jaccard_top8", _c("s2_weighted", "jaccard_top8")),
        ("s2_weighted × jaccard_top16", _c("s2_weighted", "jaccard_top16")),
        ("s2_weighted × s2_bt", _c("s2_weighted", "s2_bt")),
        ("s2_naive × jaccard_top8", _c("s2_naive", "jaccard_top8")),
    ]
    corr_highlight_html = "".join(
        f"<li><code>{name}</code>: r = {_fmt(v, 4)}</li>\n"
        for name, v in corr_highlights
        if not math.isnan(v)
    )

    # --- Kappa sensitivity ---
    kappa_cols = ["s2_k050", "s2_k100", "s2_k200", "s2_k376", "s2_k500", "s2_k800"]
    kappa_labels = ["0.50", "1.00", "2.00", "3.76", "5.00", "8.00"]
    kappa_rows = []
    for col, lab in zip(kappa_cols, kappa_labels):
        r_k, _ = stats.pearsonr(df[col], df["s2_weighted"])
        kappa_rows.append(
            [lab, _fmt(df[col].mean(), 4), _fmt(df[col].std(ddof=1), 4), _fmt(r_k, 6)]
        )

    # --- BT ---
    bt_ok = df["s2_bt"].notna()
    n_bt = int(bt_ok.sum())
    r_bt = None
    if n_bt > 10:
        r_bt, _ = stats.pearsonr(df.loc[bt_ok, "s2_weighted"], df.loc[bt_ok, "s2_bt"])

    # --- Caudas |Var B − Var A| ---
    ad = np.abs(diff_ab)
    ad_p50 = float(np.percentile(ad, 50))
    ad_p90 = float(np.percentile(ad, 90))
    ad_p99 = float(np.percentile(ad, 99))
    ad_p999 = float(np.percentile(ad, 99.9))
    n_gt1 = int(np.sum(ad > 1.0))
    n_gt2 = int(np.sum(ad > 2.0))
    n_ad_zero = int(np.sum(ad == 0))
    r_nv_ad, _ = stats.pearsonr(df["n_v_star"].values, ad)

    jk_ab = jk_bt = jk_nv = None
    if not skip_jackknife:
        print("Jackknife por utilizador (correlações-chave)...", flush=True)
        jk_ab = jackknife_pearson_leave_user_out(ia, ib, vb, va)
        if n_bt > 10:
            ia_bt = df.loc[bt_ok, "idx_a"].to_numpy()
            ib_bt = df.loc[bt_ok, "idx_b"].to_numpy()
            x_bt = df.loc[bt_ok, "s2_weighted"].to_numpy()
            y_bt = df.loc[bt_ok, "s2_bt"].to_numpy()
            jk_bt = jackknife_pearson_leave_user_out(ia_bt, ib_bt, x_bt, y_bt)
        jk_nv = jackknife_pearson_leave_user_out(
            ia, ib, df["n_v_star"].values.astype(np.float64), ad.astype(np.float64)
        )

    boot_ab = boot_bt = boot_nv = None
    boot_user_mean_info = None
    n_boot = 0 if skip_bootstrap or bootstrap_n <= 0 else int(bootstrap_n)
    boot_rng = np.random.default_rng(seed)
    if n_boot > 0:
        print(f"Bootstrap por cluster (n={n_boot}, seed={seed})...", flush=True)
        _, rs_ab, s_ab = bootstrap_pearson_induced_subgraph(
            ia, ib, vb, va, user_ids_arr, n_boot=n_boot, rng=boot_rng
        )
        boot_ab = (rs_ab, s_ab)
        nv = df["n_v_star"].values.astype(np.float64)
        _, rs_nv, s_nv = bootstrap_pearson_induced_subgraph(
            ia, ib, nv, ad.astype(np.float64), user_ids_arr, n_boot=n_boot, rng=boot_rng
        )
        boot_nv = (rs_nv, s_nv)
        if n_bt > 10:
            ia_b = df.loc[bt_ok, "idx_a"].to_numpy()
            ib_b = df.loc[bt_ok, "idx_b"].to_numpy()
            x_b = df.loc[bt_ok, "s2_weighted"].to_numpy()
            y_b = df.loc[bt_ok, "s2_bt"].to_numpy()
            _, rs_bt, s_bt = bootstrap_pearson_induced_subgraph(
                ia_b, ib_b, x_b, y_b, user_ids_arr, n_boot=n_boot, rng=boot_rng
            )
            boot_bt = (rs_bt, s_bt)
        _, s_um = bootstrap_user_mean_of_means(user_means, n_boot=n_boot, rng=boot_rng)
        boot_user_mean_info = s_um

    jk_note_skip = (
        '<p class="note">Jackknife por utilizador <strong>não executado</strong> '
        "(regenerar sem <code>--skip-jackknife</code>).</p>"
        if skip_jackknife
        else ""
    )
    jk_table_html = f"""
  <h3>Inferência: jackknife leave-one-user-out</h3>
  <p>Para cada um dos <strong>{n_users_idx}</strong> índices de utilizador no JSONL, removem-se todos os pares em que participa e recalcula-se <em>r</em>.
  O erro padrão jackknife reflete a dependência entre pares que partilham utilizadores; <strong>não</strong> assume pares i.i.d.</p>
  {jk_note_skip}
  <table>
    <thead><tr><th>Contraste (Pearson)</th><th><em>r</em> (todos os pares)</th><th>SE jackknife</th><th>IC 95% inf.</th><th>IC 95% sup.</th></tr></thead>
    <tbody>
      {_jk_table_row("Var B × Var A (<code>s2_weighted</code> × <code>s2_weighted_varA</code>)", jk_ab)}
      {_jk_table_row("S2 weighted × S2 BT (só linhas com BT válido)", jk_bt)}
      {_jk_table_row("<code>n_v_star</code> × |Var B − Var A|", jk_nv)}
    </tbody>
  </table>
  <p class="note">Valor-<em>p</em> clássico sob i.i.d. com <em>N</em> de pares foi <strong>omitido</strong> no resumo: com centenas de milhares de pares dependentes, rejeitar H₀ é trivial e não informa sobre precisão para generalização.</p>
"""

    limitations_glossary_html = f"""
  <h3>Limitações do desenho (generalização)</h3>
  <ul class="tight">
    <li><strong>Amostra de conveniência:</strong> utilizadores de uma aplicação web, com sessão elegível e filtros de cobertura/comparações — não amostra probabilística da população geral.</li>
    <li><strong>N efetivo para inferência sobre “população alvo”:</strong> ordem de grandeza do número de <em>utilizadores</em> ({n_users_idx:,}), não do número de <em>pares</em> ({n:,}). Correlações ao nível do par são descritivas e estáveis; ICs para população usam o jackknife acima ou modelos hierárquicos.</li>
    <li><strong>Percentis v9 no produto</strong> descrevem a coorte calibrada, não normas populacionais “oficiais” sem estudo adicional.</li>
    <li><strong>Validade de critério externa</strong> (outcomes, outros instrumentos) não faz parte deste relatório técnico.</li>
  </ul>
  <h3>Glossário — variáveis ao nível do <em>par</em></h3>
  <ul class="tight">
    <li><code>spearman_rho</code> / <code>kendall_tau</code>: correlação de ranks entre os dois utilizadores, restrita ao conjunto V* comum daquele par (não é um score agregado por pessoa).</li>
    <li><code>s2_naive</code> / <code>s2_minrank</code>: variantes de S2 com re-ranking em V* (ver script de testes de pares).</li>
    <li><code>delta_paradox</code>: <code>s2_weighted</code> − <code>s2_minrank</code> no mesmo par (quanto o peso no topo eleva o score face ao min-rank).</li>
    <li><code>jaccard_top8</code> / <code>jaccard_top16</code>: sobreposição dos tops nos rankings brutos 1–48.</li>
    <li><code>s2_bt</code> / <code>s2_bt_weighted</code>: transformação do θ de Bradley–Terry em escala 0–100 (quando convergência válida em ambas as sessões).</li>
    <li><code>tension_mass</code> / <code>tension_count</code>: massa e contagem de valores em “fricção” (definição legada top/bottom 12 na escala 1–48).</li>
    <li><code>consistency_a</code> / <code>consistency_b</code>: medidas de consistência interna por sessão no par.</li>
  </ul>
"""

    # --- Outliers S2 (IQR) ---
    q1, q3 = np.percentile(sw, [25, 75])
    iqr = q3 - q1
    low_fence = q1 - 1.5 * iqr
    high_fence = q3 + 1.5 * iqr
    n_out_low = int(np.sum(sw < low_fence))
    n_out_high = int(np.sum(sw > high_fence))

    # --- tension_count distribuição ---
    tc_vc = df["tension_count"].value_counts().sort_index()
    tension_rows = [[str(int(k)), _fmt(int(v))] for k, v in tc_vc.items()]

    # --- n_comp ---
    ncomp_rows = [
        ["n_comp_a", _fmt(int(df["n_comp_a"].min())), _fmt(int(df["n_comp_a"].max())), _fmt(df["n_comp_a"].mean(), 2), _fmt(df["n_comp_a"].median(), 2)],
        ["n_comp_b", _fmt(int(df["n_comp_b"].min())), _fmt(int(df["n_comp_b"].max())), _fmt(df["n_comp_b"].mean(), 2), _fmt(df["n_comp_b"].median(), 2)],
    ]

    # --- v8 vs v9 S2 summary ---
    v8_block = ""
    if v8:
        v8_block = f"""
    <h2>4. Comparação com calibração anterior (v8)</h2>
    <p>A calibração <strong>v8</strong> usou <code>n_pairs_used = {v8.get("n_pairs_used", "?")}</code>,
    <code>n_users = {v8.get("n_users", "?")}</code>, e a fórmula de ponderação com posições brutas 1–48 normalizadas por 47
    (variante de calibração Python, alinhada ao legado). A calibração <strong>v9</strong> reporta
    <code>s2_weighted</code> na <strong>variante B</strong> (re-ranking dentro de V*, normalização por <em>n</em>−1),
    alinhada ao TypeScript de produção.</p>
    <table>
      <thead><tr><th>Métrica</th><th>v8 (221k, legado)</th><th>v9 (863k, Var B)</th><th>Δ</th></tr></thead>
      <tbody>
        <tr><td>Média S2</td><td>{v8.get("mean", 0):.4f}</td><td>{v9.get("mean", 0):.4f}</td><td>{v9.get("mean", 0) - v8.get("mean", 0):+.4f}</td></tr>
        <tr><td>DP S2</td><td>{v8.get("sd", 0):.4f}</td><td>{v9.get("sd", 0):.4f}</td><td>{v9.get("sd", 0) - v8.get("sd", 0):+.4f}</td></tr>
        <tr><td>p25</td><td>{v8.get("percentiles", {}).get("p25", 0):.4f}</td><td>{v9.get("percentiles", {}).get("p25", 0):.4f}</td><td>—</td></tr>
        <tr><td>p50</td><td>{v8.get("percentiles", {}).get("p50", 0):.4f}</td><td>{v9.get("percentiles", {}).get("p50", 0):.4f}</td><td>—</td></tr>
        <tr><td>p75</td><td>{v8.get("percentiles", {}).get("p75", 0):.4f}</td><td>{v9.get("percentiles", {}).get("p75", 0):.4f}</td><td>—</td></tr>
      </tbody>
    </table>
    <p class="note">As diferenças de localização e escala entre v8 e v9 refletem <em>dois fatores</em>:
    (1) mudança de fórmula (Var A vs Var B) e (2) amostra distinta (subconjunto de pares e N maior).
    A coluna <code>s2_weighted_varA</code> no JSONL permite comparar Var A e Var B <em>no mesmo conjunto de pares</em>.</p>
    """

    # --- Figures ---
    fig_sw = FIG_DIR / "full_report_hist_s2_weighted.png"
    plt.figure(figsize=(10, 5))
    plt.hist(sw, bins=80, color="#38bdf8", edgecolor="#0f172a", alpha=0.85)
    plt.axvline(np.mean(sw), color="#fbbf24", linestyle="--", label=f"Mean = {np.mean(sw):.2f}")
    plt.axvline(np.median(sw), color="#a78bfa", linestyle=":", label=f"Median = {np.median(sw):.2f}")
    plt.xlabel("s2_weighted (Variant B, 0–100)")
    plt.ylabel("Frequency")
    plt.title(f"Distribution of weighted S2 (N = {n:,})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_sw, dpi=150)
    plt.close()

    fig_user_mean = FIG_DIR / "full_report_user_mean_s2_hist.png"
    plt.figure(figsize=(9, 5))
    plt.hist(user_means, bins=40, color="#34d399", edgecolor="#0f172a", alpha=0.88)
    plt.axvline(mean_of_user_means, color="#fbbf24", linestyle="--", label=f"Mean of user means = {mean_of_user_means:.3f}")
    plt.axvline(med_user_mean, color="#a78bfa", linestyle=":", label=f"Median = {med_user_mean:.3f}")
    plt.xlabel("Mean s2_weighted over dyads incident to user")
    plt.ylabel("Number of users")
    plt.title(f"Per-user profile (N = {n_users_idx:,})")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_user_mean, dpi=150)
    plt.close()

    fig_ba = FIG_DIR / "full_report_bland_altman_varAB.png"
    mean_ab = (vb + va) / 2
    plt.figure(figsize=(8, 6))
    plt.scatter(mean_ab, diff_ab, s=1, alpha=0.15, c="#38bdf8", rasterized=True)
    plt.axhline(ba_m, color="#fbbf24", label=f"Mean Δ = {ba_m:.4f}")
    plt.axhline(ba_lo, color="#94a3b8", linestyle="--", label=f"LoA 95% [{ba_lo:.3f}, {ba_hi:.3f}]")
    plt.axhline(ba_hi, color="#94a3b8", linestyle="--")
    plt.xlabel("Mean (Var B + Var A) / 2")
    plt.ylabel("Difference (Var B − Var A)")
    plt.title("Bland–Altman: Variant B (production) vs. Variant A (legacy calibration)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(fig_ba, dpi=150)
    plt.close()

    fig_corr = FIG_DIR / "full_report_corr_heatmap.png"
    fig, ax = plt.subplots(figsize=(11, 9))
    im = ax.imshow(corr_df.values, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(corr_df.columns)))
    ax.set_yticks(range(len(corr_df.index)))
    ax.set_xticklabels(corr_df.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr_df.index, fontsize=8)
    for i in range(len(corr_df.index)):
        for j in range(len(corr_df.columns)):
            v = corr_df.values[i, j]
            if not np.isnan(v):
                lbl = f"{v:.4f}" if abs(v) > 0.97 else f"{v:.3f}"
                ax.text(
                    j, i, lbl, ha="center", va="center", fontsize=5,
                    color="white" if abs(v) > 0.55 else "black",
                )
    plt.colorbar(im, ax=ax, fraction=0.046, label="Pearson r")
    plt.title("Correlation matrix (selected metrics)")
    plt.tight_layout()
    plt.savefig(fig_corr, dpi=150)
    plt.close()

    fig_kappa = FIG_DIR / "full_report_kappa_sensitivity.png"
    means_k = [df[c].mean() for c in kappa_cols]
    plt.figure(figsize=(8, 5))
    plt.plot(kappa_labels, means_k, "o-", color="#38bdf8", linewidth=2, markersize=8)
    plt.xlabel("κ (k′ on the continuous depth axis, Variant B)")
    plt.ylabel("Mean score (0–100)")
    plt.title("Sensitivity to κ: mean weighted S2 by κ")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(fig_kappa, dpi=150)
    plt.close()

    fig_cov = FIG_DIR / "full_report_coverage_nstar.png"
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(df["coverage_pair"], bins=50, color="#34d399", edgecolor="#0f172a", alpha=0.85)
    axes[0].set_xlabel("coverage_pair")
    axes[0].set_ylabel("Frequency")
    axes[0].set_title("Pair coverage (|V*|/48)")
    axes[1].hist(df["n_v_star"], bins=48, range=(38.5, 48.5), color="#a78bfa", edgecolor="#0f172a", alpha=0.85)
    axes[1].set_xlabel("n_v_star")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title("Size of intersection V*")
    plt.tight_layout()
    plt.savefig(fig_cov, dpi=150)
    plt.close()

    fig_nv = FIG_DIR / "full_report_n_v_star_vs_absdiff.png"
    plt.figure(figsize=(8, 5))
    plt.hexbin(df["n_v_star"], ad, gridsize=(12, 40), cmap="Blues", mincnt=1, linewidths=0)
    plt.colorbar(label="Count")
    plt.xlabel("n_v_star (|V*|)")
    plt.ylabel("|Var B − Var A|")
    plt.title("Variant discrepancy vs. |V*| (hexbin)")
    plt.tight_layout()
    plt.savefig(fig_nv, dpi=150)
    plt.close()

    # Relative paths for HTML
    rel = lambda p: p.relative_to(CAL_DIR).as_posix()

    # Correlation table HTML
    corr_html = "<table class='matrix'><thead><tr><th></th>"
    for c in corr_df.columns:
        corr_html += f"<th class='rot'>{c}</th>"
    corr_html += "</tr></thead><tbody>"
    for i, row_name in enumerate(corr_df.index):
        corr_html += f"<tr><th>{row_name}</th>"
        for j in range(len(corr_df.columns)):
            v = corr_df.values[i, j]
            corr_html += f"<td class=\"num\">{_fmt_corr_cell(v)}</td>"
        corr_html += "</tr>"
    corr_html += "</tbody></table>"

    boot_skip_note = (
        '<p class="note">Bootstrap por cluster <strong>não executado</strong> '
        "(<code>--skip-bootstrap</code> ou <code>--bootstrap 0</code>).</p>"
        if n_boot <= 0
        else ""
    )
    boot_user_para = ""
    if boot_user_mean_info is not None:
        boot_user_para = (
            f"<p><strong>Bootstrap da média das médias por utilizador</strong> "
            f"({n_boot} réplicas, seed {seed}): média = {_fmt(boot_user_mean_info['mean'], 4)}; "
            f"IC 95% [{_fmt(boot_user_mean_info['p2_5'], 4)}, {_fmt(boot_user_mean_info['p97_5'], 4)}].</p>"
        )

    boot_nv_note = ""
    if boot_nv is not None and boot_nv[1]["frac_valid"] < 0.95:
        boot_nv_note = (
            "<p class=\"note\">Contraste <code>n_v_star</code> × |B−A|: só parte das réplicas de subgrafo tem correlação válida "
            f"(frac. válidas = {_fmt(boot_nv[1]['frac_valid'], 3)}). Percentis calculados só sobre réplicas finitas.</p>"
        )

    boot_med_pairs_p = ""
    if boot_ab is not None:
        boot_med_pairs_p = (
            "<p class=\"note\">Var B×Var A: mediana do número de pares no subgrafo induzido (por réplica de bootstrap) ≈ "
            f"<strong>{_fmt(boot_ab[1]['median_n_pairs_mask'], 0)}</strong>.</p>"
        )

    user_img_rel = rel(fig_user_mean)
    user_bootstrap_section_html = f"""
  <h2>3. Nível utilizador e bootstrap por cluster</h2>
  <p>Ficheiro <code>{OUT_USER_CSV.name}</code>: uma linha por <code>user_idx</code> com estatísticas de <code>s2_weighted</code> nos pares incidentes.</p>
  <p class="note"><strong>Média ao nível do par</strong> ({_fmt(float(np.mean(sw)), 4)}) difere da <strong>média das médias por utilizador</strong> ({_fmt(mean_of_user_means, 4)}): na primeira cada par entra uma vez; na segunda cada pessoa tem igual peso no agregado dos seus scores médios em pares (cada utilizador pesa igual, independentemente de quantos pares incidentes tenha).</p>
  <table>
    <thead><tr><th>Estatística</th><th class="num">Valor</th></tr></thead>
    <tbody>
      <tr><td>N utilizadores (índice no JSONL)</td><td class="num">{n_users_idx:,}</td></tr>
      <tr><td>Média das médias por utilizador</td><td class="num">{_fmt(mean_of_user_means, 4)}</td></tr>
      <tr><td>DP entre utilizadores (entre médias)</td><td class="num">{_fmt(std_between_users, 4)}</td></tr>
      <tr><td>Mediana das médias por utilizador</td><td class="num">{_fmt(med_user_mean, 4)}</td></tr>
      <tr><td>Mín / máx (média por utilizador)</td><td class="num">{_fmt(min_um, 4)} / {_fmt(max_um, 4)}</td></tr>
      <tr><td>Média de pares incidentes por utilizador</td><td class="num">{_fmt(mean_pairs_per_user, 2)}</td></tr>
      <tr><td>Mediana de pares incidentes</td><td class="num">{_fmt(median_pairs_per_user, 1)}</td></tr>
    </tbody>
  </table>
  {boot_user_para}
  <figure>
    <img src="{user_img_rel}" alt="Histograma médias por utilizador">
    <figcaption>Distribuição da média de <code>s2_weighted</code> nos pares incidentes a cada utilizador.</figcaption>
  </figure>
  <h3>Bootstrap por cluster (subgrafo induzido)</h3>
  <p>Por réplica: amostram-se <strong>{n_users_idx}</strong> utilizadores <em>com reposição</em>; incluem-se apenas pares cujo <code>idx_a</code> e <code>idx_b</code> pertencem ao conjunto <em>único</em> de IDs sorteados; calcula-se de novo o <em>r</em> de Pearson. IC = percentis 2,5 e 97,5% das réplicas válidas.</p>
  {boot_skip_note}
  <table>
    <thead><tr><th>Contraste</th><th class="num">r (total)</th><th class="num">mediana boot</th><th class="num">p2,5</th><th class="num">p97,5</th><th class="num">frac válidas</th></tr></thead>
    <tbody>
      {_boot_table_row("Var B × Var A", boot_ab)}
      {_boot_table_row("S2 weighted × S2 BT", boot_bt)}
      {_boot_table_row("n_v_star × |B−A|", boot_nv)}
    </tbody>
  </table>
  {boot_med_pairs_p}
  {boot_nv_note}
"""

    pair_comps, comp_rows = _connected_components_from_edges(df, user_df["user_idx"].to_numpy())
    n_comp_jsonl = len(pair_comps)
    giant_set = set(pair_comps[0]) if pair_comps else set()
    df_giant = df[df["idx_a"].isin(giant_set) & df["idx_b"].isin(giant_set)]
    n_giant = len(df_giant)
    if n_giant > 2:
        sw_g = df_giant["s2_weighted"].values
        va_g = df_giant["s2_weighted_varA"].values
        r_giant, _rg = stats.pearsonr(sw_g, va_g)
        mad_giant = float(np.mean(np.abs(sw_g - va_g)))
    else:
        r_giant = float("nan")
        mad_giant = float("nan")

    comp_table_rows = ""
    tot_edges = len(df)
    for i, (m, e_cnt, _max_e, is_cl) in enumerate(comp_rows):
        pct = 100.0 * e_cnt / tot_edges if tot_edges else 0.0
        yna = "sim" if is_cl else "não"
        comp_table_rows += (
            f"<tr><td>{i + 1}</td><td class=\"num\">{m:,}</td><td class=\"num\">{e_cnt:,}</td>"
            f"<td class=\"num\">{_fmt(pct, 2)}%</td><td>{yna}</td></tr>"
        )

    diag_block = ""
    if PAIR_GRAPH_DIAGNOSIS_PATH.exists():
        with open(PAIR_GRAPH_DIAGNOSIS_PATH, "r", encoding="utf-8") as f:
            diag = json.load(f)
        diag_block += (
            "<table><thead><tr><th>coverage ≥</th><th class=\"num\">Pares incl.</th>"
            "<th class=\"num\">Componentes</th><th>Maiores |V| (até 5)</th></tr></thead><tbody>"
        )
        for t in diag.get("thresholds", []):
            comps_d = t.get("components", [])
            topv = ", ".join(str(c.get("n_users", "?")) for c in comps_d[:5])
            diag_block += (
                f"<tr><td>{t['min_coverage']}</td><td class=\"num\">{t['n_pairs_included']:,}</td>"
                f"<td class=\"num\">{t['n_components']}</td><td>{topv}</td></tr>"
            )
        diag_block += "</tbody></table>"
        exc = None
        for x in diag.get("thresholds", []):
            if abs(float(x.get("min_coverage", -99)) - 0.8) < 1e-9:
                exc = x
                break
        if exc and exc.get("exclusion_reason_counts"):
            diag_block += "<p>Razões de exclusão (pares não incluídos) com <code>coverage ≥ 0,8</code>:</p><ul class=\"tight\">"
            labels = {
                "n_v_star_lt_2": "|V*| &lt; 2",
                "coverage_below_threshold": "coverage_pair abaixo do corte",
            }
            for k, v in sorted(exc["exclusion_reason_counts"].items(), key=lambda kv: -kv[1]):
                diag_block += f"<li>{labels.get(k, k)} — <strong>{_fmt(v, 0)}</strong></li>"
            diag_block += "</ul>"
    else:
        diag_block = (
            '<p class="note">Varredura multi-limiar: executar <code>python scripts/diagnose_s2_pair_graph.py</code> '
            f"(requer <code>_session_cache.pkl.gz</code>). Saída: <code>{PAIR_GRAPH_DIAGNOSIS_PATH.name}</code>.</p>"
        )

    giant_pct = 100.0 * n_giant / len(df) if len(df) else 0.0
    graph_structure_html = f"""
  <h3>Estrutura do grafo de pares (JSONL calibrado)</h3>
  <p>Cada linha do JSONL é uma aresta entre dois <code>user_idx</code> que passou nos filtros da calibração (p.ex. <code>coverage_pair</code> ≥ 0,8).</p>
  <p class="note">Vários <strong>componentes ligados</strong> significam que não existe par elegível <em>entre</em> grupos sob os mesmos gates (p.ex. sem |V*| ≥ 2 ou coverage insuficiente cruzado). Isto reflecte critérios upstream, não o gerador HTML.</p>
  <table>
    <thead><tr><th>#</th><th class="num">|V|</th><th class="num">|E|</th><th class="num">% arestas</th><th>Clique?</th></tr></thead>
    <tbody>
      {comp_table_rows}
    </tbody>
  </table>
  <p><strong>Componentes:</strong> {n_comp_jsonl} · <strong>Maior componente:</strong> {len(giant_set):,} utilizadores, {n_giant:,} pares ({_fmt(giant_pct, 2)}% das arestas do JSONL).</p>

  <h3>Sensibilidade: maior componente vs amostra completa</h3>
  <table>
    <thead><tr><th>Amostra</th><th class="num">N pares</th><th class="num">Média S2 (Var B)</th><th class="num">r(Var B, Var A)</th><th class="num">EAM |B−A|</th></tr></thead>
    <tbody>
      <tr><td>Todos os pares do JSONL</td><td class="num">{n:,}</td><td class="num">{_fmt(float(np.mean(sw)), 4)}</td><td class="num">{_fmt(r_ab, 6)}</td><td class="num">{_fmt(mad, 4)}</td></tr>
      <tr><td>Só pares no maior componente</td><td class="num">{n_giant:,}</td><td class="num">{_fmt(float(np.mean(df_giant["s2_weighted"])) if n_giant else float("nan"), 4)}</td><td class="num">{_fmt(r_giant, 6) if n_giant > 2 else "—"}</td><td class="num">{_fmt(mad_giant, 4) if n_giant else "—"}</td></tr>
    </tbody>
  </table>

  <h3>Varredura por limiar <code>coverage_pair</code> (cache de sessões)</h3>
  <p>Mesma regra que <code>evaluate_pair_eligibility</code> em <code>calibrate_s2_full_metrics.py</code>, variando o corte.
  Compara-se <strong>História A</strong> (componentes já com coverage ≥ 0) vs <strong>História B</strong> (fragmentação só com corte alto).</p>
  {diag_block}
"""

    gen_at = v9.get("generated_at", datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))

    if jk_ab is not None:
        _, se_ab, lo_ab, hi_ab, _ = jk_ab
        r_ab_exec_line = (
            f"r = {_fmt(r_ab, 6)}; IC 95% jackknife (leave-one-user-out): "
            f"[{_fmt(lo_ab, 6)}, {_fmt(hi_ab, 6)}]; SE = {_fmt(se_ab, 6)}"
        )
        jk_ab_sec5 = f"IC 95% jackknife: [{_fmt(lo_ab, 6)}, {_fmt(hi_ab, 6)}]; SE = {_fmt(se_ab, 6)}"
    else:
        r_ab_exec_line = (
            f"r = {_fmt(r_ab, 6)} — IC jackknife na secção 2 "
            "(regenerar sem <code>--skip-jackknife</code> se estiver omitido)."
        )
        jk_ab_sec5 = "— (jackknife não executado)"

    if jk_bt is not None and r_bt is not None:
        _, se_btk, lo_btk, hi_btk, _ = jk_bt
        r_bt_exec_line = (
            f"r = {_fmt(r_bt, 4)}; IC 95% jackknife: [{_fmt(lo_btk, 4)}, {_fmt(hi_btk, 4)}]; "
            f"SE = {_fmt(se_btk, 4)}"
        )
    elif r_bt is not None:
        r_bt_exec_line = f"r = {_fmt(r_bt, 4)} — IC jackknife na secção 2"
    else:
        r_bt_exec_line = "—"

    if jk_nv is not None:
        _, se_nv, lo_nv, hi_nv, _ = jk_nv
        r_nv_jk_note = (
            f" Jackknife (utilizador): IC 95% [{_fmt(lo_nv, 4)}, {_fmt(hi_nv, 4)}], SE = {_fmt(se_nv, 4)}."
        )
    else:
        r_nv_jk_note = ""

    html = f"""<!DOCTYPE html>
<html lang="pt-BR">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Relatório unificado — Calibração S2 Full Metrics (v9)</title>
  <style>
    :root {{
      --bg: #0f172a; --fg: #f1f5f9; --accent: #38bdf8; --muted: #94a3b8;
      --card: #1e293b; --border: #334155; --ok: #34d399; --warn: #fbbf24;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      font-family: "Segoe UI", system-ui, sans-serif; background: var(--bg); color: var(--fg);
      line-height: 1.65; margin: 0; padding: 2rem 1.5rem 4rem; max-width: 1100px; margin-left: auto; margin-right: auto;
    }}
    h1 {{ color: var(--accent); font-size: 1.85rem; font-weight: 600; border-bottom: 1px solid var(--border); padding-bottom: 0.6rem; }}
    h2 {{ color: var(--accent); font-size: 1.35rem; margin-top: 2.5rem; font-weight: 600; }}
    h3 {{ font-size: 1.05rem; margin-top: 1.75rem; color: #e2e8f0; }}
    p, li {{ color: #cbd5e1; }}
    .meta {{ color: var(--muted); font-size: 0.92rem; margin: 0.5rem 0 1.5rem; }}
    .note {{ background: var(--card); border-left: 4px solid var(--warn); padding: 0.85rem 1rem; border-radius: 0 8px 8px 0; margin: 1rem 0; font-size: 0.95rem; }}
    .conclusion {{ background: var(--card); padding: 1.25rem; border-radius: 10px; border: 1px solid var(--border); margin-top: 1rem; }}
    table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; font-size: 0.88rem; }}
    th, td {{ padding: 0.45rem 0.65rem; border: 1px solid var(--border); text-align: left; }}
    th {{ background: var(--card); color: var(--accent); font-weight: 600; }}
    tr:nth-child(even) {{ background: rgba(30,41,59,0.35); }}
    td.num, th.num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    table.matrix th.rot {{ writing-mode: vertical-rl; transform: rotate(180deg); max-width: 2rem; font-size: 0.65rem; }}
    table.matrix td.num {{ font-size: 0.72rem; padding: 0.2rem; }}
    code {{ background: #0f172a; padding: 0.15rem 0.4rem; border-radius: 4px; font-size: 0.88em; }}
    figure {{ margin: 1.5rem 0; }}
    figure img {{ max-width: 100%; height: auto; border-radius: 10px; border: 1px solid var(--border); }}
    figcaption {{ color: var(--muted); font-size: 0.85rem; margin-top: 0.5rem; }}
    ul.tight li {{ margin: 0.35rem 0; }}
    .grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1rem; }}
    @media (max-width: 800px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
  </style>
</head>
<body>
  <h1>Relatório unificado — calibração S2 (full metrics, utilizador, jackknife, bootstrap)</h1>
  <p class="meta">
    Gerado em {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")} ·
    Fonte JSON: <code>{JSONL_PATH.name}</code> ·
    Metadados v9: <code>{V9_PATH.name}</code> ·
    Calibração registrada em <code>{gen_at}</code> ·
    Bootstrap: <strong>{n_boot}</strong> réplicas (seed <strong>{seed}</strong>) ·
    CSV utilizadores: <code>{OUT_USER_CSV.name}</code>
  </p>

  <h2>1. Resumo executivo</h2>
  <ul class="tight">
    <li><strong>Pares com coverage ≥ 0,8:</strong> {n:,} (todos os registros no JSONL já passaram pelo filtro do script de calibração).</li>
    <li><strong>Usuários únicos na calibração:</strong> {v9.get("n_users", "?")} (uma sessão elegível por usuário, ≥ {v9.get("min_comps", 64)} comparações, emails de teste excluídos).</li>
    <li><strong>Pares possíveis na população elegível:</strong> C({v9.get("n_users", 0)},2) = {v9.get("n_users", 0) * (v9.get("n_users", 0)-1) // 2:,};
      pares <em>abaixo</em> do corte de coverage: {(v9.get("n_users", 0) * (v9.get("n_users", 0)-1) // 2) - n:,}.</li>
    <li><strong>S2 ponderado (variante B, canônico para produção):</strong> média {_fmt(float(np.mean(sw)), 4)}, DP {_fmt(float(np.std(sw, ddof=1)), 4)},
      mediana {_fmt(float(np.median(sw)), 4)}, mínimo {_fmt(float(np.min(sw)), 4)}, máximo {_fmt(float(np.max(sw)), 4)}.</li>
    <li><strong>Ao nível do utilizador:</strong> média das médias de <code>s2_weighted</code> por pessoa = {_fmt(mean_of_user_means, 4)} (ver secção 3 e <code>{OUT_USER_CSV.name}</code>).</li>
    <li><strong>Correlação Var B × Var A (mesmo par):</strong> {r_ab_exec_line}.</li>
    <li><strong>Bland–Altman (B − A):</strong> média da diferença {_fmt(ba_m, 4)}; DP {_fmt(ba_s, 4)}; limites 95% [{_fmt(ba_lo, 4)}, {_fmt(ba_hi, 4)}].</li>
    <li><strong>Bradley–Terry (S2 BT):</strong> {n_bt:,} pares com θ válido em ambas as sessões;
      Pearson(S2 weighted, S2 BT): {r_bt_exec_line}.</li>
  </ul>

  <h2>2. Metodologia e definições</h2>
  <p><strong>Variante B (<code>s2_weighted</code>):</strong> para cada par, considera-se o conjunto V* = valores comparados por <em>ambos</em> os utilizadores.
  Dentro de V*, reordenam-se os valores por posição em cada ranking (1…<em>n</em>, <em>n</em> = |V*|). A distância normalizada é |r<sub>A</sub>−r<sub>B</sub>|/(<em>n</em>−1);
  o peso usa a profundidade média no ranking <em>reindexado</em>: exp(−3,76·<em>r</em>), com <em>r</em> = (rank̄−1)/(<em>n</em>−1). O score é 100×(1−S) com S a média ponderada das distâncias.</p>
  <p><strong>Variante A (<code>s2_weighted_varA</code>):</strong> mesma lógica de peso com <em>k</em>′ = 3,76, mas distâncias e profundidade usam posições <em>brutas</em> na lista completa 1–48 e divisão por 47 (calibração legado em Python, documentada em relatórios anteriores).</p>
  <p><strong>Outras métricas:</strong> <code>s2_naive</code> e <code>s2_minrank</code> seguem a convenção de re-ranking dentro de V* (como em <code>s2_test_pairs.py</code>).
  Spearman e Kendall usam ranks em V*. Jaccard top-<em>k</em> usa posições brutas 1–48. <code>tension_mass</code> soma as contribuições wd (Variant A) nos valores classificados como fricção (top 12 vs bottom 12 fixo em escala 1–48), alinhado ao script Python legado.</p>
  <p class="note"><strong>Independência:</strong> os pares partilham utilizadores; inferência i.i.d. ao nível do par é inadequada. A subsecção seguinte reporta jackknife leave-one-user-out para contrastes-chave; modelos hierárquicos permanecem opcionais para o artigo.</p>

  {jk_table_html}
  {limitations_glossary_html}

  {user_bootstrap_section_html}
  {graph_structure_html}

  {v8_block}

  <h2>5. Distribuição e normalidade (S2 weighted, Var B)</h2>
  <table>
    <thead><tr><th>Estatística</th><th>Valor</th><th>Nota</th></tr></thead>
    <tbody>
      <tr><td>Assimetria (Fisher)</td><td>{_fmt(skew_sw, 6)}</td><td>Próximo de 0 → aproximadamente simétrica.</td></tr>
      <tr><td>Curtose em excesso</td><td>{_fmt(kurt_sw, 6)}</td><td>Próximo de 0 vs normal; valores negativos → caudas mais leves.</td></tr>
      <tr><td>Teste de Shapiro–Wilk</td><td>W = {_fmt(float(shapiro_w), 6)}, p = {shapiro_p:.2e}</td><td>Subamostra aleatória <em>n</em> = {sub_n} (limite computacional do teste).</td></tr>
      <tr><td>Kolmogorov–Smirnov vs N(μ̂, σ̂)</td><td>estatística = {_fmt(float(ks_stat), 6)}, p = {ks_p:.2e}</td><td>Com <em>N</em> muito grande, rejeição de normalidade é esperada mesmo para pequenos desvios.</td></tr>
    </tbody>
  </table>
  <figure>
    <img src="{rel(fig_sw)}" alt="Histograma S2 weighted">
    <figcaption>Figura 1. Histograma de <code>s2_weighted</code> (variante B), com média e mediana.</figcaption>
  </figure>

  <h2>6. Variante A vs variante B (acordo)</h2>
  <table>
    <thead><tr><th>Métrica</th><th>Valor</th></tr></thead>
    <tbody>
      <tr><td>Correlação de Pearson (Var B, Var A)</td><td>{_fmt(r_ab, 6)}</td></tr>
      <tr><td>IC 95% jackknife (utilizador), Var B × Var A</td><td>{jk_ab_sec5}</td></tr>
      <tr><td>Erro absoluto médio |B − A|</td><td>{_fmt(mad, 4)}</td></tr>
      <tr><td>Erro absoluto máximo</td><td>{_fmt(maxd, 4)}</td></tr>
      <tr><td>% pares com |B − A| ≤ 0,5</td><td>{_fmt(pct_within_0_5, 2)}%</td></tr>
      <tr><td>% pares com |B − A| ≤ 1,0</td><td>{_fmt(pct_within_1, 2)}%</td></tr>
      <tr><td>Bland–Altman: média(B−A)</td><td>{_fmt(ba_m, 4)}</td></tr>
      <tr><td>Bland–Altman: DP(B−A)</td><td>{_fmt(ba_s, 4)}</td></tr>
      <tr><td>Limites de acordo 95%</td><td>[{_fmt(ba_lo, 4)}, {_fmt(ba_hi, 4)}]</td></tr>
    </tbody>
  </table>
  <figure>
    <img src="{rel(fig_ba)}" alt="Bland-Altman">
    <figcaption>Figura 2. Gráfico de Bland–Altman: diferença (Var B − Var A) versus média. A nuvem mostra heterocedasticidade ligeira para médias baixas (pares com desalinhamento mais extremo).</figcaption>
  </figure>

  <h2>7. Sensibilidade ao parâmetro κ</h2>
  <p>O mesmo kernel exponencial é avaliado com <em>k</em>′ ∈ {{{", ".join(kappa_labels)}}}. A coluna <code>s2_k376</code> coincide numericamente com <code>s2_weighted</code> (κ = 3,76).</p>
  {_html_table(["κ", "Média", "DP", "r vs s2_weighted"], kappa_rows, numeric_cols={"Média", "DP", "r vs s2_weighted"})}
  <figure>
    <img src="{rel(fig_kappa)}" alt="Sensibilidade kappa">
    <figcaption>Figura 3. Média do score em função de κ (curva monótona: κ maior → mais peso no topo → scores médios mais altos quando há concordância no topo).</figcaption>
  </figure>

  <h2>8. Convergência entre métricas (Pearson)</h2>
  <p>Matriz calculada sobre os {n:,} pares (lista mínima de períodos = 1000 para pares com NA em BT).</p>
  <p class="note">Valores são <strong>descritivos</strong> ao nível do par. ICs jackknife (secção 2) e bootstrap por cluster (secção 3) foram calculados só para contrastes-chave — não extrapolar <em>N</em> i.i.d. = número de pares.</p>
  <figure>
    <img src="{rel(fig_corr)}" alt="Heatmap correlações">
    <figcaption>Figura 4. Heatmap das correlações entre métricas selecionadas.</figcaption>
  </figure>
  <h3>Tabela numérica (mesmos valores que o mapa de calor)</h3>
  <p class="note">Correlações com <strong>5 casas decimais</strong> (com 4 dp, <code>s2_weighted</code> × <code>s2_weighted_varA</code> ≈ 0,99995 aparecia como 1,0000).</p>
  {corr_html}

  <h2>9. Estrutura dos pares: cobertura e |V*|</h2>
  <figure>
    <img src="{rel(fig_cov)}" alt="Coverage e n_v_star">
    <figcaption>Figura 5. Distribuição de <code>coverage_pair</code> e de <code>n_v_star</code>. O filtro ≥ 0,8 remove cauda inferior; a maioria dos pares está próxima de cobertura completa.</figcaption>
  </figure>

  <h2>10. Bradley–Terry, tensão e consistência</h2>
  <table>
    <thead><tr><th>Variável</th><th>Resumo</th></tr></thead>
    <tbody>
      <tr><td><code>s2_bt</code></td><td>N válido = {n_bt:,}; média = {_fmt(df["s2_bt"].mean(), 4) if n_bt else "—"}; DP = {_fmt(df["s2_bt"].std(ddof=1), 4) if n_bt > 1 else "—"}</td></tr>
      <tr><td><code>s2_bt_weighted</code></td><td>N válido = {int(df["s2_bt_weighted"].notna().sum()):,}</td></tr>
      <tr><td><code>delta_paradox</code> (S2 weighted − S2 minrank)</td><td>média = {_fmt(df["delta_paradox"].mean(), 4)}; DP = {_fmt(df["delta_paradox"].std(ddof=1), 4)}; mediana = {_fmt(df["delta_paradox"].median(), 4)}</td></tr>
      <tr><td><code>tension_count</code></td><td>média = {_fmt(df["tension_count"].mean(), 4)}; máximo = {int(df["tension_count"].max())}</td></tr>
      <tr><td><code>tension_mass</code></td><td>média = {_fmt(df["tension_mass"].mean(), 6)}; p95 = {_fmt(df["tension_mass"].quantile(0.95), 6)}</td></tr>
      <tr><td><code>consistency_a</code> / <code>consistency_b</code></td><td>médias {_fmt(df["consistency_a"].mean(), 4)} / {_fmt(df["consistency_b"].mean(), 4)}</td></tr>
    </tbody>
  </table>

  <h2>11. Estatísticas descritivas — todas as colunas numéricas</h2>
  {_html_table(
    ["Coluna", "N", "Mín", "Máx", "Média", "DP", "Mediana", "Q1", "Q3"],
    desc_rows,
    numeric_cols={"N", "Mín", "Máx", "Média", "DP", "Mediana", "Q1", "Q3"},
  )}

  <h2>12. Análise aprofundada: caudas, outliers e qualidade dos dados</h2>
  <h3>12.1 Por que o erro máximo |B − A| é ~2,8 pontos com EAM ~0,001?</h3>
  <p>A discrepância entre variantes explode quando <code>n_v_star</code> é pequeno: com <em>n</em>−1 &lt; 47, o denominador da Var B difere materialmente do 47 da Var A.
  Correlação de Pearson entre <code>n_v_star</code> e <code>|B−A|</code>: <strong>{_fmt(r_nv_ad, 6)}</strong>
  (correlação negativa forte: <em>menor</em> |V*| tende a coincidir com <em>maior</em> discrepância entre variantes).{r_nv_jk_note}</p>
  <p class="note">Em muitos pares, <code>s2_weighted</code> e <code>s2_weighted_varA</code> coincidem na precisão guardada no JSONL (4 casas decimais), logo |Δ| = 0.
  Neste conjunto: <strong>{n_ad_zero:,}</strong> pares com |Δ| exatamente 0; <strong>{n - n_ad_zero:,}</strong> com |Δ| &gt; 0.
  Por isso mediana e alguns percentis inferiores da tabela abaixo podem ser 0 — não é erro de cálculo.</p>
  <table>
    <thead><tr><th>Estatística de |Var B − Var A|</th><th>Valor</th></tr></thead>
    <tbody>
      <tr><td>Mediana</td><td class="num">{_fmt_small_pos(ad_p50)}</td></tr>
      <tr><td>p90</td><td class="num">{_fmt_small_pos(ad_p90)}</td></tr>
      <tr><td>p99</td><td class="num">{_fmt_small_pos(ad_p99)}</td></tr>
      <tr><td>p99,9</td><td class="num">{_fmt_small_pos(ad_p999)}</td></tr>
      <tr><td>Pares com |Δ| &gt; 1,0</td><td class="num">{n_gt1:,}</td></tr>
      <tr><td>Pares com |Δ| &gt; 2,0</td><td class="num">{n_gt2:,}</td></tr>
    </tbody>
  </table>
  <figure>
    <img src="{rel(fig_nv)}" alt="n_v_star vs abs diff">
    <figcaption>Figura 6. Hexbin: |Var B − Var A| versus <code>n_v_star</code>. A massa está em |Δ| ≈ 0; valores grandes concentram-se à esquerda (V* menor).</figcaption>
  </figure>

  <h3>12.2 Outliers de <code>s2_weighted</code> (regra IQR clássica)</h3>
  <p>Q1 = {_fmt(q1, 4)}, Q3 = {_fmt(q3, 4)}, IQR = {_fmt(iqr, 4)}. Cercas: [{_fmt(low_fence, 4)}, {_fmt(high_fence, 4)}].</p>
  <ul class="tight">
    <li>Abaixo da cerca inferior: <strong>{n_out_low:,}</strong> pares.</li>
    <li>Acima da cerca superior: <strong>{n_out_high:,}</strong> pares.</li>
  </ul>
  <p class="note">Em <em>N</em> muito grande, alguns pontos ultrapassam as cercas por acaso mesmo sob distribuição suave; interpretar como <em>valores extremos exploratórios</em>, não necessariamente erros.</p>

  <h3>12.3 Frequência de <code>tension_count</code> (todas as fricções em V*, não truncado ao top 5 do relatório M3)</h3>
  {_html_table(["tension_count", "N pares"], tension_rows, numeric_cols={"N pares"})}

  <h3>12.4 Comparações por sessão (<code>n_comp_a</code>, <code>n_comp_b</code>)</h3>
  {_html_table(["Campo", "Mín", "Máx", "Média", "Mediana"], ncomp_rows, numeric_cols={"Mín", "Máx", "Média", "Mediana"})}

  <h2>13. Percentis oficiais (v9) — S2 weighted</h2>
  <p>Estes valores alimentam a lookup de percentil populacional no produto (ficheiro JSON v9).</p>
  <table>
    <thead><tr><th>Percentil</th><th>Score</th></tr></thead>
    <tbody>
"""
    for pk, pv in sorted(v9.get("percentiles", {}).items(), key=lambda x: _percentile_sort_key(x[0])):
        html += f"      <tr><td>{pk}</td><td class=\"num\">{pv:.4f}</td></tr>\n"

    html += f"""    </tbody>
  </table>

  <h2>14. Conclusões e leitura para o artigo</h2>
  <h3>14.1 Correlações bivariadas-chave (Pearson, mesmo N)</h3>
  <ul class="tight">
{corr_highlight_html}
  </ul>
  <div class="conclusion">
    <ul class="tight">
      <li>A amostra única de <strong>{n:,}</strong> pares cobre todas as métricas com o mesmo <em>N</em>, eliminando o problema de dois tamanhos amostrais distintos entre calibração S2 e métricas sombra.</li>
      <li>A variante B (produção) e a variante A (legado) estão fortemente correlacionadas; o Bland–Altman quantifica o viés sistemático e a largura dos limites de acordo para relatório de robustez.</li>
      <li>A sensibilidade a κ é estável no sentido de correlações muito altas com o score canônico; a média desloca-se de forma interpretável com o foco no topo.</li>
      <li>Spearman, Kendall, Jaccard e BT oferecem perfis de convergência distintos — a matriz de correlação sustenta a secção de validação convergente do manuscrito.</li>
      <li>Jackknife e bootstrap por cluster (secções 2–3) dão intervalos para correlações-chave sem assumir pares independentes; a média das médias por utilizador e o CSV apoiam narrativa com <em>N</em> ≈ pessoas.</li>
    </ul>
  </div>

  <p class="meta" style="margin-top:3rem;">Fim do relatório · Script: <code>scripts/generate_s2_full_calibration_report.py</code>
  · <code>--skip-jackknife</code> / <code>--skip-bootstrap</code> / <code>--bootstrap N</code> / <code>--seed</code></p>
</body>
</html>
"""

    OUT_HTML.write_text(html, encoding="utf-8")
    print(f"Relatório escrito: {OUT_HTML}", flush=True)


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Relatório HTML unificado: full metrics + utilizador + jackknife + bootstrap.")
    ap.add_argument(
        "--skip-jackknife",
        action="store_true",
        help="Não computar leave-one-user-out.",
    )
    ap.add_argument(
        "--skip-bootstrap",
        action="store_true",
        help="Não computar bootstrap por cluster nem bootstrap da média das médias.",
    )
    ap.add_argument(
        "--bootstrap",
        type=int,
        default=400,
        help="Réplicas bootstrap (0 = desligar).",
    )
    ap.add_argument("--seed", type=int, default=42, help="Semente RNG (bootstrap).")
    args = ap.parse_args()
    main(
        skip_jackknife=args.skip_jackknife,
        skip_bootstrap=args.skip_bootstrap,
        bootstrap_n=args.bootstrap,
        seed=args.seed,
    )
