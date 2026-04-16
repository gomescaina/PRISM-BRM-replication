#!/usr/bin/env python3
"""
Diagnóstico da estrutura do grafo de pares elegíveis (cache de sessões da calibração).

Responde:
  - Quantos componentes existem a vários limiares de coverage_pair?
  - Cada componente é clique? (|E| = C(|V|,2))
  - Contagem de razões de exclusão para pares não incluídos (amostra global)

Requer: docs/s2_calibration/_session_cache.pkl.gz (gerado por calibrate_s2_full_metrics.py)

Saída: docs/s2_calibration/s2_pair_graph_diagnosis.json

Uso:
  python scripts/diagnose_s2_pair_graph.py
  python scripts/diagnose_s2_pair_graph.py --thresholds 0,0.7,0.8,0.9
"""

from __future__ import annotations

import argparse
import gzip
import json
import pickle
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))

from calibrate_s2_full_metrics import (  # noqa: E402
    OUTPUT_DIR,
    SESSION_CACHE_PATH,
    evaluate_pair_eligibility,
)


def _load_cache():
    if not SESSION_CACHE_PATH.exists():
        raise SystemExit(
            f"Cache não encontrado: {SESSION_CACHE_PATH}\n"
            "Execute primeiro a fase 2 de calibrate_s2_full_metrics.py (ou --resume após Phase 2)."
        )
    with gzip.open(SESSION_CACHE_PATH, "rb") as f:
        blob = pickle.load(f)
    cache = blob["cache"]
    user_ids = list(blob["user_ids"])
    return cache, user_ids


def _scan_threshold(
    cache: dict, user_ids: list, min_cov: float
) -> tuple[list[tuple[int, int]], dict[str, int]]:
    """Uma passagem: arestas incluídas + contagem de razões para pares excluídos."""
    edges: list[tuple[int, int]] = []
    reasons: Counter[str] = Counter()
    for u1, u2 in combinations(user_ids, 2):
        ca, cb = cache[u1], cache[u2]
        ok, _cp, _n, reason = evaluate_pair_eligibility(ca, cb, min_cov)
        if ok:
            ia, ib = ca["idx"], cb["idx"]
            if ia > ib:
                ia, ib = ib, ia
            edges.append((ia, ib))
        else:
            reasons[reason] += 1
    return edges, dict(reasons)


def _components_and_cliques(
    n_users: int, edges: list[tuple[int, int]]
) -> tuple[list[list[int]], list[dict]]:
    adj: dict[int, set[int]] = defaultdict(set)
    for i, j in edges:
        adj[i].add(j)
        adj[j].add(i)

    seen: set[int] = set()
    comps: list[list[int]] = []
    for u in range(n_users):
        if u in seen:
            continue
        stack = [u]
        comp = []
        while stack:
            v = stack.pop()
            if v in seen:
                continue
            seen.add(v)
            comp.append(v)
            for w in adj.get(v, ()):
                if w not in seen:
                    stack.append(w)
        comps.append(sorted(comp))

    details = []
    for comp in sorted(comps, key=len, reverse=True):
        s = set(comp)
        m = len(comp)
        e_count = 0
        clique = m <= 1
        if m > 1:
            clique = True
            for i, a in enumerate(comp):
                neigh = adj.get(a, set()) & s
                if len(neigh) != m - 1:
                    clique = False
                    break
            e_count = sum(len(adj.get(a, set()) & s) for a in comp) // 2
        max_edges = m * (m - 1) // 2 if m > 1 else 0
        details.append(
            {
                "n_users": m,
                "n_edges": e_count,
                "max_edges_if_clique": max_edges,
                "is_clique": clique,
                "min_idx": min(comp) if comp else None,
                "max_idx": max(comp) if comp else None,
            }
        )
    return comps, details


def main():
    ap = argparse.ArgumentParser(description="Diagnóstico grafo de pares S2 por limiar de coverage.")
    ap.add_argument(
        "--thresholds",
        type=str,
        default="0,0.65,0.7,0.75,0.8,0.85,0.9",
        help="Limiares coverage_pair (lista separada por vírgula).",
    )
    args = ap.parse_args()
    thresholds = [float(x.strip()) for x in args.thresholds.split(",") if x.strip()]

    cache, user_ids = _load_cache()
    n_users = len(user_ids)
    idxs = [cache[u]["idx"] for u in user_ids]
    if set(idxs) != set(range(n_users)):
        print("AVISO: índices no cache não são 0..N-1 contíguos; verificar.", file=sys.stderr)

    out_thresholds = []
    for tau in thresholds:
        edges, reasons = _scan_threshold(cache, user_ids, tau)
        comps, details = _components_and_cliques(n_users, edges)
        n_ok = len(edges)
        n_fail = (n_users * (n_users - 1)) // 2 - n_ok
        out_thresholds.append(
            {
                "min_coverage": tau,
                "n_pairs_included": n_ok,
                "n_pairs_excluded": n_fail,
                "n_components": len(comps),
                "components": details,
                "exclusion_reason_counts": reasons,
            }
        )
        print(
            f"coverage>={tau:g}: arestas={n_ok:,} componentes={len(comps)} "
            f"(maiores: {[d['n_users'] for d in details[:5]]})",
            flush=True,
        )

    payload = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "session_cache": str(SESSION_CACHE_PATH),
        "n_users": n_users,
        "production_min_coverage_default": 0.8,
        "thresholds": out_thresholds,
        "interpretation_hint": (
            "Se n_components>1 já com min_coverage=0, a desconexão não vem só do corte de coverage "
            "(|V*|<2 entre grupos). Se componentes=1 com tau=0 e >1 só com tau alto, o gate de coverage fragmenta."
        ),
    }

    out_path = OUTPUT_DIR / "s2_pair_graph_diagnosis.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)
    print(f"Escrito: {out_path}", flush=True)


if __name__ == "__main__":
    main()
