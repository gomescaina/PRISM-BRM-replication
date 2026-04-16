"""
S2 Monte Carlo — Calibração do score de similaridade (fórmula v7)
================================================================

Rodar S2 em pares aleatórios da base real; fixar k e faixas (P25–P75).
Fórmula v7: d(v) = |rank_A - rank_B| / (N-1); peso percentil r(v); w = exp(-k'*r).
Conforme PLANO_REFINADO_PAIRING_V2.md seção 2.2–2.3.

Uso:
  python scripts/s2_monte_carlo.py
  python scripts/s2_monte_carlo.py --stratum alta --n_pairs 100
"""

import os
import json
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
import functools

print = functools.partial(print, flush=True)

from dotenv import load_dotenv
load_dotenv('.env.local')
from supabase import create_client

np.random.seed(42)

# 48 valores canônicos (lib/constants.ts)
ALL_48_VALUES = [
    "Aprendizado", "Autocuidado", "Compaixão", "Competência", "Confiança",
    "Honestidade", "Intimidade", "Lealdade", "Resiliência", "Respeito", "Responsabilidade",
    "Carinho", "Conforto", "Coragem", "Criatividade", "Curiosidade", "Empatia",
    "Espontaneidade", "Humildade", "Justiça", "Liberdade", "Paz",
    "Pertencimento", "Racionalidade", "Segurança",
    "Conexão com a Natureza", "Controle", "Cooperação", "Disciplina",
    "Diversidade", "Diversão", "Fé", "Generosidade", "Gratidão", "Influência",
    "Intuição", "Ordem", "Paciência", "Perdão", "Privacidade", "Simplicidade",
    "Ambição", "Aventura", "Beleza", "Competitividade",
    "Corporeidade", "Fantasia", "Tradição"
]

ENGLISH_TO_PT = {
    "Discipline": "Disciplina", "Competence": "Competência", "Courage": "Coragem",
    "Affection": "Carinho", "Empathy": "Empatia", "Connection with nature": "Conexão com a Natureza",
    "Ambition": "Ambição", "Confidence": "Confiança", "Control": "Controle",
    "Freedom": "Liberdade", "Compassion": "Compaixão", "Spontaneity": "Espontaneidade",
    "Simplicity": "Simplicidade", "Adventure": "Aventura", "Order": "Ordem",
    "Fantasy": "Fantasia", "Fun": "Diversão", "Loyalty": "Lealdade",
    "Learning": "Aprendizado", "Creativity": "Criatividade", "Rationality": "Racionalidade",
    "Intimacy": "Intimidade", "Gratitude": "Gratidão", "Respect": "Respeito",
    "Diversity": "Diversidade", "Influence": "Influência", "Resilience": "Resiliência",
    "Cooperation": "Cooperação", "Responsibility": "Responsabilidade",
    "Belonging": "Pertencimento", "Privacy": "Privacidade", "Justice": "Justiça",
    "Tradition": "Tradição", "Forgiveness": "Perdão", "Peace": "Paz", "Faith": "Fé",
}


def normalize_value(v: str) -> str:
    """Mapeia valor EN para PT se necessário."""
    v = (v or "").strip()
    return ENGLISH_TO_PT.get(v, v)


def load_data():
    url = os.getenv('NEXT_PUBLIC_SUPABASE_URL')
    key = os.getenv('SUPABASE_SERVICE_ROLE_KEY')
    if not url or not key:
        raise SystemExit("Defina NEXT_PUBLIC_SUPABASE_URL e SUPABASE_SERVICE_ROLE_KEY em .env.local")
    supabase = create_client(url, key)

    print('Carregando value_comparisons...')
    all_comp = []
    offset = 0
    while True:
        resp = supabase.table('value_comparisons').select('session_id, value_a, value_b, chosen_value, created_at').range(offset, offset + 999).execute()
        if not resp.data:
            break
        all_comp.extend(resp.data)
        offset += 1000
        if len(resp.data) < 1000:
            break

    print('Carregando value_sessions...')
    all_sess = []
    offset = 0
    while True:
        resp = supabase.table('value_sessions').select('id, user_id').range(offset, offset + 999).execute()
        if not resp.data:
            break
        all_sess.extend(resp.data)
        offset += 1000
        if len(resp.data) < 1000:
            break

    df = pd.DataFrame(all_comp).merge(
        pd.DataFrame(all_sess), left_on='session_id', right_on='id', how='inner'
    )
    df = df[df['user_id'].notna()]
    df['value_a'] = df['value_a'].apply(normalize_value)
    df['value_b'] = df['value_b'].apply(normalize_value)
    df['chosen_value'] = df['chosen_value'].apply(normalize_value)
    df = df.sort_values('created_at')
    return df


def compute_ranking(comp_df: pd.DataFrame) -> dict:
    """
    Ranking por sessão: win-rate + smoothing (α=1).
    Desempate: total desc, wins desc, value asc.
    Retorna: {value: position 1..48} apenas para valores com duelos.
    """
    stats = {}
    for _, row in comp_df.iterrows():
        a, b = row['value_a'], row['value_b']
        winner = row['chosen_value']
        loser = b if winner == a else a
        for v in (a, b):
            if v not in stats:
                stats[v] = {'wins': 0, 'losses': 0}
        stats[winner]['wins'] += 1
        stats[loser]['losses'] += 1

    rows = []
    for v, s in stats.items():
        total = s['wins'] + s['losses']
        score = (s['wins'] + 1) / (total + 2)
        rows.append({'value': v, 'wins': s['wins'], 'losses': s['losses'], 'total': total, 'score': score})

    rows.sort(key=lambda r: (-r['score'], -r['total'], -r['wins'], r['value']))
    pos_by_value = {}
    for i, r in enumerate(rows):
        pos_by_value[r['value']] = i + 1
    return pos_by_value


def compute_coverage(comp_df: pd.DataFrame) -> set:
    """Valores com pelo menos 1 duelo."""
    covered = set()
    for _, row in comp_df.iterrows():
        covered.add(row['value_a'])
        covered.add(row['value_b'])
    return covered


def compute_s2_v7(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set, k: float):
    """
    S2 v7: rank dentro de V*, normalização por (N-1), peso percentil.
    d(v) = |rank_A - rank_B| / (N-1)
    r(v) = (mean_rank - 1) / (N-1), w(v) = exp(-k' * r), k' = k * 47
    Retorna (s2_raw 0..1, coverage_pair). Exclui |V*| < 2.
    """
    v_star = covered_a & covered_b
    v_star = {v for v in v_star if pos_a.get(v) is not None and pos_b.get(v) is not None}
    n = len(v_star)
    if n < 2:
        return 0.0, 0.0

    # Rank 1..N dentro de V* (ordem por posição no ranking completo)
    sorted_by_a = sorted(v_star, key=lambda v: (pos_a[v], v))
    sorted_by_b = sorted(v_star, key=lambda v: (pos_b[v], v))
    rank_a = {v: i + 1 for i, v in enumerate(sorted_by_a)}
    rank_b = {v: i + 1 for i, v in enumerate(sorted_by_b)}

    k_prime = k * 47.0
    total_wd = 0.0
    total_w = 0.0
    for v in v_star:
        ra, rb = rank_a[v], rank_b[v]
        d = abs(ra - rb) / (n - 1.0)
        mean_rank = (ra + rb) / 2.0
        r = (mean_rank - 1.0) / (n - 1.0)  # percentil 0..1
        w = np.exp(-k_prime * r)
        total_wd += w * d
        total_w += w

    if total_w <= 0:
        return 0.0, n / 48.0
    sim = 1.0 - (total_wd / total_w)
    coverage_pair = n / 48.0
    return sim, coverage_pair


def main():
    parser = argparse.ArgumentParser(description='S2 Monte Carlo - calibracao k e faixas')
    parser.add_argument('--stratum', choices=['alta', 'media', 'both'], default='both',
                        help='Estrato para calibracao (default: both)')
    parser.add_argument('--n_pairs', type=int, default=100,
                        help='Numero de pares a amostrar por estrato (default: 100)')
    args = parser.parse_args()

    df = load_data()
    n_comp = df.groupby('session_id').size()
    sessions_20 = set(n_comp[n_comp >= 20].index)
    df = df[df['session_id'].isin(sessions_20)]

    print(f'Sessoes com >=20 comparisons: {len(sessions_20)}')
    print(f'Total comparisons: {len(df)}')
    print(f'Args: stratum={args.stratum}, n_pairs={args.n_pairs}')

    # Pré-computar rankings e coverage por sessão
    session_data = {}
    for sid, g in df.groupby('session_id'):
        comp = g[['value_a', 'value_b', 'chosen_value']]
        pos = compute_ranking(comp)
        cov = compute_coverage(comp)
        n = len(comp)
        session_data[sid] = {'pos': pos, 'covered': cov, 'n_comp': n}

    sessions = list(session_data.keys())
    if len(sessions) < 2:
        print('Poucas sessões. Abortando.')
        return

    # Estratificar
    alta = [s for s in sessions if session_data[s]['n_comp'] >= 64]
    media = [s for s in sessions if 20 <= session_data[s]['n_comp'] < 64]
    print(f'Sessoes estrato alta (>=64): {len(alta)}')
    print(f'Sessoes estrato media (20-63): {len(media)}')

    def sample_pairs(pool, n_target=100):
        """Amostra pares UNICOS para evitar SD=0 por repeticao do mesmo par."""
        if len(pool) < 2:
            return []
        all_pairs = list(combinations(pool, 2))
        n_unique = len(all_pairs)
        if n_unique <= n_target:
            pairs = [(a, b) for a, b in all_pairs]
            if n_unique < n_target:
                print(f'  AVISO: pool tem so {n_unique} pares unicos (pedido {n_target})')
        else:
            idx = np.random.choice(n_unique, n_target, replace=False)
            pairs = [all_pairs[i] for i in idx]
        return pairs

    n_target = args.n_pairs
    pairs_alta = sample_pairs(alta, n_target) if (args.stratum in ('alta', 'both')) else []
    pairs_media = sample_pairs(media, n_target) if (args.stratum in ('media', 'both')) else []
    print(f'Pares alta confiabilidade: {len(pairs_alta)}')
    print(f'Pares media: {len(pairs_media)}')

    # Abortar se stratum=media foi pedido mas pool insuficiente para calibracao
    if args.stratum == 'media' and len(pairs_media) < 10:
        print('\nAVISO: Estrato media tem poucas sessoes. Calibracao requer >=10 pares unicos.')
        print('Use --stratum alta ou --stratum both para calibracao valida.')
        return

    # Filtrar alta por coverage_pair >= 0.80
    def run_pairs(pairs, k_val, use_alta_filter=True):
        scores = []
        for s1, s2 in pairs:
            d1, d2 = session_data[s1], session_data[s2]
            cov_a = d1['covered']
            cov_b = d2['covered']
            s2_val, cov_pair = compute_s2_v7(d1['pos'], d2['pos'], cov_a, cov_b, k_val)
            if use_alta_filter and pairs == pairs_alta and cov_pair < 0.80:
                continue
            if s2_val > 0:  # exclui |V*| < 2
                scores.append(s2_val * 100)  # 0-100
        return np.array(scores) if scores else np.array([])

    # Grid search k (usa estrato alta para calibracao; se so media, usa media)
    pairs_for_calib = pairs_alta if pairs_alta else pairs_media
    if not pairs_for_calib:
        print('Nenhum par para calibracao. Abortando.')
        return

    k_grid = [0.04, 0.05, 0.06, 0.07, 0.08]
    best_k = 0.06
    best_sd = -1

    print('\nGrid search k (v7: maximizar SD):')
    for k in k_grid:
        scores = run_pairs(pairs_for_calib, k)
        if len(scores) < 10:
            continue
        mean_s = scores.mean()
        sd_s = scores.std()
        estrato = 'alta' if pairs_for_calib == pairs_alta else 'media'
        print(f'  k={k:.2f}: mean={mean_s:.1f}, SD={sd_s:.2f}, n={len(scores)} ({estrato})')
        if sd_s > best_sd:
            best_sd = sd_s
            best_k = k

    print(f'\nk recomendado: {best_k} (k\'={best_k * 47:.2f})')

    # Calcular percentis no estrato de calibracao
    scores_final = run_pairs(pairs_for_calib, best_k)
    if len(scores_final) < 5:
        scores_final = run_pairs(pairs_for_calib, 0.06)  # fallback
    p25 = float(np.percentile(scores_final, 25)) if len(scores_final) > 0 else 0
    p50 = float(np.percentile(scores_final, 50)) if len(scores_final) > 0 else 0
    p75 = float(np.percentile(scores_final, 75)) if len(scores_final) > 0 else 0
    mean_random = float(scores_final.mean()) if len(scores_final) > 0 else 0

    # Histograma
    out_dir = Path('docs/s2_calibration')
    out_dir.mkdir(parents=True, exist_ok=True)

    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.figure(figsize=(8, 5))
        plt.hist(scores_final, bins=20, edgecolor='black', alpha=0.7)
        plt.axvline(p25, color='orange', linestyle='--', label=f'P25={p25:.1f}')
        plt.axvline(p50, color='green', linestyle='--', label=f'P50={p50:.1f}')
        plt.axvline(p75, color='blue', linestyle='--', label=f'P75={p75:.1f}')
        plt.xlabel('S2 (0-100)')
        plt.ylabel('Frequencia')
        estrato_label = 'alta' if pairs_for_calib == pairs_alta else 'media'
        plt.title(f'S2 Monte Carlo - k={best_k}, n={len(scores_final)} pares {estrato_label}')
        plt.legend()
        plt.tight_layout()
        plt.savefig(out_dir / 's2_histogram.png', dpi=150)
        plt.close()
        print(f'Histograma salvo em {out_dir / "s2_histogram.png"}')
    except ImportError:
        print('matplotlib nao instalado; histograma nao gerado.')

    result = {
        'formula_version': 'v7',
        'k_recommended': best_k,
        'k_prime': round(best_k * 47, 2),
        'p25': p25,
        'p50': p50,
        'p75': p75,
        'mean_random': mean_random,
        'sd_final': float(scores_final.std()) if len(scores_final) > 0 else 0,
        'n_pairs_alta': len(pairs_alta),
        'n_pairs_media': len(pairs_media),
        'n_scores_used': len(scores_final),
        'stratum_calibrated': 'alta' if pairs_for_calib == pairs_alta else 'media',
    }
    out_path = out_dir / 's2_calibration.json'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
    print(f'JSON salvo em {out_path}')
    print('\nResultado:', json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
