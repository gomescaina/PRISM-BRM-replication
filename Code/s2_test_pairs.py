"""
S2 Test Pairs — Testar algoritmos de compatibilidade com pares específicos
==========================================================================

Roda os 3 scores (S2 weighted, naive, minrank) em pares de usuários da base.
Permite testar localmente antes de colocar em produção, sem precisar de dois
navegadores/contas. Usa .env.local (Supabase local ou remoto).

Conformidade com PLANO_REFINADO_PAIRING_V2:
  - 2.2: ranking derivado das comparações ordenadas por created_at ascendente
  - 4.1: sessão do criador = última sessão (mais recente com 64+ comparações)

Uso:
  # Por email (2 emails = 1 par)
  python scripts/s2_test_pairs.py --emails "email1@x.com,email2@y.com"

  # Múltiplos pares (4 emails = 2 pares: 1-2 e 3-4)
  python scripts/s2_test_pairs.py --emails "a@x.com,b@y.com,c@z.com,d@w.com"

  # N pares aleatórios da base (alta confiabilidade)
  python scripts/s2_test_pairs.py --n-pairs 5

  # Mínimo de comparações por sessão (default 64)
  python scripts/s2_test_pairs.py --emails "a@x.com,b@y.com" --min-comps 40
"""

import os
import sys
import json
import argparse
import hashlib
import numpy as np
import pandas as pd
from pathlib import Path
from itertools import combinations
import functools

# Permitir import de ranking_utils
sys.path.insert(0, str(Path(__file__).resolve().parent))

print = functools.partial(print, flush=True)

from dotenv import load_dotenv
load_dotenv('.env.local')
from supabase import create_client
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr, kendalltau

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

# 4 clusters (lib/constants.ts) — CPI conforme ranking-service.ts
CLUSTERS = {
    "Integridade, Competência e Cuidado": [
        "Aprendizado", "Autocuidado", "Compaixão", "Competência", "Confiança",
        "Honestidade", "Intimidade", "Lealdade", "Resiliência", "Respeito", "Responsabilidade",
    ],
    "Vínculo, Pertencimento e Autonomia": [
        "Carinho", "Conforto", "Coragem", "Criatividade", "Curiosidade", "Empatia",
        "Espontaneidade", "Humildade", "Justiça", "Liberdade", "Paz",
        "Pertencimento", "Racionalidade", "Segurança",
    ],
    "Estrutura, Expressão e Significado": [
        "Conexão com a Natureza", "Controle", "Cooperação", "Disciplina",
        "Diversidade", "Diversão", "Fé", "Generosidade", "Gratidão", "Influência",
        "Intuição", "Ordem", "Paciência", "Perdão", "Privacidade", "Simplicidade",
    ],
    "Intensidade e Identidade": [
        "Ambição", "Aventura", "Beleza", "Competitividade",
        "Corporeidade", "Fantasia", "Tradição",
    ],
}
CPI_WEIGHTS = {"nucleo": 0.55, "alta": 0.30, "moderada": 0.12, "baixa": 0.03}

MAX_EM_COMUM = 5
MAX_DIFERENCAS = 5
MAX_FRICCOES = 5

# Faixas de score (s2_calibration_population.json — alinhado com lib/ranking-pairing.ts)
FAIXA_P25 = 69.07
FAIXA_P75 = 74.18


def _get_faixa(score: float) -> str:
    if score < FAIXA_P25:
        return "baixo"
    if score <= FAIXA_P75:
        return "medio"
    return "alto"

# Mapeamento valor -> índice 0..47 para Bradley-Terry
VALUE_TO_ID = {v: i for i, v in enumerate(ALL_48_VALUES)}


def fit_bradley_terry_session(comp_df: pd.DataFrame, n_values: int = 48, reg: float = 0.01) -> tuple[np.ndarray, bool]:
    """
    Ajusta Bradley-Terry por sessão. Retorna (theta, success).
    theta centrado (mean=0). Fallback: (zeros, False) se falhar.
    """
    from collections import defaultdict
    pair_counts = defaultdict(lambda: {'wins_a': 0, 'wins_b': 0})
    for _, row in comp_df.iterrows():
        va, vb = row['value_a'], row['value_b']
        if va not in VALUE_TO_ID or vb not in VALUE_TO_ID:
            continue
        a, b = VALUE_TO_ID[va], VALUE_TO_ID[vb]
        key = (min(a, b), max(a, b))
        winner = row['chosen_value']
        if winner not in VALUE_TO_ID:
            continue
        w_id = VALUE_TO_ID[winner]
        if w_id == a:
            pair_counts[key]['wins_a' if a < b else 'wins_b'] += 1
        else:
            pair_counts[key]['wins_a' if b < a else 'wins_b'] += 1
    if not pair_counts:
        return np.zeros(n_values), False

    def nll(theta):
        loss = 0.0
        for (i, j), c in pair_counts.items():
            p = expit(theta[i] - theta[j])
            p = np.clip(p, 1e-10, 1 - 1e-10)
            loss -= c['wins_a'] * np.log(p) + c['wins_b'] * np.log(1 - p)
        return loss + reg * np.sum(theta**2)

    try:
        result = minimize(nll, np.zeros(n_values), method='L-BFGS-B')
        theta = result.x - np.mean(result.x)
        success = getattr(result, 'success', True)
        return theta, success
    except Exception:
        return np.zeros(n_values), False


def compute_s2_bt(theta_a: np.ndarray, theta_b: np.ndarray) -> float | None:
    """
    Similaridade S2 baseada em Bradley-Terry: correlação de Pearson entre θ_A e θ_B.
    Escala 0-100: (corr + 1) / 2 * 100. Retorna None se correlação indefinida.
    """
    if len(theta_a) != len(theta_b) or len(theta_a) < 2:
        return None
    if np.std(theta_a) < 1e-10 or np.std(theta_b) < 1e-10:
        return None
    r, _ = pearsonr(theta_a, theta_b)
    if np.isnan(r):
        return None
    return float((r + 1) / 2 * 100)


def _get_priority_bin(pos: int) -> str:
    if pos <= 8:
        return "nucleo"
    if pos <= 16:
        return "alta"
    if pos <= 32:
        return "moderada"
    return "baixa"


def compute_cluster_cpi(pos: dict) -> dict:
    """CPI por cluster (0-1). Bins: nucleo 1-8, alta 9-16, moderada 17-32, baixa 33-48."""
    result = {}
    for cluster_name, cluster_values in CLUSTERS.items():
        cluster_size = len(cluster_values)
        if cluster_size == 0:
            result[cluster_name] = 0.0
            continue
        counts = {"nucleo": 0, "alta": 0, "moderada": 0, "baixa": 0}
        for v in cluster_values:
            p = pos.get(v)
            if p is None:
                continue
            counts[_get_priority_bin(p)] += 1
        p_core = counts["nucleo"] / cluster_size
        p_high = counts["alta"] / cluster_size
        p_mid = counts["moderada"] / cluster_size
        p_low = counts["baixa"] / cluster_size
        result[cluster_name] = (
            CPI_WEIGHTS["nucleo"] * p_core
            + CPI_WEIGHTS["alta"] * p_high
            + CPI_WEIGHTS["moderada"] * p_mid
            + CPI_WEIGHTS["baixa"] * p_low
        )
    return result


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
    v = (v or "").strip()
    return ENGLISH_TO_PT.get(v, v)


def get_supabase():
    url = os.getenv('NEXT_PUBLIC_SUPABASE_URL')
    key = os.getenv('SUPABASE_SERVICE_ROLE_KEY')
    if not url or not key:
        raise SystemExit("Defina NEXT_PUBLIC_SUPABASE_URL e SUPABASE_SERVICE_ROLE_KEY em .env.local")
    return create_client(url, key)


def get_user_id_by_email(supabase, email: str) -> str | None:
    """Retorna user_id para o email ou None."""
    resp = supabase.rpc('get_user_by_email', {'p_email': email.strip()}).execute()
    if resp.data and len(resp.data) > 0:
        return resp.data[0]['id']
    return None


# Limite de IDs no .in_() para evitar URI too long (PostgREST)
_IN_CHUNK = 15


def load_data(supabase, session_ids=None):
    """
    Carrega value_comparisons + value_sessions.
    Se session_ids for fornecido (ex.: quando --emails), filtra para essas sessões apenas.
    Carrega em lotes para evitar limite de URI do PostgREST (~15+ UUIDs).
    """
    if session_ids is not None:
        session_ids = list(session_ids)
        if not session_ids:
            return pd.DataFrame()

    all_comp = []
    if session_ids is not None:
        for i in range(0, len(session_ids), _IN_CHUNK):
            chunk = session_ids[i : i + _IN_CHUNK]
            offset = 0
            while True:
                q = (
                    supabase.table('value_comparisons')
                    .select('session_id, value_a, value_b, chosen_value, created_at, id, comparison_time_ms')
                    .in_('session_id', chunk)
                    .range(offset, offset + 999)
                )
                resp = q.execute()
                if not resp.data:
                    break
                all_comp.extend(resp.data)
                offset += 1000
                if len(resp.data) < 1000:
                    break
    else:
        offset = 0
        while True:
            q = supabase.table('value_comparisons').select(
                'session_id, value_a, value_b, chosen_value, created_at, id, comparison_time_ms'
            )
            resp = q.range(offset, offset + 999).execute()
            if not resp.data:
                break
            all_comp.extend(resp.data)
            offset += 1000
            if len(resp.data) < 1000:
                break

    if not all_comp:
        return pd.DataFrame()

    all_sess = []
    target_ids = session_ids if session_ids is not None else list({r['session_id'] for r in all_comp})
    if session_ids is not None:
        for i in range(0, len(target_ids), _IN_CHUNK):
            chunk = target_ids[i : i + _IN_CHUNK]
            resp = supabase.table('value_sessions').select('id, user_id, created_at').in_('id', chunk).execute()
            if resp.data:
                all_sess.extend(resp.data)
    else:
        offset = 0
        while True:
            resp = supabase.table('value_sessions').select('id, user_id, created_at').range(offset, offset + 999).execute()
            if not resp.data:
                break
            all_sess.extend(resp.data)
            offset += 1000
            if len(resp.data) < 1000:
                break

    sess_df = pd.DataFrame(all_sess).rename(columns={'created_at': 'session_created_at'})
    df = pd.DataFrame(all_comp).merge(
        sess_df, left_on='session_id', right_on='id', how='inner'
    )
    df = df[df['user_id'].notna()]
    df['value_a'] = df['value_a'].apply(normalize_value)
    df['value_b'] = df['value_b'].apply(normalize_value)
    df['chosen_value'] = df['chosen_value'].apply(normalize_value)
    # Deduplicação: retry do recordComparison pode inserir mesma comparação 2x (INVESTIGACAO_N_COMP_ALTO.md)
    df = df.sort_values('created_at')
    before = len(df)
    df = df.drop_duplicates(subset=['session_id', 'value_a', 'value_b', 'chosen_value'], keep='first')
    if len(df) < before:
        print(f'Deduplicação: removidas {before - len(df)} comparações duplicadas')
    # PLANO 2.2: ranking derivado das comparações ordenadas por created_at ascendente
    return df


def _compute_ranking_winrate(comp_df: pd.DataFrame) -> dict:
    """Ranking por win-rate apenas (igual à API de clusters / computePriorityScores)."""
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
    return {r['value']: i + 1 for i, r in enumerate(rows)}


def compute_ranking(comp_df: pd.DataFrame, use_winrate_only: bool = False) -> tuple[dict, str]:
    """Ranking: winrate_only = API clusters; senão = app style (knockout top3 + win-rate resto).
    Returns (pos_dict, ranking_mode) where mode is 'app_style' or 'winrate_fallback'."""
    if use_winrate_only:
        return _compute_ranking_winrate(comp_df), 'winrate_fallback'
    try:
        from ranking_utils import compute_ranking_app_style
        if len(comp_df) >= 32 and 'created_at' in comp_df.columns:
            time_col = 'comparison_time_ms' if 'comparison_time_ms' in comp_df.columns else None
            ranking = compute_ranking_app_style(comp_df, comparison_time_col=time_col)
            return {v: p for v, p in ranking}, 'app_style'
    except ImportError:
        pass
    return _compute_ranking_winrate(comp_df), 'winrate_fallback'


def compute_coverage(comp_df: pd.DataFrame) -> set:
    covered = set()
    for _, row in comp_df.iterrows():
        covered.add(row['value_a'])
        covered.add(row['value_b'])
    return covered


def _stable_seed(s1: str, s2: str) -> int:
    """Seed determinístico para seleção de templates. Nunca usar hash() do Python (randomizado por processo)."""
    key = "|".join(sorted([str(s1), str(s2)]))
    digest = hashlib.sha256(key.encode()).hexdigest()
    return int(digest[:16], 16) % (2**31)


def _get_rank_structures(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set):
    """Retorna v_star, rank_a, rank_b, n."""
    v_star = covered_a & covered_b
    v_star = {v for v in v_star if pos_a.get(v) is not None and pos_b.get(v) is not None}
    n = len(v_star)
    if n < 2:
        return None, None, None, 0

    sorted_by_a = sorted(v_star, key=lambda v: (pos_a[v], v))
    sorted_by_b = sorted(v_star, key=lambda v: (pos_b[v], v))
    rank_a = {v: i + 1 for i, v in enumerate(sorted_by_a)}
    rank_b = {v: i + 1 for i, v in enumerate(sorted_by_b)}
    return v_star, rank_a, rank_b, n


def _compute_s2_weighted_decomposition(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set, k: float = 0.08):
    """Retorna (sim, cov, diag). diag: dict com total_w e contributions [(v, wd, rank_diff, w, mean_rank), ...].
    Fix re-indexação (P1): d(v) e r(v) usam posições brutas 1-48, normalizadas por 47. Evita drift de peso em V*."""
    v_star, _, _, n = _get_rank_structures(pos_a, pos_b, covered_a, covered_b)
    if n < 2:
        return 0.0, 0.0, None

    k_prime = k * 47.0
    total_wd = 0.0
    total_w = 0.0
    contributions = []
    for v in v_star:
        pa, pb = pos_a[v], pos_b[v]
        dist = abs(pa - pb) / 47.0
        mean_rank = (pa + pb) / 2.0
        r_v = (mean_rank - 1.0) / 47.0
        w = np.exp(-k_prime * r_v)
        wd = w * dist
        total_wd += wd
        total_w += w
        contributions.append((v, wd, abs(pa - pb), w, mean_rank))

    if total_w <= 0:
        return 0.0, n / 48.0, None
    sim = 1.0 - (total_wd / total_w)
    diag = {'total_w': total_w, 'contributions': contributions}
    return sim, n / 48.0, diag


def compute_s2_weighted(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set, k: float = 0.08):
    """S2 v7 (principal): peso por média de rank."""
    sim, cov, _ = _compute_s2_weighted_decomposition(pos_a, pos_b, covered_a, covered_b, k)
    return sim, cov


def compute_s2_naive(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set):
    """S2 naive: distância absoluta média normalizada (L1/NAARD), sem peso.
    Não é Spearman — Spearman usa L2 (Σd²); esta métrica usa L1 (Σ|d|). Mais robusta a outliers."""
    v_star, rank_a, rank_b, n = _get_rank_structures(pos_a, pos_b, covered_a, covered_b)
    if n < 2:
        return 0.0, 0.0

    total_d = 0.0
    for v in v_star:
        total_d += abs(rank_a[v] - rank_b[v]) / (n - 1.0)
    sim = 1.0 - (total_d / len(v_star))
    return sim, n / 48.0


def compute_s2_top16_only(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set, k: float = 0.08):
    """S2 weighted restrito a valores em top16 de pelo menos uma sessão. Foca em 'concordamos sobre o que é importante?'"""
    v_star, _, _, _ = _get_rank_structures(pos_a, pos_b, covered_a, covered_b)
    if not v_star:
        return 0.0, 0.0
    v_star_top16 = {v for v in v_star if pos_a.get(v, 99) <= 16 or pos_b.get(v, 99) <= 16}
    if len(v_star_top16) < 2:
        return 0.0, len(v_star_top16) / 48.0
    sim, cov, _ = _compute_s2_weighted_decomposition(pos_a, pos_b, v_star_top16, v_star_top16, k)
    return sim, cov


def compute_spearman(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set):
    """Spearman real: 1 - 6*Σd²/(n(n²-1)). d = rank_A - rank_B."""
    v_star, rank_a, rank_b, n = _get_rank_structures(pos_a, pos_b, covered_a, covered_b)
    if n < 2:
        return 0.0, 0.0
    sum_d_sq = sum((rank_a[v] - rank_b[v]) ** 2 for v in v_star)
    rho = 1.0 - 6.0 * sum_d_sq / (n * (n * n - 1))
    return rho, n / 48.0


def compute_s2_minrank(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set, k: float = 0.08):
    """S2 minrank: peso por posição mínima (penaliza fricções extrema)."""
    v_star, rank_a, rank_b, n = _get_rank_structures(pos_a, pos_b, covered_a, covered_b)
    if n < 2:
        return 0.0, 0.0

    k_prime = k * 47.0
    total_wd = 0.0
    total_w = 0.0
    for v in v_star:
        ra, rb = rank_a[v], rank_b[v]
        d = abs(ra - rb) / (n - 1.0)
        min_rank = min(ra, rb)
        r = (min_rank - 1.0) / (n - 1.0)
        w = np.exp(-k_prime * r)
        total_wd += w * d
        total_w += w

    if total_w <= 0:
        return 0.0, n / 48.0
    sim = 1.0 - (total_wd / total_w)
    return sim, n / 48.0


def compute_kendall_tau(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set):
    """Kendall tau: conta inversões concordantes vs discordantes. Mais robusto a outliers que Spearman (L2)."""
    v_star, rank_a, rank_b, n = _get_rank_structures(pos_a, pos_b, covered_a, covered_b)
    if n < 2:
        return 0.0, 0.0
    vals = sorted(v_star)
    a_vec = [rank_a[v] for v in vals]
    b_vec = [rank_b[v] for v in vals]
    tau, _ = kendalltau(a_vec, b_vec)
    if np.isnan(tau):
        return 0.0, n / 48.0
    return float(tau), n / 48.0


def compute_jaccard_topk(pos_a: dict, pos_b: dict, k: int = 8) -> float:
    """Jaccard similarity entre top-K de A e B. Mede 'concordam sobre o que é importante?'"""
    top_a = {v for v, p in pos_a.items() if p <= k}
    top_b = {v for v, p in pos_b.items() if p <= k}
    union = top_a | top_b
    if not union:
        return 0.0
    return len(top_a & top_b) / len(union)


def compute_tension_index(contributions: list, friccoes: list) -> tuple[float, int]:
    """
    tension_mass = Σ(w*d) sobre valores classificados como fricção.
    tension_count = número de fricções (0-5).
    Retorna (tension_mass, tension_count).
    """
    vals_fric = {f["valor"] for f in friccoes}
    tension_mass = sum(wd for v, wd, *_ in contributions if v in vals_fric)
    return float(tension_mass), len(friccoes)


def compute_exposure_stats(comp_df: pd.DataFrame) -> tuple[int, float]:
    """
    Por sessão: exposures por valor = nº de duelos onde o valor participou.
    Retorna (min_exposures, p25_exposures). Útil para qualidade do ranking (shadow).
    """
    if comp_df is None or comp_df.empty:
        return 0, 0.0
    counts = {}
    for _, row in comp_df.iterrows():
        for v in (row.get('value_a'), row.get('value_b')):
            if v:
                counts[v] = counts.get(v, 0) + 1
    if not counts:
        return 0, 0.0
    vals = list(counts.values())
    return int(min(vals)), float(np.percentile(vals, 25))


def compute_decomposition_metrics(contributions: list, total_w: float) -> tuple[float, float]:
    """
    mass_top10: fração do peso total nos 10 valores com menor mean_rank.
    dispersion_wd: desvio padrão das contribuições wd em V*.
    """
    if not contributions or total_w <= 0:
        return 0.0, 0.0
    sorted_by_mr = sorted(contributions, key=lambda x: x[4])  # mean_rank
    top10 = sorted_by_mr[:10]
    mass_top10 = sum(x[3] for x in top10) / total_w  # w
    wd_vals = [x[1] for x in contributions]
    dispersion_wd = float(np.std(wd_vals)) if len(wd_vals) > 1 else 0.0
    return mass_top10, dispersion_wd


def compute_s2_asymmetric_rank_overlap(pos_a: dict, pos_b: dict, k: int = 10, m: int = 20) -> tuple[float, float]:
    """
    score_a_to_b = |topK(A) ∩ topM(B)| / K
    score_b_to_a = |topK(B) ∩ topM(A)| / K
    Retorna (score_a_to_b, score_b_to_a) em escala 0-1.
    """
    top_k_a = {v for v, p in pos_a.items() if p <= k}
    top_k_b = {v for v, p in pos_b.items() if p <= k}
    top_m_a = {v for v, p in pos_a.items() if p <= m}
    top_m_b = {v for v, p in pos_b.items() if p <= m}
    score_a_to_b = len(top_k_a & top_m_b) / k if k > 0 else 0.0
    score_b_to_a = len(top_k_b & top_m_a) / k if k > 0 else 0.0
    return float(score_a_to_b), float(score_b_to_a)


def compute_s2_asymmetric_theta_overlap(
    theta_a: np.ndarray, theta_b: np.ndarray, k: int = 10, m: int = 20
) -> tuple[float, float] | None:
    """
    Dos topK por θ de A, quantos estão no topM por θ de B (e vice-versa).
    Retorna (score_a_to_b, score_b_to_a) em 0-1 ou None se inválido.
    """
    if theta_a is None or theta_b is None or len(theta_a) != 48 or len(theta_b) != 48:
        return None
    order_a = np.argsort(-theta_a)
    order_b = np.argsort(-theta_b)
    top_k_a = set(ALL_48_VALUES[i] for i in order_a[:k])
    top_k_b = set(ALL_48_VALUES[i] for i in order_b[:k])
    top_m_a = set(ALL_48_VALUES[i] for i in order_a[:m])
    top_m_b = set(ALL_48_VALUES[i] for i in order_b[:m])
    score_a_to_b = len(top_k_a & top_m_b) / k if k > 0 else 0.0
    score_b_to_a = len(top_k_b & top_m_a) / k if k > 0 else 0.0
    return float(score_a_to_b), float(score_b_to_a)


def _shrinkage_by_coverage(score_raw: float, coverage: float, gamma: float = 1.0) -> float:
    """
    score_adj = 50 + (score_raw - 50) * f(coverage)
    f(coverage) = coverage^gamma. coverage=1 -> intacto; coverage=0.5 -> ~50.
    """
    f = coverage ** gamma if coverage > 0 else 0.0
    return 50.0 + (score_raw - 50.0) * f


def compute_consistency_score(comp_df: pd.DataFrame, pos: dict) -> float:
    """
    Fração das comparações observadas consistentes com o ranking inferido.
    Se A vence B e pos(A) < pos(B), é consistente.
    1.0 = perfeitamente consistente; <0.7 sugere perfil hesitante.
    """
    consistent = 0
    total = 0
    for _, row in comp_df.iterrows():
        winner = row['chosen_value']
        a, b = row['value_a'], row['value_b']
        loser = b if winner == a else a
        pw = pos.get(winner)
        pl = pos.get(loser)
        if pw is not None and pl is not None:
            total += 1
            if pw < pl:
                consistent += 1
    return consistent / total if total > 0 else 1.0


def compute_s2_bt_weighted(theta_a: np.ndarray, theta_b: np.ndarray,
                           pos_a: dict, pos_b: dict,
                           covered_a: set, covered_b: set,
                           k: float = 0.08) -> float | None:
    """
    Correlação de Pearson ponderada entre theta_A e theta_B, pesos do kernel de posição S2.
    Combina escala contínua do BT com foco no topo do ranking.
    """
    v_star = covered_a & covered_b
    v_star = {v for v in v_star if pos_a.get(v) is not None and pos_b.get(v) is not None}
    if len(v_star) < 2:
        return None
    k_prime = k * 47.0
    weights, ta_vec, tb_vec = [], [], []
    for v in sorted(v_star):
        if v not in VALUE_TO_ID:
            continue
        idx = VALUE_TO_ID[v]
        pa, pb = pos_a[v], pos_b[v]
        mean_rank = (pa + pb) / 2.0
        r_v = (mean_rank - 1.0) / 47.0
        weights.append(np.exp(-k_prime * r_v))
        ta_vec.append(theta_a[idx])
        tb_vec.append(theta_b[idx])
    if len(ta_vec) < 2:
        return None
    w_arr = np.array(weights)
    ta = np.array(ta_vec)
    tb = np.array(tb_vec)
    w_sum = w_arr.sum()
    if w_sum <= 0:
        return None
    mean_a = np.average(ta, weights=w_arr)
    mean_b = np.average(tb, weights=w_arr)
    cov_ab = np.sum(w_arr * (ta - mean_a) * (tb - mean_b)) / w_sum
    var_a = np.sum(w_arr * (ta - mean_a) ** 2) / w_sum
    var_b = np.sum(w_arr * (tb - mean_b) ** 2) / w_sum
    if var_a < 1e-15 or var_b < 1e-15:
        return None
    r = cov_ab / np.sqrt(var_a * var_b)
    if np.isnan(r):
        return None
    return float((r + 1) / 2 * 100)


def compute_blocks_m3(pos_a: dict, pos_b: dict, covered_a: set, covered_b: set):
    """
    Blocos M3 conforme PLANO_REFINADO_PAIRING_V2 seção 2.4.
    pos_a/pos_b: {value: position 1..48} (1 = mais prioritário)
    Fricção usa ranking bruto 1-48: top12 (pos<=12) vs bottom12 (pos>36 fixo). Correção de bug: antes usava n-12.
    Retorna: em_comum, diferencas, friccoes
    """
    v_star = covered_a & covered_b
    v_star = {v for v in v_star if pos_a.get(v) is not None and pos_b.get(v) is not None}

    em_comum = []
    diferencas = []
    friccoes = []

    for v in v_star:
        pa, pb = pos_a[v], pos_b[v]
        # Pontos em comum: top16 em ambos
        if pa <= 16 and pb <= 16:
            em_comum.append(v)
        # Diferenças: um top16, outro fora
        elif pa <= 16 and pb > 16:
            diferencas.append({'valor': v, 'quem_prioriza': 'A', 'pos_prioriza': pa, 'pos_outro': pb})
        elif pb <= 16 and pa > 16:
            diferencas.append({'valor': v, 'quem_prioriza': 'B', 'pos_prioriza': pb, 'pos_outro': pa})
        # Fricções: top12 de um, bottom12 do outro (bottom12 = pos > 36, fixo em escala 1-48)
        top12_a_bot12_b = pa <= 12 and pb > 36
        top12_b_bot12_a = pb <= 12 and pa > 36
        if top12_a_bot12_b or top12_b_bot12_a:
            quem = 'A' if top12_a_bot12_b else 'B'
            friccoes.append({'valor': v, 'pos_a': pa, 'pos_b': pb, 'quem_prioriza': quem})

    # Ordenar e truncar ao top 5 mais significativos (PLANO 2.4.4)
    em_comum = sorted(em_comum, key=lambda v: (pos_a[v] + pos_b[v]) / 2)[:MAX_EM_COMUM]
    diferencas = sorted(
        diferencas,
        key=lambda d: (-abs(d["pos_prioriza"] - d["pos_outro"]), d["pos_prioriza"]),
    )[:MAX_DIFERENCAS]
    friccoes = sorted(friccoes, key=lambda f: -abs(f["pos_a"] - f["pos_b"]))[:MAX_FRICCOES]

    return em_comum, diferencas, friccoes


def _tipo_valor(v: str, friccoes: list, diferencas: list, em_comum: list) -> str:
    """Retorna 'friccao', 'assimetria' ou 'comum' conforme a origem do valor."""
    if any(f["valor"] == v for f in friccoes):
        return "friccao"
    if any(d["valor"] == v for d in diferencas):
        return "assimetria"
    if v in em_comum:
        return "comum"
    return "comum"


# --- compute_baixo_em_comum (alinhado com lib/ranking-pairing.ts) ---
MAX_BAIXO_EM_COMUM = 5


def compute_baixo_em_comum(pos_a: dict, pos_b: dict, v_star: set, n_a: int, n_b: int) -> list:
    """
    Valores que ambos priorizam pouco (bottom 10 em comum).
    Para cada valor em v_star: pos_a > n_a-10 e pos_b > n_b-10.
    """
    threshold_a = max(1, n_a - 10)
    threshold_b = max(1, n_b - 10)
    result = []
    for v in v_star:
        pa = pos_a.get(v)
        pb = pos_b.get(v)
        if pa is not None and pb is not None and pa > threshold_a and pb > threshold_b:
            result.append(v)
    # Ordenar por média de posição descendente (ambos priorizam pouco = posições altas primeiro)
    result.sort(key=lambda a: -(pos_b[a] + pos_a[a]) / 2)
    return result[:MAX_BAIXO_EM_COMUM]


# --- RNG determinístico (compatível com createSeededRng do TS) ---
def _seeded_rng(seed: int):
    """Generator determinístico para pick()."""
    s = seed & 0xFFFFFFFF
    while True:
        s = (s + 0x6D2B79F5) & 0xFFFFFFFF
        yield s / 0x100000000


def _pick(arr: list, gen):
    return arr[int(next(gen) * len(arr)) % len(arr)]


# Slots e templates — taxonomia atual (lib/ranking-pairing.ts)
SLOT_EPISODIO = "Olhando para a vida real"
SLOT_SIGNIFICADO = "O que isso quer dizer"
SLOT_COORDENACAO = "Como lidar melhor com isso"

TEMPLATES_EPISODIO_FRICCAO = [
    "Na última situação em que vocês quiseram coisas diferentes, em que momento {v} puxou vocês para direções distintas?",
    "Quando {v} entra em jogo numa decisão importante, como cada um de vocês tende a reagir?",
]
TEMPLATES_EPISODIO_ASSIMETRIA = [
    "{v} é central para um de vocês. Conte um momento em que isso ficou evidente na relação.",
    "Quando foi a última vez que {v} guiou uma decisão importante para você?",
]
TEMPLATES_EPISODIO_COMUM = [
    "Onde {v} já fortaleceu algo importante entre vocês?",
    "O que vocês já fazem juntos que reflete {v}?",
]
TEMPLATES_SIGNIFICADO_NOVO = [
    "Quando cada um fala em {v}, o que está tentando proteger de verdade?",
    "O que {v} significa para cada um no dia a dia? Vocês podem definir de formas diferentes.",
]
TEMPLATES_COORDENACAO_NOVO = [
    "Qual acordo simples ajudaria a preservar {v3} sem que {valor_outro} pareça abandono de algo importante?",
    "Imaginem ter que escolher entre {v3} e {valor_outro}. Qual acordo deixaria os dois confortáveis?",
]
TEMPLATES_COORDENACAO_ALTO = [
    "Qual hábito pequeno poderia expressar melhor o que vocês já têm em comum?",
    "O que você admira no jeito como a outra pessoa vive {v}?",
]


def compute_valor_ponte(em_comum: list, friccoes: list, diferencas: list) -> dict | None:
    """Valor-ponte: terreno comum que pode ajudar a conversar sobre diferenças."""
    VALORES_PONTE_PREFERIDOS = ["Respeito", "Empatia", "Honestidade", "Paz", "Compaixão", "Lealdade"]
    fric_set = {f["valor"] for f in friccoes}
    diff_set = {d["valor"] for d in diferencas}
    candidatos = [v for v in em_comum if v not in fric_set and v not in diff_set]
    if not candidatos:
        return None
    preferido = next((vp for vp in VALORES_PONTE_PREFERIDOS if vp in candidatos), None)
    valor = preferido if preferido else candidatos[0]
    return {"valor": valor}


def compute_perguntas(
    em_comum: list,
    diferencas: list,
    friccoes: list,
    seed: int = 0,
    report: dict | None = None,
):
    """
    Perguntas para aprofundar — taxonomia atual (lib/ranking-pairing.ts).
    Slots: Olhando para a vida real, O que isso quer dizer, Como lidar melhor com isso.
    Inclui por_que (microcopy) quando aplicável.
    """
    rng_gen = _seeded_rng(seed)
    candidatos = [f["valor"] for f in friccoes] + [d["valor"] for d in diferencas] + list(em_comum)
    valores_outro = [
        f["valor"] for f in friccoes if f.get("quem_prioriza") == "B"
    ] + [d["valor"] for d in diferencas if d.get("quem_prioriza") == "B"]

    most_divisive = (report or {}).get("most_divisive_value")
    most_divisive_val = most_divisive.get("valor") if isinstance(most_divisive, dict) else None
    top5 = (report or {}).get("top5_negative_contributions") or []
    valor_ponte = (report or {}).get("valor_ponte")
    valor_ponte_val = valor_ponte.get("valor") if isinstance(valor_ponte, dict) else None
    score = (report or {}).get("score_s2_weighted", 0)
    faixa = (report or {}).get("faixa", "medio")
    if isinstance(faixa, tuple):
        faixa = faixa[0] if faixa else "medio"

    v1 = None
    v1_tipo = "comum"
    if friccoes:
        v1 = next((f["valor"] for f in friccoes if len(f["valor"]) < 20), friccoes[0]["valor"])
        if most_divisive_val and any(f["valor"] == most_divisive_val for f in friccoes):
            v1 = most_divisive_val
        v1_tipo = "friccao"
    elif diferencas:
        v1 = diferencas[0]["valor"]
        v1_tipo = "assimetria"
    elif em_comum:
        v1 = em_comum[0]
        v1_tipo = "comum"

    v2 = next((c for c in candidatos if c != v1), v1) if v1 else None
    v3 = next((c for c in candidatos if c not in (v1, v2)), v2 if v2 != v1 else v1) if v1 else None

    valor_outro = None
    if len(top5) >= 2:
        par = next((t for t in top5 if t.get("valor") != v3), None)
        valor_outro = par.get("valor") if par else None
    if not valor_outro:
        valor_outro = next((v for v in valores_outro if v != v3), None)
    vo = valor_outro if valor_outro else "o que o outro prioriza"

    perguntas = []

    tpl_episodio = (
        _pick(TEMPLATES_EPISODIO_FRICCAO, rng_gen)
        if v1_tipo == "friccao"
        else _pick(TEMPLATES_EPISODIO_ASSIMETRIA, rng_gen)
        if v1_tipo == "assimetria"
        else _pick(TEMPLATES_EPISODIO_COMUM, rng_gen)
    )
    pergunta_ep = tpl_episodio.replace("{v}", v1) if v1 else "O que vocês têm em comum em termos de prioridades?"
    por_que_ep = None
    if v1:
        if v1_tipo == "friccao":
            por_que_ep = f"Perguntamos isso porque {v1} apareceu muito alta para uma pessoa e bem mais baixa para a outra."
        elif v1_tipo == "assimetria":
            por_que_ep = f"Perguntamos isso porque {v1} é prioridade para um de vocês e não para o outro."
        else:
            por_que_ep = f"Perguntamos isso porque {v1} apareceu como prioridade comum relevante."
    perguntas.append({"slot": SLOT_EPISODIO, "pergunta": pergunta_ep, "por_que": por_que_ep})

    tpl_sign = _pick(TEMPLATES_SIGNIFICADO_NOVO, rng_gen)
    pergunta_sign = tpl_sign.replace("{v}", v2) if v2 else "O que um valor em comum significa para cada um de vocês?"
    v2_friccao_ou_diff = v2 and (
        any(f["valor"] == v2 for f in friccoes) or any(d["valor"] == v2 for d in diferencas)
    )
    por_que_sign = None
    if v2:
        if v2_friccao_ou_diff:
            por_que_sign = f"Perguntamos isso porque {v2} aparece de forma diferente para cada um."
        elif valor_ponte_val == v2:
            por_que_sign = f"Perguntamos isso porque {v2} pode funcionar como ponto de coordenação entre vocês."
        else:
            por_que_sign = f"Perguntamos isso porque {v2} aparece como prioridade comum relevante."
    perguntas.append({"slot": SLOT_SIGNIFICADO, "pergunta": pergunta_sign, "por_que": por_que_sign})

    alto_alinhamento = faixa == "alto" and len(friccoes) == 0 and len(diferencas) == 0
    if alto_alinhamento and v3:
        tpl_coord = _pick(TEMPLATES_COORDENACAO_ALTO, rng_gen)
        pergunta_coord = tpl_coord.replace("{v}", v3)
        por_que_coord = f"Perguntamos isso porque {v3} apareceu como prioridade comum relevante."
        perguntas.append({"slot": SLOT_COORDENACAO, "pergunta": pergunta_coord, "por_que": por_que_coord})
    else:
        opts = TEMPLATES_COORDENACAO_NOVO if valor_outro else [TEMPLATES_COORDENACAO_NOVO[0]]
        tpl_coord = _pick(opts, rng_gen)
        pergunta_coord = (
            tpl_coord.replace("{v3}", v3 or "").replace("{valor_outro}", vo)
            if v3
            else "Como vocês podem coordenar prioridades diferentes no dia a dia?"
        )
        por_que_coord = None
        if v3 and valor_outro:
            por_que_coord = f"Perguntamos isso porque {v3} e {vo} podem puxar vocês para direções diferentes."
        elif v3:
            por_que_coord = f"Perguntamos isso porque {v3} pode funcionar como ponto de coordenação entre vocês."
        perguntas.append({"slot": SLOT_COORDENACAO, "pergunta": pergunta_coord, "por_que": por_que_coord})

    return perguntas


def _qa_invariants(result: dict, label_a: str, label_b: str) -> None:
    """Checagens de invariantes (plano 2.12). Registra avisos em stderr."""
    issues = []
    for k in ('score_s2_weighted', 'score_s2_naive', 'score_s2_minrank'):
        v = result.get(k)
        if v is not None and (v < 0 or v > 100):
            issues.append(f"{k}={v} fora de [0,100]")
    cov = result.get('coverage_pair')
    if cov is not None and (cov < 0 or cov > 1):
        issues.append(f"coverage_pair={cov} fora de [0,1]")
    tc = result.get('tension_count')
    if tc is not None and tc > 5:
        issues.append(f"tension_count={tc} > 5")
    for k in ('score_spearman', 'score_s2_bt', 'score_kendall_tau'):
        v = result.get(k)
        if v is not None and (np.isnan(v) or np.isinf(v)):
            issues.append(f"{k} NaN/Inf")
    j8 = result.get('jaccard_top8')
    if j8 is not None and (np.isnan(j8) or np.isinf(j8)):
        issues.append("jaccard_top8 NaN/Inf")
    if issues:
        print(f"QA AVISO [{label_a} vs {label_b}]: {'; '.join(issues)}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description='S2 Test Pairs - testar algoritmos com pares específicos')
    parser.add_argument('--emails', type=str, help='Emails separados por vírgula: "a@x.com,b@y.com" (1 par) ou "a,b,c,d" (2 pares)')
    parser.add_argument('--n-pairs', type=int, default=0, help='Número de pares aleatórios (ignora --emails)')
    parser.add_argument('--min-comps', type=int, default=64, help='Mínimo de comparações por sessão (default 64)')
    parser.add_argument('--ranking', type=str, default='app', choices=['app', 'winrate'],
                        help='app=knockout top3+winrate (PLANO); winrate=apenas win-rate (igual API clusters, valores antigos)')
    parser.add_argument('--output', type=str, help='Salvar JSON em arquivo (ex: docs/s2_test_pairs_output.json)')
    parser.add_argument('--output-fixture', type=str, help='Salvar fixture para validação TS vs Python (ex: docs/s2_validate_fixture.json)')
    parser.add_argument('--debug', action='store_true', help='Incluir _diagnostics (score decomposition) no JSON')
    parser.add_argument('--shadow', action='store_true', help='Incluir shadow scores (top16_only, coverage_adj, spearman) no JSON para validação')
    parser.add_argument('--bt', action='store_true', help='Incluir score S2 Bradley-Terry (θ com ridge) como shadow score')
    parser.add_argument('--beta', type=float, default=10.0, help='β para Friction-Taxed: score - β*tension_mass (default 10)')
    args = parser.parse_args()
    if args.shadow:
        args.bt = True

    supabase = get_supabase()

    # Quando --emails: filtrar dados no servidor para só sessões dos usuários
    session_ids = None
    if args.emails:
        emails = [e.strip() for e in args.emails.split(',')]
        emails = emails[: (len(emails) // 2) * 2]
        user_ids = []
        for e in emails:
            uid = get_user_id_by_email(supabase, e)
            if uid:
                user_ids.append(uid)
        if user_ids:
            try:
                # Paginar: Supabase limita a 1000 linhas por query; sem paginação, sessões antigas podem ficar de fora
                all_sess = []
                offset = 0
                while True:
                    resp = (
                        supabase.table('value_sessions')
                        .select('id, user_id, created_at')
                        .in_('user_id', user_ids)
                        .range(offset, offset + 999)
                        .execute()
                    )
                    if not resp.data:
                        break
                    all_sess.extend(resp.data)
                    offset += 1000
                    if len(resp.data) < 1000:
                        break
                if all_sess:
                    session_ids = [r['id'] for r in all_sess]
            except Exception as ex:
                print(f'AVISO: não foi possível filtrar sessões por usuário: {ex}')

    df = load_data(supabase, session_ids=session_ids)
    if df.empty and session_ids:
        print('Nenhum dado encontrado para os emails informados.')
        return

    n_comp = df.groupby('session_id').size()
    sessions_ok = set(n_comp[n_comp >= args.min_comps].index)
    df = df[df['session_id'].isin(sessions_ok)]

    use_winrate_only = args.ranking == 'winrate'
    session_data = {}
    for sid, g in df.groupby('session_id'):
        pos, ranking_mode = compute_ranking(g, use_winrate_only=use_winrate_only)
        cov = compute_coverage(g)
        n = len(g)
        session_data[sid] = {'pos': pos, 'covered': cov, 'n_comp': n, 'ranking_mode': ranking_mode}

    # Mapear session_id -> user_id e session_created_at
    sess_df = df[['session_id', 'user_id', 'session_created_at']].drop_duplicates()
    session_to_user = dict(zip(sess_df['session_id'], sess_df['user_id']))
    # PLANO 4.1: "última sessão do criador (a mais recente com 64+ comparações)"
    session_created = {}
    for _, row in sess_df.iterrows():
        session_created[row['session_id']] = pd.to_datetime(row['session_created_at'], errors='coerce') or pd.Timestamp.min

    user_to_email = {}
    if args.emails:
        emails = [e.strip() for e in args.emails.split(',')]
        if len(emails) % 2 != 0:
            print('AVISO: número ímpar de emails; último ignorado.')
            emails = emails[: (len(emails) // 2) * 2]
        for e in emails:
            uid = get_user_id_by_email(supabase, e)
            if uid:
                user_to_email[uid] = e
            else:
                print(f'AVISO: email não encontrado: {e}')

    pairs_to_run = []

    if args.n_pairs > 0:
        # Pares aleatórios
        user_sessions = {}
        for sid, data in session_data.items():
            uid = session_to_user.get(sid)
            if uid:
                if uid not in user_sessions or session_created[sid] > session_created[user_sessions[uid]]:
                    user_sessions[uid] = sid

        users = list(user_sessions.keys())
        all_pairs = list(combinations(users, 2))
        if len(all_pairs) < args.n_pairs:
            pairs_to_run = [(user_sessions[a], user_sessions[b]) for a, b in all_pairs]
        else:
            idx = np.random.choice(len(all_pairs), args.n_pairs, replace=False)
            pairs_to_run = [(user_sessions[all_pairs[i][0]], user_sessions[all_pairs[i][1]]) for i in idx]
        # Buscar emails para exibição
        uids = set()
        for s1, s2 in pairs_to_run:
            uids.add(session_to_user[s1])
            uids.add(session_to_user[s2])
        try:
            resp = supabase.rpc('get_emails_by_user_ids', {'p_ids': list(uids)}).execute()
            if resp.data:
                for r in resp.data:
                    user_to_email[r.get('user_id') or r.get('id')] = r.get('email') or '?'
        except Exception as e:
            print(f'AVISO: não foi possível carregar emails: {e}')
        print(f'Pares aleatórios: {len(pairs_to_run)} (min {args.min_comps} comps/sessão)')
    elif args.emails:
        emails = [e.strip() for e in args.emails.split(',')]
        emails = emails[: (len(emails) // 2) * 2]
        for i in range(0, len(emails), 2):
            e1, e2 = emails[i], emails[i + 1]
            u1 = get_user_id_by_email(supabase, e1)
            u2 = get_user_id_by_email(supabase, e2)
            if not u1:
                print(f'ERRO: usuário não encontrado: {e1}')
                continue
            if not u2:
                print(f'ERRO: usuário não encontrado: {e2}')
                continue
            s1 = None
            s2 = None
            for sid in sessions_ok:
                uid = session_to_user.get(sid)
                if uid == u1 and (s1 is None or session_created[sid] > session_created[s1]):
                    s1 = sid
                if uid == u2 and (s2 is None or session_created[sid] > session_created[s2]):
                    s2 = sid
            if s1 is None:
                print(f'ERRO: nenhuma sessão com >= {args.min_comps} comps para {e1}')
                continue
            if s2 is None:
                print(f'ERRO: nenhuma sessão com >= {args.min_comps} comps para {e2}')
                continue
            pairs_to_run.append((s1, s2))
        print(f'Pares por email: {len(pairs_to_run)}')
    else:
        print('Use --emails "a@x.com,b@y.com" ou --n-pairs 5')
        return

    if not pairs_to_run:
        print('Nenhum par para processar.')
        return

    results = []
    header = f'{"Email A":<30} {"Email B":<30} {"S2 (main)":>8} {"S2 naive":>8} {"S2 minrank":>8}'
    if args.bt:
        header += f' {"S2 BT":>8}'
    header += f' {"cov":>5}'
    if args.shadow:
        header += f' {"Spearman":>8} {"Jacc8%":>7} {"Ensemble":>8} {"Cons":>5}'
    sep_len = len(header)
    print('\n' + '=' * sep_len)
    print(header)
    print('=' * sep_len)

    for s1, s2 in pairs_to_run:
        d1, d2 = session_data[s1], session_data[s2]
        cov_a, cov_b = d1['covered'], d2['covered']

        sw, cov, diag = _compute_s2_weighted_decomposition(d1['pos'], d2['pos'], cov_a, cov_b)
        sn, _ = compute_s2_naive(d1['pos'], d2['pos'], cov_a, cov_b)
        sm, _ = compute_s2_minrank(d1['pos'], d2['pos'], cov_a, cov_b)

        u1 = session_to_user.get(s1, '?')
        u2 = session_to_user.get(s2, '?')
        label_a = user_to_email.get(u1, str(u1)[:8] + '...') if isinstance(u1, str) else '?'
        label_b = user_to_email.get(u2, str(u2)[:8] + '...') if isinstance(u2, str) else '?'

        sw100 = sw * 100
        sn100 = sn * 100
        sm100 = sm * 100

        g1 = df[df['session_id'] == s1]
        g2 = df[df['session_id'] == s2]

        theta_a, theta_b = None, None
        sbt100 = None
        if args.bt:
            theta_a, ok_a = fit_bradley_terry_session(g1)
            theta_b, ok_b = fit_bradley_terry_session(g2)
            if ok_a and ok_b:
                sbt100 = compute_s2_bt(theta_a, theta_b)
            else:
                theta_a, theta_b = None, None
            if sbt100 is None:
                sbt100 = sw100

        v_star, _, _, n_vs = _get_rank_structures(d1['pos'], d2['pos'], cov_a, cov_b)
        n_v_star = n_vs if v_star else 0
        n_missing_a = 48 - len(cov_a)
        n_missing_b = 48 - len(cov_b)

        em_comum, diferencas, friccoes = compute_blocks_m3(d1['pos'], d2['pos'], cov_a, cov_b)
        score_a_to_b, score_b_to_a = compute_s2_asymmetric_rank_overlap(d1['pos'], d2['pos'])
        seed = _stable_seed(str(s1), str(s2))

        # Relatório parcial para compute_perguntas (most_divisive, top5, valor_ponte, faixa)
        partial_report = {
            "score_s2_weighted": sw100,
            "faixa": _get_faixa(sw100),
            "em_comum": em_comum,
            "friccoes": friccoes,
            "diferencas": diferencas,
        }
        if diag and diag.get("contributions"):
            contribs = diag["contributions"]
            top5_wd = sorted(contribs, key=lambda x: -x[1])[:5]
            partial_report["top5_negative_contributions"] = [
                {"valor": v, "wd": round(wd, 4)} for v, wd, *_ in top5_wd
            ]
            if top5_wd:
                v_div = top5_wd[0][0]
                partial_report["most_divisive_value"] = {
                    "valor": v_div,
                    "pos_a": d1["pos"].get(v_div),
                    "pos_b": d2["pos"].get(v_div),
                }
        else:
            partial_report["top5_negative_contributions"] = []
        valor_ponte = compute_valor_ponte(em_comum, friccoes, diferencas)
        if valor_ponte:
            partial_report["valor_ponte"] = valor_ponte

        perguntas = compute_perguntas(em_comum, diferencas, friccoes, seed, report=partial_report)
        cluster_cpi_a = compute_cluster_cpi(d1['pos'])
        cluster_cpi_b = compute_cluster_cpi(d2['pos'])

        line = f'{label_a:<30} {label_b:<30} {sw100:>8.1f} {sn100:>8.1f} {sm100:>8.1f}'
        if args.bt:
            line += f' {sbt100:>8.1f}' if sbt100 is not None else '      —'
        line += f' {cov:>5.2f}'

        coverage_a = len(cov_a) / 48.0
        coverage_b = len(cov_b) / 48.0
        score_adj = _shrinkage_by_coverage(sw100, cov)

        tension_mass, tension_count = 0.0, len(friccoes)
        if diag:
            tension_mass, tension_count = compute_tension_index(diag['contributions'], friccoes)
        score_friction_taxed = max(0.0, sw100 - args.beta * tension_mass)
        score_friction_taxed_beta10 = max(0.0, sw100 - 10.0 * tension_mass)  # auditoria rápida; β só shadow até Bloco 0
        delta_paradox = sw100 - sm100
        theta_overlap = None
        if theta_a is not None and theta_b is not None:
            theta_overlap = compute_s2_asymmetric_theta_overlap(theta_a, theta_b)

        min_exp_a, p25_a = compute_exposure_stats(g1)
        min_exp_b, p25_b = compute_exposure_stats(g2)

        n_a = max(d1["pos"].values(), default=0)
        n_b = max(d2["pos"].values(), default=0)
        v_star_set = v_star if v_star is not None else set()
        baixo_em_comum = compute_baixo_em_comum(d1["pos"], d2["pos"], v_star_set, n_a, n_b)

        result = {
            'email_a': label_a,
            'email_b': label_b,
            'session_a_id': str(s1),
            'session_b_id': str(s2),
            'score_s2_weighted': round(sw100, 2),
            'score_s2_naive': round(sn100, 2),
            'score_s2_minrank': round(sm100, 2),
            'coverage_pair': round(cov, 3),
            'coverage_a': round(coverage_a, 3),
            'coverage_b': round(coverage_b, 3),
            'score_adj': round(score_adj, 2),
            'tension_mass': round(tension_mass, 4),
            'tension_count': tension_count,
            'score_friction_taxed': round(score_friction_taxed, 2),
            'score_friction_taxed_beta10': round(score_friction_taxed_beta10, 2),
            'delta_paradox': round(delta_paradox, 2),
            'score_a_to_b': round(score_a_to_b * 100, 2),
            'score_b_to_a': round(score_b_to_a * 100, 2),
            'n_v_star': n_v_star,
            'n_missing_a': n_missing_a,
            'n_missing_b': n_missing_b,
            'n_comp_a': d1['n_comp'],
            'n_comp_b': d2['n_comp'],
            'ranking_mode': d1['ranking_mode'] if d1['ranking_mode'] == d2['ranking_mode'] else 'mixed',
            'ranking_mode_a': d1['ranking_mode'],
            'ranking_mode_b': d2['ranking_mode'],
            'cluster_cpi_a': {k: round(v, 3) for k, v in cluster_cpi_a.items()},
            'cluster_cpi_b': {k: round(v, 3) for k, v in cluster_cpi_b.items()},
            'em_comum': em_comum,
            'diferencas': [{'valor': d['valor'], 'quem_prioriza': d['quem_prioriza']} for d in diferencas],
            'friccoes': [{'valor': f['valor'], 'pos_a': f['pos_a'], 'pos_b': f['pos_b'], 'quem_prioriza': f.get('quem_prioriza')} for f in friccoes],
            'perguntas': perguntas,
            'min_exposures_a': min_exp_a,
            'min_exposures_b': min_exp_b,
            'p25_exposures_a': round(p25_a, 2),
            'p25_exposures_b': round(p25_b, 2),
        }
        if baixo_em_comum:
            result['baixo_em_comum'] = baixo_em_comum
        if diag:
            contribs = diag['contributions']
            top5_wd = sorted(contribs, key=lambda x: -x[1])[:5]
            result['top5_negative_contributions'] = [
                {'valor': v, 'wd': round(wd, 4), 'rank_diff': rd, 'w': round(w, 4), 'mean_rank': round(mr, 2)}
                for v, wd, rd, w, mr in top5_wd
            ]
            if top5_wd:
                v_div = top5_wd[0][0]
                result['most_divisive_value'] = {
                    'valor': v_div,
                    'weighted_distance': round(top5_wd[0][1], 4),
                    'rank_diff': top5_wd[0][2],
                    'pos_a': d1['pos'].get(v_div),
                    'pos_b': d2['pos'].get(v_div),
                }
        else:
            result['top5_negative_contributions'] = []
        if args.bt:
            result['score_s2_bt'] = round(sbt100, 2) if sbt100 is not None else None
            if sbt100 is not None:
                result['bt_divergence'] = round(abs(sw100 - sbt100), 2)
        if theta_overlap is not None:
            result['score_a_to_b_theta'] = round(theta_overlap[0] * 100, 2)
            result['score_b_to_a_theta'] = round(theta_overlap[1] * 100, 2)
        if args.shadow:
            st16, _ = compute_s2_top16_only(d1['pos'], d2['pos'], cov_a, cov_b)
            sp, _ = compute_spearman(d1['pos'], d2['pos'], cov_a, cov_b)
            kt, _ = compute_kendall_tau(d1['pos'], d2['pos'], cov_a, cov_b)
            result['score_s2_top16_only'] = round(st16 * 100, 2)
            result['score_s2_coverage_adj'] = round(sw * (cov ** 0.5) * 100, 2)
            # Escala 0-100: (rho+1)/2*100, normalizada para facilitar leitura (sem equivalência conceitual ao S2)
            result['score_spearman'] = round((sp + 1) / 2 * 100, 2)
            result['score_kendall_tau'] = round(kt, 4)
            result['jaccard_top8'] = round(compute_jaccard_topk(d1['pos'], d2['pos'], k=8), 4)
            result['jaccard_top16'] = round(compute_jaccard_topk(d1['pos'], d2['pos'], k=16), 4)
            result['consistency_a'] = round(compute_consistency_score(g1, d1['pos']), 4)
            result['consistency_b'] = round(compute_consistency_score(g2, d2['pos']), 4)
            # min_exposures/p25 já computados sempre (P3)
            if diag:
                mass_top10, dispersion_wd = compute_decomposition_metrics(diag['contributions'], diag['total_w'])
                result['mass_top10'] = round(mass_top10, 4)
                result['dispersion_wd'] = round(dispersion_wd, 4)
            if theta_a is not None and theta_b is not None:
                sbt_w = compute_s2_bt_weighted(theta_a, theta_b, d1['pos'], d2['pos'], cov_a, cov_b)
                result['score_s2_bt_weighted'] = round(sbt_w, 2) if sbt_w is not None else None
                if sbt100 is not None:
                    result['score_ensemble'] = round(0.6 * sw100 + 0.4 * sbt100, 2)
        if args.debug and diag:
            contribs = diag['contributions']
            total_w = diag['total_w']
            top5_rank_diff = sorted(contribs, key=lambda x: -x[2])[:5]
            mass_top8 = sum(x[3] for x in contribs if x[4] <= 8) / total_w if total_w > 0 else 0
            mass_top16 = sum(x[3] for x in contribs if x[4] <= 16) / total_w if total_w > 0 else 0
            result['_diagnostics'] = {
                'top5_rank_differences': [{'valor': v, 'rank_diff': rd} for v, _, rd, _, _ in top5_rank_diff],
                'mass_in_top8': round(mass_top8, 4),
                'mass_in_top16': round(mass_top16, 4),
            }
        if args.shadow:
            line += f' {result.get("score_spearman") or 0:>8.1f} {(100 * (result.get("jaccard_top8") or 0)):>6.1f}% {result.get("score_ensemble") or 0:>8.1f} {(result.get("consistency_a") or 0):>5.2f}'
        # QA invariantes (conforme plano 2.12)
        _qa_invariants(result, label_a, label_b)
        print(line)
        results.append(result)

    print('=' * sep_len)
    leg = 'Legenda: S2 (main)=ponderado por media; naive=distancia media; minrank=peso por posicao minima.'
    if args.bt:
        leg += ' S2 BT=correlacao Pearson entre theta (Bradley-Terry com ridge).'
    if args.shadow:
        leg += ' Spearman=(rho+1)/2*100 (0-100); Jacc8%=Jaccard top-8*100; Ensemble=0.6*main+0.4*BT; Cons=consistencia sessao A.'
    print('\n' + leg)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump({'pairs': results}, f, indent=2)
        print(f'\nResultado salvo em {out_path}')

    if args.output_fixture and results and pairs_to_run:
        s1, s2 = pairs_to_run[0]
        g1 = df[df['session_id'] == s1]
        g2 = df[df['session_id'] == s2]
        r = results[0]

        def comps_to_list(g):
            id_col = 'id_x' if 'id_x' in g.columns else 'id'
            rows = g.sort_values(['created_at', id_col]).to_dict('records')
            return [
                {
                    'id': str(row[id_col]),
                    'value_a': row['value_a'],
                    'value_b': row['value_b'],
                    'chosen_value': row['chosen_value'],
                    'created_at': row['created_at'],
                    'comparison_time_ms': row.get('comparison_time_ms'),
                    'trial_index': row.get('trial_index'),
                }
                for row in rows
            ]

        py_report = {
            'score_s2_weighted': r.get('score_s2_weighted'),
            'coverage_pair': r.get('coverage_pair'),
            'em_comum': r.get('em_comum', []),
            'diferencas': [{'valor': d['valor'], 'quem_prioriza': d['quem_prioriza']} for d in r.get('diferencas', [])],
            'friccoes': [{'valor': f['valor'], 'pos_a': f['pos_a'], 'pos_b': f['pos_b'], 'quem_prioriza': f.get('quem_prioriza')} for f in r.get('friccoes', [])],
        }
        if r.get('score_s2_naive') is not None:
            py_report['score_s2_naive'] = r.get('score_s2_naive')
        if r.get('score_spearman') is not None:
            py_report['score_spearman'] = r.get('score_spearman')
        if r.get('score_kendall_tau') is not None:
            py_report['score_kendall_tau'] = r.get('score_kendall_tau')
        if r.get('jaccard_top8') is not None:
            py_report['jaccard_top8'] = r.get('jaccard_top8')
        if r.get('perguntas'):
            py_report['perguntas'] = r.get('perguntas')
        fixture = {
            'session_a_id': str(s1),
            'session_b_id': str(s2),
            'comparisons_a': comps_to_list(g1),
            'comparisons_b': comps_to_list(g2),
            'python_report': py_report,
        }
        out_path = Path(args.output_fixture)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, 'w', encoding='utf-8') as f:
            json.dump(fixture, f, indent=2, ensure_ascii=False)
        print(f'\nFixture para validação TS salvo em {out_path}')


if __name__ == '__main__':
    main()
