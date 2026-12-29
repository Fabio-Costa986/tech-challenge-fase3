"""Métricas ponderadas pelo peso amostral, limiar operacional e intervalos por bootstrap por cluster.

Por que bootstrap por MUNICÍPIO: alunos do mesmo município não são observações independentes.
Reamostrar alunos subestimaria a variância (IC estreito demais). Reamostramos municípios inteiros.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def limiar_capacidade(proba: np.ndarray, w: np.ndarray, capacidade: float) -> float:
    """Limiar que sinaliza `capacidade` (fração ponderada) dos alunos de maior risco."""
    order = np.argsort(-proba)
    cw = np.cumsum(w[order]) / w.sum()
    k = int(np.searchsorted(cw, capacidade))
    return float(proba[order][min(k, len(order) - 1)])


def ece(y: np.ndarray, p: np.ndarray, w: np.ndarray, bins: int = 15) -> float:
    """Expected Calibration Error ponderado (bins de quantis)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    tot = w.sum()
    err = 0.0
    for b in range(len(edges) - 1):
        m = idx == b
        if m.any():
            wb = w[m]
            err += wb.sum() / tot * abs(np.average(y[m], weights=wb) - np.average(p[m], weights=wb))
    return float(err)


def curva_calibracao_ponderada(y: np.ndarray, p: np.ndarray, w: np.ndarray, bins: int = 12):
    """(prevista, observada) por bin de quantil ponderado. Indispensável no grão comprimido: sem o peso,
    cada escola contribui uma linha positiva e uma negativa e a 'frequência observada' tende a 0,5."""
    ordem = np.argsort(p)
    cum = np.cumsum(w[ordem]) / w.sum()
    idx = np.empty(len(p), dtype=int)
    idx[ordem] = np.minimum((cum * bins).astype(int), bins - 1)
    prev, obs = [], []
    for b in range(bins):
        m = idx == b
        if m.any():
            prev.append(np.average(p[m], weights=w[m]))
            obs.append(np.average(y[m], weights=w[m]))
    return np.array(prev), np.array(obs)


def classificacao(y: np.ndarray, p: np.ndarray, w: np.ndarray, limiar: float) -> dict[str, float]:
    yhat = (p >= limiar).astype(int)
    prevalencia = float(np.average(y, weights=w))
    flagged = float(np.average(yhat, weights=w))
    prec = precision_score(y, yhat, sample_weight=w, zero_division=0)
    mc = matriz_confusao(y, p, w, limiar)
    return {
        "roc_auc": roc_auc_score(y, p, sample_weight=w),
        "pr_auc": average_precision_score(y, p, sample_weight=w),
        "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), sample_weight=w),
        "brier": brier_score_loss(y, p, sample_weight=w),
        "ece": ece(y, p, w),
        "limiar": limiar,
        "prevalencia": prevalencia,
        "fracao_sinalizada": flagged,
        "precisao": prec,
        "recall": recall_score(y, yhat, sample_weight=w, zero_division=0),
        "f1": f1_score(y, yhat, sample_weight=w, zero_division=0),
        "especificidade": mc["especificidade"],
        "acuracia": mc["acuracia"],
        "acuracia_balanceada": balanced_accuracy_score(y, yhat, sample_weight=w),
        "lift": prec / prevalencia if prevalencia else np.nan,
    }


def matriz_confusao(y: np.ndarray, p: np.ndarray, w: np.ndarray, limiar: float) -> dict[str, float]:
    """Matriz de confusão PONDERADA (alunos estimados pelo peso amostral) no limiar dado.

    Positivo = não alfabetizado; "previsto positivo" = sinalizado para intervenção (p >= limiar).
    No grão comprimido cada linha representa vários alunos: contar linhas distorceria a matriz."""
    y = np.asarray(y).astype(bool)
    yhat = np.asarray(p) >= limiar
    w = np.asarray(w, dtype=float)
    vp, fp = float(w[y & yhat].sum()), float(w[~y & yhat].sum())
    fn, vn = float(w[y & ~yhat].sum()), float(w[~y & ~yhat].sum())
    tot = vp + fp + fn + vn

    def razao(a: float, b: float) -> float:
        return a / b if b else float("nan")

    return {
        "limiar": float(limiar), "vp": vp, "fp": fp, "fn": fn, "vn": vn, "total": tot,
        "recall": razao(vp, vp + fn), "especificidade": razao(vn, vn + fp),
        "precisao": razao(vp, vp + fp), "valor_preditivo_negativo": razao(vn, vn + fn),
        "acuracia": razao(vp + vn, tot), "taxa_falso_positivo": razao(fp, fp + vn),
        "taxa_falso_negativo": razao(fn, fn + vp),
    }


def tabela_limiares(y: np.ndarray, p: np.ndarray, w: np.ndarray, capacidades,
                    p_ref: np.ndarray | None = None, w_ref: np.ndarray | None = None) -> pd.DataFrame:
    """Compromisso precisão x recall por capacidade de intervenção (fração de alunos sinalizados).

    Sem vazamento: o limiar de cada capacidade é calculado em (p_ref, w_ref), as predições OOF do
    TREINO, e só então aplicado ao teste (y, p, w). Sem referência, usa o próprio conjunto
    (descritivo, não serve para escolher o limiar)."""
    p_ref = p if p_ref is None else p_ref
    w_ref = w if w_ref is None else w_ref
    prevalencia = float(np.average(y, weights=w))
    linhas = []
    for cap in capacidades:
        limiar = limiar_capacidade(np.asarray(p_ref), np.asarray(w_ref), cap)
        mc = matriz_confusao(y, p, w, limiar)
        f1 = 2 * mc["precisao"] * mc["recall"] / (mc["precisao"] + mc["recall"]) if mc["vp"] else 0.0
        linhas.append({
            "capacidade": cap, "limiar": limiar, "fracao_sinalizada": (mc["vp"] + mc["fp"]) / mc["total"],
            "precisao": mc["precisao"], "recall": mc["recall"], "especificidade": mc["especificidade"],
            "f1": f1, "acuracia": mc["acuracia"],
            "lift": mc["precisao"] / prevalencia if prevalencia else float("nan"),
            "vp": mc["vp"], "fp": mc["fp"], "fn": mc["fn"], "vn": mc["vn"],
        })
    return pd.DataFrame(linhas)


def corr_ponderada(x, y, w) -> float:
    """Correlação de Pearson ponderada (NaN se uma das variáveis não varia)."""
    x, y, w = (np.asarray(v, dtype=float) for v in (x, y, w))
    dx, dy = x - np.average(x, weights=w), y - np.average(y, weights=w)
    den = np.sqrt(np.average(dx**2, weights=w) * np.average(dy**2, weights=w))
    return float(np.average(dx * dy, weights=w) / den) if den > 0 else float("nan")


def auc_oraculo(y: np.ndarray, w: np.ndarray, grupos, n: np.ndarray | None = None,
                sem_o_proprio: bool = False) -> float:
    """AUC de um 'oráculo' que conhece a taxa REAL do grupo (escola, município) e nada mais.

    Vazamento proposital: o escore de cada aluno é a taxa ponderada do alvo no seu grupo. Alunos do mesmo grupo
    recebem o mesmo escore, então esta AUC é o teto de qualquer modelo cujas features só variam entre grupos.
    Com o próprio aluno na taxa, o teto é otimista (o escore contém o rótulo); sem ele (leave-one-out), é
    conservador. O teto verdadeiro fica entre os dois.

    No grão comprimido cada linha representa `n` alunos com o mesmo desfecho e peso total `w`: o peso de cada
    aluno é aproximado por w / n. Sem o próprio aluno, um grupo de um aluno só recebe a taxa geral."""
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    codigos = pd.factorize(np.asarray(grupos))[0]
    if (codigos < 0).any():
        raise ValueError("auc_oraculo: há linhas sem grupo")
    soma_yw = np.bincount(codigos, weights=w * y)
    soma_w = np.bincount(codigos, weights=w)
    if not sem_o_proprio:
        escore = soma_yw[codigos] / soma_w[codigos]
    else:
        wi = w / (np.asarray(n, dtype=float) if n is not None else 1.0)
        resto = soma_w[codigos] - wi
        ok = resto > 1e-9 * soma_w[codigos]
        geral = float(soma_yw.sum() / soma_w.sum())
        escore = np.where(ok, (soma_yw[codigos] - wi * y) / np.where(ok, resto, 1.0), geral)
    return float(roc_auc_score(y, escore, sample_weight=w))


def bootstrap_cluster(y: np.ndarray, p: np.ndarray, w: np.ndarray, groups: np.ndarray, reps: int,
                      seed: int, metric=roc_auc_score, p_ref: np.ndarray | None = None) -> dict:
    """IC 95% por bootstrap de clusters. Com p_ref, devolve o IC da DIFERENÇA pareada
    metric(p) - metric(p_ref) (mesmas reamostras para os dois modelos)."""
    rng = np.random.default_rng(seed)
    codes, uniq = pd.factorize(groups)
    idx_by_group = pd.Series(np.arange(len(y))).groupby(codes).indices
    keys = np.arange(len(uniq))
    stats = []
    for _ in range(reps):
        sample = rng.choice(keys, size=len(keys), replace=True)
        idx = np.concatenate([idx_by_group[k] for k in sample])
        try:
            v = metric(y[idx], p[idx], sample_weight=w[idx])
            if p_ref is not None:
                v -= metric(y[idx], p_ref[idx], sample_weight=w[idx])
        except ValueError:
            continue
        stats.append(v)
    arr = np.asarray(stats)
    point = metric(y, p, sample_weight=w) - (metric(y, p_ref, sample_weight=w) if p_ref is not None else 0)
    return {"estimativa": float(point), "ic95_inf": float(np.percentile(arr, 2.5)),
            "ic95_sup": float(np.percentile(arr, 97.5)), "reps": len(arr)}


def por_subgrupo(df: pd.DataFrame, y: str, p: str, w: str, coluna: str, limiar: float,
                 minimo: int = 2000, n: str | None = "n_alunos") -> pd.DataFrame:
    """Desempenho e calibração por subgrupo (equidade): AUC, recall no limiar e viés de calibração.

    `minimo` conta ALUNOS (coluna `n` do grão comprimido), não linhas."""
    rows = []
    for nivel, g in df.groupby(coluna, observed=True):
        n_alunos = int(g[n].sum()) if n and n in g else len(g)
        if n_alunos < minimo or g[y].nunique() < 2:
            continue
        yy, pp, ww = g[y].to_numpy(), g[p].to_numpy(), g[w].to_numpy()
        yhat = pp >= limiar
        rows.append({
            coluna: nivel,
            "n_alunos": n_alunos,
            "n_municipios": g["id_municipio"].nunique() if "id_municipio" in g else None,
            "taxa_nao_alfab_obs": np.average(yy, weights=ww),
            "taxa_nao_alfab_prevista": np.average(pp, weights=ww),
            "roc_auc": roc_auc_score(yy, pp, sample_weight=ww),
            "recall_no_limiar": recall_score(yy, yhat, sample_weight=ww, zero_division=0),
            "fracao_sinalizada": np.average(yhat, weights=ww),
        })
    out = pd.DataFrame(rows)
    if not out.empty:
        out["vies_calibracao_pp"] = 100 * (out["taxa_nao_alfab_prevista"] - out["taxa_nao_alfab_obs"])
    return out
