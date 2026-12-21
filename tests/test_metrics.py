from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import metrics as M
from src.modeling.municipal import faixa_risco, p_abaixo, sigma_hetero


def test_limiar_capacidade_sinaliza_fracao_pedida():
    rng = np.random.default_rng(0)
    p, w = rng.uniform(size=10_000), rng.uniform(0.5, 2, 10_000)
    lim = M.limiar_capacidade(p, w, 0.3)
    frac = np.average(p >= lim, weights=w)
    assert abs(frac - 0.3) < 0.01


def test_bootstrap_cluster_contem_estimativa():
    rng = np.random.default_rng(0)
    n = 4000
    g = np.repeat(np.arange(80), 50)
    p = rng.uniform(size=n)
    y = (rng.uniform(size=n) < p).astype(int)
    r = M.bootstrap_cluster(y, p, np.ones(n), g, reps=60, seed=0)
    assert r["ic95_inf"] <= r["estimativa"] <= r["ic95_sup"]


def test_bootstrap_diferenca_pareada_de_modelo_igual_e_zero():
    rng = np.random.default_rng(0)
    p = rng.uniform(size=1000)
    y = (rng.uniform(size=1000) < p).astype(int)
    r = M.bootstrap_cluster(y, p, np.ones(1000), np.arange(1000) // 10, 30, 0, p_ref=p)
    assert r["estimativa"] == 0 and r["ic95_inf"] == 0 and r["ic95_sup"] == 0


def test_por_subgrupo_reporta_vies():
    df = pd.DataFrame({"y": [0, 1] * 2000, "p": [0.2, 0.8] * 2000, "w": 1.0, "g": ["a"] * 4000})
    t = M.por_subgrupo(df, "y", "p", "w", "g", 0.5)
    assert abs(t["vies_calibracao_pp"].iat[0]) < 1e-9 and t["roc_auc"].iat[0] == 1.0


def test_matriz_confusao_ponderada_bate_com_sklearn():
    from sklearn.metrics import accuracy_score, confusion_matrix, recall_score

    rng = np.random.default_rng(1)
    n = 5000
    p, w = rng.uniform(size=n), rng.uniform(0.5, 3, n)
    y = (rng.uniform(size=n) < p).astype(int)
    mc = M.matriz_confusao(y, p, w, 0.6)
    vn, fp, fn, vp = confusion_matrix(y, p >= 0.6, sample_weight=w).ravel()
    assert np.allclose([mc["vp"], mc["fp"], mc["fn"], mc["vn"]], [vp, fp, fn, vn])
    assert np.isclose(mc["total"], w.sum())
    assert np.isclose(mc["acuracia"], accuracy_score(y, p >= 0.6, sample_weight=w))
    assert np.isclose(mc["especificidade"], recall_score(y, p >= 0.6, pos_label=0, sample_weight=w))
    r = M.classificacao(y, p, w, 0.6)
    assert np.isclose(r["recall"], mc["recall"]) and np.isclose(r["precisao"], mc["precisao"])


def test_matriz_confusao_conta_alunos_e_nao_linhas():
    # Uma linha com peso 10 vale 10 alunos: duplicar a linha com metade do peso não muda nada.
    y, p = np.array([1, 0]), np.array([0.9, 0.1])
    a = M.matriz_confusao(y, p, np.array([10.0, 4.0]), 0.5)
    b = M.matriz_confusao(np.repeat(y, 2), np.repeat(p, 2), np.array([5.0, 5.0, 2.0, 2.0]), 0.5)
    assert all(np.isclose(a[k], b[k]) for k in ("vp", "fp", "fn", "vn"))


def test_tabela_limiares_usa_referencia_e_e_monotona():
    rng = np.random.default_rng(2)
    p_ref, p = rng.uniform(size=8000), rng.uniform(size=4000)
    y = (rng.uniform(size=4000) < p).astype(int)
    caps = [0.1, 0.3, 0.5]
    t = M.tabela_limiares(y, p, np.ones(4000), caps, p_ref=p_ref, w_ref=np.ones(8000))
    lim_ref = [M.limiar_capacidade(p_ref, np.ones(8000), c) for c in caps]
    assert np.allclose(t["limiar"], lim_ref)  # limiar vem da referência (treino), não do teste
    assert t["recall"].is_monotonic_increasing and t["especificidade"].is_monotonic_decreasing


def test_sigma_hetero_recupera_ruido_de_amostra_pequena():
    rng = np.random.default_rng(0)
    n = rng.integers(10, 2000, 20_000)
    resid = rng.normal(0, np.sqrt(4 + 900 / n))
    a, b = sigma_hetero(resid, n)
    assert 2 < a < 6 and 700 < b < 1100


def test_p_abaixo_monotona_na_meta():
    z = np.random.default_rng(0).normal(size=5000)
    p = p_abaixo(np.array([40, 50, 60]), np.full(3, 50.0), np.full(3, 5.0), z)
    assert p[0] < p[1] < p[2] and abs(p[1] - 0.5) < 0.03


def test_faixa_risco():
    assert list(faixa_risco(np.array([0.1, 0.3, 0.6, 0.9]))) == ["baixo", "moderado", "alto", "critico"]
