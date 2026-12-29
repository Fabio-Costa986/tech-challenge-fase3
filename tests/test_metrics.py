from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.evaluation import metrics as M
from src.modeling.municipal import (
    _sigma,
    cobertura_validacao_cruzada,
    faixa_risco,
    p_abaixo,
    p_meta_por_residuos,
    sigma_hetero,
)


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


def _alunos_e_grao_comprimido(seed: int = 3):
    """Alunos individuais (peso igual dentro de cada escola x desfecho) e o mesmo dado no grão comprimido."""
    rng = np.random.default_rng(seed)
    n = 3000
    escola = rng.integers(0, 120, n)
    y = (rng.uniform(size=n) < 0.2 + 0.6 * (escola % 7) / 6).astype(int)
    peso_celula = rng.uniform(0.5, 2.0, (120, 2))
    alunos = pd.DataFrame({"escola": escola, "y": y, "w": peso_celula[escola, y]})
    comp = alunos.groupby(["escola", "y"], as_index=False).agg(w=("w", "sum"), n=("w", "size"))
    return alunos, comp


def test_auc_oraculo_usa_a_taxa_ponderada_do_grupo():
    alunos, _ = _alunos_e_grao_comprimido()
    taxa = alunos.assign(yw=alunos["y"] * alunos["w"]).groupby("escola")[["yw", "w"]].transform("sum")
    esperado = roc_auc_score(alunos["y"], taxa["yw"] / taxa["w"], sample_weight=alunos["w"])
    assert np.isclose(M.auc_oraculo(alunos["y"], alunos["w"], alunos["escola"]), esperado)


def test_auc_oraculo_no_grao_comprimido_equivale_ao_de_alunos():
    alunos, comp = _alunos_e_grao_comprimido()
    for sem in (False, True):
        a = M.auc_oraculo(alunos["y"], alunos["w"], alunos["escola"], sem_o_proprio=sem)
        b = M.auc_oraculo(comp["y"], comp["w"], comp["escola"], n=comp["n"], sem_o_proprio=sem)
        assert np.isclose(a, b)


def test_auc_oraculo_sem_o_proprio_aluno_e_mais_conservador():
    alunos, _ = _alunos_e_grao_comprimido()
    com = M.auc_oraculo(alunos["y"], alunos["w"], alunos["escola"])
    sem = M.auc_oraculo(alunos["y"], alunos["w"], alunos["escola"], sem_o_proprio=True)
    assert 0.5 < sem < com


def test_auc_oraculo_grupo_de_um_aluno_recebe_a_taxa_geral():
    # Sem o próprio aluno, o grupo "c" (um aluno só) não tem informação: recebe a taxa geral, 0,5.
    y, w, g = np.array([1, 0, 1, 0, 1]), np.ones(5), np.array(["a", "a", "b", "b", "c"])
    assert np.isclose(M.auc_oraculo(y, w, g, sem_o_proprio=True), roc_auc_score(y, [0, 1, 0, 1, 0.6]))


def test_p_meta_por_residuos_e_a_regra_do_radar():
    rng = np.random.default_rng(4)
    n = rng.integers(10, 800, 3000).astype(float)
    yhat = rng.uniform(30, 80, 3000)
    y = yhat + rng.normal(0, np.sqrt(9 + 900 / n))
    idx, meta = np.arange(0, 3000, 7), rng.uniform(30, 80, 429)
    a, b = sigma_hetero(y - yhat, n)
    sig = _sigma(a, b, n)
    esperado = p_abaixo(meta, yhat[idx], sig[idx], (y - yhat) / sig)
    assert np.allclose(p_meta_por_residuos(y, yhat, n, idx, meta), esperado)


def test_cobertura_validacao_cruzada_fica_perto_do_nominal():
    rng = np.random.default_rng(5)
    m = 6000
    n = rng.integers(10, 2000, m).astype(float)
    n[rng.choice(m, 300, replace=False)] = np.nan  # avaliados ausentes: mediana, como no radar
    resid = rng.standard_t(6, m) * np.sqrt(4 + 900 / np.where(np.isnan(n), np.nanmedian(n), n))
    grupos = pd.Series(rng.integers(0, 150, m).astype(str))
    cobre = cobertura_validacao_cruzada(resid, n, grupos, alpha=0.2, folds=5, seed=0)
    assert not np.isnan(cobre).any() and set(np.unique(cobre)) <= {0.0, 1.0}
    assert abs(cobre.mean() - 0.8) < 0.02
