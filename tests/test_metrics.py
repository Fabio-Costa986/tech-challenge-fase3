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
