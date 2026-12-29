"""Funções de apoio dos relatórios: janela do histograma da EDA e médias ponderadas da interpretabilidade."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation.interpretability import media_abs_ponderada
from src.evaluation.metrics import corr_ponderada
from src.visualization.eda import correlacao_por_uf, massa_na_janela


def test_massa_na_janela_corta_faixas_ao_meio():
    # Faixas de 10 pontos com borda inferior 700..790 e a mesma massa: 743 ± 30 = [713, 773) cobre 6 faixas.
    hist = pd.Series(1.0, index=range(700, 800, 10))
    assert np.isclose(massa_na_janela(hist, 713, 773), 0.6)
    # Só a faixa 710 (borda inferior): 7 dos 10 pontos de [710, 720) estão na janela.
    so_710 = pd.Series([0.0, 1.0, 0.0], index=[700, 710, 720])
    assert np.isclose(massa_na_janela(so_710, 713, 773), 0.7)
    assert np.isclose(massa_na_janela(hist, 0, 1000), 1.0)


def test_media_abs_ponderada_equivale_a_repetir_linhas():
    sv = pd.DataFrame({"a": [1.0, -3.0], "b": [-2.0, 0.5]})
    repetido = pd.DataFrame({"a": [1.0, -3.0, -3.0], "b": [-2.0, 0.5, 0.5]})
    assert np.allclose(media_abs_ponderada(sv, np.array([1.0, 2.0])), repetido.abs().mean())


def test_corr_ponderada_com_pesos_iguais_e_pearson_e_respeita_o_peso():
    rng = np.random.default_rng(0)
    x = rng.normal(size=500)
    y = 0.5 * x + rng.normal(size=500)
    assert np.isclose(corr_ponderada(x, y, np.ones(500)), np.corrcoef(x, y)[0, 1])
    w = rng.integers(1, 4, 500)
    assert np.isclose(corr_ponderada(x, y, w), np.corrcoef(np.repeat(x, w), np.repeat(y, w))[0, 1])
    assert np.isnan(corr_ponderada(np.ones(10), np.arange(10), np.ones(10)))  # sem variância: NaN, sem erro


def test_correlacao_por_uf_mostra_o_paradoxo_de_simpson():
    # Entre UFs, mais pobreza vem com mais risco; dentro de cada UF, a relação é inversa.
    rng = np.random.default_rng(1)
    uf = np.repeat(["A", "B", "C"], 400)
    nivel = np.repeat([0.0, 10.0, 20.0], 400)
    x = nivel + rng.uniform(0, 5, 1200)
    y = nivel - 0.8 * (x - nivel) + rng.normal(0, 1, 1200)
    r = correlacao_por_uf(x, y, np.ones(1200), uf)
    assert r["nacional"] > 0.8 and r["dentro_da_uf"] < -0.5 and r["entre_ufs"] > 0.99
    assert list(r["medias_uf"].index) == ["A", "B", "C"]
