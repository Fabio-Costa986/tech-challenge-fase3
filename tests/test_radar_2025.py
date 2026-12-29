"""Validação do radar 2025 contra o resultado oficial por UF."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.evaluation import radar_2025 as R
from src.modeling.municipal import _sigma, faixa_risco, p_abaixo


def _cenario():
    radar = pd.DataFrame({
        "id_municipio": ["1", "2", "3", "4"], "nome_municipio": list("abcd"), "sigla_uf": ["AA", "AA", "BB", "BB"],
        "alunos_avaliados_2024": [100.0, 300.0, 200.0, 200.0],
        "taxa_2024": [40.0, 60.0, 50.0, 70.0],            # AA agregada = 55; BB = 60
        "taxa_prevista_2025": [42.0, 62.0, 51.0, 71.0],   # AA +2; BB +1
        "meta_2025": [50.0, 65.0, 55.0, 72.0],
    })
    oficial = pd.DataFrame({
        "sigla_uf": ["AA", "AA", "AA", "BB", "BB", "BB"],
        "rede_canonica": ["municipal", "publica", "publica", "municipal", "publica", "publica"],
        "ano": [2024, 2024, 2025, 2024, 2024, 2025],
        "taxa_alfabetizacao": [55.0, 55.0, 65.0, 60.0, 60.0, 59.0],  # AA +10 observado; BB −1
        "meta_pactuada_pct": [np.nan, np.nan, 60.0, np.nan, np.nan, 62.0],
        "status_meta": [None, None, "ATINGIU", None, None, "NAO_ATINGIU"],
    })
    z = np.random.default_rng(0).standard_normal(4000)
    a, b = 4.0, 400.0
    sig = _sigma(a, b, radar["alunos_avaliados_2024"].to_numpy())
    radar["p_nao_atingir_meta"] = p_abaixo(radar["meta_2025"], radar["taxa_prevista_2025"].to_numpy(), sig, z)
    radar["faixa_risco"] = faixa_risco(radar["p_nao_atingir_meta"].to_numpy())
    return radar, oficial, z, a, b


def test_agregacao_e_deltas_por_uf():
    radar, oficial, *_ = _cenario()
    uf = R.comparar_por_uf(radar, oficial).set_index("sigla_uf")
    assert np.isclose(uf.loc["AA", "taxa_2024_agregada"], 55.0)       # ponderada pelos avaliados
    assert np.isclose(uf.loc["AA", "erro_agregacao_2024_pp"], 0.0)
    assert np.isclose(uf.loc["AA", "delta_previsto_pp"], 2.0) and np.isclose(uf.loc["AA", "delta_observado_pp"], 10.0)
    assert np.isclose(uf.loc["AA", "erro_delta_pp"], -8.0)            # subestimou a melhora
    assert np.isclose(uf.loc["BB", "erro_delta_pp"], 2.0)             # superestimou
    assert bool(uf.loc["AA", "prevista_abaixo_da_meta"]) and bool(uf.loc["BB", "prevista_abaixo_da_meta"])


def test_resumo_conta_metas_das_ufs():
    radar, oficial, *_ = _cenario()
    r = R.resumir(R.comparar_por_uf(radar, oficial))
    m = r["metas_uf_2025"]
    assert r["erro_delta"]["ufs_subestimadas"] == 1 and np.isclose(r["erro_delta"]["medio_pp"], -3.0)
    assert (m["previstas_abaixo_e_nao_atingiram"], m["previstas_abaixo_mas_atingiram"]) == (1, 1)
    assert m["acuracia"] == 0.5


def test_ajuste_por_uf_reproduz_radar_e_desloca_pelo_erro_da_uf():
    radar, oficial, z, a, b = _cenario()
    uf = R.comparar_por_uf(radar, oficial)
    aj = R.ajustar_por_uf(radar, uf, z, a, b).set_index("id_municipio")
    assert np.allclose(aj["p_recalculado"], radar.set_index("id_municipio")["p_nao_atingir_meta"])
    assert np.allclose(aj["ajuste_uf_pp"], [8.0, 8.0, -2.0, -2.0])
    # AA melhorou mais que o previsto: risco cai; BB piorou: risco sobe.
    assert (aj.loc[["1", "2"], "p_nao_atingir_ajustado"] <= aj.loc[["1", "2"], "p_nao_atingir_meta"]).all()
    assert (aj.loc[["3", "4"], "p_nao_atingir_ajustado"] >= aj.loc[["3", "4"], "p_nao_atingir_meta"]).all()


def test_uf_sem_resultado_2025_nao_e_ajustada():
    radar, oficial, z, a, b = _cenario()
    oficial = oficial[~((oficial["sigla_uf"] == "BB") & (oficial["ano"] == 2025))]
    aj = R.ajustar_por_uf(radar, R.comparar_por_uf(radar, oficial), z, a, b)
    assert np.allclose(aj.loc[aj["sigla_uf"] == "BB", "ajuste_uf_pp"], 0.0)


def test_resumo_traz_referencias_na_mesma_regua():
    radar, oficial, *_ = _cenario()
    # AA: 2024 pública 59 < meta 60 (a persistência prevê falha), 59 + Δ previsto 2 = 61 >= 60 (atinge): AA
    # atingiu. BB: 60 < 62 e 60 + 1 < 62 (as duas preveem falha): BB não atingiu.
    oficial.loc[(oficial["sigla_uf"] == "AA") & (oficial["rede_canonica"] == "publica")
                & (oficial["ano"] == 2024), "taxa_alfabetizacao"] = 59.0
    r = R.resumir(R.comparar_por_uf(radar, oficial))
    ref = {k: tuple(v.values()) for k, v in r["metas_uf_2025"]["referencias"].items()}
    # (acurácia, previstas abaixo da meta, previstas abaixo e que de fato não atingiram)
    assert ref == {"maioria": (0.5, 0, 0), "persistencia_2024": (0.5, 2, 1), "radar_em_variacao": (1.0, 1, 1)}
    o = r["ordenacao_nivel_uf"]
    assert o["ufs"] == 2
    # previsto: AA 57 < BB 61; observado 2025: AA 65 > BB 59; 2024: AA 59 < BB 60
    assert np.isclose(o["spearman_radar_x_observado_2025"], -1.0)
    assert np.isclose(o["spearman_persistencia_x_observado_2025"], -1.0)
