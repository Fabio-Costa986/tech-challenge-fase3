"""Regras de construção: compressão sem perda, portão de plausibilidade e defasagem temporal."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score

from src.data.build import _lag_ultimo_valido, anos_inep_validos, comprimir_alunos, comprimir_alunos_arquivo


def _inep(ano, horas, sup, aband, dist):
    return {"ano": ano, "id_municipio": "2900000", "inep_horas_aula_diarias": horas,
            "inep_docentes_superior": sup, "inep_abandono_anos_iniciais": aband, "inep_distorcao_idade_serie": dist}


def test_portao_reprova_ano_com_colunas_desalinhadas():
    df = pd.DataFrame([_inep(2021, 4.3, 94, 0.0, 5.6), _inep(2022, 4.5, 94, 0.0, 4.8),
                       _inep(2023, 0.0, 18, 28.6, 20.0)])
    assert anos_inep_validos(df) == [2021, 2022]


def test_lag_usa_ultimo_ano_valido_anterior():
    df = pd.DataFrame([_inep(2021, 4.3, 90, 0.0, 5), _inep(2022, 4.5, 91, 0.0, 4)])
    out = _lag_ultimo_valido(df, ["inep_docentes_superior"], [2021, 2022], [2022, 2023, 2024])
    ref = dict(zip(out["ano"], out["inep_ano_ref"], strict=True))
    assert ref == {2022: 2021, 2023: 2022, 2024: 2022}
    assert (out["ano"] > out["inep_ano_ref"]).all()  # nunca o próprio ano


def test_compressao_sem_perda_preserva_verossimilhanca_e_auc():
    rng = np.random.default_rng(0)
    n = 6000
    escola = rng.integers(0, 120, n).astype(str)
    x_escola = pd.Series(rng.normal(size=120), index=np.arange(120).astype(str))
    p_true = 1 / (1 + np.exp(-x_escola[escola].to_numpy()))
    alunos = pd.DataFrame({
        "ano": 2024, "id_escola": escola, "id_municipio": "2900000", "sigla_uf": "BA",
        "rede_canonica": "municipal", "peso_aluno": rng.uniform(0.5, 2, n),
        "alfabetizado": rng.uniform(size=n) >= p_true,
    })
    comp = comprimir_alunos(alunos)
    assert comp["n_alunos"].sum() == n and np.isclose(comp["peso_aluno"].sum(), alunos["peso_aluno"].sum())

    # mesmo modelo ajustado nas duas representações -> mesmos coeficientes, mesma log loss e AUC
    xa = x_escola[alunos["id_escola"]].to_numpy().reshape(-1, 1)
    ya = (~alunos["alfabetizado"]).astype(int).to_numpy()
    xc = x_escola[comp["id_escola"]].to_numpy().reshape(-1, 1)
    yc = comp["nao_alfabetizado"].to_numpy()
    ma = LogisticRegression(C=1e6).fit(xa, ya, sample_weight=alunos["peso_aluno"])
    mc = LogisticRegression(C=1e6).fit(xc, yc, sample_weight=comp["peso_aluno"])
    assert np.allclose(ma.coef_, mc.coef_, atol=1e-3)
    pa, pc = ma.predict_proba(xa)[:, 1], ma.predict_proba(xc)[:, 1]
    assert np.isclose(log_loss(ya, pa, sample_weight=alunos["peso_aluno"]),
                      log_loss(yc, pc, sample_weight=comp["peso_aluno"]))
    assert np.isclose(roc_auc_score(ya, pa, sample_weight=alunos["peso_aluno"]),
                      roc_auc_score(yc, pc, sample_weight=comp["peso_aluno"]))


def test_compressao_em_lotes_identica_a_compressao_em_memoria(tmp_path):
    """Lotes de 37 linhas espalham a mesma escola por vários lotes: a re-agregação tem de ser exata."""
    rng = np.random.default_rng(1)
    n = 2000
    escola = rng.integers(0, 60, n)
    alunos = pd.DataFrame({
        "ano": rng.choice([2023, 2024], n), "id_aluno": np.arange(n).astype(str),
        "id_escola": escola.astype(str), "id_municipio": (2900000 + escola // 6).astype(str),
        "sigla_uf": "BA", "rede_canonica": np.where(escola % 2, "municipal", "estadual"),
        "caderno": rng.integers(1, 20, n), "peso_aluno": rng.uniform(0.5, 2, n),
        "alfabetizado": rng.random(n) > 0.4})
    alunos.to_parquet(tmp_path / "alunos.parquet", index=False)
    k = ["ano", "id_escola", "rede_canonica", "nao_alfabetizado"]
    esperado = comprimir_alunos(alunos).sort_values(k).reset_index(drop=True)
    obtido = comprimir_alunos_arquivo(tmp_path / "alunos.parquet", batch_size=37).sort_values(k).reset_index(drop=True)
    pd.testing.assert_frame_equal(obtido[esperado.columns], esperado, check_dtype=False, rtol=1e-12)
    assert obtido["n_alunos"].sum() == n
