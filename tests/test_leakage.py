"""Garantias anti-vazamento verificadas automaticamente (CI)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.config import ROOT
from src.data.contracts import ContractError, validate_base_aluno
from src.modeling.splits import assert_disjuntos, cv_grupos, holdout_grupos, recorte_aluno
from src.preprocessing.features import FeatureEngineer, catalog

DISPONIBILIDADES_PERMITIDAS = {"t-estrutural", "t-pre", "t-1"}


def test_catalogo_nao_tem_feature_posterior_a_prova():
    c = catalog()
    for f in [*c.numericas, *c.categoricas]:
        assert c.disponibilidade(f) in DISPONIBILIDADES_PERMITIDAS, f


def test_catalogo_nao_contem_colunas_proibidas():
    c = catalog()
    assert not set(c.proibidas) & set(c.numericas) and not set(c.proibidas) & set(c.categoricas)


def test_historico_sempre_defasado():
    c = catalog()
    for f, m in c.numericas.items():
        if m["grupo"] == "historico":
            assert f.endswith("_t1") and m["disponibilidade"] == "t-1", f


def test_sql_de_alunos_nao_extrai_proficiencia():
    sql = (ROOT / "src/data/sql/alunos.sql").read_text(encoding="utf-8")
    corpo = "\n".join(line for line in sql.splitlines() if not line.strip().startswith("--"))
    assert "proficiencia" not in corpo


@pytest.mark.parametrize("arquivo", ["municipio_inep.sql", "municipio_economia.sql"])
def test_fontes_de_rendimento_e_economia_sao_documentadas_como_t_menos_1(arquivo):
    sql = (ROOT / "src/data/sql" / arquivo).read_text(encoding="utf-8")
    assert "t-1" in sql


def test_contrato_rejeita_proficiencia(base_aluno_sintetica):
    df = base_aluno_sintetica.assign(proficiencia=700.0)
    with pytest.raises(ContractError, match="proficiencia"):
        validate_base_aluno(df)


def test_contrato_rejeita_historico_sem_defasagem(base_aluno_sintetica):
    df = base_aluno_sintetica.assign(hist_mun_taxa=50.0)
    with pytest.raises(ContractError, match="defasagem"):
        validate_base_aluno(df)


def test_contrato_rejeita_historico_de_escola(base_aluno_sintetica):
    """id_escola é re-sorteado a cada edição: histórico de escola ligaria escolas diferentes."""
    df = base_aluno_sintetica.assign(hist_escola_taxa_t1=50.0)
    with pytest.raises(ContractError, match="re-sorteado"):
        validate_base_aluno(df)


def test_holdout_nao_compartilha_municipios(base_aluno_sintetica):
    df = base_aluno_sintetica
    tr, te = holdout_grupos(df, "nao_alfabetizado", "id_municipio", 0.2, 42)
    assert set(df["id_municipio"].iloc[tr]).isdisjoint(df["id_municipio"].iloc[te])
    assert 0.1 < len(te) / len(df) < 0.3


CFG_ALUNO = {"ano_modelagem": 2024, "group": "id_municipio", "test_size": 0.2}


def test_recorte_aluno_e_deterministico_e_igual_ao_holdout(base_aluno_sintetica):
    df = base_aluno_sintetica
    d1, tr1, te1 = recorte_aluno(df, CFG_ALUNO, "nao_alfabetizado", 42)
    d2, tr2, te2 = recorte_aluno(df.copy(), CFG_ALUNO, "nao_alfabetizado", 42)
    assert np.array_equal(te1, te2) and np.array_equal(tr1, tr2)
    tr, te = holdout_grupos(df, "nao_alfabetizado", "id_municipio", 0.2, 42)
    assert np.array_equal(te1, te) and len(d1) == len(df)


def test_eda_exclui_exatamente_os_municipios_de_teste(base_aluno_sintetica):
    """A EDA olha só o treino: os municípios que ela exclui são os do teste final do modelo de aluno."""
    from src.visualization.eda import municipios_de_teste

    df = base_aluno_sintetica
    d, _, te = recorte_aluno(df, CFG_ALUNO, "nao_alfabetizado", 42)
    teste = municipios_de_teste(df, CFG_ALUNO, "nao_alfabetizado", 42)
    assert teste == set(d.iloc[te]["id_municipio"].astype(str))
    assert 0 < len(teste) < df["id_municipio"].nunique()


def test_cv_agrupada_disjunta(base_aluno_sintetica):
    df = base_aluno_sintetica
    for tr, va in cv_grupos(5, 0).split(df, df["nao_alfabetizado"], df["id_municipio"]):
        assert_disjuntos(df, tr, va, "id_municipio")


def test_assert_disjuntos_detecta_vazamento(base_aluno_sintetica):
    df = base_aluno_sintetica
    idx = np.arange(len(df))
    with pytest.raises(AssertionError):
        assert_disjuntos(df, idx[:100], idx[50:150], "id_municipio")


def test_feature_engineer_e_sem_estado(base_aluno_sintetica):
    """Ajustar em dados diferentes não muda a transformação (não aprende nada dos dados)."""
    df = base_aluno_sintetica
    a = FeatureEngineer("completo").fit(df.iloc[:100]).transform(df.iloc[500:600])
    b = FeatureEngineer("completo").fit(df.iloc[1000:]).transform(df.iloc[500:600])
    assert a.equals(b)


def test_feature_engineer_nao_expoe_alvo_nem_ids(base_aluno_sintetica):
    out = FeatureEngineer("completo").fit_transform(base_aluno_sintetica)
    assert not set(catalog().proibidas) & set(out.columns)


def test_sql_sem_identificador_de_projeto_versionado():
    for p in Path(ROOT / "src/data/sql").glob("*.sql"):
        assert "midyear" not in p.read_text(encoding="utf-8"), p.name
