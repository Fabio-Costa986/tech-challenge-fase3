"""Pipeline: ordem, cache por assinatura, propagação de mudanças, falhas e contratos da camada raw."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from src.data.contracts import ContractError, validate_raw
from src.data.extract import hash_conteudo, tabelas_fonte
from src.pipeline import Etapa, PipelineError, executar, ordem_topologica


def _dag(raiz, chamadas: list[str], falhar: str | None = None):
    """a (lê in.txt -> a.txt) -> b (a.txt -> b.txt); c depende de a; d depende de b e c."""

    def passo(nome, entrada, saida):
        def f(ctx):
            chamadas.append(nome)
            if nome == falhar:
                raise RuntimeError("boom")
            (raiz / saida).write_text((raiz / entrada).read_text() + nome)
        return f

    return [
        Etapa("d", passo("d", "b.txt", "d.txt"), depende=("b", "c"), entradas=("b.txt", "c.txt"), saidas=("d.txt",)),
        Etapa("a", passo("a", "in.txt", "a.txt"), entradas=("in.txt",), saidas=("a.txt",)),
        Etapa("b", passo("b", "a.txt", "b.txt"), depende=("a",), entradas=("a.txt",), saidas=("b.txt",)),
        Etapa("c", passo("c", "a.txt", "c.txt"), depende=("a",), entradas=("a.txt",), saidas=("c.txt",),
              config=("k",)),
    ]


@pytest.fixture
def raiz(tmp_path):
    (tmp_path / "in.txt").write_text("x")
    return tmp_path


def _status(ex):
    return {r.etapa: r.status for r in ex.resultados}


def test_ordem_topologica_respeita_dependencias(raiz):
    ordem = [e.nome for e in ordem_topologica(_dag(raiz, []))]
    assert ordem.index("a") < ordem.index("b") < ordem.index("d")
    assert ordem.index("c") < ordem.index("d")


def test_ciclo_e_dependencia_inexistente_falham():
    f = lambda ctx: None
    with pytest.raises(PipelineError, match="ciclo"):
        ordem_topologica([Etapa("x", f, depende=("y",)), Etapa("y", f, depende=("x",))])
    with pytest.raises(PipelineError, match="inexistente"):
        ordem_topologica([Etapa("x", f, depende=("z",))])


def test_segunda_execucao_fica_em_cache(raiz):
    chamadas: list[str] = []
    estado = raiz / "estado.json"
    executar(_dag(raiz, chamadas), raiz, estado, {"k": 1})
    assert sorted(chamadas) == ["a", "b", "c", "d"]
    chamadas.clear()
    ex = executar(_dag(raiz, chamadas), raiz, estado, {"k": 1})
    assert chamadas == []
    assert set(_status(ex).values()) == {"cache"}


def test_mudanca_na_entrada_propaga_para_as_seguintes(raiz):
    estado = raiz / "estado.json"
    executar(_dag(raiz, []), raiz, estado, {"k": 1})
    (raiz / "in.txt").write_text("y")
    chamadas: list[str] = []
    executar(_dag(raiz, chamadas), raiz, estado, {"k": 1})
    assert sorted(chamadas) == ["a", "b", "c", "d"]


def test_mudanca_de_config_roda_so_a_etapa_afetada_e_dependentes(raiz):
    estado = raiz / "estado.json"
    executar(_dag(raiz, []), raiz, estado, {"k": 1})
    chamadas: list[str] = []
    executar(_dag(raiz, chamadas), raiz, estado, {"k": 2})
    # c lê a config; a saída de c não muda de conteúdo, então d continua em cache
    assert chamadas == ["c"]


def test_saida_apagada_invalida_o_cache(raiz):
    estado = raiz / "estado.json"
    executar(_dag(raiz, []), raiz, estado, {"k": 1})
    (raiz / "b.txt").unlink()
    chamadas: list[str] = []
    executar(_dag(raiz, chamadas), raiz, estado, {"k": 1})
    assert "b" in chamadas and "a" not in chamadas


def test_falha_bloqueia_dependentes_e_nao_grava_cache(raiz):
    estado = raiz / "estado.json"
    ex = executar(_dag(raiz, [], falhar="b"), raiz, estado, {"k": 1})
    st = _status(ex)
    assert st["b"] == "falhou" and st["d"] == "bloqueada"
    assert st["c"] == "executada"  # independente de b: roda mesmo com a falha
    chamadas: list[str] = []
    executar(_dag(raiz, chamadas), raiz, estado, {"k": 1})
    assert "b" in chamadas and "a" not in chamadas  # a ficou em cache; b roda de novo


def test_ate_e_desde_e_plano(raiz):
    estado = raiz / "estado.json"
    chamadas: list[str] = []
    executar(_dag(raiz, chamadas), raiz, estado, {"k": 1}, ate="b")
    assert sorted(chamadas) == ["a", "b"]
    chamadas.clear()
    ex = executar(_dag(raiz, chamadas), raiz, estado, {"k": 1}, plano=True)
    assert chamadas == [] and _status(ex) == {"a": "cache", "b": "cache", "c": "executaria", "d": "executaria"}
    executar(_dag(raiz, chamadas), raiz, estado, {"k": 1})
    chamadas.clear()
    executar(_dag(raiz, chamadas), raiz, estado, {"k": 1}, desde="b")
    assert sorted(chamadas) == ["b", "d"]


# --------------------------------------------------------------------------- ingestão e contratos raw
def test_tabelas_fonte_ignora_crases_em_comentarios():
    sql = "-- a `proficiencia` não sai\nSELECT * FROM `p-1.gold.t` JOIN `basedosdados.br_x.y` USING (id)"
    assert tabelas_fonte(sql) == ["basedosdados.br_x.y", "p-1.gold.t"]


def test_hash_de_conteudo_independe_da_ordem_das_linhas(tmp_path):
    df = pd.DataFrame({"a": np.arange(1000), "b": np.random.default_rng(0).random(1000).astype(str)})
    df.to_parquet(tmp_path / "x.parquet", index=False)
    df.sample(frac=1, random_state=1).to_parquet(tmp_path / "y.parquet", index=False)
    df.assign(b=df["b"].where(df.index != 5, "mudou")).to_parquet(tmp_path / "z.parquet", index=False)
    assert hash_conteudo(tmp_path / "x.parquet", 300) == hash_conteudo(tmp_path / "y.parquet", 300)
    assert hash_conteudo(tmp_path / "x.parquet") != hash_conteudo(tmp_path / "z.parquet")


def _hist():
    return pd.DataFrame({"ano": [2023, 2024], "id_municipio": ["3550308", "3550308"],
                         "rede_canonica": ["municipal"] * 2, "taxa_alfabetizacao": [50.0, 60.0],
                         "media_portugues": [740.0, 750.0], "alunos_avaliados": [10, 12]})


def _base_hist():
    """10 mil linhas (mínimo do contrato) com chave única: anos distintos por bloco."""
    base = _hist()
    df = base.loc[base.index.repeat(5000)].reset_index(drop=True)
    df["ano"] = df["ano"] + 10 * np.tile(np.arange(5000), len(base))  # chave (ano, município, rede) única
    return df


def test_contrato_raw_aceita_dado_valido():
    assert validate_raw("historico_municipio", _base_hist())["linhas"] == 10_000


@pytest.mark.parametrize("estrago, erro", [
    (lambda d: d.drop(columns="taxa_alfabetizacao"), "colunas ausentes"),
    (lambda d: pd.concat([d, d.iloc[[0]]]), "duplicada"),
    (lambda d: d.assign(taxa_alfabetizacao=[50.0, 140.0] * (len(d) // 2)), "fora de"),
    (lambda d: d.assign(id_municipio="355030"), "IBGE"),
    (lambda d: d.assign(taxa_microdado_sem_peso_ERRADA=1.0), "proibida"),
])
def test_contrato_raw_reprova_violacoes(estrago, erro):
    base = _base_hist()
    with pytest.raises(ContractError, match=erro):
        validate_raw("historico_municipio", estrago(base))


def test_contrato_raw_de_alunos_proibe_proficiencia():
    n = 1_000_000
    df = pd.DataFrame({"ano": 2024, "id_aluno": np.arange(n).astype(str), "id_escola": "1",
                       "id_municipio": "3550308", "sigla_uf": "SP", "rede_canonica": "municipal",
                       "peso_aluno": 1.0, "alfabetizado": True, "proficiencia": 700.0})
    with pytest.raises(ContractError, match="proficiencia"):
        validate_raw("alunos", df)


# --------------------------------------------------------------------------- isolamento por processo
def test_etapa_isolada_devolve_o_erro_do_processo_filho():
    """Ida e volta real por subprocesso: o erro do filho chega ao orquestrador com a mensagem original."""
    from src.pipeline import isolada
    with pytest.raises(PipelineError, match="KeyError"):
        isolada("etapa_que_nao_existe")({})


def test_ponto_de_entrada_do_processo_grava_detalhe_e_erro(tmp_path, monkeypatch):
    import json

    from src import pipeline
    monkeypatch.setitem(pipeline.FUNCOES, "ok", lambda ctx: {"recebeu": ctx["x"]})
    monkeypatch.setitem(pipeline.FUNCOES, "quebra", lambda ctx: 1 / 0)
    assert pipeline.executar_etapa_no_processo("ok", {"x": 7}, tmp_path / "a.json") == 0
    assert json.loads((tmp_path / "a.json").read_text())["detalhe"] == {"recebeu": 7}
    assert pipeline.executar_etapa_no_processo("quebra", {}, tmp_path / "b.json") == 1
    assert "ZeroDivisionError" in json.loads((tmp_path / "b.json").read_text())["erro"]


def test_todas_as_etapas_do_projeto_rodam_isoladas_por_padrao():
    from src.pipeline import FUNCOES, etapas_projeto
    etapas = etapas_projeto()
    assert {e.nome for e in etapas} == set(FUNCOES)
    assert all(e.executar.__name__ == f"isolada_{e.nome}" for e in etapas)
    assert all(e.executar is FUNCOES[e.nome] for e in etapas_projeto(isolar=False))


def test_eda_depende_da_definicao_do_teste():
    """A EDA exclui os municípios de teste: mudar o split ou a semente precisa invalidar o cache dela."""
    from src.pipeline import etapas_projeto
    eda = {e.nome: e for e in etapas_projeto()}["eda"]
    assert "src/modeling/splits.py" in eda.codigo and {"project", "aluno"} <= set(eda.config)


def test_assinatura_ignora_fim_de_linha_do_codigo(raiz):
    """Checkout em Windows (CRLF) e Linux (LF) do mesmo código: mesma assinatura, cache preservado."""
    from src.pipeline import _Hashes, assinatura
    etapa = Etapa("x", lambda ctx: None, codigo=("mod.py",))
    (raiz / "mod.py").write_bytes(b"a = 1\nb = 2\n")
    lf = assinatura(etapa, raiz, _Hashes({}), {}, {})
    (raiz / "mod.py").write_bytes(b"a = 1\r\nb = 2\r\n")
    assert assinatura(etapa, raiz, _Hashes({}), {}, {}) == lf
    (raiz / "mod.py").write_bytes(b"a = 1\nb = 3\n")
    assert assinatura(etapa, raiz, _Hashes({}), {}, {}) != lf


def test_validacao_em_lotes_equivale_a_validacao_em_memoria(tmp_path):
    """Lotes pequenos forçam a chave duplicada a cair em lotes diferentes: precisa ser detectada."""
    from src.data.contracts import validate_raw_arquivo
    base = _base_hist()
    base.to_parquet(tmp_path / "ok.parquet", index=False)
    assert validate_raw_arquivo("historico_municipio", tmp_path / "ok.parquet", batch_size=777) == \
        validate_raw("historico_municipio", base)
    pd.concat([base, base.iloc[[0]]]).to_parquet(tmp_path / "dup.parquet", index=False)
    with pytest.raises(ContractError, match="duplicada"):
        validate_raw_arquivo("historico_municipio", tmp_path / "dup.parquet", batch_size=777)
    base.assign(taxa_alfabetizacao=101.0).to_parquet(tmp_path / "faixa.parquet", index=False)
    with pytest.raises(ContractError, match="fora de"):
        validate_raw_arquivo("historico_municipio", tmp_path / "faixa.parquet", batch_size=777)
    base.assign(taxa_microdado_sem_peso_ERRADA=1.0).to_parquet(tmp_path / "proib.parquet", index=False)
    with pytest.raises(ContractError, match="proibida"):
        validate_raw_arquivo("historico_municipio", tmp_path / "proib.parquet")


# ------------------------------------------------------------------ trava de execução única
def test_trava_impede_segunda_execucao_e_libera_no_fim(tmp_path):
    from src.pipeline import PipelineEmExecucaoError, TravaExecucao

    caminho = tmp_path / ".trava"
    with TravaExecucao(caminho):
        assert caminho.exists()
        with pytest.raises(PipelineEmExecucaoError, match="já existe um pipeline em execução"):
            TravaExecucao(caminho).adquirir()
    assert not caminho.exists()
    TravaExecucao(caminho).adquirir()  # livre de novo


def test_trava_orfa_de_processo_morto_e_descartada(tmp_path):
    import json

    from src.pipeline import TravaExecucao

    caminho = tmp_path / ".trava"
    caminho.write_text(json.dumps({"pid": 2**22 + 12345, "criado_em": 1.0, "inicio": "ontem"}), encoding="utf-8")
    t = TravaExecucao(caminho)
    t.adquirir()
    assert json.loads(caminho.read_text(encoding="utf-8"))["pid"] == os.getpid()
    t.liberar()


def test_trava_com_pid_reaproveitado_e_orfa(tmp_path):
    # Mesmo PID vivo, mas instante de criação diferente: é outro processo (PID reaproveitado pelo SO).
    import json

    from src.pipeline import TravaExecucao

    caminho = tmp_path / ".trava"
    caminho.write_text(json.dumps({"pid": os.getpid(), "criado_em": 123.0}), encoding="utf-8")
    t = TravaExecucao(caminho)
    t.adquirir()
    t.liberar()
    assert not caminho.exists()


def test_trava_corrompida_e_descartada(tmp_path):
    from src.pipeline import TravaExecucao

    caminho = tmp_path / ".trava"
    caminho.write_text("{lixo", encoding="utf-8")
    with TravaExecucao(caminho):
        pass
    assert not caminho.exists()
