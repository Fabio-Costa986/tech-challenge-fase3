"""Ingestão incremental com um BigQuery falso: decide o que baixar sem custo e só reescreve o que mudou."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.data import extract

PROJ = "projeto-falso-123"
TABELA = f"{PROJ}.gold.fct"


class _Settings:
    def __init__(self, raiz):
        self.raiz = raiz
        self.gcp_project = PROJ
        self.raw = {"gcp": {"location": "US", "gold_dataset": "gold", "silver_dataset": "silver",
                            "public_project": "basedosdados", "maximum_bytes_billed": 10**9},
                    "data": {"anos_aluno": [2024], "redes_modelagem": ["municipal"]}}

    def __getitem__(self, k):
        return self.raw[k]

    def path(self, nome):
        p = self.raiz / nome
        p.mkdir(parents=True, exist_ok=True)
        return p


class _BigQueryFalso:
    """Guarda o estado da 'origem': dados, data de modificação e quantas consultas foram faturadas."""

    def __init__(self):
        self.dados = pd.DataFrame({"id": np.arange(500), "taxa": np.linspace(0, 100, 500)})
        self.modificada = datetime(2026, 11, 3, tzinfo=UTC)
        self.consultas = 0
        self.rng = np.random.default_rng(0)

    def client(self, project=None, location=None):
        origem = self

        class _Client:
            def get_table(self, t):
                assert t == TABELA
                return SimpleNamespace(table_type="TABLE", modified=origem.modificada,
                                       num_rows=len(origem.dados), view_query=None)

            def query(self, sql, job_config=None):
                if "GROUP BY 1" in sql:  # linhagem: _run_id da Fase 2
                    df = pd.DataFrame({"_run_id": ["run-fase2"], "processado_em": [origem.modificada]})
                else:
                    origem.consultas += 1
                    # o BigQuery não garante ordem: embaralha a cada consulta
                    df = origem.dados.sample(frac=1, random_state=int(origem.rng.integers(1e6)))
                res = SimpleNamespace(to_dataframe=lambda **kw: df.reset_index(drop=True))
                return SimpleNamespace(result=lambda: res, job_id="job", total_bytes_billed=0,
                                       total_bytes_processed=0)
        return _Client()


@pytest.fixture
def ambiente(tmp_path, monkeypatch):
    from google.cloud import bigquery

    (tmp_path / "sql").mkdir()
    (tmp_path / "sql" / "t.sql").write_text("-- `comentario`\nSELECT id, taxa FROM `{project}.{gold}.fct`")
    bq = _BigQueryFalso()
    monkeypatch.setattr(extract, "settings", lambda: _Settings(tmp_path))
    monkeypatch.setattr(extract, "SQL_DIR", tmp_path / "sql")
    monkeypatch.setattr(extract, "extractions", lambda: [extract.Extraction("t", "t.sql", {}, "teste")])
    monkeypatch.setattr(bigquery, "Client", bq.client)
    return tmp_path, bq


def test_primeira_carga_baixa_e_registra_linhagem_sem_expor_o_projeto(ambiente):
    raiz, bq = ambiente
    assert extract.run() == {"t": "atualizada"}
    man_txt = (raiz / "raw" / "_manifest.json").read_text(encoding="utf-8")
    man = json.loads(man_txt)["t"]
    assert PROJ not in man_txt                                      # manifesto é versionado
    assert man["fontes"] == {"{project}.gold.fct": {"tipo": "TABLE", "modificada_em": "2026-11-03T00:00:00+00:00",
                                                    "linhas": 500}}
    assert man["linhagem_fase2"]["{project}.gold.fct"][0]["run_id"] == "run-fase2"
    assert len(pd.read_parquet(raiz / "raw" / "t.parquet")) == 500


def test_origem_inalterada_nao_consulta_o_bigquery(ambiente):
    _, bq = ambiente
    extract.run()
    assert extract.run() == {"t": "inalterada"}
    assert bq.consultas == 1                                        # só a primeira carga consultou


def test_rebaixar_o_mesmo_conteudo_em_outra_ordem_nao_reescreve_o_arquivo(ambiente):
    raiz, bq = ambiente
    extract.run()
    sha = extract.sha256_arquivo(raiz / "raw" / "t.parquet")
    assert extract.run(force=True) == {"t": "conteudo_igual"}
    assert bq.consultas == 2
    assert extract.sha256_arquivo(raiz / "raw" / "t.parquet") == sha  # bytes intactos: nada a jusante re-treina


def test_origem_modificada_com_dado_novo_atualiza(ambiente):
    raiz, bq = ambiente
    extract.run()
    bq.dados.loc[0, "taxa"] = 99.9
    bq.modificada = datetime(2026, 12, 1, tzinfo=UTC)
    assert extract.run() == {"t": "atualizada"}
    assert pd.read_parquet(raiz / "raw" / "t.parquet").query("id == 0")["taxa"].item() == 99.9


def test_origem_recarregada_com_o_mesmo_dado_nao_reescreve(ambiente):
    """Fase 2 regravou a tabela (modified mudou), mas o conteúdo é o mesmo: consulta, mas não reescreve."""
    raiz, bq = ambiente
    extract.run()
    sha = extract.sha256_arquivo(raiz / "raw" / "t.parquet")
    bq.modificada = datetime(2026, 12, 1, tzinfo=UTC)
    assert extract.run() == {"t": "conteudo_igual"}
    assert extract.sha256_arquivo(raiz / "raw" / "t.parquet") == sha


def test_arquivo_local_corrompido_forca_nova_extracao(ambiente):
    raiz, bq = ambiente
    extract.run()
    (raiz / "raw" / "t.parquet").write_bytes(b"corrompido")
    assert extract.run() == {"t": "atualizada"}
    assert len(pd.read_parquet(raiz / "raw" / "t.parquet")) == 500
