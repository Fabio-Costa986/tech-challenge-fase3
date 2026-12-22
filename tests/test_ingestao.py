"""Ingestão incremental com um BigQuery falso: decide o que baixar sem custo e só reescreve o que mudou."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow as pa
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
    """Guarda o estado da 'origem': dados, data de modificação, `_processed_at` da Fase 2 e quantas
    consultas foram faturadas (completas e de linhagem, separadas)."""

    def __init__(self):
        self.dados = pd.DataFrame({"id": np.arange(500), "taxa": np.linspace(0, 100, 500)})
        self.modificada = datetime(2026, 11, 3, tzinfo=UTC)
        self.processado = datetime(2026, 11, 3, tzinfo=UTC)  # muda quando a Fase 2 reprocessa
        self.consultas = 0
        self.consultas_linhagem = 0
        self.metadados = 0
        self.lote = 100
        self.rng = np.random.default_rng(0)

    def regravar(self, reprocessada: bool):
        """A Fase 2 regravou a tabela: `modified` sempre muda; `_processed_at` só se reprocessou o dado."""
        self.modificada = self.modificada.replace(day=self.modificada.day + 1)
        if reprocessada:
            self.processado = self.modificada

    def client(self, project=None, location=None):
        origem = self

        class _Client:
            def get_table(self, t):
                assert t == TABELA
                origem.metadados += 1
                return SimpleNamespace(table_type="TABLE", modified=origem.modificada,
                                       num_rows=len(origem.dados), view_query=None)

            def query(self, sql, job_config=None):
                if "GROUP BY 1" in sql:  # linhagem: _run_id da Fase 2
                    origem.consultas_linhagem += 1
                    df = pd.DataFrame({"_run_id": ["run-fase2"], "processado_em": [origem.processado]})
                else:
                    origem.consultas += 1
                    # o BigQuery não garante ordem: embaralha a cada consulta
                    df = origem.dados.sample(frac=1, random_state=int(origem.rng.integers(1e6)))
                df = df.reset_index(drop=True)

                def lotes(bqstorage_client=None):  # a API entrega o resultado em lotes
                    for i in range(0, len(df), origem.lote):
                        yield pa.RecordBatch.from_pandas(df.iloc[i:i + origem.lote], preserve_index=False)

                res = SimpleNamespace(to_dataframe=lambda **kw: df, to_arrow_iterable=lotes)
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
    monkeypatch.setattr(extract, "_leitor_bqstorage", lambda: None)  # sem credencial real nos testes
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
    bq.regravar(reprocessada=True)
    assert extract.run() == {"t": "atualizada"}
    assert pd.read_parquet(raiz / "raw" / "t.parquet").query("id == 0")["taxa"].item() == 99.9


def test_origem_recarregada_com_o_mesmo_dado_nao_reescreve(ambiente):
    """Fase 2 reprocessou (nova linhagem), mas o conteúdo é o mesmo: consulta, mas não reescreve."""
    raiz, bq = ambiente
    extract.run()
    sha = extract.sha256_arquivo(raiz / "raw" / "t.parquet")
    bq.regravar(reprocessada=True)
    assert extract.run() == {"t": "conteudo_igual"}
    assert extract.sha256_arquivo(raiz / "raw" / "t.parquet") == sha


def test_arquivo_local_corrompido_forca_nova_extracao(ambiente):
    raiz, bq = ambiente
    extract.run()
    (raiz / "raw" / "t.parquet").write_bytes(b"corrompido")
    assert extract.run() == {"t": "atualizada"}
    assert len(pd.read_parquet(raiz / "raw" / "t.parquet")) == 500


# ------------------------------------------------------------------ regravação com a mesma linhagem
def test_regravacao_com_a_mesma_linhagem_nao_paga_a_consulta_completa(ambiente):
    raiz, bq = ambiente
    extract.run()
    sha = extract.sha256_arquivo(raiz / "raw" / "t.parquet")
    bq.regravar(reprocessada=False)                                 # modified mudou; _processed_at não
    assert extract.run() == {"t": "linhagem_igual"}
    assert bq.consultas == 1                                        # só a carga inicial foi completa
    assert extract.sha256_arquivo(raiz / "raw" / "t.parquet") == sha
    linhagem_antes = bq.consultas_linhagem
    assert extract.run() == {"t": "inalterada"}                     # manifesto já tem a nova impressão digital
    assert bq.consultas_linhagem == linhagem_antes                  # e nem a consulta de linhagem roda


def test_fonte_externa_alterada_nao_usa_o_atalho_da_linhagem(ambiente, monkeypatch):
    raiz, bq = ambiente
    extract.run()
    monkeypatch.setattr(extract, "_e_fase2", lambda t: False)       # ex.: tabela da Base dos Dados
    bq.regravar(reprocessada=False)
    assert extract.run() == {"t": "conteudo_igual"}
    assert bq.consultas == 2


def test_force_ignora_o_atalho_da_linhagem(ambiente):
    _, bq = ambiente
    extract.run()
    bq.regravar(reprocessada=False)
    assert extract.run(force=True) == {"t": "conteudo_igual"}
    assert bq.consultas == 2


# ------------------------------------------------------------------ download em lotes
def test_download_em_lotes_preserva_o_dado_e_agrupa_row_groups(ambiente, monkeypatch):
    import pyarrow.parquet as pq

    raiz, bq = ambiente
    bq.dados = pd.DataFrame({"id": np.arange(2_500), "taxa": np.linspace(0, 100, 2_500)})
    bq.lote = 100                                                   # 25 lotes da API
    original = extract._baixar_em_lotes
    monkeypatch.setattr(extract, "_baixar_em_lotes", lambda r, d, leitor=None: original(r, d, leitor, linhas_por_grupo=1_000))
    assert extract.run() == {"t": "atualizada"}
    arq = pq.ParquetFile(raiz / "raw" / "t.parquet")
    assert arq.metadata.num_row_groups == 3                         # 1.000 + 1.000 + 500, não 25
    df = pd.read_parquet(raiz / "raw" / "t.parquet").sort_values("id").reset_index(drop=True)
    pd.testing.assert_frame_equal(df, bq.dados, check_dtype=False)  # inteiros chegam como Int64
    man = json.loads((raiz / "raw" / "_manifest.json").read_text(encoding="utf-8"))["t"]
    assert man["rows"] == 2_500 and man["columns"] == ["id", "taxa"]


# ------------------------------------------------------------------ verificação sem custo
def test_verificar_nao_consulta_e_aponta_a_mudanca_sem_expor_o_projeto(ambiente):
    raiz, bq = ambiente
    extract.run()
    consultas = (bq.consultas, bq.consultas_linhagem)
    manifesto = (raiz / "raw" / "_manifest.json").read_text(encoding="utf-8")

    r = extract.verificar()
    assert r["mudou_na_origem"] == [] and r["tabelas"]["t"]["arquivo"] == "ok"

    bq.regravar(reprocessada=True)
    r = extract.verificar(checar_arquivos=False)
    assert r["mudou_na_origem"] == ["t"] and "arquivo" not in r["tabelas"]["t"]
    alt = r["tabelas"]["t"]["fontes_alteradas"]["{project}.gold.fct"]
    assert alt["antes"]["modificada_em"] != alt["agora"]["modificada_em"]
    md = extract.relatorio_markdown(r)
    assert "`t`" in md and PROJ not in md and PROJ not in json.dumps(r)
    assert (bq.consultas, bq.consultas_linhagem) == consultas        # nenhuma consulta paga
    assert (raiz / "raw" / "_manifest.json").read_text(encoding="utf-8") == manifesto  # nada gravado


def test_verificar_detecta_arquivo_local_alterado_e_extracao_nova(ambiente, monkeypatch):
    raiz, bq = ambiente
    extract.run()
    (raiz / "raw" / "t.parquet").write_bytes(b"x")
    assert extract.verificar()["tabelas"]["t"]["arquivo"] == "alterado"
    (raiz / "sql" / "u.sql").write_text("SELECT id FROM `{project}.{gold}.fct`")
    monkeypatch.setattr(extract, "extractions", lambda: [extract.Extraction("t", "t.sql", {}, "teste"),
                                                         extract.Extraction("u", "u.sql", {}, "nova")])
    r = extract.verificar()
    assert r["mudou_na_origem"] == ["u"] and r["tabelas"]["u"]["nova"]


def test_verificar_anonimiza_erros_de_metadados(ambiente, monkeypatch):
    raiz, bq = ambiente

    def falha(client, tabelas):
        raise PermissionError(f"403 sem acesso a {TABELA}")
    monkeypatch.setattr(extract, "impressao_digital", falha)
    r = extract.verificar()
    assert r["erros"] == ["t"] and PROJ not in json.dumps(r)
    assert "{project}.gold.fct" in r["tabelas"]["t"]["erro"]


def test_lotes_gravam_os_mesmos_tipos_e_hash_do_to_dataframe(tmp_path):
    """Inteiros e booleanos anuláveis: o arquivo em lotes precisa sair igual ao do `to_dataframe()` antigo
    (mesmo hash de conteúdo e mesmos dtypes no pandas), senão o mesmo dado dispararia o retreino."""
    import pyarrow.parquet as pq

    df = pd.DataFrame({"ano": pd.array([2023, None, 2024] * 400, dtype="Int64"),
                       "capital": pd.array([True, None, False] * 400, dtype="boolean"),
                       "nome": ["a", None, "c"] * 400, "taxa": [1.5, np.nan, 3.0] * 400})
    antigo = tmp_path / "antigo.parquet"
    df.to_parquet(antigo, index=False, compression="zstd")              # o que o método antigo gravava
    da_api = pq.read_table(antigo).replace_schema_metadata(None)         # como os lotes chegam da API
    res = SimpleNamespace(to_arrow_iterable=lambda bqstorage_client=None: iter(da_api.to_batches(max_chunksize=7)))
    novo = tmp_path / "novo.parquet"
    assert extract._baixar_em_lotes(res, novo)[0] == 1_200
    assert extract.hash_conteudo(novo) == extract.hash_conteudo(antigo)
    assert dict(pd.read_parquet(novo).dtypes) == dict(df.dtypes)
