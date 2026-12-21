"""Ingestão das fontes (Gold/Silver da Fase 2 + Base dos Dados) para data/raw em Parquet.

Ingestão INCREMENTAL e auditável:

1. Impressão digital da origem, sem custo: para cada tabela citada no SQL, a API de metadados do BigQuery
   devolve `modified` e `num_rows` (nenhum byte faturado). Se o SQL e a impressão digital forem iguais aos
   do manifesto e o arquivo local estiver íntegro (SHA-256), a extração é PULADA.
2. Quando algo mudou, a consulta roda (com teto de bytes), e o resultado passa por um hash de CONTEÚDO que
   não depende da ordem das linhas (o BigQuery não garante ordem). Se o conteúdo for igual ao arquivo atual,
   o arquivo não é reescrito. Assim, as etapas seguintes do pipeline não re-treinam à toa.
3. Linhagem: para tabelas da Fase 2 (gold/silver), o manifesto registra os `_run_id` de origem, ligando
   cada linha do treino à execução da Fase 2 que a produziu.

O manifesto (`data/raw/_manifest.json`) é versionado. Por isso, o identificador do projeto GCP nunca é gravado
nele: aparece como `{project}`.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from src.config import ROOT, settings

log = logging.getLogger(__name__)
SQL_DIR = Path(__file__).parent / "sql"
_TABELA = re.compile(r"`([\w-]+\.[\w-]+\.[\w-]+)`")


@dataclass(frozen=True)
class Extraction:
    name: str
    sql: str
    params: dict
    description: str


def extractions() -> list[Extraction]:
    s = settings()
    anos = s["data"]["anos_aluno"]
    redes = s["data"]["redes_modelagem"]
    return [
        Extraction("alunos", "alunos.sql", {"anos": anos, "redes": redes},
                   "Alunos avaliados (Silver Fase 2), sem proficiência"),
        Extraction("porte_escola", "porte_escola.sql", {"anos": anos},
                   "Inscritos por escola no ano t"),
        Extraction("historico_municipio", "historico_municipio.sql", {},
                   "Resultado oficial municipal (Gold Fase 2)"),
        Extraction("metas_municipio", "metas_municipio.sql", {},
                   "Metas pactuadas municipais (Gold Fase 2)"),
        Extraction("censo_escola", "censo_escola.sql", {"anos": [2022, 2023, 2024, 2025]},
                   "Censo Escolar: escolas públicas com anos iniciais"),
        Extraction("municipio_inep", "municipio_inep.sql", {"anos": [2021, 2022, 2023, 2024]},
                   "Indicadores educacionais INEP por município"),
        Extraction("municipio_socioeconomico", "municipio_socioeconomico.sql", {},
                   "Atlas 2010 + Censo 2022 + diretório"),
        Extraction("municipio_economia", "municipio_economia.sql", {"anos": [2021, 2022, 2023, 2024]},
                   "PIB, população e FUNDEB por município"),
        Extraction("eda_proficiencia", "eda_proficiencia.sql", {"anos": anos, "redes": redes},
                   "Histograma agregado de proficiência (somente EDA)"),
        Extraction("resultado_uf", "resultado_uf.sql", {},
                   "Resultado oficial e meta por UF (somente validação do radar 2025)"),
    ]


def render(ex: Extraction) -> str:
    s = settings()
    g = s["gcp"]
    params = {
        "project": s.gcp_project,
        "silver": g["silver_dataset"],
        "gold": g["gold_dataset"],
        "public": g["public_project"],
        **{k: repr(list(v)) for k, v in ex.params.items()},
    }
    return (SQL_DIR / ex.sql).read_text(encoding="utf-8").format(**params)


def tabelas_fonte(sql: str) -> list[str]:
    """Tabelas totalmente qualificadas (projeto.dataset.tabela) citadas no SQL, sem repetição."""
    return sorted(set(_TABELA.findall(sql)))


def _anonimo(tabela: str) -> str:
    """Troca o projeto GCP do usuário por {project} (o manifesto é versionado)."""
    proj = settings().gcp_project
    return tabela.replace(proj, "{project}") if proj else tabela


def sha256_arquivo(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_conteudo(path: Path, batch_size: int = 500_000) -> str:
    """Hash do CONTEÚDO de um Parquet, independente da ordem das linhas.

    Soma (mod 2^64) do hash de cada linha + nomes e tipos das colunas. Lê em lotes para não carregar
    o arquivo inteiro na memória (alunos tem 3,35 milhões de linhas)."""
    import pyarrow.parquet as pq

    arq = pq.ParquetFile(path)
    total, n = 0, 0
    for batch in arq.iter_batches(batch_size=batch_size):
        h = pd.util.hash_pandas_object(batch.to_pandas(), index=False).to_numpy()
        total = (total + int(h.sum(dtype="uint64"))) % 2**64
        n += len(h)
    esquema = "|".join(f"{f.name}:{f.type}" for f in arq.schema_arrow)
    return hashlib.sha256(f"{esquema}#{n}#{total}".encode()).hexdigest()


def impressao_digital(client, tabelas: list[str]) -> dict:
    """Metadados das tabelas de origem (API gratuita). Views: hash da definição (o dado de uma view
    estática, como o Atlas 2010, só muda se a definição mudar)."""
    out = {}
    for t in tabelas:
        tb = client.get_table(t)
        info = {"tipo": tb.table_type, "modificada_em": tb.modified.isoformat(timespec="seconds"),
                "linhas": tb.num_rows}
        if tb.table_type == "VIEW":
            info["definicao_sha256"] = hashlib.sha256((tb.view_query or "").encode()).hexdigest()[:16]
        out[_anonimo(t)] = info
    return out


def _linhagem_fase2(client, tabelas: list[str], cfg) -> dict:
    """`_run_id` e último `_processed_at` das tabelas da Fase 2 (gold/silver) usadas na extração."""
    s = settings()
    alvo = {s["gcp"]["gold_dataset"], s["gcp"]["silver_dataset"]}
    out = {}
    for t in tabelas:
        if s.gcp_project and t.startswith(s.gcp_project + ".") and t.split(".")[1] in alvo:
            df = client.query(f"SELECT _run_id, MAX(_processed_at) AS processado_em FROM `{t}` GROUP BY 1",
                              job_config=cfg).result().to_dataframe()
            out[_anonimo(t)] = [{"run_id": r["_run_id"], "processado_em": r["processado_em"].isoformat()}
                                for r in df.to_dict("records")]
    return out


def _arquivo_integro(entry: dict, path: Path) -> bool:
    return path.exists() and entry.get("file_sha256") == sha256_arquivo(path)


def _hash_atual(entry: dict, path: Path, integro: bool) -> str | None:
    """Hash de conteúdo do arquivo local. O do manifesto só vale se o arquivo estiver íntegro: se ele foi
    corrompido ou editado, comparar com o manifesto descartaria o download novo e manteria o arquivo ruim."""
    if integro and entry.get("content_sha256"):
        return entry["content_sha256"]
    if not path.exists():
        return None
    try:
        return hash_conteudo(path)
    except Exception:  # arquivo ilegível: trata como ausente
        return None


def run(only: list[str] | None = None, dry_run: bool = False, force: bool = False) -> dict[str, str]:
    """Executa a ingestão. Devolve {extração: status}, com status em
    {'inalterada', 'conteudo_igual', 'atualizada', 'dry-run'}.

    dry_run=True só estima bytes (custo) sem baixar dados. force=True ignora a impressão digital."""
    from google.cloud import bigquery  # import tardio: o resto do projeto roda sem GCP

    s = settings()
    client = bigquery.Client(project=s.gcp_project, location=s["gcp"]["location"])
    out_dir = s.path("raw")
    manifest_path = out_dir / "_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    status: dict[str, str] = {}

    for ex in extractions():
        if only and ex.name not in only:
            continue
        sql = render(ex)
        query_sha = hashlib.sha256(sql.encode()).hexdigest()[:16]
        tabelas = tabelas_fonte(sql)
        cfg = bigquery.QueryJobConfig(
            dry_run=dry_run,
            use_query_cache=not dry_run,
            maximum_bytes_billed=s["gcp"]["maximum_bytes_billed"],
            labels={"app": "alfab-ml", "etapa": f"extract-{ex.name.replace('_', '-')}"},
        )
        if dry_run:
            job = client.query(sql, job_config=cfg)
            # Algumas consultas (ex.: com views da Base dos Dados) não informam estimativa no dry run.
            gib = (job.total_bytes_processed or 0) / 2**30
            log.info("[dry-run] %-26s %.3f GiB processados", ex.name, gib)
            manifest.setdefault("_dry_run", {})[ex.name] = round(gib, 4)
            status[ex.name] = "dry-run"
            continue

        path = out_dir / f"{ex.name}.parquet"
        entry = manifest.get(ex.name, {})
        fontes = impressao_digital(client, tabelas)
        integro = _arquivo_integro(entry, path)
        if not force and entry.get("query_sha256") == query_sha and entry.get("fontes") == fontes and integro:
            log.info("%-26s inalterada na origem: extração pulada", ex.name)
            status[ex.name] = "inalterada"
            continue

        job = client.query(sql, job_config=cfg)
        resultado = job.result()
        df = resultado.to_dataframe(create_bqstorage_client=True)
        linhas, colunas = len(df), list(df.columns)
        tmp = path.with_suffix(".parquet.tmp")
        df.to_parquet(tmp, index=False, compression="zstd")
        del df
        novo = hash_conteudo(tmp)
        atual = _hash_atual(entry, path, integro)
        if atual is not None and novo == atual:
            tmp.unlink()
            status[ex.name] = "conteudo_igual"
        else:
            os.replace(tmp, path)
            status[ex.name] = "atualizada"
        manifest[ex.name] = {
            "description": ex.description,
            "extracted_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "job_id": job.job_id,
            "query_sha256": query_sha,
            "bytes_billed": int(job.total_bytes_billed or 0),
            "rows": linhas,
            "columns": colunas,
            "file_sha256": sha256_arquivo(path),
            "content_sha256": novo,
            "fontes": fontes,
            "linhagem_fase2": _linhagem_fase2(client, tabelas, bigquery.QueryJobConfig(
                maximum_bytes_billed=s["gcp"]["maximum_bytes_billed"],
                labels={"app": "alfab-ml", "etapa": "extract-linhagem"})),
        }
        log.info("%-26s %-15s %9d linhas  %.3f GiB faturados", ex.name, status[ex.name], linhas,
                 (job.total_bytes_billed or 0) / 2**30)

    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    return status


def load(name: str) -> pd.DataFrame:
    path = settings().path("raw") / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Rode: python -m src pipeline")
    return pd.read_parquet(path)


__all__ = ["ROOT", "extractions", "hash_conteudo", "load", "render", "run", "sha256_arquivo", "tabelas_fonte"]
