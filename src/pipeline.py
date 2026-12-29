"""Pipeline de ingestão e treino: BigQuery (Fase 2 + fontes públicas) -> modelos avaliados e registrados.

    ingestao -> validar -> build -> eda
                                 -> treino_aluno -> interpretabilidade
                                 -> treino_municipio -> validacao_radar (+ resultado oficial 2025 por UF)
                                 -> clusters
                                                      -> notebooks (depende de todos os relatórios)

Cada etapa declara dependências, arquivos de entrada, código e seções de configuração. A ASSINATURA da etapa
é o SHA-256 disso tudo. Se a assinatura é igual à da última execução bem-sucedida e as saídas existem, a etapa
é pulada (cache). Mudou um dado na origem, um SQL, uma feature ou um hiperparâmetro? Só a etapa afetada e as
seguintes rodam de novo.

Cada execução grava um registro em reports/pipeline/ (etapas, status, tempos, assinaturas, status da
ingestão por tabela, linhagem até os `_run_id` da Fase 2 e os run_ids dos modelos produzidos).

Só UMA execução por vez: reports/pipeline/.trava (criada de forma atômica) guarda o PID e o instante de
criação do processo dono. Uma segunda execução falha com mensagem clara; uma trava de processo que já morreu
(queda, kill) é descartada sozinha.

Uso: python -m src pipeline [--plano] [--ate ETAPA] [--desde ETAPA] [--forcar ETAPA ...] [--sem-ingestao]
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)


class PipelineError(RuntimeError):
    pass


class PipelineEmExecucaoError(PipelineError):
    pass


def _processo_vivo(pid: int, criado_em: float | None) -> bool:
    """O PID existe E é o mesmo processo (o instante de criação confere: o SO reaproveita PIDs)."""
    import psutil
    try:
        proc = psutil.Process(pid)
        return criado_em is None or abs(proc.create_time() - criado_em) < 1.0
    except (psutil.NoSuchProcess, psutil.AccessDenied, ValueError):
        return False


class TravaExecucao:
    """Trava de execução única baseada em arquivo, criada com O_CREAT | O_EXCL (atômica no SO)."""

    def __init__(self, caminho: Path):
        self.caminho = Path(caminho)
        self._minha = False

    def _dono(self) -> dict | None:
        try:
            return json.loads(self.caminho.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def adquirir(self) -> None:
        import psutil
        self.caminho.parent.mkdir(parents=True, exist_ok=True)
        dados = {"pid": os.getpid(), "criado_em": psutil.Process().create_time(),
                 "inicio": datetime.now(UTC).isoformat(timespec="seconds")}
        for _ in range(2):
            try:
                fd = os.open(self.caminho, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                dono = self._dono()
                if dono and _processo_vivo(int(dono.get("pid", -1)), dono.get("criado_em")):
                    raise PipelineEmExecucaoError(
                        f"já existe um pipeline em execução (PID {dono['pid']}, desde {dono.get('inicio')}). "
                        f"Aguarde terminar; se tiver certeza de que não há outro, apague {self.caminho}.") from None
                log.warning("trava órfã descartada (%s)", dono)
                self.caminho.unlink(missing_ok=True)
                continue
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(dados, f)
            self._minha = True
            return
        raise PipelineEmExecucaoError(f"não foi possível obter a trava {self.caminho}")

    def liberar(self) -> None:
        if self._minha:
            dono = self._dono()
            if dono is None or dono.get("pid") == os.getpid():
                self.caminho.unlink(missing_ok=True)
            self._minha = False

    def __enter__(self):
        self.adquirir()
        return self

    def __exit__(self, *exc):
        self.liberar()


@dataclass(frozen=True)
class Etapa:
    nome: str
    executar: Callable[[dict], Any]
    depende: tuple[str, ...] = ()
    entradas: tuple[str, ...] = ()   # globs relativos à raiz (dados lidos)
    codigo: tuple[str, ...] = ()     # globs relativos à raiz (código que define o resultado)
    config: tuple[str, ...] = ()     # seções do settings.yaml que afetam o resultado
    saidas: tuple[str, ...] = ()     # arquivos que precisam existir para o cache valer
    sempre: bool = False             # roda sempre (a ingestão decide sozinha, por tabela, o que baixar)
    params: tuple[str, ...] = ()     # chaves do contexto que entram na assinatura (ex.: trials)
    descricao: str = ""


@dataclass
class Resultado:
    etapa: str
    status: str                      # executada | cache | falhou | bloqueada | pulada
    segundos: float = 0.0
    assinatura: str | None = None
    detalhe: Any = None


@dataclass
class Execucao:
    id: str
    inicio: str
    resultados: list[Resultado] = field(default_factory=list)


# --------------------------------------------------------------------------- motor genérico
def ordem_topologica(etapas: list[Etapa]) -> list[Etapa]:
    """Ordem estável (Kahn) respeitando dependências. Falha com dependência inexistente ou ciclo."""
    por_nome = {e.nome: e for e in etapas}
    for e in etapas:
        faltam = [d for d in e.depende if d not in por_nome]
        if faltam:
            raise PipelineError(f"etapa '{e.nome}' depende de etapa inexistente: {faltam}")
    grau = {e.nome: len(e.depende) for e in etapas}
    filhos: dict[str, list[str]] = {e.nome: [] for e in etapas}
    for e in etapas:
        for d in e.depende:
            filhos[d].append(e.nome)
    fila = [e.nome for e in etapas if grau[e.nome] == 0]
    ordem: list[str] = []
    while fila:
        n = fila.pop(0)
        ordem.append(n)
        for f in filhos[n]:
            grau[f] -= 1
            if grau[f] == 0:
                fila.append(f)
    if len(ordem) != len(etapas):
        raise PipelineError(f"ciclo entre as etapas: {sorted(set(grau) - set(ordem))}")
    return [por_nome[n] for n in ordem]


def ancestrais(etapas: list[Etapa], nome: str) -> set[str]:
    por_nome = {e.nome: e for e in etapas}
    out, pilha = set(), [nome]
    while pilha:
        for d in por_nome[pilha.pop()].depende:
            if d not in out:
                out.add(d)
                pilha.append(d)
    return out


def descendentes(etapas: list[Etapa], nome: str) -> set[str]:
    out, mudou = set(), True
    while mudou:
        mudou = False
        for e in etapas:
            if e.nome not in out and (nome in e.depende or out & set(e.depende)):
                out.add(e.nome)
                mudou = True
    return out


TEXTO = {".py", ".sql", ".yaml", ".yml", ".toml", ".md", ".json", ".csv", ".txt", ".ipynb"}


class _Hashes:
    """SHA-256 de arquivos com memo por (mtime, tamanho): re-hash só do que mudou no disco."""

    def __init__(self, memo: dict):
        self.memo = memo

    def arquivo(self, p: Path) -> str:
        st = p.stat()
        chave = str(p)
        m = self.memo.get(chave)
        if m and m[0] == st.st_mtime_ns and m[1] == st.st_size:
            return m[2]
        h = hashlib.sha256()
        if p.suffix.lower() in TEXTO:
            # Fim de linha normalizado: o mesmo código tem a mesma assinatura em Windows (CRLF) e Linux (LF),
            # e um checkout que só troca o fim de linha não invalida o cache.
            h.update(p.read_bytes().replace(b"\r\n", b"\n"))
        else:
            with open(p, "rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
        self.memo[chave] = [st.st_mtime_ns, st.st_size, h.hexdigest()]
        return h.hexdigest()


def _expandir(raiz: Path, globs: tuple[str, ...]) -> list[Path]:
    """Arquivos que casam com os globs (relativos à raiz), sem repetição e em ordem estável."""
    return sorted({p for g in globs for p in raiz.glob(g) if p.is_file()})


def assinatura(etapa: Etapa, raiz: Path, hashes: _Hashes, config: dict, ctx: dict) -> str:
    partes = {
        "entradas": {p.relative_to(raiz).as_posix(): hashes.arquivo(p) for p in _expandir(raiz, etapa.entradas)},
        "codigo": {p.relative_to(raiz).as_posix(): hashes.arquivo(p) for p in _expandir(raiz, etapa.codigo)},
        "config": {k: config.get(k) for k in etapa.config},
        "params": {k: ctx.get(k) for k in etapa.params},
    }
    return hashlib.sha256(json.dumps(partes, sort_keys=True, default=str).encode()).hexdigest()


def executar(etapas: list[Etapa], raiz: Path, estado_path: Path, config: dict, ctx: dict | None = None,
             ate: str | None = None, desde: str | None = None, forcar: set[str] | None = None,
             pular: set[str] | None = None, plano: bool = False) -> Execucao:
    """Executa as etapas em ordem topológica com cache por assinatura.

    ate:    roda só a etapa e seus ancestrais.
    desde:  força a etapa e todas as que dependem dela.
    forcar: força etapas específicas (as dependentes rodam se a assinatura delas mudar).
    pular:  não executa (ex.: ingestão sem credenciais); as dependentes usam o que já está no disco.
    plano:  não executa nada; informa o que rodaria.
    """
    ctx = dict(ctx or {})
    forcar = set(forcar or set())
    pular = set(pular or set())
    ordem = ordem_topologica(etapas)
    nomes = {e.nome for e in etapas}
    for n in [ate, desde, *forcar, *pular]:
        if n and n not in nomes:
            raise PipelineError(f"etapa desconhecida: '{n}'. Etapas: {[e.nome for e in ordem]}")
    if ate:
        alvo = ancestrais(etapas, ate) | {ate}
        ordem = [e for e in ordem if e.nome in alvo]
    if desde:
        forcar |= {desde} | descendentes(etapas, desde)

    estado = json.loads(estado_path.read_text(encoding="utf-8")) if estado_path.exists() else {}
    hashes = _Hashes(estado.setdefault("_hashes", {}))
    ex = Execucao(id=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
                  inicio=datetime.now(UTC).isoformat(timespec="seconds"))
    rodou: set[str] = set()   # etapas executadas (ou que executariam, no plano) nesta execução
    interrompidas: set[str] = set()  # falharam ou foram bloqueadas: suas dependentes não rodam

    for e in ordem:
        causa = interrompidas & set(e.depende)
        if causa:
            log.warning("[%s] bloqueada: depende de %s, que não concluiu", e.nome, sorted(causa))
            ex.resultados.append(Resultado(e.nome, "bloqueada", detalhe=f"depende de {sorted(causa)}"))
            interrompidas.add(e.nome)
            continue
        if e.nome in pular:
            log.info("[%s] pulada por opção", e.nome)
            ex.resultados.append(Resultado(e.nome, "pulada"))
            continue
        sig = assinatura(e, raiz, hashes, config, ctx)
        saidas_ok = all(_expandir(raiz, (s,)) for s in e.saidas)
        upstream_mudou = bool(rodou & set(e.depende)) and plano  # no plano, a entrada nova ainda não existe
        em_cache = (not e.sempre and e.nome not in forcar and not upstream_mudou and saidas_ok
                    and estado.get(e.nome, {}).get("assinatura") == sig)
        if em_cache:
            log.info("[%s] em cache (assinatura %s)", e.nome, sig[:10])
            ex.resultados.append(Resultado(e.nome, "cache", assinatura=sig))
            continue
        motivo = ("sempre verifica a origem" if e.sempre else "forçada" if e.nome in forcar
                  else "saídas ausentes" if not saidas_ok else "entradas/código/config mudaram")
        if plano:
            log.info("[%s] EXECUTARIA (%s)", e.nome, motivo)
            ex.resultados.append(Resultado(e.nome, "executaria", assinatura=sig, detalhe=motivo))
            rodou.add(e.nome)
            continue
        log.info("[%s] executando (%s) | %s", e.nome, motivo, e.descricao)
        t0 = time.time()
        try:
            detalhe = e.executar(ctx)
        except Exception as err:  # registra e bloqueia as seguintes; o erro original sobe no final
            log.exception("[%s] FALHOU", e.nome)
            ex.resultados.append(Resultado(e.nome, "falhou", time.time() - t0, sig, f"{type(err).__name__}: {err}"))
            interrompidas.add(e.nome)
            continue
        # A assinatura gravada é a das ENTRADAS consumidas (calculada antes de rodar).
        estado[e.nome] = {"assinatura": sig, "concluida_em": datetime.now(UTC).isoformat(timespec="seconds")}
        estado_path.parent.mkdir(parents=True, exist_ok=True)
        estado_path.write_text(json.dumps(estado, indent=1), encoding="utf-8")
        ex.resultados.append(Resultado(e.nome, "executada", time.time() - t0, sig, detalhe))
        rodou.add(e.nome)
        log.info("[%s] concluída em %.1f s", e.nome, time.time() - t0)

    if not plano:
        estado_path.parent.mkdir(parents=True, exist_ok=True)
        estado_path.write_text(json.dumps(estado, indent=1), encoding="utf-8")
    return ex


# --------------------------------------------------------------------------- etapas do projeto
def _ingestao(ctx: dict) -> dict:
    from src.data.extract import run
    return run(force=ctx.get("forcar_ingestao", False))


def _validar(ctx: dict) -> dict:

    from src.config import settings
    from src.data.contracts import RAW_CONTRACTS, validate_raw_arquivo
    from src.modeling.registry import write_json

    s = settings()
    resumo = {}
    for nome in RAW_CONTRACTS:
        resumo[nome] = validate_raw_arquivo(nome, s.path("raw") / f"{nome}.parquet")
        log.info("  contrato raw OK: %-26s %s", nome, resumo[nome])
    write_json(resumo, s.path("reports") / "pipeline" / "validacao_raw.json")
    return resumo


def _build(ctx: dict) -> None:
    from src.data.build import build_base_aluno, build_base_municipio
    build_base_aluno()
    build_base_municipio()


def _eda(ctx: dict) -> None:
    from src.visualization.eda import run
    run()


def _treino_aluno(ctx: dict) -> dict:
    from src.modeling.train_aluno import run
    r = run(n_trials=ctx.get("trials"), skip_tuning=ctx.get("skip_tuning", False))
    return {"run_id": r["run_id"], "auc_teste_lgbm": round(r["teste"]["lgbm"]["roc_auc"], 4)}


def _interpretabilidade(ctx: dict) -> None:
    from src.evaluation.interpretability import run
    run()


def _treino_municipio(ctx: dict) -> dict:
    from src.modeling.municipal import run
    r = run()
    return {"run_id": r.get("run_id"), "campeao": r.get("campeao")}


def _clusters(ctx: dict) -> dict:
    from src.modeling.clustering import run
    r = run()
    return {"k": r.get("k_escolhido")}


def _validacao_radar(ctx: dict) -> dict:
    from src.evaluation.radar_2025 import run
    r = run()
    return {"erro_delta_medio_pp": round(r["erro_delta"]["medio_pp"], 2),
            "mudam_de_faixa": r["sensibilidade_ajuste_uf"]["municipios_que_mudam_de_faixa"]}


def _notebooks(ctx: dict) -> None:
    import glob
    import subprocess
    import sys

    from src.config import ROOT
    subprocess.run([sys.executable, str(ROOT / "scripts" / "gerar_notebooks.py")], check=True, cwd=ROOT)
    subprocess.run([sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
                    "--ExecutePreprocessor.kernel_name=alfab-ml", "--ExecutePreprocessor.timeout=900",
                    *sorted(glob.glob(str(ROOT / "notebooks" / "*.ipynb")))], check=True, cwd=ROOT)


FUNCOES: dict[str, Callable[[dict], Any]] = {
    "ingestao": _ingestao, "validar": _validar, "build": _build, "eda": _eda, "treino_aluno": _treino_aluno,
    "interpretabilidade": _interpretabilidade, "treino_municipio": _treino_municipio, "clusters": _clusters,
    "validacao_radar": _validacao_radar,
    "notebooks": _notebooks,
}
ENV_LOG = "ALFAB_LOG_ARQUIVO"
# Tabelas raw que o build lê. Explícitas (e não data/raw/*.parquet): uma tabela nova usada só na
# validação (ex.: resultado_uf) não pode invalidar o build e, em cascata, o retreino de todos os modelos.
RAW_BUILD = tuple(f"data/raw/{t}.parquet" for t in (
    "alunos", "porte_escola", "historico_municipio", "metas_municipio", "censo_escola", "municipio_inep",
    "municipio_socioeconomico", "municipio_economia"))


def executar_etapa_no_processo(nome: str, ctx: dict, saida: Path) -> int:
    """Ponto de entrada do processo filho (`python -m src etapa`): roda a etapa e grava o detalhe ou o erro."""
    from src.modeling.registry import write_json
    try:
        detalhe = FUNCOES[nome](ctx)
    except Exception as err:
        log.exception("[%s] erro no processo isolado", nome)
        write_json({"erro": f"{type(err).__name__}: {err}"}, saida)
        return 1
    write_json({"detalhe": detalhe}, saida)
    return 0


def isolada(nome: str) -> Callable[[dict], Any]:
    """Envolve uma etapa para rodar em um processo Python próprio.

    Por quê: no mesmo processo, a memória das etapas anteriores (3,35 milhões de alunos na ingestão,
    validação e build) não volta ao sistema operacional, e o treino esgotava 8 GB de RAM. Em processo
    próprio, cada etapa começa com a máquina livre, e uma falha grave (falta de memória, segfault de
    biblioteca nativa) derruba só a etapa, não o orquestrador."""
    def rodar(ctx: dict) -> Any:
        import subprocess
        import sys
        import tempfile

        from src.config import ROOT
        with tempfile.TemporaryDirectory() as tmp:
            saida = Path(tmp) / "resultado.json"
            cmd = [sys.executable, "-m", "src", "etapa", nome, "--ctx", json.dumps(ctx), "--saida", str(saida)]
            proc = subprocess.run(cmd, cwd=ROOT, env=os.environ.copy())
            res = json.loads(saida.read_text(encoding="utf-8")) if saida.exists() else {}
        if proc.returncode != 0:
            raise PipelineError(res.get("erro") or f"processo da etapa terminou com código {proc.returncode} "
                                "(possível falta de memória; veja o log da execução)")
        return res.get("detalhe")
    rodar.__name__ = f"isolada_{nome}"
    return rodar


VIS = ("src/visualization/plots.py", "src/visualization/theme.py")
PRE = ("src/preprocessing/*.py", "config/features.yaml")


def etapas_projeto(isolar: bool = True) -> list[Etapa]:
    """Etapas do projeto. isolar=True (padrão): cada uma em processo próprio."""
    def _fn(nome: str) -> Callable[[dict], Any]:
        return isolada(nome) if isolar else FUNCOES[nome]

    return [
        Etapa("ingestao", _fn("ingestao"), sempre=True, codigo=("src/data/extract.py", "src/data/sql/*.sql"),
              saidas=("data/raw/_manifest.json",),
              descricao="BigQuery -> data/raw (incremental por impressão digital da origem)"),
        Etapa("validar", _fn("validar"), depende=("ingestao",), entradas=("data/raw/*.parquet",),
              codigo=("src/data/contracts.py",), saidas=("reports/pipeline/validacao_raw.json",),
              descricao="contratos da camada raw (esquema, chaves, domínios, vazamento)"),
        Etapa("build", _fn("build"), depende=("validar",), entradas=RAW_BUILD,
              codigo=("src/data/build.py", "src/data/contracts.py"), config=("data", "municipio"),
              saidas=("data/processed/base_aluno.parquet", "data/processed/base_municipio.parquet"),
              descricao="data/raw -> bases analíticas (aluno comprimido e município)"),
        Etapa("eda", _fn("eda"), depende=("build",),
              entradas=("data/processed/*.parquet", "data/raw/alunos.parquet", "data/raw/eda_proficiencia.parquet",
                        "data/raw/historico_municipio.parquet"),
              # splits.py e a semente (project) definem o teste que a EDA deixa de fora.
              codigo=("src/visualization/eda.py", "src/modeling/splits.py", "src/evaluation/metrics.py", *VIS, *PRE),
              config=("project", "aluno"),
              saidas=("reports/eda/eda_resumo.json",), descricao="análise exploratória (municípios de treino)"),
        Etapa("treino_aluno", _fn("treino_aluno"), depende=("build",),
              entradas=("data/processed/base_aluno.parquet",),
              codigo=("src/modeling/train_aluno.py", "src/modeling/splits.py", "src/modeling/tuning.py",
                      "src/modeling/calibration.py", "src/modeling/registry.py", "src/evaluation/metrics.py",
                      *PRE, *VIS),
              config=("project", "aluno"), params=("trials", "skip_tuning"),
              saidas=("reports/metricas_aluno.json", "reports/aluno_matriz_confusao.json",
                      "reports/aluno_limiares.csv", "models/aluno/LATEST"),
              descricao="modelo de aluno: tuning, CV agrupada, teste, ablação, equidade, registro"),
        Etapa("interpretabilidade", _fn("interpretabilidade"), depende=("treino_aluno",),
              entradas=("models/aluno/LATEST", "data/processed/base_aluno.parquet",
                        "reports/split_municipios_teste.json"),
              codigo=("src/evaluation/interpretability.py", *PRE, *VIS), config=("aluno",),
              saidas=("reports/interpretabilidade.json",), descricao="SHAP, permutação e ganho"),
        Etapa("treino_municipio", _fn("treino_municipio"), depende=("build",),
              entradas=("data/processed/base_municipio.parquet",),
              codigo=("src/modeling/municipal.py", "src/modeling/registry.py", "src/evaluation/metrics.py",
                      *PRE, *VIS),
              config=("project", "municipio"),
              saidas=("reports/metricas_municipio.json", "reports/risco_municipios_2025.csv",
                      "reports/municipio_residuos_oof.csv"),
              descricao="taxa t+1, incerteza, risco de não atingir a meta, backtest"),
        Etapa("clusters", _fn("clusters"), depende=("build",), entradas=("data/processed/base_municipio.parquet",),
              codigo=("src/modeling/clustering.py", "src/modeling/municipal.py", *VIS),
              config=("project", "municipio", "clusters"), saidas=("reports/clusters.json",),
              descricao="perfis territoriais"),
        Etapa("validacao_radar", _fn("validacao_radar"), depende=("validar", "treino_municipio"),
              entradas=("data/raw/resultado_uf.parquet", "reports/risco_municipios_2025.csv",
                        "reports/municipio_residuos_oof.csv", "reports/metricas_municipio.json"),
              codigo=("src/evaluation/radar_2025.py", "src/modeling/municipal.py", *VIS),
              saidas=("reports/validacao_radar_2025.json",),
              descricao="radar 2025 x resultado oficial 2025 por UF (validação e sensibilidade)"),
        Etapa("notebooks", _fn("notebooks"),
              depende=("eda", "interpretabilidade", "treino_municipio", "clusters", "validacao_radar"),
              entradas=("reports/*.json", "reports/*.csv", "reports/eda/*", "images/*.png"),
              codigo=("scripts/gerar_notebooks.py",), saidas=("notebooks/*.ipynb",),
              descricao="gera e executa os notebooks com as saídas atuais"),
    ]


def _linhagem() -> dict:
    """Fontes (impressão digital + `_run_id` da Fase 2) e modelos produzidos, para o registro da execução."""
    from src.config import settings
    s = settings()
    man_path = s.path("raw") / "_manifest.json"
    man = json.loads(man_path.read_text(encoding="utf-8")) if man_path.exists() else {}
    fontes = {k: {"linhas": v.get("rows"), "content_sha256": (v.get("content_sha256") or "")[:16],
                  "extraida_em": v.get("extracted_at"), "fase2_run_id": v.get("linhagem_fase2")}
              for k, v in man.items() if isinstance(v, dict) and "rows" in v}
    modelos = {}
    for exp in ("aluno", "aluno_logreg", "municipio"):
        p = s.path("models") / exp / "LATEST"
        if p.exists():
            modelos[exp] = p.read_text(encoding="utf-8").strip()
    return {"fontes": fontes, "modelos": modelos}


def run(plano: bool = False, ate: str | None = None, desde: str | None = None, forcar: list[str] | None = None,
        sem_ingestao: bool = False, forcar_ingestao: bool = False, trials: int | None = None,
        skip_tuning: bool = False, isolar: bool = True) -> Execucao:
    from src.config import ROOT, settings
    from src.modeling.registry import _git_sha, write_json

    s = settings()
    dir_pipe = s.path("reports") / "pipeline"
    dir_exec = dir_pipe / "execucoes"
    dir_exec.mkdir(parents=True, exist_ok=True)
    trava = TravaExecucao(dir_pipe / ".trava")
    if not plano:  # o plano só lê o estado; não precisa (nem deve) disputar a trava
        trava.adquirir()
    log_path = dir_exec / f"{datetime.now(UTC):%Y%m%dT%H%M%SZ}.log"
    handler = logging.FileHandler(log_path, encoding="utf-8")
    os.environ[ENV_LOG] = str(log_path)  # herdado pelos processos das etapas
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
    logging.getLogger().addHandler(handler)
    try:
        config = {k: s[k] for k in ("project", "data", "aluno", "municipio", "clusters")}
        ctx = {"trials": trials, "skip_tuning": skip_tuning, "forcar_ingestao": forcar_ingestao}
        ex = executar(etapas_projeto(isolar), ROOT, dir_pipe / "estado.json", config, ctx, ate=ate, desde=desde,
                      forcar=set(forcar or []), pular={"ingestao"} if sem_ingestao else set(), plano=plano)
        registro = {
            "id": ex.id, "inicio": ex.inicio, "fim": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": _git_sha(), "plano": plano,
            "opcoes": {"isolar": isolar, "ate": ate, "desde": desde, "forcar": forcar, "sem_ingestao": sem_ingestao,
                       "forcar_ingestao": forcar_ingestao, **ctx},
            "etapas": [{"etapa": r.etapa, "status": r.status, "segundos": round(r.segundos, 1),
                        "assinatura": (r.assinatura or "")[:16], "detalhe": r.detalhe} for r in ex.resultados],
            **_linhagem(),
        }
        if not plano:
            write_json(registro, dir_exec / f"{ex.id}.json")
            write_json(registro, dir_pipe / "ultima_execucao.json")
        _resumo(ex)
        falhas = [r for r in ex.resultados if r.status == "falhou"]
        if falhas:
            raise PipelineError(f"etapa '{falhas[0].etapa}' falhou: {falhas[0].detalhe}")
        return ex
    finally:
        logging.getLogger().removeHandler(handler)
        handler.close()
        os.environ.pop(ENV_LOG, None)
        trava.liberar()


def _resumo(ex: Execucao) -> None:
    log.info("%-20s %-11s %8s", "etapa", "status", "tempo")
    for r in ex.resultados:
        log.info("%-20s %-11s %7.1fs", r.etapa, r.status, r.segundos)
