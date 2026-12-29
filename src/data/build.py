"""Construção das bases analíticas a partir de data/raw.

Regras temporais (ADR-003) aplicadas aqui, num único lugar:
  * Censo Escolar ............ mesmo ano t (referência em maio, antes da prova)
  * INEP, PIB, FUNDEB ........ t-1
  * histórico de desempenho .. t-1 (outra coorte de alunos)
  * Atlas 2010 / Censo 2022 .. estrutural

O id_escola do microdado é pseudonimizado pelo INEP e NÃO casa com o Censo Escolar (ADR-005).
Por isso o Censo entra como PERFIL DA REDE: município x rede x ano, ponderado por matrículas
de anos iniciais. Não tentamos reidentificar escolas.

Saídas (data/processed):
  base_aluno.parquet       grão aluno x ano, alvo `nao_alfabetizado`
  base_municipio.parquet   grão município x ano t (rede municipal), alvo `taxa_t_mais_1`
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from src.config import settings
from src.data.contracts import validate_base_aluno, validate_base_municipio
from src.data.extract import load

log = logging.getLogger(__name__)

LOCALIZACAO = {"1": "urbana", "2": "rural"}
LOCALIZACAO_DIFERENCIADA = {
    "0": "nenhuma", "1": "assentamento", "2": "terra_indigena",
    "3": "quilombola", "8": "comunidade_tradicional",
}
REDE_CENSO = {"2": "estadual", "3": "municipal"}
INFRA_ITENS = ["agua_potavel", "energia_rede_publica", "esgoto_rede_publica", "banheiro",
               "biblioteca_ou_sala_leitura", "laboratorio_informatica", "quadra_esportes", "internet",
               "alimentacao", "parque_infantil"]
FLAGS_REDE = ["agua_potavel", "esgoto_rede_publica", "biblioteca_ou_sala_leitura", "laboratorio_informatica",
              "quadra_esportes", "parque_infantil", "material_pedagogico_infantil", "internet_aprendizagem",
              "banda_larga", "orgao_conselho_escolar", "organizacao_fundamental_ciclo", "profissional_bibliotecario"]


def _norm_code(s: pd.Series) -> pd.Series:
    """'1.0' / 1 / '1' -> '1'; nulo preservado."""
    return s.astype("string").str.replace(r"\.0$", "", regex=True)


def censo_escola() -> pd.DataFrame:
    c = load("censo_escola").copy()
    c["localizacao"] = _norm_code(c["tipo_localizacao"]).map(LOCALIZACAO)
    c["localizacao_diferenciada"] = (
        _norm_code(c["tipo_localizacao_diferenciada"]).map(LOCALIZACAO_DIFERENCIADA).fillna("nenhuma"))
    c["rede_canonica"] = _norm_code(c["rede_codigo"]).map(REDE_CENSO)
    c = c.drop(columns=["tipo_localizacao", "tipo_localizacao_diferenciada", "rede_codigo"])
    dup = c.duplicated(["ano", "id_escola"]).sum()
    if dup:
        raise ValueError(f"censo_escola com {dup} chaves (ano, id_escola) duplicadas")
    num = c.columns.difference(["id_escola", "id_municipio", "sigla_uf", "localizacao",
                                "localizacao_diferenciada", "rede_canonica"])
    c[num] = c[num].apply(pd.to_numeric, errors="coerce").astype("float64")
    c["biblioteca_ou_sala_leitura"] = c[["biblioteca", "biblioteca_sala_leitura", "sala_leitura"]].max(axis=1)
    c["indice_infraestrutura"] = c[INFRA_ITENS].mean(axis=1, skipna=True)
    return c


def perfil_rede(c: pd.DataFrame) -> pd.DataFrame:
    """Perfil da rede (município x rede x ano) a partir das escolas com anos iniciais (AI).

    Proporções ponderadas por matrícula de AI: representam a escola "do aluno típico" da rede.
    """
    c = c.copy()
    w = c["quantidade_matricula_fundamental_anos_iniciais"].fillna(0)
    c["_w"] = w
    for f in [*FLAGS_REDE, "indice_infraestrutura"]:
        c[f"_w_{f}"] = c[f] * w
    c["_rural"] = (c["localizacao"] == "rural") * w
    c["_diferenciada"] = (c["localizacao_diferenciada"] != "nenhuma") * w
    eb = c["quantidade_matricula_educacao_basica"].fillna(0)
    soma = {
        "_integral": c["quantidade_matricula_fundamental_anos_iniciais_integral"],
        "_turmas": c["quantidade_turma_fundamental_anos_iniciais"],
        "_docentes": c["quantidade_docente_fundamental_anos_iniciais"],
        "_eb": eb,
        "_res_rural": c["quantidade_matricula_zona_residencia_rural"],
        "_transporte": c["quantidade_matricula_utiliza_transporte_publico"],
        "_ppi": c["quantidade_matricula_preta"].fillna(0) + c["quantidade_matricula_parda"].fillna(0)
                + c["quantidade_matricula_indigena"].fillna(0),
        "_cor_nd": c["quantidade_matricula_nao_declarada"],
        "_especial": c["quantidade_matricula_especial"],
        # quantidade_computador_aluno é extraída, mas fica fora: vem vazia na origem nos anos usados e a razão
        # computadores/aluno saía 0 em todas as redes (ganho, SHAP e permutação nulos no modelo).
    }
    for k, v in soma.items():
        c[k] = v.fillna(0)
    g = c.groupby(["id_municipio", "ano", "rede_canonica"])
    sw = g["_w"].sum().replace(0, np.nan)
    seb = g["_eb"].sum().replace(0, np.nan)

    def razao(num, den, lo=0.0, hi=1.0):
        return (num / den).clip(lo, hi)

    out = pd.DataFrame({
        "rede_n_escolas_ai": g.size().astype(float),
        "rede_log_matriculas_ai": np.log1p(g["_w"].sum()),
        "rede_matriculas_por_escola": g["_w"].mean(),
        "rede_alunos_por_turma": razao(g["_w"].sum(), g["_turmas"].sum().replace(0, np.nan), 1, 60),
        "rede_alunos_por_docente": razao(g["_w"].sum(), g["_docentes"].sum().replace(0, np.nan), 1, 80),
        "rede_prop_integral": razao(g["_integral"].sum(), sw),
        "rede_prop_matricula_escola_rural": razao(g["_rural"].sum(), sw),
        "rede_prop_area_diferenciada": razao(g["_diferenciada"].sum(), sw),
        "rede_prop_residencia_rural": razao(g["_res_rural"].sum(), seb),
        "rede_prop_transporte_publico": razao(g["_transporte"].sum(), seb),
        "rede_prop_pretos_pardos_indigenas": razao(g["_ppi"].sum(), seb),
        "rede_prop_cor_nao_declarada": razao(g["_cor_nd"].sum(), seb),
        "rede_prop_educacao_especial": razao(g["_especial"].sum(), seb),
        "rede_indice_infraestrutura": g["_w_indice_infraestrutura"].sum() / sw,
        **{f"rede_prop_{f}": g[f"_w_{f}"].sum() / sw for f in FLAGS_REDE},
    })
    return out.reset_index()


def _lag(df: pd.DataFrame, keys: list[str], cols: list[str], suffix: str = "_t1") -> pd.DataFrame:
    """Desloca o ano em +1: o valor observado em t-1 vira feature do ano t."""
    out = df[keys + ["ano"] + cols].copy()
    out["ano"] = out["ano"] + 1
    return out.rename(columns={c: f"{c}{suffix}" for c in cols})


# Portão de plausibilidade da fonte INEP (ADR-008). Medianas nacionais esperadas por indicador.
# Em 2023-2024 a tabela da Base dos Dados tem colunas desalinhadas (ex.: docentes com superior
# cai de 94% para 18%, abandono nos anos iniciais sobe de 0% para 28%).
PLAUSIBILIDADE_INEP = {
    "inep_horas_aula_diarias": (3.5, 6.0),
    "inep_docentes_superior": (70.0, 100.0),
    "inep_abandono_anos_iniciais": (0.0, 3.0),
    "inep_distorcao_idade_serie": (1.0, 15.0),
}


def anos_inep_validos(inep: pd.DataFrame) -> list[int]:
    med = inep.groupby("ano").median(numeric_only=True)
    ok = pd.Series(True, index=med.index)
    for col, (lo, hi) in PLAUSIBILIDADE_INEP.items():
        ok &= med[col].between(lo, hi)
    invalidos = sorted(int(a) for a in ok[~ok].index)
    if invalidos:
        log.warning("INEP: anos reprovados no portão de plausibilidade (colunas desalinhadas na fonte): %s",
                    invalidos)
    return sorted(int(a) for a in ok[ok].index)


def _lag_ultimo_valido(df: pd.DataFrame, cols: list[str], anos_validos: list[int], anos_alvo: list[int],
                       suffix: str = "_t1") -> pd.DataFrame:
    """Para cada ano-alvo t, usa o ÚLTIMO ano válido <= t-1. O sufixo _t1 significa
    'disponível até t-1' (disponibilidade), e a coluna inep_ano_ref registra o ano usado."""
    partes = []
    for t in anos_alvo:
        cand = [a for a in anos_validos if a <= t - 1]
        if not cand:
            continue
        ref = max(cand)
        p = df[df["ano"] == ref][["id_municipio", *cols]].copy()
        p["ano"], p["inep_ano_ref"] = t, ref
        partes.append(p)
    out = pd.concat(partes, ignore_index=True)
    return out.rename(columns={c: f"{c}{suffix}" for c in cols})


def municipio_contexto() -> pd.DataFrame:
    """Contexto municipal por ano t: estrutural + INEP (último ano válido <= t-1) + PIB/FUNDEB de t-1."""
    socio = load("municipio_socioeconomico")
    inep = load("municipio_inep")
    eco = load("municipio_economia")
    inep_cols = [c for c in inep.columns if c not in ("ano", "id_municipio")]
    inep_l = _lag_ultimo_valido(inep, inep_cols, anos_inep_validos(inep), [2022, 2023, 2024, 2025])
    eco_l = _lag(eco, ["id_municipio"], [c for c in eco.columns if c not in ("ano", "id_municipio")])
    ctx = inep_l.merge(eco_l, on=["id_municipio", "ano"], how="outer")
    return ctx.merge(socio, on="id_municipio", how="left")


def comprimir_alunos(alunos: pd.DataFrame) -> pd.DataFrame:
    """Compressão SEM PERDA do grão aluno (ADR-006).

    Todas as features disponíveis são constantes dentro de (ano, escola, rede): o microdado não traz
    atributo individual além do caderno (excluído, EDA E8). Logo, para qualquer estimador com perda
    ponderada, a log-verossimilhança de N alunos é a soma de duas parcelas por escola:
        sum_i w_i * l(y_i, p_escola) = W1 * l(1, p_escola) + W0 * l(0, p_escola)
    com W1/W0 = soma dos pesos amostrais dos (não) alfabetizados. AUC, log loss e Brier ponderados
    também são idênticos (alunos da mesma escola recebem o mesmo escore). A previsão continua sendo
    por aluno: P(não alfabetizado | contexto da escola do aluno).
    """
    a = alunos[["ano", "id_escola", "id_municipio", "sigla_uf", "rede_canonica", "peso_aluno", "alfabetizado"]]
    a = a.assign(nao_alfabetizado=(~a["alfabetizado"].astype(bool)).astype("int8"))
    chaves = ["ano", "id_escola", "rede_canonica", "nao_alfabetizado"]
    # cada escola pertence a um único município/UF
    amb = a.groupby(["ano", "id_escola"], observed=True)["id_municipio"].nunique()
    if (amb > 1).any():
        raise ValueError(f"{int((amb > 1).sum())} escolas em mais de um município")
    out = a.groupby(chaves, observed=True, sort=False).agg(
        id_municipio=("id_municipio", "first"), sigla_uf=("sigla_uf", "first"),
        peso_aluno=("peso_aluno", "sum"), n_alunos=("peso_aluno", "size")).reset_index()
    out["ano"] = out["ano"].astype("int64")
    return out


COLUNAS_COMPRESSAO = ["ano", "id_escola", "id_municipio", "sigla_uf", "rede_canonica", "peso_aluno", "alfabetizado"]


def comprimir_alunos_arquivo(path, batch_size: int = 500_000) -> pd.DataFrame:
    """comprimir_alunos lendo o Parquet em lotes: mesmo resultado, memória constante.

    A compressão é uma soma por (ano, escola, rede, desfecho), então pode ser feita por lote e
    re-agregada sem perda. Só as 7 colunas necessárias são lidas (id_aluno, em texto, fica no disco)."""
    import pyarrow.parquet as pq

    parciais = []
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=COLUNAS_COMPRESSAO):
        a = batch.to_pandas()
        a = a.assign(nao_alfabetizado=(~a["alfabetizado"].astype(bool)).astype("int8")).drop(columns="alfabetizado")
        parciais.append(a.groupby(["ano", "id_escola", "rede_canonica", "nao_alfabetizado", "id_municipio",
                                   "sigla_uf"], observed=True, sort=False)
                        .agg(peso_aluno=("peso_aluno", "sum"), n_alunos=("peso_aluno", "size")).reset_index())
    p = pd.concat(parciais, ignore_index=True)
    amb = p.groupby(["ano", "id_escola"], observed=True)["id_municipio"].nunique()
    if (amb > 1).any():
        raise ValueError(f"{int((amb > 1).sum())} escolas em mais de um município")
    out = p.groupby(["ano", "id_escola", "rede_canonica", "nao_alfabetizado"], observed=True, sort=False).agg(
        id_municipio=("id_municipio", "first"), sigla_uf=("sigla_uf", "first"),
        peso_aluno=("peso_aluno", "sum"), n_alunos=("n_alunos", "sum")).reset_index()
    out["ano"] = out["ano"].astype("int64")
    out["n_alunos"] = out["n_alunos"].astype("int64")
    return out


def build_base_aluno() -> pd.DataFrame:
    s = settings()
    porte = load("porte_escola")
    base = comprimir_alunos_arquivo(s.path("raw") / "alunos.parquet")
    log.info("compressão sem perda: %d alunos -> %d linhas (escola x ano x rede x desfecho)",
             int(base["n_alunos"].sum()), len(base))
    base = base.merge(porte, on=["ano", "id_escola", "rede_canonica"], how="left", validate="many_to_one")

    # Sem histórico da ESCOLA: o id_escola é re-sorteado a cada edição do INEP (ADR-005).
    # A junção por id entre anos ligaria escolas diferentes (só 2,4% caem no mesmo município).

    hm = load("historico_municipio")
    # (proporção por nível de desempenho é nula em 2023 na fonte; não entra)
    hm = hm[["ano", "id_municipio", "rede_canonica", "taxa_alfabetizacao", "media_portugues"]]
    hm = hm.rename(columns={"taxa_alfabetizacao": "hist_mun_taxa", "media_portugues": "hist_mun_media_portugues"})
    hm_l = _lag(hm, ["id_municipio", "rede_canonica"], [c for c in hm.columns if c.startswith("hist_mun_")])
    base = base.merge(hm_l, on=["ano", "id_municipio", "rede_canonica"], how="left", validate="many_to_one")

    rede = perfil_rede(censo_escola())
    base = base.merge(rede, on=["id_municipio", "ano", "rede_canonica"], how="left", validate="many_to_one")
    log.info("match aluno -> perfil da rede (Censo): %.2f%%", 100 * base["rede_n_escolas_ai"].notna().mean())

    ctx = municipio_contexto().drop(columns=["sigla_uf"])
    base = base.merge(ctx, on=["id_municipio", "ano"], how="left", validate="many_to_one")

    base = _downcast(base)
    validate_base_aluno(base)
    path = s.path("processed") / "base_aluno.parquet"
    base.to_parquet(path, index=False, compression="zstd")
    log.info("base_aluno: %d linhas, %d colunas -> %s", len(base), base.shape[1], path)
    return base


def build_base_municipio() -> pd.DataFrame:
    """Grão município (rede municipal) x ano t, features até t, alvo = taxa em t+1."""
    s = settings()
    rede_alvo = s["municipio"]["rede"]
    hm = load("historico_municipio")
    hm = hm[hm["rede_canonica"] == rede_alvo].copy()
    niveis = [f"proporcao_aluno_nivel_{i}" for i in range(9)]

    feat = hm[["ano", "id_municipio", "taxa_alfabetizacao", "media_portugues", "alunos_avaliados",
               "proficiencia_media_ponderada", *niveis]].copy()
    feat = feat.rename(columns={"taxa_alfabetizacao": "taxa_t", "media_portugues": "media_portugues_t",
                                "alunos_avaliados": "alunos_avaliados_t",
                                "proficiencia_media_ponderada": "proficiencia_media_t"})
    feat["prop_niveis_0_2_t"] = feat[niveis[:3]].sum(axis=1)
    feat["prop_niveis_5_8_t"] = feat[niveis[5:]].sum(axis=1)
    feat = feat.drop(columns=niveis)

    alvo = hm[["ano", "id_municipio", "taxa_alfabetizacao"]].copy()
    alvo["ano"] = alvo["ano"] - 1
    base = feat.merge(alvo.rename(columns={"taxa_alfabetizacao": "taxa_t_mais_1"}),
                      on=["ano", "id_municipio"], how="left")

    metas = load("metas_municipio")
    metas = metas[metas["rede_canonica"] == rede_alvo][["id_municipio", "ano", "meta_pactuada_pct", "status_meta"]]
    metas["ano"] = metas["ano"] - 1  # meta de t+1 alinhada à linha de t (só para DECISÃO/AVALIAÇÃO)
    base = base.merge(metas.rename(columns={"meta_pactuada_pct": "meta_t_mais_1",
                                            "status_meta": "status_meta_t_mais_1"}),
                      on=["ano", "id_municipio"], how="left")

    rede = perfil_rede(censo_escola())
    rede = rede[rede["rede_canonica"] == rede_alvo].drop(columns=["rede_canonica"])
    base = base.merge(rede, on=["id_municipio", "ano"], how="left")
    base = base.merge(municipio_contexto(), on=["id_municipio", "ano"], how="left")
    base = _downcast(base)
    validate_base_municipio(base)
    path = s.path("processed") / "base_municipio.parquet"
    base.to_parquet(path, index=False, compression="zstd")
    log.info("base_municipio: %d linhas -> %s", len(base), path)
    return base


def _downcast(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.select_dtypes(include=["float64", "Float64"]).columns:
        df[c] = df[c].astype("float32")
    for c in df.select_dtypes(include=["Int64", "int64", "Int32"]).columns:
        if c != "ano":
            df[c] = pd.to_numeric(df[c], downcast="float" if df[c].isna().any() else "integer")
    for c in df.select_dtypes(include=["string", "object", "boolean"]).columns:
        if c.startswith("id_"):
            df[c] = df[c].astype("string")
        elif df[c].nunique(dropna=True) < 200:
            df[c] = df[c].astype("category")
    return df


def load_processed(name: str, columns: list[str] | None = None) -> pd.DataFrame:
    path = settings().path("processed") / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} não existe. Rode: python -m src build")
    return pd.read_parquet(path, columns=columns)
