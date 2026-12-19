"""Contratos de dados das bases analíticas. Falham alto (exceção) em vez de corrigir em silêncio,
mesmo princípio dos portões bloqueantes da Fase 2."""

from __future__ import annotations

import pandas as pd


class ContractError(ValueError):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ContractError(msg)


def _pct_range(df: pd.DataFrame, cols: list[str]) -> None:
    for c in cols:
        if c in df:
            v = df[c].dropna()
            _require(v.between(0, 100).all(), f"{c} fora de [0, 100]")


# --------------------------------------------------------------------------- contratos da camada raw
# Validados logo após a ingestão (etapa `validar` do pipeline), ANTES do build: um problema na origem
# (coluna renomeada, chave duplicada, taxa fora de faixa, vazamento) para o pipeline na porta de entrada.
_ID_IBGE = r"\d{7}"
RAW_CONTRACTS: dict[str, dict] = {
    "alunos": {
        "colunas": ["ano", "id_aluno", "id_escola", "id_municipio", "sigla_uf", "rede_canonica", "peso_aluno",
                    "alfabetizado"],
        "chave": ["ano", "id_aluno"], "min_linhas": 1_000_000,
        "nao_nulos": ["id_municipio", "peso_aluno", "alfabetizado"],
        "dominios": {"rede_canonica": {"municipal", "estadual"}},
        "positivos": ["peso_aluno"],
        "proibidas": ["proficiencia"],  # define o alvo: nunca pode chegar ao treino
    },
    "porte_escola": {"colunas": ["ano", "id_escola", "rede_canonica", "escola_inscritos_t"],
                     "chave": ["ano", "id_escola", "rede_canonica"], "positivos": ["escola_inscritos_t"]},
    "historico_municipio": {
        "colunas": ["ano", "id_municipio", "rede_canonica", "taxa_alfabetizacao", "media_portugues",
                    "alunos_avaliados"],
        "chave": ["ano", "id_municipio", "rede_canonica"], "min_linhas": 10_000,
        "pct": ["taxa_alfabetizacao"], "proibidas_prefixo": ["taxa_microdado_sem_peso", "taxa_denominador"],
    },
    "metas_municipio": {
        "colunas": ["id_municipio", "rede_canonica", "ano", "meta_pactuada_pct", "status_meta"],
        "chave": ["id_municipio", "rede_canonica", "ano"], "pct": ["meta_pactuada_pct", "taxa_alfabetizacao"],
        "dominios": {"status_meta": {"AGUARDANDO_RESULTADO", "ATINGIU", "NAO_ATINGIU", "SEM_META"}},
    },
    "censo_escola": {"colunas": ["ano", "id_escola", "id_municipio", "rede_codigo"], "chave": ["ano", "id_escola"],
                     "min_linhas": 100_000},
    "municipio_inep": {"colunas": ["ano", "id_municipio"], "chave": ["ano", "id_municipio"]},
    "municipio_socioeconomico": {
        "colunas": ["id_municipio", "sigla_uf", "regiao", "lat", "lon", "idhm"], "chave": ["id_municipio"],
        "min_linhas": 5_500, "faixas": {"lat": (-34.0, 5.5), "lon": (-74.5, -28.0), "idhm": (0.0, 1.0)},
    },
    "municipio_economia": {"colunas": ["id_municipio", "ano"], "chave": ["id_municipio", "ano"]},
    "eda_proficiencia": {"colunas": ["ano", "rede_canonica", "faixa_proficiencia", "n_alunos", "peso"],
                         "chave": ["ano", "rede_canonica", "faixa_proficiencia"]},
}


def validate_raw(nome: str, df: pd.DataFrame) -> dict:
    """Valida uma extração contra RAW_CONTRACTS[nome]. Lança ContractError na primeira violação e
    devolve um resumo quando passa."""
    c = RAW_CONTRACTS[nome]
    faltam = set(c["colunas"]) - set(df.columns)
    _require(not faltam, f"{nome}: colunas ausentes {sorted(faltam)}")
    _require(len(df) >= c.get("min_linhas", 1), f"{nome}: {len(df)} linhas, mínimo {c.get('min_linhas', 1)}")
    for col in c.get("proibidas", []):
        _require(col not in df.columns, f"{nome}: coluna proibida '{col}'")
    for pref in c.get("proibidas_prefixo", []):
        _require(not any(x.startswith(pref) for x in df.columns), f"{nome}: coluna proibida '{pref}*'")
    chave = c["chave"]
    _require(not df[chave].isna().any().any(), f"{nome}: chave {chave} com nulos")
    dup = int(df.duplicated(chave).sum())
    _require(dup == 0, f"{nome}: {dup} linhas com chave {chave} duplicada")
    if "id_municipio" in df:
        _require(bool(df["id_municipio"].astype(str).str.fullmatch(_ID_IBGE).all()),
                 f"{nome}: id_municipio fora do padrão IBGE (7 dígitos)")
    for col in c.get("nao_nulos", []):
        _require(not df[col].isna().any(), f"{nome}: '{col}' com nulos")
    for col, dom in c.get("dominios", {}).items():
        fora = set(df[col].dropna().unique()) - dom
        _require(not fora, f"{nome}: '{col}' com valores fora do domínio {sorted(map(str, fora))}")
    for col in c.get("positivos", []):
        _require(bool((df[col].dropna() > 0).all()), f"{nome}: '{col}' com valores <= 0")
    _pct_range(df, c.get("pct", []))
    for col, (lo, hi) in c.get("faixas", {}).items():
        v = df[col].dropna()
        _require(bool(v.between(lo, hi).all()), f"{nome}: '{col}' fora de [{lo}, {hi}]")
    return {"linhas": len(df), "colunas": len(df.columns),
            "nulos_%": round(float(100 * df.isna().to_numpy().mean()), 2)}


def validate_base_aluno(df: pd.DataFrame) -> None:
    required = {"ano", "id_escola", "id_municipio", "sigla_uf", "rede_canonica",
                "peso_aluno", "n_alunos", "nao_alfabetizado"}
    _require(required <= set(df.columns), f"colunas ausentes: {required - set(df.columns)}")
    _require("proficiencia" not in df.columns, "proficiencia não pode estar na base (define o alvo)")
    grao = ["ano", "id_escola", "rede_canonica", "nao_alfabetizado"]
    _require(not df.duplicated(grao).any(), f"grão {grao} duplicado")
    _require(set(df["nao_alfabetizado"].unique()) <= {0, 1}, "alvo não binário")
    _require(bool((df["peso_aluno"] > 0).all()), "peso_aluno nulo ou não positivo")
    _require(df["id_municipio"].astype(str).str.fullmatch(r"\d{7}").all(), "id_municipio fora do padrão IBGE")
    # Nenhuma feature histórica pode vir do mesmo ano: todas carregam o sufixo _t1.
    hist = [c for c in df.columns if c.startswith("hist_")]
    _require(all(c.endswith("_t1") for c in hist), f"histórico sem defasagem: {hist}")
    _require(not any(c.startswith("hist_escola") for c in df.columns),
             "histórico de escola proibido: id_escola é re-sorteado a cada edição (ADR-005)")
    _pct_range(df, ["hist_mun_taxa_t1"])


def validate_base_municipio(df: pd.DataFrame) -> None:
    required = {"ano", "id_municipio", "taxa_t", "taxa_t_mais_1", "meta_t_mais_1"}
    _require(required <= set(df.columns), f"colunas ausentes: {required - set(df.columns)}")
    _require(not df.duplicated(["ano", "id_municipio"]).any(), "grão (ano, id_municipio) duplicado")
    _pct_range(df, ["taxa_t", "taxa_t_mais_1", "meta_t_mais_1"])
