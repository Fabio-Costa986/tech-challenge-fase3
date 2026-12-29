"""Validação do radar de metas 2025 contra o resultado oficial de 2025.

O radar (src/modeling/municipal.py) prevê a taxa de 2025 da rede MUNICIPAL de cada município. O resultado
oficial de 2025 só existe, na Gold da Fase 2, no grão UF e para a rede PÚBLICA. A validação, portanto, é
feita por UF:

1. Agregação: a média das taxas municipais ponderada pelos avaliados reproduz o resultado oficial
   municipal da UF em 2024? Se sim, a mesma agregação das previsões é uma previsão da UF em 2025.
2. Variação: Δ previsto (2025 previsto − 2024 agregado) contra Δ observado (oficial pública 2025 − 2024).
   Comparar variações, e não níveis, neutraliza a pequena diferença entre rede pública e municipal.
3. Metas das UFs: a UF prevista abaixo da própria meta de 2025 de fato não atingiu? Ao lado, as referências
   na mesma régua (classe majoritária, persistência do resultado de 2024 e o radar lido como variação sobre o
   resultado oficial) e a ordenação dos níveis das UFs (Spearman) contra a da persistência.
4. Sensibilidade (nowcasting): desloca a previsão de cada município pelo erro da sua UF e recalcula
   P(não atingir) com a MESMA regra do radar (resíduos OOF e sigma heterocedástico). Mostra quantos
   municípios mudariam de faixa. É uma atualização com informação de 2025, não uma métrica do modelo.

Nada aqui altera o modelo ou o radar publicado: as saídas são relatórios de validação.
"""

from __future__ import annotations

import json
import logging

import numpy as np
import pandas as pd

from src.config import settings
from src.data.extract import load
from src.modeling.municipal import RISCO_FAIXAS, _sigma, faixa_risco, p_abaixo
from src.modeling.registry import write_json
from src.visualization import plots as P
from src.visualization import theme as T

log = logging.getLogger(__name__)

ANO_BASE, ANO_ALVO = 2024, 2025
FAIXAS = [nome for _, nome in RISCO_FAIXAS]


def _media_ponderada(g: pd.DataFrame, col: str) -> float:
    m = g[col].notna()
    return float(np.average(g.loc[m, col], weights=g.loc[m, "peso"])) if m.any() else np.nan


def comparar_por_uf(radar: pd.DataFrame, oficial: pd.DataFrame) -> pd.DataFrame:
    """Uma linha por UF: agregação do radar, resultado e meta oficiais, Δ previsto x Δ observado."""
    r = radar.assign(peso=radar["alunos_avaliados_2024"].fillna(radar["alunos_avaliados_2024"].median()))
    uf = r.groupby("sigla_uf", observed=True).apply(lambda g: pd.Series({
        "municipios": len(g),
        "taxa_2024_agregada": _media_ponderada(g, "taxa_2024"),
        "taxa_2025_prevista": _media_ponderada(g, "taxa_prevista_2025"),
        "p_nao_atingir_medio": float(g["p_nao_atingir_meta"].mean()),
        "frac_alto_ou_critico": float(g["faixa_risco"].isin(["alto", "critico"]).mean()),
    }), include_groups=False)

    def serie(rede: str, ano: int, col: str = "taxa_alfabetizacao") -> pd.Series:
        o = oficial[(oficial["rede_canonica"] == rede) & (oficial["ano"] == ano)]
        return o.set_index("sigla_uf")[col]

    uf["oficial_municipal_2024"] = serie("municipal", ANO_BASE)
    uf["oficial_publica_2024"] = serie("publica", ANO_BASE)
    uf["oficial_publica_2025"] = serie("publica", ANO_ALVO)
    uf["meta_2025"] = serie("publica", ANO_ALVO, "meta_pactuada_pct")
    uf["status_oficial_2025"] = serie("publica", ANO_ALVO, "status_meta")
    uf["erro_agregacao_2024_pp"] = uf["taxa_2024_agregada"] - uf["oficial_municipal_2024"]
    uf["delta_previsto_pp"] = uf["taxa_2025_prevista"] - uf["taxa_2024_agregada"]
    uf["delta_observado_pp"] = uf["oficial_publica_2025"] - uf["oficial_publica_2024"]
    uf["erro_delta_pp"] = uf["delta_previsto_pp"] - uf["delta_observado_pp"]
    uf["prevista_abaixo_da_meta"] = np.where(uf["meta_2025"].notna(),
                                             uf["taxa_2025_prevista"] < uf["meta_2025"], np.nan)
    return uf.reset_index()


def resumir(uf: pd.DataFrame) -> dict:
    ok = uf.dropna(subset=["erro_delta_pp"])
    e = ok["erro_delta_pp"]
    metas = uf[uf["status_oficial_2025"].isin(["ATINGIU", "NAO_ATINGIU"]) & uf["prevista_abaixo_da_meta"].notna()]
    prev_falha = metas["prevista_abaixo_da_meta"].astype(bool)
    real_falha = metas["status_oficial_2025"] == "NAO_ATINGIU"
    # Referências nas mesmas UFs. Maioria: todas recebem a classe mais comum. Persistência: "não atinge" se o
    # resultado oficial de 2024 (rede pública, a da meta) já estava abaixo da meta de 2025. Radar em variação: o
    # mesmo resultado de 2024 somado ao Δ previsto pelo radar, o que põe previsão e meta na mesma rede.
    # Acurácia sozinha engana numa triagem: "todas atingem" acerta muito e não encontra nenhuma UF em risco.
    referencias = {
        "maioria": pd.Series(bool(real_falha.mean() > 0.5), index=metas.index),
        "persistencia_2024": metas["oficial_publica_2024"] < metas["meta_2025"],
        "radar_em_variacao": (metas["oficial_publica_2024"] + metas["delta_previsto_pp"]) < metas["meta_2025"],
    }
    nivel = uf.dropna(subset=["taxa_2025_prevista", "oficial_publica_2024", "oficial_publica_2025"])
    return {
        "ufs_comparadas": len(ok),
        "agregacao_2024": {"erro_medio_pp": float(ok["erro_agregacao_2024_pp"].mean()),
                           "erro_max_abs_pp": float(ok["erro_agregacao_2024_pp"].abs().max())},
        "delta_previsto_medio_pp": float(ok["delta_previsto_pp"].mean()),
        "delta_observado_medio_pp": float(ok["delta_observado_pp"].mean()),
        "erro_delta": {"medio_pp": float(e.mean()), "mae_pp": float(e.abs().mean()),
                       "mediano_pp": float(e.median()), "ufs_subestimadas": int((e < 0).sum()),
                       "spearman_previsto_x_observado": float(
                           ok["delta_previsto_pp"].corr(ok["delta_observado_pp"], method="spearman"))},
        "metas_uf_2025": {
            "ufs": len(metas), "atingiram": int((~real_falha).sum()), "nao_atingiram": int(real_falha.sum()),
            "previstas_abaixo_da_meta": int(prev_falha.sum()),
            "previstas_abaixo_e_nao_atingiram": int((prev_falha & real_falha).sum()),
            "previstas_abaixo_mas_atingiram": int((prev_falha & ~real_falha).sum()),
            "previstas_acima_mas_nao_atingiram": int((~prev_falha & real_falha).sum()),
            "acuracia": float((prev_falha == real_falha).mean()),
            "referencias": {nome: {"acuracia": float((prev == real_falha).mean()),
                                   "previstas_abaixo_da_meta": int(prev.sum()),
                                   "previstas_abaixo_e_nao_atingiram": int((prev & real_falha).sum())}
                            for nome, prev in referencias.items()},
        },
        "ordenacao_nivel_uf": {
            "ufs": len(nivel),
            "spearman_radar_x_observado_2025": float(
                nivel["taxa_2025_prevista"].corr(nivel["oficial_publica_2025"], method="spearman")),
            "spearman_persistencia_x_observado_2025": float(
                nivel["oficial_publica_2024"].corr(nivel["oficial_publica_2025"], method="spearman")),
        },
    }


def ajustar_por_uf(radar: pd.DataFrame, uf: pd.DataFrame, z_oof: np.ndarray, a: float, b: float) -> pd.DataFrame:
    """Sensibilidade: previsão de cada município + (Δ observado − Δ previsto) da sua UF; mesmo cálculo de
    P(não atingir) do radar. UFs sem resultado de 2025 ficam sem ajuste."""
    desloc = uf.set_index("sigla_uf")["erro_delta_pp"].mul(-1)
    r = radar.copy()
    r["ajuste_uf_pp"] = r["sigla_uf"].map(desloc).fillna(0.0).astype(float)
    sig = _sigma(a, b, r["alunos_avaliados_2024"].to_numpy(dtype=float))
    tem_meta = r["meta_2025"].notna().to_numpy()
    meta = r["meta_2025"].fillna(0).to_numpy(dtype=float)
    # O radar calcula P(não atingir) com a previsão antes do clip de exibição em [0, 100]; o clip quase
    # nunca é atingido e run() confere que o recálculo reproduz o radar publicado.
    bruta = r["taxa_prevista_2025"].to_numpy(dtype=float)
    r["p_recalculado"] = np.where(tem_meta, p_abaixo(meta, bruta, sig, z_oof), np.nan)
    r["taxa_prevista_2025_ajustada"] = np.clip(bruta + r["ajuste_uf_pp"], 0, 100)
    r["p_nao_atingir_ajustado"] = np.where(tem_meta, p_abaixo(meta, bruta + r["ajuste_uf_pp"], sig, z_oof), np.nan)
    r["faixa_risco_ajustada"] = faixa_risco(r["p_nao_atingir_ajustado"].to_numpy())
    return r


def run() -> dict:
    s = settings()
    rep, fig_dir = s.path("reports"), s.path("figures")
    radar = pd.read_csv(rep / "risco_municipios_2025.csv", dtype={"id_municipio": str})
    oficial = load("resultado_uf")
    mm = json.loads((rep / "metricas_municipio.json").read_text(encoding="utf-8"))
    z_oof = pd.read_csv(rep / "municipio_residuos_oof.csv")["z"].to_numpy(dtype=float)
    a, b = mm["sigma"]["a"], mm["sigma"]["b"]

    uf = comparar_por_uf(radar, oficial)
    resumo = resumir(uf)

    aj = ajustar_por_uf(radar, uf, z_oof, a, b)
    ok = aj["p_nao_atingir_meta"].notna()
    # P(não atingir) é uma distribuição empírica: anda em degraus de 1/len(z). A ida e volta pelo CSV pode
    # deslocar um ponto que cai exatamente na borda de um resíduo em UM degrau; mais que isso, ou qualquer
    # mudança de faixa, significa que o recálculo não é o do radar.
    dif = float(np.nanmax(np.abs(aj.loc[ok, "p_recalculado"] - aj.loc[ok, "p_nao_atingir_meta"])))
    mudou = int((faixa_risco(aj.loc[ok, "p_recalculado"].to_numpy()) != aj.loc[ok, "faixa_risco"].to_numpy()).sum())
    if dif > 1.5 / len(z_oof) or mudou:
        raise ValueError(f"o recálculo não reproduz o radar publicado (diferença máxima {dif:.2e}, "
                         f"{mudou} municípios em outra faixa)")

    transicao = pd.crosstab(aj["faixa_risco"], aj["faixa_risco_ajustada"]).reindex(
        index=FAIXAS, columns=FAIXAS, fill_value=0)
    resumo["sensibilidade_ajuste_uf"] = {
        "reproduz_radar_publicado": True,
        "faixas_publicadas": aj["faixa_risco"].value_counts().reindex(FAIXAS, fill_value=0).to_dict(),
        "faixas_ajustadas": aj["faixa_risco_ajustada"].value_counts().reindex(FAIXAS, fill_value=0).to_dict(),
        "municipios_que_mudam_de_faixa": int((aj["faixa_risco"] != aj["faixa_risco_ajustada"]).sum()),
        "p_medio_publicado": float(aj["p_nao_atingir_meta"].mean()),
        "p_medio_ajustado": float(aj["p_nao_atingir_ajustado"].mean()),
        "transicao": {k: {kk: int(vv) for kk, vv in v.items()} for k, v in transicao.to_dict("index").items()},
    }

    uf.round(4).to_csv(rep / "validacao_radar_2025_uf.csv", index=False, encoding="utf-8")
    aj[["id_municipio", "nome_municipio", "sigla_uf", "taxa_2024", "taxa_prevista_2025", "ajuste_uf_pp",
        "taxa_prevista_2025_ajustada", "meta_2025", "p_nao_atingir_meta", "p_nao_atingir_ajustado", "faixa_risco",
        "faixa_risco_ajustada"]].round(4).to_csv(rep / "radar_2025_ajustado_uf.csv", index=False, encoding="utf-8")
    write_json(resumo, rep / "validacao_radar_2025.json")
    _figura(uf, fig_dir)
    e = resumo["erro_delta"]
    log.info("radar 2025 x oficial: Δ previsto %.1f p.p. x observado %.1f p.p. (erro médio %.1f; %d/%d UFs "
             "subestimadas); %d municípios mudariam de faixa com o ajuste por UF",
             resumo["delta_previsto_medio_pp"], resumo["delta_observado_medio_pp"], e["medio_pp"],
             e["ufs_subestimadas"], resumo["ufs_comparadas"],
             resumo["sensibilidade_ajuste_uf"]["municipios_que_mudam_de_faixa"])
    return resumo


def _figura(uf: pd.DataFrame, fig_dir) -> None:
    import matplotlib.pyplot as plt

    d = uf.dropna(subset=["delta_observado_pp", "delta_previsto_pp"]).sort_values("delta_observado_pp")
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(T.FIG_WIDTH["single"], 0.26 * len(d) + 1.6))
    ax.hlines(y, d["delta_previsto_pp"], d["delta_observado_pp"], color=T.GRID, lw=2, zorder=1)
    ax.scatter(d["delta_previsto_pp"], y, s=T.MARKER_SIZE, color=T.CATEGORICAL[0], zorder=2,
               edgecolors=T.SURFACE, linewidths=1.5, label="previsto pelo radar (rede municipal)")
    ax.scatter(d["delta_observado_pp"], y, s=T.MARKER_SIZE, color=T.CATEGORICAL[1], zorder=3,
               edgecolors=T.SURFACE, linewidths=1.5, label="observado (resultado oficial, rede pública)")
    ax.axvline(0, color=T.AXIS, lw=1)
    ax.set_yticks(y, d["sigla_uf"])
    ax.set_xlabel("variação da taxa de alfabetização, 2024 → 2025 (p.p.)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", frameon=False)
    P._titulo(ax, "O radar previu bem menos melhora do que houve em 2025",
              f"média por UF: previsto {d['delta_previsto_pp'].mean():+.1f} p.p., "
              f"observado {d['delta_observado_pp'].mean():+.1f} p.p.")
    fig.tight_layout()
    P.salvar(fig, fig_dir / "radar_2025_validacao_uf.png",
             "Gold Fase 2: resultado_oficial e meta_vs_resultado (UF). Radar: previsão municipal agregada "
             "pelos avaliados de 2024.")
