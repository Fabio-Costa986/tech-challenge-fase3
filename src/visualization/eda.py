"""Análise exploratória orientada a decisões de modelagem.

Cada bloco responde uma pergunta e termina numa decisão registrada em reports/eda/hipoteses.md:
  E1 alvo e corte de 743 .......... definição e balanceamento do alvo
  E2 território .................... desigualdade regional; necessidade de estratificar/avaliar por região
  E3 variância entre escolas (ICC) . teto de previsibilidade sem dados individuais
  E4 relações bivariadas ........... forma (não linear?) e direção dos efeitos -> escolha do algoritmo
  E5 persistência t-1 -> t ......... valor do histórico como feature
  E6 correlações ................... redundância -> regularização / leitura cautelosa de importâncias
  E7 ausências ..................... imputação + indicadores de ausência
  E8 caderno de prova .............. checagem de sanidade (deve ser neutro)
  E9 pobreza x UF .................. paradoxo de Simpson: a associação nacional some dentro da UF

Só municípios de TREINO: a exploração orienta decisões de modelagem (features, transformações, imputação) e não
pode olhar o teste final. O teste é o mesmo do treino (splits.recorte_aluno), e os municípios de teste saem
dos dois anos. Única exceção: o histograma da proficiência (E1) é um agregado nacional (por ano e rede) e não tem
município; ele descreve a régua do alvo, não as features.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import settings
from src.data.extract import load
from src.evaluation.metrics import auc_oraculo, corr_ponderada
from src.modeling.registry import write_json
from src.modeling.splits import recorte_aluno
from src.preprocessing.features import catalog, engineer
from src.visualization import plots as P
from src.visualization import theme as T

log = logging.getLogger(__name__)
FONTE = "Silver/Gold Fase 2 (INEP, Indicador Criança Alfabetizada), Censo Escolar, IBGE, PNUD."
FONTE_TREINO = FONTE + " Só municípios de treino (o teste final fica de fora)."


def _wmean(x, w):
    return float(np.average(x, weights=w))


def _taxa_por_decil(df: pd.DataFrame, col: str, y: str, w: str, q: int = 10) -> pd.DataFrame:
    """Decis PONDERADOS (cada linha comprimida pesa pelo seu peso amostral)."""
    d = df[[col, y, w]].dropna().sort_values(col)
    cw = d[w].cumsum() / d[w].sum()
    d["decil"] = np.minimum((cw * q).apply(np.ceil).astype(int), q).clip(lower=1)
    return d.groupby("decil").apply(lambda g: pd.Series({
        "valor_mediano": g[col].median(), "taxa_nao_alfab": 100 * _wmean(g[y], g[w]), "peso": g[w].sum()}),
        include_groups=False).reset_index()


def massa_na_janela(hist: pd.Series, lo: float, hi: float, largura: float = 10) -> float:
    """Fração da massa de um histograma em [lo, hi). O índice é a borda INFERIOR de cada faixa de `largura`
    pontos; dentro da faixa a densidade é tida como uniforme, porque as bordas da janela não caem nas bordas
    das faixas (743 ± 30 corta as faixas 710 e 770 ao meio)."""
    ini = hist.index.to_numpy(dtype=float)
    fracao = (np.minimum(ini + largura, hi) - np.maximum(ini, lo)).clip(0, largura) / largura
    return float((hist.to_numpy(dtype=float) * fracao).sum() / hist.sum())


def correlacao_por_uf(x, y, w, uf) -> dict:
    """Correlação ponderada entre x e o desfecho y no país, dentro da UF (as duas variáveis centradas na média
    ponderada da própria UF) e entre as médias das UFs. Mostra o paradoxo de Simpson: uma associação nacional
    pode vir só das diferenças entre UFs e sumir (ou inverter) dentro delas."""
    d = pd.DataFrame({"x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float),
                      "w": np.asarray(w, dtype=float), "uf": np.asarray(uf).astype(str)}).dropna()
    medias = d.groupby("uf").apply(lambda g: pd.Series({"x": np.average(g["x"], weights=g["w"]),
                                                        "y": np.average(g["y"], weights=g["w"])}),
                                   include_groups=False)
    centrado = d[["x", "y"]].to_numpy() - medias.loc[d["uf"], ["x", "y"]].to_numpy()
    return {"nacional": corr_ponderada(d["x"], d["y"], d["w"]),
            "dentro_da_uf": corr_ponderada(centrado[:, 0], centrado[:, 1], d["w"]),
            "entre_ufs": float(medias["x"].corr(medias["y"])),
            "media_x": float(np.average(d["x"], weights=d["w"])), "medias_uf": medias}


def municipios_de_teste(base: pd.DataFrame, cfg: dict, target: str, seed: int) -> set[str]:
    """Municípios do teste final do modelo de aluno, pela mesma função que o treino usa."""
    df, _, te = recorte_aluno(base, cfg, target, seed)
    return set(df.iloc[te][cfg["group"]].astype(str))


def icc_binario(df: pd.DataFrame, y: str, grupo: str, n: str = "n_alunos") -> dict:
    """ICC (estimador ANOVA) para alvo binário: fração da variância entre grupos.

    Trabalha no grão comprimido: cada linha carrega `n` alunos com o mesmo desfecho `y`.
    """
    t = df.assign(_yn=df[y] * df[n]).groupby(grupo, observed=True).agg(s=("_yn", "sum"), c=(n, "sum"))
    t = t[t["c"] >= 5]
    m = t["s"] / t["c"]
    n_bar = t["c"].mean()
    p = float(np.average(m, weights=t["c"]))
    var_between = float(np.average((m - p) ** 2, weights=t["c"]))
    var_within = p * (1 - p)
    var_between_adj = max(var_between - var_within / n_bar, 0)
    return {"icc": var_between_adj / var_within, "grupos": len(t), "alunos_medio": float(n_bar)}


def run() -> dict:
    s = settings()
    out_dir = s.path("reports") / "eda"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = s.path("figures")
    c = catalog()
    y, w = c.target, c.weight
    res: dict = {}

    base = pd.read_parquet(s.path("processed") / "base_aluno.parquet")
    teste = municipios_de_teste(base, s["aluno"], y, s.seed)
    no_teste = base["id_municipio"].astype(str).isin(teste)
    res["recorte"] = {"municipios_de_teste_excluidos": len(teste),
                      "alunos_excluidos": int(base.loc[no_teste, "n_alunos"].sum()),
                      "alunos_analisados": int(base.loc[~no_teste, "n_alunos"].sum())}
    base = base[~no_teste].reset_index(drop=True)
    log.info("EDA em %d alunos (%d linhas comprimidas) de municípios de treino; %d municípios de teste fora",
             base["n_alunos"].sum(), len(base), len(teste))

    # E1 ------------------------------------------------------------------ alvo
    alvo = base.groupby(["ano", "rede_canonica"], observed=True).apply(
        lambda g: pd.Series({"alunos": g["n_alunos"].sum(), "taxa_nao_alfab_%": 100 * _wmean(g[y], g[w])}),
        include_groups=False).round(2)
    alvo.to_csv(out_dir / "e1_alvo_ano_rede.csv")
    res["E1_prevalencia_geral_%"] = round(100 * _wmean(base[y], base[w]), 2)
    # Exceção documentada: histograma nacional (agregado no BigQuery por ano e rede, sem município).
    prof = load("eda_proficiencia")
    prof["ano_rede"] = prof["ano"].astype(str) + " · " + prof["rede_canonica"].astype(str)
    cores = {"2023 · municipal": T.CATEGORICAL[0], "2024 · municipal": T.CATEGORICAL[1],
             "2023 · estadual": T.CATEGORICAL[2], "2024 · estadual": T.CATEGORICAL[3]}
    fig, _ = P.histograma_ponderado(prof, "faixa_proficiencia", "peso", "ano_rede", cores,
                                    "Distribuição da proficiência e o corte de alfabetização",
                                    "proficiência Saeb (faixas de 10 pontos), ponderada pelo peso amostral",
                                    corte=743, xlabel="proficiência")
    P.salvar(fig, fig_dir / "eda_proficiencia_corte.png", FONTE + " Agregado nacional.")
    total = prof.groupby("faixa_proficiencia")["peso"].sum()
    res["E1_massa_a_30_pontos_do_corte_%"] = round(100 * massa_na_janela(total, 743 - 30, 743 + 30), 1)

    # E2 ------------------------------------------------------------------ território
    d24 = base[base["ano"] == 2024]
    uf = d24.groupby("sigla_uf", observed=True).apply(lambda g: 100 * _wmean(g[y], g[w]), include_groups=False)
    reg = d24.groupby("sigla_uf", observed=True)["regiao"].first()
    uf.sort_values().to_csv(out_dir / "e2_nao_alfab_por_uf_2024.csv")
    fig, _ = P.barras_h(uf, "Não alfabetizados por UF (2024)", "% ponderado dos alunos avaliados; cor = região",
                        cores=[T.REGIAO.get(reg[u], T.NEUTRAL) for u in uf.sort_values().index], fmt="{:.0f}%",
                        ref=100 * _wmean(d24[y], d24[w]))
    P.salvar(fig, fig_dir / "eda_uf.png", FONTE_TREINO)
    res["E2_amplitude_uf_pp"] = round(float(uf.max() - uf.min()), 1)
    res["E2_uf_extremos"] = {"maior": uf.idxmax(), "menor": uf.idxmin()}

    # E3 ------------------------------------------------------------------ ICC
    res["E3_icc_escola"] = icc_binario(d24, y, "id_escola")
    res["E3_icc_municipio"] = icc_binario(d24, y, "id_municipio")
    # AUC-oráculo: escore = taxa REAL da própria escola (ou município) no mesmo ano (vazamento proposital).
    # É o teto de qualquer modelo que só conhece o contexto da escola: alunos da mesma escola
    # recebem o mesmo escore, então nada separa os alunos DENTRO da escola. Com o próprio aluno na taxa o teto
    # é otimista; sem ele, conservador (metrics.auc_oraculo). O teto do modelo, no teste, está em metricas_aluno.
    for nome, grupo in (("escola", "id_escola"), ("municipio", "id_municipio")):
        chave = d24[grupo].astype(str)
        res[f"E3_auc_oraculo_{nome}"] = round(auc_oraculo(d24[y], d24[w], chave), 4)
        res[f"E3_auc_oraculo_{nome}_sem_o_proprio_aluno"] = round(
            auc_oraculo(d24[y], d24[w], chave, n=d24["n_alunos"].to_numpy(), sem_o_proprio=True), 4)

    # E4 ------------------------------------------------------------------ bivariadas (amostra)
    amostra = d24  # grão comprimido: ~80 mil linhas, não precisa amostrar
    feats = engineer(amostra)
    feats[y], feats[w] = amostra[y].to_numpy(), amostra[w].to_numpy()
    chaves = ["hist_mun_taxa_t1", "censo22_alfabetizacao_15_mais", "prop_pobreza_criancas",
              "rede_indice_infraestrutura", "inep_distorcao_idade_serie_t1", "rede_prop_pretos_pardos_indigenas",
              "escola_log_inscritos_t", "inep_docentes_superior_t1"]
    from src.evaluation.interpretability import rotulo
    fig, axes = plt.subplots(2, 4, figsize=(T.FIG_WIDTH["wide"] + 2, 5.6), sharey=True)
    biv = {}
    for ax, col in zip(axes.ravel(), chaves, strict=True):
        t = _taxa_por_decil(feats, col, y, w)
        biv[col] = t.assign(feature=col)
        ax.plot(t["decil"], t["taxa_nao_alfab"], marker="o", ms=4, color=T.CATEGORICAL[0])
        ax.set_title(rotulo(col), fontsize=8.5, loc="left")
        ax.set_xticks([1, 5, 10])
        ax.set_xlabel("decil da feature", fontsize=8)
    axes[0, 0].set_ylabel("% não alfabetizados")
    axes[1, 0].set_ylabel("% não alfabetizados")
    fig.suptitle("Taxa de não alfabetização por decil de cada fator (2024)", x=0.01, ha="left",
                 fontsize=T.FONT_SIZE["title"], fontweight="semibold")
    fig.tight_layout()
    P.salvar(fig, fig_dir / "eda_bivariadas.png", FONTE_TREINO)
    pd.concat(biv.values()).to_csv(out_dir / "e4_taxa_por_decil.csv", index=False)
    res["E4_amplitude_decis_pp"] = {k: round(float(v["taxa_nao_alfab"].max() - v["taxa_nao_alfab"].min()), 1)
                                    for k, v in biv.items()}

    # E5 ------------------------------------------------------------------ persistência t-1 -> t
    # (a) o id_escola NÃO é estável entre edições: verificação que derrubou o "histórico da escola"
    # a base comprimida tem exatamente as mesmas escolas do microdado (mesmos alunos, mesmas redes)
    ids = base[["ano", "id_escola", "id_municipio"]].astype({"id_escola": str, "id_municipio": str})
    ids = ids.drop_duplicates(["ano", "id_escola"]).pivot(index="id_escola", columns="ano", values="id_municipio")
    ids = ids.dropna()
    res["E5_ids_escola_em_2023_e_2024"] = len(ids)
    res["E5_ids_escola_mesmo_municipio_%"] = round(float(100 * (ids[2023] == ids[2024]).mean()), 1)
    # (b) persistência no MUNICÍPIO (rede x município, resultado oficial da Gold)
    hm = pd.read_parquet(s.path("raw") / "historico_municipio.parquet")
    hm = hm[hm["rede_canonica"].isin(["municipal", "estadual"]) & ~hm["id_municipio"].astype(str).isin(teste)]
    pv = hm.pivot_table(index=["id_municipio", "rede_canonica"], columns="ano", values="taxa_alfabetizacao").dropna()
    nn = hm.pivot_table(index=["id_municipio", "rede_canonica"], columns="ano", values="alunos_avaliados")
    pv = pv.join(nn.add_prefix("n_"))
    grandes = pv[["n_2023", "n_2024"]].min(axis=1) >= 100
    res["E5_corr_municipio_2023_2024"] = round(float(pv[2023].corr(pv[2024])), 3)
    res["E5_corr_municipio_2023_2024_n>=100"] = round(float(pv[grandes][2023].corr(pv[grandes][2024])), 3)
    res["E5_variacao_media_pp"] = round(float((pv[2024] - pv[2023]).mean()), 2)
    fig, ax = plt.subplots(figsize=(T.FIG_WIDTH["half"], 4.4))
    for rede, cor in T.REDE.items():
        g = pv[grandes].xs(rede, level="rede_canonica") if rede in pv.index.get_level_values(1) else None
        if g is not None:
            ax.scatter(g[2023], g[2024], s=5, alpha=0.35, color=cor, linewidths=0, label=rede)
    ax.plot([0, 100], [0, 100], color=T.NEUTRAL, ls="--", lw=1)
    ax.set(xlabel="taxa de alfabetização 2023 (%)", ylabel="taxa de alfabetização 2024 (%)", xlim=(0, 100),
           ylim=(0, 100))
    ax.legend(loc="lower right", markerscale=3)
    ax.set_title("A mesma rede municipal, um ano depois")
    ax.text(3, 93, f"r = {res['E5_corr_municipio_2023_2024_n>=100']:.2f} (≥100 avaliados)", fontsize=8.5)
    P.salvar(fig, fig_dir / "eda_persistencia_municipio.png", FONTE_TREINO)

    # E6 ------------------------------------------------------------------ correlações (nível escola)
    num, _ = c.features("completo")
    esc_feats = feats[num].groupby(amostra["id_escola"].astype(str).to_numpy()).first()
    corr = esc_feats.corr(method="spearman")
    corr.round(3).to_csv(out_dir / "e6_correlacao_spearman.csv")
    pares = (corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).stack().rename("rho").reset_index()
             .assign(abs=lambda d: d["rho"].abs()).sort_values("abs", ascending=False))
    pares.head(20).to_csv(out_dir / "e6_pares_mais_correlacionados.csv", index=False)
    res["E6_pares_rho>0.8"] = int((pares["abs"] > 0.8).sum())
    top = pares.head(1).iloc[0]
    res["E6_par_mais_correlacionado"] = f"{top['level_0']} x {top['level_1']} (rho={top['rho']:.2f})"
    sel = corr.abs().mean().sort_values(ascending=False).head(18).index
    fig, ax = plt.subplots(figsize=(8.5, 7.2))
    im = ax.imshow(corr.loc[sel, sel], cmap=T.CMAP_DIV.reversed(), vmin=-1, vmax=1)
    ax.set_xticks(range(len(sel)), [rotulo(x)[:28] for x in sel], rotation=90, fontsize=7.5)
    ax.set_yticks(range(len(sel)), [rotulo(x)[:28] for x in sel], fontsize=7.5)
    ax.grid(False)
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.outline.set_visible(False)
    ax.set_title("Correlação de Spearman entre fatores (nível escola)")
    P.salvar(fig, fig_dir / "eda_correlacoes.png", FONTE_TREINO)

    # E7 ------------------------------------------------------------------ ausências
    aus = {}
    for ano in (2023, 2024):
        b = base[base["ano"] == ano]
        f = engineer(b)
        # % de ALUNOS com o campo ausente (pondera pelo número de alunos da linha)
        aus[ano] = (100 * f[num].isna().mul(b["n_alunos"].to_numpy(), axis=0).sum() / b["n_alunos"].sum()).round(2)
    aus = pd.DataFrame(aus)
    aus.to_csv(out_dir / "e7_ausencia_por_ano.csv")
    res["E7_features_com_ausencia>5%_2024"] = aus[aus[2024] > 5][2024].to_dict()
    res["E7_match_perfil_rede_censo_%"] = round(float(100 * base.loc[base["rede_n_escolas_ai"].notna(), "n_alunos"]
                                                      .sum() / base["n_alunos"].sum()), 2)
    sem_hist = d24["hist_mun_taxa_t1"].isna()
    res["E7_alunos_2024_sem_historico_municipio_%"] = round(float(100 * d24.loc[sem_hist, "n_alunos"].sum()
                                                                / d24["n_alunos"].sum()), 2)

    # E8 ------------------------------------------------------------------ caderno
    # em lotes (o caderno só existe no microdado): soma de pesos por caderno = média ponderada exata
    import pyarrow.parquet as pq
    partes = []
    for batch in pq.ParquetFile(s.path("raw") / "alunos.parquet").iter_batches(
            batch_size=500_000, columns=["ano", "id_municipio", "caderno", "peso_aluno", "alfabetizado"]):
        m = batch.to_pandas()
        m = m[(m["ano"] == 2024) & ~m["id_municipio"].astype(str).isin(teste)]
        m = m.assign(n=1, wy=m["peso_aluno"] * (~m["alfabetizado"].astype(bool)).astype(int))
        partes.append(m.groupby("caderno", observed=True)[["n", "peso_aluno", "wy"]].sum())
    cad = pd.concat(partes).groupby(level=0).sum()
    cad = pd.DataFrame({"n": cad["n"].astype(float), "taxa": 100 * cad["wy"] / cad["peso_aluno"]})
    cad = cad[cad["n"] > 1000]
    res["E8_caderno_amplitude_pp"] = round(float(cad["taxa"].max() - cad["taxa"].min()), 2)
    cad.to_csv(out_dir / "e8_taxa_por_caderno.csv")

    # E9 ------------------------------------------------------------------ pobreza x UF (paradoxo de Simpson)
    simpson = correlacao_por_uf(feats["prop_pobreza_criancas"], feats[y], feats[w], amostra["sigla_uf"])
    res["E9_pobreza_corr_nacional"] = round(simpson["nacional"], 3)
    res["E9_pobreza_corr_dentro_da_uf"] = round(simpson["dentro_da_uf"], 3)
    res["E9_pobreza_corr_entre_ufs"] = round(simpson["entre_ufs"], 3)
    melhor = uf.idxmin()
    res["E9_uf_com_menos_nao_alfabetizados"] = {
        "uf": melhor, "nao_alfab_%": round(float(uf.min()), 1),
        "pobreza_criancas_%": round(float(simpson["medias_uf"].loc[melhor, "x"]), 1),
        "pobreza_criancas_brasil_%": round(simpson["media_x"], 1)}

    write_json(res, out_dir / "eda_resumo.json")
    log.info("EDA: %s", res)
    return res
