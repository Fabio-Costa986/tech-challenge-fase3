"""Perfis territoriais: quais municípios têm padrões semelhantes?

Pipeline não supervisionado: imputação (mediana) -> QuantileTransformer (normal) -> PCA (90% da
variância) -> KMeans. Escolha de k por critérios em conjunto: silhueta, Calinski-Harabasz,
Davies-Bouldin (menor = grupos mais compactos e separados; informativo) e ESTABILIDADE (ARI médio
entre ajustes em reamostras bootstrap). Um agrupamento que muda a cada amostra não serve
para orientar política pública, mesmo com boa silhueta.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer

from src.config import settings
from src.data.build import load_processed
from src.modeling.municipal import preparar
from src.modeling.registry import write_json
from src.visualization import plots as P
from src.visualization import theme as T

log = logging.getLogger(__name__)

PERFIL = [
    "taxa_t", "idhm_r", "idhm_e", "prop_pobreza_criancas", "censo22_alfabetizacao_15_mais",
    "censo22_log_densidade", "rede_prop_matricula_escola_rural", "rede_prop_biblioteca_ou_sala_leitura",
    "rede_prop_internet_aprendizagem", "rede_prop_esgoto_rede_publica", "inep_distorcao_idade_serie_t1",
    "inep_docentes_superior_t1", "rede_alunos_por_turma", "log_pib_per_capita_t1", "censo22_prop_indigena",
]


def _embed(seed: int) -> Pipeline:
    return Pipeline([
        ("imputar", SimpleImputer(strategy="median")),
        ("normalizar", QuantileTransformer(output_distribution="normal", n_quantiles=500, random_state=seed)),
        ("pca", PCA(n_components=0.90, random_state=seed)),
    ])


def estabilidade(Z: np.ndarray, k: int, seed: int, reps: int = 10) -> float:
    rng = np.random.default_rng(seed)
    ref = KMeans(k, n_init=10, random_state=seed).fit(Z)
    aris = []
    for r in range(reps):
        idx = rng.choice(len(Z), size=len(Z), replace=True)
        km = KMeans(k, n_init=5, random_state=seed + r + 1).fit(Z[idx])
        aris.append(adjusted_rand_score(ref.predict(Z), km.predict(Z)))
    return float(np.mean(aris))


NIVEIS_M = ["muito baixo", "baixo", "médio", "alto", "muito alto"]
NIVEIS_F = ["muito baixa", "baixa", "média", "alta", "muito alta"]


def _quintil(valor: float, serie: pd.Series, niveis: list[str] = NIVEIS_M) -> str:
    cortes = serie.quantile([0.2, 0.4, 0.6, 0.8]).to_numpy()
    return niveis[int(np.searchsorted(cortes, valor, side="right"))]


def nomear(df: pd.DataFrame, cluster_col: str = "cluster") -> dict[int, str]:
    """Nome descritivo por regras transparentes, relativas à distribuição NACIONAL (quintis):
    desempenho (taxa 2024), vulnerabilidade (pobreza infantil), território (rede rural se >= 35% das
    matrículas em escola rural) e acesso a leitura (biblioteca/sala de leitura < 60%)."""
    med = df.groupby(cluster_col)[["taxa_t", "prop_pobreza_criancas", "rede_prop_matricula_escola_rural",
                                   "rede_prop_biblioteca_ou_sala_leitura"]].median()
    nomes = {}
    for k, r in med.iterrows():
        partes = [f"desempenho {_quintil(r['taxa_t'], df['taxa_t'])}",
                  f"vulnerabilidade {_quintil(r['prop_pobreza_criancas'], df['prop_pobreza_criancas'], NIVEIS_F)}",
                  "rede rural" if r["rede_prop_matricula_escola_rural"] >= 0.35 else "rede urbana"]
        if r["rede_prop_biblioteca_ou_sala_leitura"] < 0.6:
            partes.append("pouca biblioteca")
        reg = df.loc[df[cluster_col] == k, "regiao"].value_counts(normalize=True)
        if not reg.empty and reg.iloc[0] >= 0.5:
            partes.append(f"predomínio {reg.index[0]}")
        nome = ", ".join(partes)
        nomes[k] = nome[0].upper() + nome[1:]
    return nomes


def run() -> dict:
    s = settings()
    seed, rep, fig_dir = s.seed, s.path("reports"), s.path("figures")
    base = preparar(load_processed("base_municipio"))
    df = base[(base["ano"] == s["municipio"]["ano_features_inferencia"]) & base["taxa_t"].notna()].reset_index(drop=True)
    emb = _embed(seed)
    Z = emb.fit_transform(df[PERFIL])
    log.info("clusters: %d municípios, PCA %d componentes", len(df), Z.shape[1])

    rows = []
    for k in range(s["clusters"]["k_min"], s["clusters"]["k_max"] + 1):
        km = KMeans(k, n_init=10, random_state=seed).fit(Z)
        rows.append({"k": k, "silhueta": silhouette_score(Z, km.labels_, sample_size=3000, random_state=seed),
                     "calinski_harabasz": calinski_harabasz_score(Z, km.labels_),
                     "davies_bouldin": davies_bouldin_score(Z, km.labels_),
                     "estabilidade_ari": estabilidade(Z, k, seed), "inercia": km.inertia_})
    sel = pd.DataFrame(rows)
    # Regra: entre os k estáveis (ARI >= 0,80), o MENOR k cuja silhueta fica a até 0,03 da melhor.
    # Diferenças de silhueta < 0,03 não mudam a leitura; menos perfis = política mais acionável.
    estaveis = sel[sel["estabilidade_ari"] >= 0.80]
    estaveis = estaveis if not estaveis.empty else sel
    k_best = int(estaveis[estaveis["silhueta"] >= estaveis["silhueta"].max() - 0.03]["k"].min())
    sel.to_csv(rep / "clusters_selecao_k.csv", index=False)

    km = KMeans(k_best, n_init=20, random_state=seed).fit(Z)
    df["cluster"] = km.labels_
    nomes = nomear(df)
    # Ordena clusters pela taxa mediana (0 = pior) para leitura estável.
    ordem = df.groupby("cluster")["taxa_t"].median().sort_values().index
    remap = {old: new for new, old in enumerate(ordem)}
    df["cluster"] = df["cluster"].map(remap)
    nomes = {remap[k]: v for k, v in nomes.items()}
    df["perfil"] = df["cluster"].map(lambda c: f"P{c + 1} · {nomes[c]}")

    resumo = df.groupby("perfil").agg(
        municipios=("id_municipio", "count"), taxa_mediana=("taxa_t", "median"),
        idhm_mediano=("idhm", "median"), pobreza_criancas=("prop_pobreza_criancas", "median"),
        rural=("rede_prop_matricula_escola_rural", "median"), biblioteca=("rede_prop_biblioteca_ou_sala_leitura", "median"),
        distorcao=("inep_distorcao_idade_serie_t1", "median"),
        regiao_predominante=("regiao", lambda s: s.mode().iat[0] if not s.mode().empty else None),
    ).round(3)
    resumo.to_csv(rep / "clusters_perfis.csv", encoding="utf-8")
    df[["id_municipio", "nome_municipio", "sigla_uf", "regiao", "cluster", "perfil", "taxa_t"]].to_csv(
        rep / "clusters_municipios.csv", index=False, encoding="utf-8")
    cruz = pd.crosstab(df["perfil"], df["regiao"], normalize="index").round(3)
    cruz.to_csv(rep / "clusters_x_regiao.csv", encoding="utf-8")

    summary = {"k_escolhido": k_best, "selecao": sel.round(4).to_dict(orient="records"),
               "perfis": resumo.reset_index().to_dict(orient="records"),
               "variancia_pca": float(emb.named_steps["pca"].explained_variance_ratio_.sum())}
    write_json(summary, rep / "clusters.json")
    _figuras(df, sel, k_best, fig_dir)
    return summary


def _figuras(df, sel, k_best, fig_dir):
    import matplotlib.pyplot as plt

    fonte = "Gold Fase 2, Censo Escolar 2024, INEP, IBGE, PNUD. KMeans em PCA."
    perfis = sorted(df["perfil"].unique())
    # Mais de 3 perfis num mapa de pontos não passa no teste de daltonismo par-a-par:
    # usamos pequenos múltiplos (um painel por perfil, destaque sobre fundo neutro).
    n = len(perfis)
    cols = 2 if n == 4 else min(3, n)
    rows = int(np.ceil(n / cols))
    import textwrap
    fig, axes = plt.subplots(rows, cols, figsize=(3.6 * cols, 4.0 * rows))
    axes = np.atleast_1d(axes).ravel()
    for ax, p in zip(axes, perfis, strict=False):
        ax.scatter(df["lon"], df["lat"], s=1.5, color="#dddddd", linewidths=0)
        g = df[df["perfil"] == p]
        ax.scatter(g["lon"], g["lat"], s=3, color=T.CATEGORICAL[0], linewidths=0)
        rotulo = textwrap.fill(p, 34)
        ax.set_title(f"{rotulo}\n{len(g)} municípios · taxa mediana {g['taxa_t'].median():.0f}%", fontsize=8,
                     loc="left", color=T.TEXT_PRIMARY)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Perfis territoriais de municípios", x=0.01, ha="left", fontsize=T.FONT_SIZE["title"],
                 fontweight="semibold")
    fig.tight_layout(h_pad=2.0, rect=(0, 0, 1, 0.95))
    P.salvar(fig, fig_dir / "clusters_mapa.png", fonte)

    fig, ax = plt.subplots(figsize=(T.FIG_WIDTH["half"], 3.2))
    ax.plot(sel["k"], sel["silhueta"], marker="o", color=T.CATEGORICAL[0], label="silhueta")
    ax.plot(sel["k"], sel["estabilidade_ari"], marker="o", color=T.CATEGORICAL[1], label="estabilidade (ARI)")
    ax.axvline(k_best, color=T.NEUTRAL, ls="--", lw=1)
    ax.set_xlabel("k")
    ax.legend(loc="center right")
    ax.set_title("Escolha do número de perfis")
    P.salvar(fig, fig_dir / "clusters_selecao_k.png", fonte)

    t = df.groupby("perfil")["taxa_t"].median()
    fig, _ = P.barras_h(t, "Taxa de alfabetização mediana por perfil (2024)", "rede municipal, %",
                        fmt="{:.0f}%", largura="wide")
    P.salvar(fig, fig_dir / "clusters_taxa.png", fonte)
