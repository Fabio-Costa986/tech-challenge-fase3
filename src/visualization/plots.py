"""Gráficos padronizados do projeto. Toda figura passa por aqui para seguir o design system."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.visualization import theme as T

T.apply()


def _titulo(ax, titulo: str, subtitulo: str | None = None) -> None:
    """Título à esquerda; subtítulo numa linha própria logo abaixo (sem colisão)."""
    if subtitulo:
        ax.set_title(titulo, color=T.TEXT_PRIMARY, pad=24)
        ax.annotate(subtitulo, xy=(0, 1), xycoords="axes fraction", xytext=(0, 8), textcoords="offset points",
                    fontsize=T.FONT_SIZE["subtitle"], color=T.TEXT_SECONDARY, va="bottom", ha="left")
    else:
        ax.set_title(titulo, color=T.TEXT_PRIMARY)


def salvar(fig, path: Path, fonte: str | None = None) -> Path:
    if fonte:
        fig.text(0.01, -0.02, f"Fonte: {fonte}", fontsize=T.FONT_SIZE["annotation"], color=T.TEXT_SECONDARY)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    return path


def barras_h(series: pd.Series, titulo: str, subtitulo: str | None = None, cores=None, fmt: str = "{:.1f}",
             xlabel: str = "", ref: float | None = None, largura: str = "single", altura: float | None = None):
    """Barras horizontais ordenadas (magnitude). Rótulo direto no fim de cada barra."""
    s = series.sort_values()
    h = altura or max(2.4, 0.32 * len(s) + 1.2)
    fig, ax = plt.subplots(figsize=(T.FIG_WIDTH[largura], h))
    cores = cores if cores is not None else [T.CATEGORICAL[0]] * len(s)
    ax.barh(s.index.astype(str), s.values, color=cores, height=0.62)
    span = (s.max() - min(0, s.min())) or 1
    for i, v in enumerate(s.values):
        ax.text(v + span * 0.01 if v >= 0 else v - span * 0.01, i, fmt.format(v), va="center",
                ha="left" if v >= 0 else "right", fontsize=T.FONT_SIZE["annotation"], color=T.TEXT_PRIMARY)
    if ref is not None:
        ax.axvline(ref, color=T.NEUTRAL, lw=1, ls="--")
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    _titulo(ax, titulo, subtitulo)
    return fig, ax


def histograma_ponderado(df: pd.DataFrame, x: str, w: str, por: str, cores: dict, titulo: str,
                         subtitulo: str | None = None, corte: float | None = None, xlabel: str = ""):
    fig, ax = plt.subplots(figsize=(T.FIG_WIDTH["single"], 3.8))
    for nivel, g in df.groupby(por, observed=True):
        dens = g.groupby(x)[w].sum()
        dens = dens / dens.sum()
        ax.plot(dens.index, dens.values, color=cores.get(nivel, T.NEUTRAL), label=str(nivel))
    if corte is not None:
        ax.axvline(corte, color=T.TEXT_PRIMARY, lw=1, ls="--")
        ax.text(corte, ax.get_ylim()[1] * 0.97, f"  corte {corte:.0f}", fontsize=T.FONT_SIZE["annotation"],
                va="top", color=T.TEXT_PRIMARY)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("proporção ponderada")
    ax.legend(loc="upper left")
    _titulo(ax, titulo, subtitulo)
    return fig, ax


def curva_calibracao(curvas: dict[str, tuple[np.ndarray, np.ndarray]], titulo: str, subtitulo: str | None = None):
    fig, ax = plt.subplots(figsize=(T.FIG_WIDTH["half"], 4.4))
    ax.plot([0, 1], [0, 1], color=T.NEUTRAL, lw=1, ls="--", label="calibração perfeita")
    for nome, (prev, obs) in curvas.items():
        ax.plot(prev, obs, marker="o", ms=4, color=T.MODELO.get(nome, T.CATEGORICAL[0]), label=nome)
    ax.set_xlabel("probabilidade prevista")
    ax.set_ylabel("frequência observada")
    ax.legend(loc="upper left")
    _titulo(ax, titulo, subtitulo)
    return fig, ax


def curvas_roc_pr(resultados: dict[str, dict], titulo: str):
    """resultados[nome] = {'fpr','tpr','rec','prec','auc','ap'}. Dois painéis, um eixo y cada."""
    fig, axes = plt.subplots(1, 2, figsize=(T.FIG_WIDTH["wide"], 4.2))
    for nome, r in resultados.items():
        cor = T.MODELO.get(nome, T.NEUTRAL)
        axes[0].plot(r["fpr"], r["tpr"], color=cor, label=f"{nome}  AUC {r['auc']:.3f}")
        axes[1].plot(r["rec"], r["prec"], color=cor, label=f"{nome}  AP {r['ap']:.3f}")
    axes[0].plot([0, 1], [0, 1], color=T.NEUTRAL, lw=1, ls="--")
    axes[0].set(xlabel="taxa de falso positivo", ylabel="taxa de verdadeiro positivo")
    axes[1].set(xlabel="recall (não alfabetizados encontrados)", ylabel="precisão")
    axes[0].set_title("ROC", loc="left")
    axes[1].set_title("Precisão x Recall", loc="left")
    for a in axes:
        a.legend(loc="lower right" if a is axes[0] else "lower left")
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=T.FONT_SIZE["title"], fontweight="semibold")
    fig.tight_layout()
    return fig, axes


def matriz_confusao(matrizes: dict[str, dict], titulo: str, subtitulo: str | None = None):
    """Uma matriz 2x2 por modelo. Cor = fração do total (rampa sequencial de um só tom); o texto traz
    a fração e os alunos estimados, então a leitura não depende da cor."""
    n = len(matrizes)
    fig, axes = plt.subplots(1, n, figsize=(T.FIG_WIDTH["half"] * n, 3.9), squeeze=False)
    rot_real = ["não alfabetizado", "alfabetizado"]
    rot_prev = ["sinalizado", "não sinalizado"]
    for ax, (nome, m) in zip(axes[0], matrizes.items(), strict=True):
        tot = m["total"]
        cel = np.array([[m["vp"], m["fn"]], [m["fp"], m["vn"]]])
        frac = cel / tot
        ax.imshow(frac, cmap=T.CMAP_SEQ, vmin=0, vmax=max(frac.max(), 0.5))
        nomes = [["VP", "FN"], ["FP", "VN"]]
        for i in range(2):
            for j in range(2):
                escuro = frac[i, j] > 0.6 * max(frac.max(), 0.5)
                ax.text(j, i, f"{nomes[i][j]}  {100 * frac[i, j]:.1f}%\n{cel[i, j] / 1000:,.1f} mil".replace(",", "."),
                        ha="center", va="center", fontsize=T.FONT_SIZE["label"],
                        color="#ffffff" if escuro else T.TEXT_PRIMARY)
        ax.set_xticks([0, 1], rot_prev)
        ax.set_yticks([0, 1], rot_real)
        ax.set_xlabel("previsto pelo modelo")
        ax.set_ylabel("real")
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(f"{nome} · recall {m['recall']:.2f} · especificidade {m['especificidade']:.2f}",
                     loc="left", fontsize=T.FONT_SIZE["label"], color=T.TEXT_PRIMARY)
    fig.suptitle(titulo, x=0.01, ha="left", fontsize=T.FONT_SIZE["title"], fontweight="semibold")
    if subtitulo:
        fig.text(0.01, 0.90, subtitulo, fontsize=T.FONT_SIZE["subtitle"], color=T.TEXT_SECONDARY)
    fig.tight_layout(rect=(0, 0, 1, 0.88))
    return fig, axes


def dispersao_territorial(df: pd.DataFrame, cor_col: str, titulo: str, subtitulo: str | None = None,
                          paleta: dict | None = None, cmap=None, cbar_label: str = "", s: float = 6):
    """'Mapa' por centróides (lon/lat) sem shapefile: cada ponto é um município."""
    fig, ax = plt.subplots(figsize=(6.6, 6.6))
    if paleta:
        for nivel, g in df.groupby(cor_col, observed=True):
            ax.scatter(g["lon"], g["lat"], s=s, color=paleta.get(nivel, T.NEUTRAL), label=str(nivel),
                       linewidths=0)
        ax.legend(loc="lower left", markerscale=2.5, title=None)
    else:
        sc = ax.scatter(df["lon"], df["lat"], c=df[cor_col], s=s, cmap=cmap or T.CMAP_SEQ, linewidths=0)
        cb = fig.colorbar(sc, ax=ax, shrink=0.6, pad=0.01)
        cb.set_label(cbar_label, color=T.TEXT_SECONDARY)
        cb.outline.set_visible(False)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    _titulo(ax, titulo, subtitulo)
    return fig, ax
