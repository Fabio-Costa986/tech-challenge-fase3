"""Design system "Alfab" - tokens de visualização (fonte única para figuras, app e relatórios).

Regras (docs/design-system.md):
  * cor por FUNÇÃO: categórica (identidade), sequencial (magnitude), divergente (polaridade),
    status (estado de risco). Nunca arco-íris; nunca cor como único canal (sempre rótulo).
  * ordem categórica fixa (validada para daltonismo); a cor segue a entidade, não o ranking.
  * marcas finas, grade recessiva, um eixo y por gráfico, texto em tinta de texto.
"""

from __future__ import annotations

import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap

# ---------------------------------------------------------------- superfícies e texto
SURFACE = "#ffffff"
SURFACE_ALT = "#f6f7f9"
TEXT_PRIMARY = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e6e6e6"
AXIS = "#bdbdbd"

# ---------------------------------------------------------------- categórica (ordem fixa)
CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL = "#9e9e9e"  # "Outros", referência, baseline

# Entidades com cor fixa em TODO o projeto (a cor segue a entidade).
REGIAO = {"Norte": CATEGORICAL[0], "Nordeste": CATEGORICAL[1], "Centro-Oeste": CATEGORICAL[2],
          "Sudeste": CATEGORICAL[3], "Sul": CATEGORICAL[4]}
REDE = {"municipal": CATEGORICAL[0], "estadual": CATEGORICAL[1]}
MODELO = {"dummy": NEUTRAL, "logreg": CATEGORICAL[0], "lgbm": CATEGORICAL[1],
          "persistencia": NEUTRAL, "ridge": CATEGORICAL[0]}
GRUPO_FEATURE = {"historico": CATEGORICAL[0], "rede_local": CATEGORICAL[1], "socioeconomico": CATEGORICAL[2],
                 "educacional_municipal": CATEGORICAL[3], "territorial": CATEGORICAL[4], "escola": CATEGORICAL[5],
                 "outro": NEUTRAL}

# ---------------------------------------------------------------- sequencial (azul) e divergente
SEQUENTIAL = ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
DIVERGING_NEG = "#1757ac"   # abaixo / melhor que referência
DIVERGING_MID = "#efefef"
DIVERGING_POS = "#c8302f"   # acima / pior que referência
CMAP_SEQ = LinearSegmentedColormap.from_list("alfab_seq", SEQUENTIAL)
CMAP_DIV = LinearSegmentedColormap.from_list("alfab_div", [DIVERGING_NEG, DIVERGING_MID, DIVERGING_POS])

# ---------------------------------------------------------------- status de risco (reservado)
STATUS = {"baixo": "#0aac23", "moderado": "#fbb315", "alto": "#f18a59", "critico": "#dc3c3d"}
STATUS_LABEL = {"baixo": "Baixo", "moderado": "Moderado", "alto": "Alto", "critico": "Crítico"}

# ---------------------------------------------------------------- tipografia e espaçamento
FONT_FAMILY = ["Segoe UI", "Inter", "Helvetica Neue", "Arial", "DejaVu Sans"]
FONT_SIZE = {"title": 13, "subtitle": 10, "label": 9.5, "tick": 9, "annotation": 8.5}
LINE_WIDTH = 2.0
MARKER_SIZE = 36  # pontos^2 (>= 8px)
FIG_WIDTH = {"single": 7.2, "wide": 10.0, "half": 4.8}
DPI = 160


def apply() -> None:
    """Aplica o tema ao matplotlib (chamado uma vez por processo)."""
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "figure.dpi": DPI, "savefig.dpi": DPI, "savefig.bbox": "tight",
        "font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
        "font.size": FONT_SIZE["label"], "axes.titlesize": FONT_SIZE["title"],
        "axes.titleweight": "semibold", "axes.titlelocation": "left", "axes.titlepad": 12,
        "axes.labelsize": FONT_SIZE["label"], "axes.labelcolor": TEXT_SECONDARY,
        "xtick.labelsize": FONT_SIZE["tick"], "ytick.labelsize": FONT_SIZE["tick"],
        "xtick.color": TEXT_SECONDARY, "ytick.color": TEXT_SECONDARY,
        "text.color": TEXT_PRIMARY, "axes.edgecolor": AXIS,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=CATEGORICAL),
        "lines.linewidth": LINE_WIDTH, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": FONT_SIZE["tick"],
        "patch.linewidth": 0,
    })
