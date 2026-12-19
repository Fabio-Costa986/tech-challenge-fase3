"""Painel executivo: streamlit run app/app.py

Lê apenas artefatos publicados pelo pipeline (reports/, images/). Não treina nada.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.visualization import theme as T  # noqa: E402

REP, IMG = ROOT / "reports", ROOT / "images"
ICONE = {"baixo": "●", "moderado": "▲", "alto": "◆", "critico": "■"}

st.set_page_config(page_title="Alfab · Inteligência para Alfabetização", layout="wide", page_icon="📘")
st.markdown(f"""
<style>
  html, body, [class*="css"] {{ font-family: {", ".join(T.FONT_FAMILY)}; color: {T.TEXT_PRIMARY}; }}
  .kpi {{ background:{T.SURFACE_ALT}; border-radius:10px; padding:14px 16px; }}
  .kpi .v {{ font-size:28px; font-weight:600; }}
  .kpi .l {{ font-size:13px; color:{T.TEXT_SECONDARY}; }}
  .tag {{ padding:2px 8px; border-radius:10px; font-size:12px; font-weight:600; color:#191919; }}
</style>""", unsafe_allow_html=True)


@st.cache_data
def carregar():
    j = lambda n: json.loads((REP / n).read_text(encoding="utf-8")) if (REP / n).exists() else {}
    risco = pd.read_csv(REP / "risco_municipios_2025.csv", dtype={"id_municipio": str})
    clusters = pd.read_csv(REP / "clusters_municipios.csv", dtype={"id_municipio": str})
    return j("metricas_aluno.json"), j("metricas_municipio.json"), j("interpretabilidade.json"), \
        j("clusters.json"), j("eda/eda_resumo.json"), risco, clusters


m_aluno, m_mun, interp, clus, eda, risco, clusters = carregar()


def kpi(col, valor, rotulo):
    col.markdown(f'<div class="kpi"><div class="v">{valor}</div><div class="l">{rotulo}</div></div>',
                 unsafe_allow_html=True)


def status(f):
    if not isinstance(f, str):
        return "sem meta"
    return f"{ICONE[f]} {T.STATUS_LABEL[f]}"


st.title("Inteligência analítica para a alfabetização")
st.caption("Indicador Criança Alfabetizada (INEP) · Fase 3 · dados oficiais 2023–2024, previsão 2025")

aba = st.tabs(["Visão geral", "Risco municipal 2025", "Fatores", "Perfis territoriais", "Modelos"])

# ------------------------------------------------------------------ visão geral
with aba[0]:
    c = st.columns(4)
    kpi(c[0], f"{eda.get('E1_prevalencia_geral_%', 0):.1f}%", "alunos avaliados não alfabetizados (2023–24)")
    fx = m_mun.get("inferencia_2025", {}).get("faixas", {})
    kpi(c[1], f"{fx.get('critico', 0) + fx.get('alto', 0):,}".replace(",", "."),
        "redes municipais com risco alto ou crítico de não atingir a meta 2025")
    kpi(c[2], f"{m_mun.get('backtest_meta_2024', {}).get('roc_auc', 0):.2f}",
        "AUC do radar de metas no backtest 2024")
    kpi(c[3], f"{m_aluno.get('teste', {}).get('lgbm', {}).get('lift', 0):.2f}×",
        "concentração de não alfabetizados na lista de prioridade (30%)")
    st.markdown("#### O que os dados mostram")
    st.markdown(
        f"- A diferença entre UFs chega a **{eda.get('E2_amplitude_uf_pp', 0):.0f} p.p.** "
        f"({eda.get('E2_uf_extremos', {}).get('menor', '')} melhor, {eda.get('E2_uf_extremos', {}).get('maior', '')} pior).\n"
        f"- Só **{100 * eda.get('E3_icc_escola', {}).get('icc', 0):.0f}%** da variação está entre escolas: "
        "a maior parte acontece dentro da sala. O modelo aponta **onde** concentrar esforço, não **quem** é o aluno.\n"
        f"- Metade dos alunos está a menos de 30 pontos do corte de 743: pequenas melhorias mudam muito o indicador.")
    st.image(str(IMG / "eda_uf.png"), use_container_width=True)

# ------------------------------------------------------------------ risco
with aba[1]:
    f1, f2, f3 = st.columns([1, 1, 2])
    ufs = sorted(risco["sigla_uf"].dropna().unique())
    uf = f1.selectbox("UF", ["Todas"] + ufs)
    faixas = f2.multiselect("Faixa de risco", ["critico", "alto", "moderado", "baixo"], ["critico", "alto"],
                            format_func=lambda x: T.STATUS_LABEL[x])
    busca = f3.text_input("Município contém")
    d = risco.copy()
    if uf != "Todas":
        d = d[d["sigla_uf"] == uf]
    if faixas:
        d = d[d["faixa_risco"].isin(faixas)]
    if busca:
        d = d[d["nome_municipio"].str.contains(busca, case=False, na=False)]
    st.caption(f"{len(d):,} municípios".replace(",", "."))
    mapa = px.scatter(d.dropna(subset=["lat"]), x="lon", y="lat", color="p_nao_atingir_meta",
                      color_continuous_scale=T.SEQUENTIAL, range_color=(0, 1), hover_name="nome_municipio",
                      hover_data={"sigla_uf": True, "taxa_2024": ":.1f", "taxa_prevista_2025": ":.1f",
                                  "meta_2025": ":.1f", "p_nao_atingir_meta": ":.0%", "lat": False, "lon": False},
                      labels={"p_nao_atingir_meta": "P(não atingir)"}, height=560)
    mapa.update_traces(marker={"size": 6})
    mapa.update_yaxes(scaleanchor="x", visible=False)
    mapa.update_xaxes(visible=False)
    mapa.update_layout(plot_bgcolor=T.SURFACE, margin={"l": 0, "r": 0, "t": 10, "b": 0})
    st.plotly_chart(mapa, use_container_width=True)
    t = d.assign(risco=d["faixa_risco"].map(status))[
        ["nome_municipio", "sigla_uf", "taxa_2024", "taxa_prevista_2025", "ic80_inf", "ic80_sup", "meta_2025",
         "p_nao_atingir_meta", "risco", "desvio_positivo_pp"]]
    st.dataframe(t, hide_index=True, use_container_width=True, column_config={
        "nome_municipio": "Município", "sigla_uf": "UF", "taxa_2024": st.column_config.NumberColumn("Taxa 2024", format="%.1f"),
        "taxa_prevista_2025": st.column_config.NumberColumn("Prevista 2025", format="%.1f"),
        "ic80_inf": st.column_config.NumberColumn("IC80 inf", format="%.0f"),
        "ic80_sup": st.column_config.NumberColumn("IC80 sup", format="%.0f"),
        "meta_2025": st.column_config.NumberColumn("Meta 2025", format="%.1f"),
        "p_nao_atingir_meta": st.column_config.ProgressColumn("P(não atingir)", min_value=0, max_value=1, format="%.0f%%"),
        "risco": "Faixa", "desvio_positivo_pp": st.column_config.NumberColumn("Acima do esperado (p.p.)", format="%+.1f")})
    st.download_button("Baixar lista (CSV)", t.to_csv(index=False).encode("utf-8"), "risco_municipios_2025.csv")

# ------------------------------------------------------------------ fatores
with aba[2]:
    g = interp.get("grupos", {})
    if g:
        gdf = pd.DataFrame({"grupo": [k.replace("_", " ") for k in g], "participacao": list(g.values())})
        fig = px.bar(gdf.sort_values("participacao"), x="participacao", y="grupo", orientation="h",
                     color="grupo", color_discrete_map={k.replace("_", " "): v for k, v in T.GRUPO_FEATURE.items()},
                     text_auto=".0%", height=320, labels={"participacao": "participação no |SHAP|", "grupo": ""})
        fig.update_layout(showlegend=False, plot_bgcolor=T.SURFACE, xaxis_tickformat=".0%")
        st.plotly_chart(fig, use_container_width=True)
    st.image(str(IMG / "shap_top_fatores.png"), use_container_width=True)
    st.info("Leitura: associações aprendidas pelo modelo, não efeitos causais. Use para formular hipóteses de "
            "política e priorizar avaliação de impacto.")

# ------------------------------------------------------------------ perfis
with aba[3]:
    st.image(str(IMG / "clusters_mapa.png"), use_container_width=True)
    st.dataframe(pd.read_csv(REP / "clusters_perfis.csv"), hide_index=True, use_container_width=True)
    mun = st.text_input("Encontrar o perfil de um município")
    if mun:
        st.dataframe(clusters[clusters["nome_municipio"].str.contains(mun, case=False, na=False)], hide_index=True)

# ------------------------------------------------------------------ modelos
with aba[4]:
    te = m_aluno.get("teste", {})
    if te:
        rows = [{"modelo": k, "ROC-AUC": v.get("roc_auc"), "PR-AUC": v.get("pr_auc"), "Brier": v.get("brier"),
                 "ECE": v.get("ece"), "recall@30%": v.get("recall"), "precisão@30%": v.get("precisao")}
                for k, v in te.items()]
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.image(str(IMG / "aluno_roc_pr.png"), use_container_width=True)
    c2.image(str(IMG / "aluno_calibracao.png"), use_container_width=True)
    c1.image(str(IMG / "municipio_backtest_meta.png"), use_container_width=True)
    c2.image(str(IMG / "municipio_previsto_observado.png"), use_container_width=True)
