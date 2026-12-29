"""Interpretabilidade do modelo de aluno.

Três lentes complementares (cada uma responde uma pergunta diferente):
  * Importância por ganho (LightGBM) ...... onde o modelo dividiu a árvore (rápida, enviesada p/ contínuas)
  * Importância por permutação (teste) .... quanto a AUC cai sem a informação (agnóstica ao modelo)
  * SHAP (TreeExplainer) .................. direção e magnitude do efeito por aluno; agregável por grupo

As explicações são ASSOCIAÇÕES aprendidas, não efeitos causais: uma escola sem biblioteca costuma
estar num contexto mais pobre. A leitura causal exige desenho próprio (docs/model-card.md).

Ponderação: no grão comprimido cada linha (escola x desfecho) representa um número diferente de alunos. A
permutação usa a AUC ponderada pelo peso amostral; pelo mesmo motivo, as médias de |SHAP| e as correlações de
direção também são ponderadas. A média simples contaria uma linha de 1 aluno como uma de 100.
"""

from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.inspection import permutation_importance
from sklearn.pipeline import Pipeline

from src.config import settings
from src.data.build import load_processed
from src.evaluation.metrics import corr_ponderada
from src.modeling.registry import load_latest, write_json
from src.preprocessing.features import catalog
from src.visualization import plots as P
from src.visualization import theme as T

log = logging.getLogger(__name__)

ROTULOS = {
    "hist_mun_taxa_t1": "Taxa do município no ano anterior",
    "hist_mun_media_portugues_t1": "Média de português do município (t-1)",
    "censo22_alfabetizacao_15_mais": "Alfabetização de adultos (Censo 2022)",
    "idhm": "IDHM", "idhm_e": "IDHM Educação", "idhm_r": "IDHM Renda",
    "prop_pobreza_criancas": "Crianças pobres (Atlas)",
    "rede_prop_pretos_pardos_indigenas": "% matrículas pretas, pardas e indígenas (rede)",
    "rede_prop_cor_nao_declarada": "% matrículas sem cor declarada (rede)",
    "rede_indice_infraestrutura": "Índice de infraestrutura (rede)",
    "rede_prop_biblioteca_ou_sala_leitura": "% em escola com biblioteca/sala de leitura",
    "rede_prop_internet_aprendizagem": "% em escola com internet p/ aprendizagem",
    "rede_prop_matricula_escola_rural": "% matrículas em escola rural (rede)",
    "rede_prop_residencia_rural": "% alunos residentes em zona rural (rede)",
    "rede_prop_transporte_publico": "% alunos com transporte escolar (rede)",
    "rede_alunos_por_turma": "Alunos por turma AI (rede)",
    "rede_alunos_por_docente": "Alunos por docente AI (rede)",
    "rede_prop_integral": "% em tempo integral AI (rede)",
    "rede_matriculas_por_escola": "Matrículas AI por escola (rede)",
    "rede_n_escolas_ai": "Nº de escolas com AI (rede)",
    "escola_log_inscritos_t": "Porte da escola (log inscritos)",
    "inep_distorcao_idade_serie_t1": "Distorção idade-série (t-1)",
    "inep_docentes_superior_t1": "Docentes com superior (t-1)",
    "inep_adequacao_docente_g1_t1": "Adequação da formação docente (t-1)",
    "inep_aprovacao_1_ano_t1": "Aprovação no 1º ano (t-1)",
    "inep_horas_aula_diarias_t1": "Horas-aula diárias (t-1)",
    "inep_regularidade_docente_baixa_t1": "Baixa regularidade docente (t-1)",
    "log_pib_per_capita_t1": "PIB per capita (log, t-1)",
    "censo22_log_densidade": "Densidade demográfica (log)",
    "censo22_prop_indigena": "% população indígena (Censo 2022)",
    "atlas_criancas_dom_sem_fund": "Crianças em domicílio sem adulto c/ fundamental",
    "fundeb_invest_por_aluno_t1": "Investimento por aluno FUNDEB (t-1)",
    "atlas_freq_escola_4_5": "Frequência escolar 4-5 anos (Atlas)",
    "sigla_uf": "UF", "regiao": "Região", "rede_canonica": "Rede (municipal/estadual)",
    "capital_uf": "Capital", "amazonia_legal": "Amazônia Legal",
    "inep_abandono_anos_iniciais_t1": "Abandono nos anos iniciais (t-1)",
    "rede_prop_educacao_especial": "% matrículas de educação especial (rede)",
    "rede_prop_esgoto_rede_publica": "% em escola com esgoto da rede pública",
    "rede_prop_parque_infantil": "% em escola com parque infantil",
    "fundeb_desp_professor_por_aluno_t1": "Despesa FUNDEB c/ professor por aluno (t-1)",
    "gini": "Índice de Gini", "idhm_l": "IDHM Longevidade",
}


def rotulo(f: str) -> str:
    return ROTULOS.get(f, f.replace("_", " "))


def media_abs_ponderada(sv: pd.DataFrame, w: np.ndarray) -> pd.Series:
    """|SHAP| médio por coluna, ponderado pelo peso amostral de cada linha."""
    return pd.Series(np.average(sv.abs().to_numpy(), axis=0, weights=w), index=sv.columns)


def _milhar(v: int) -> str:
    return f"{v:,}".replace(",", ".")


def _raiz(col: str, num: list[str], cat: list[str]) -> str:
    """Nome transformado (ex.: 'sigla_uf_BA', 'missingindicator_x') -> feature do catálogo."""
    if col.startswith("missingindicator_"):
        return col.removeprefix("missingindicator_")
    for c in sorted(cat, key=len, reverse=True):
        if col.startswith(c + "_") or col == c:
            return c
    return col


def run(n_shap: int = 20_000, n_perm: int = 120_000) -> dict:
    s = settings()
    seed, rep, fig_dir = s.seed, s.path("reports"), s.path("figures")
    model, meta = load_latest("aluno")
    pipe: Pipeline = model.pipeline
    c = catalog()
    num, cat = meta["features_numericas"], meta["features_categoricas"]

    teste = set(pd.read_json(rep / "split_municipios_teste.json")[0].astype(str))
    base = load_processed("base_aluno")
    df = base[(base["ano"] == s["aluno"]["ano_modelagem"]) & base["id_municipio"].astype(str).isin(teste)]
    df = df.sample(n=min(n_perm, len(df)), random_state=seed)
    X_eng = pipe.named_steps["features"].transform(df)
    y, w = df[c.target].to_numpy(), df[c.weight].to_numpy(dtype="float64")
    tail = Pipeline(pipe.steps[1:])

    # ---- permutação (no espaço do catálogo, antes do one-hot: uma importância por fator)
    log.info("importância por permutação em %d alunos de teste", len(df))
    perm = permutation_importance(tail, X_eng, y, scoring="roc_auc", n_repeats=3, random_state=seed,
                                  sample_weight=w, n_jobs=1)
    perm_df = pd.DataFrame({"feature": X_eng.columns, "queda_auc": perm.importances_mean,
                            "desvio": perm.importances_std}).sort_values("queda_auc", ascending=False)
    perm_df["grupo"] = perm_df["feature"].map(c.grupo)
    perm_df.to_csv(rep / "importancia_permutacao.csv", index=False)

    # ---- ganho do LightGBM
    lgbm = pipe.named_steps["model"]
    names = pipe.named_steps["preprocess"].get_feature_names_out()
    gain = pd.Series(lgbm.booster_.feature_importance("gain"), index=names)
    gain = gain.groupby([_raiz(n, num, cat) for n in names]).sum()
    gain = (gain / gain.sum()).sort_values(ascending=False).rename("ganho_relativo")
    gain.to_csv(rep / "importancia_ganho.csv")

    # ---- SHAP (médias ponderadas pelo peso amostral; ver docstring do módulo)
    sub = X_eng.sample(n=min(n_shap, len(X_eng)), random_state=seed)
    w_sub = df.loc[sub.index, c.weight].to_numpy(dtype="float64")
    Xt = pipe.named_steps["preprocess"].transform(sub)
    explainer = shap.TreeExplainer(lgbm)
    sv = explainer.shap_values(Xt)
    sv = sv[1] if isinstance(sv, list) else sv
    sv_df = pd.DataFrame(sv, columns=Xt.columns)
    raiz = [_raiz(n, num, cat) for n in Xt.columns]
    shap_feat = media_abs_ponderada(sv_df.abs().T.groupby(raiz).sum().T, w_sub).sort_values(ascending=False)
    shap_feat.rename("shap_medio_abs").to_csv(rep / "shap_por_feature.csv")
    grupos = pd.Series({f: c.grupo(f) for f in shap_feat.index})
    shap_grupo = shap_feat.groupby(grupos).sum().sort_values(ascending=False)
    (shap_grupo / shap_grupo.sum()).rename("participacao").to_csv(rep / "shap_por_grupo.csv")

    # Direção do efeito: correlação (ponderada) entre valor da feature e SHAP (sinal) nas numéricas.
    direcao = {}
    for f in [f for f in shap_feat.index[:25] if f in num]:
        x = sub[f].astype(float)
        m = x.notna().to_numpy()
        if m.sum() > 100 and x[m].std() > 0:
            direcao[f] = corr_ponderada(x[m], sv_df.loc[m, f], w_sub[m])
    amostra = {"linhas_permutacao": len(df), "alunos_permutacao": int(df["n_alunos"].sum()),
               "linhas_shap": len(sub), "alunos_shap": int(df.loc[sub.index, "n_alunos"].sum()),
               "ponderacao": "peso amostral: AUC da permutação, médias de |SHAP| e correlações de direção"}
    write_json({"top_shap": shap_feat.head(20).round(5).to_dict(), "grupos": (shap_grupo / shap_grupo.sum())
                .round(4).to_dict(), "direcao_corr_valor_shap": direcao,
                "top_permutacao": perm_df.head(15).set_index("feature")["queda_auc"].round(5).to_dict(),
                "amostra": amostra},
               rep / "interpretabilidade.json")

    _figuras(shap_feat, shap_grupo, perm_df, sv_df, Xt, w_sub, amostra, fig_dir)
    return {"grupos": shap_grupo.to_dict()}


def _figuras(shap_feat, shap_grupo, perm_df, sv_df, Xt, w_sub, amostra, fig_dir):
    c = catalog()
    fonte = (f"SHAP (TreeExplainer) no teste de 2024: {_milhar(amostra['linhas_shap'])} linhas (escola x desfecho), "
             f"{_milhar(amostra['alunos_shap'])} alunos; médias ponderadas pelo peso amostral.")
    top = shap_feat.head(15)
    s = pd.Series(top.values, index=[rotulo(f) for f in top.index])
    cores = {rotulo(f): T.GRUPO_FEATURE.get(c.grupo(f), T.NEUTRAL) for f in top.index}
    fig, ax = P.barras_h(s, "Fatores com maior influência na previsão",
                         "|SHAP| médio (log-odds de NÃO alfabetização); cor = grupo do fator",
                         cores=[cores[i] for i in s.sort_values().index], fmt="{:.3f}", largura="wide")
    handles = [plt.Rectangle((0, 0), 1, 1, color=T.GRUPO_FEATURE[g]) for g in T.GRUPO_FEATURE if g != "outro"]
    ax.legend(handles, [g.replace("_", " ") for g in T.GRUPO_FEATURE if g != "outro"], loc="lower right")
    P.salvar(fig, fig_dir / "shap_top_fatores.png", fonte)

    g = (100 * shap_grupo / shap_grupo.sum())
    fig, _ = P.barras_h(g.rename(lambda x: x.replace("_", " ")), "Peso de cada grupo de fatores",
                        "participação no |SHAP| total (%)", fmt="{:.1f}%",
                        cores=[T.GRUPO_FEATURE.get(k.replace(" ", "_"), T.NEUTRAL) for k in
                               g.rename(lambda x: x.replace("_", " ")).sort_values().index])
    P.salvar(fig, fig_dir / "shap_grupos.png", fonte)

    # beeswarm nativo do SHAP, nas 15 colunas transformadas mais relevantes
    plt.figure()
    cols = media_abs_ponderada(sv_df, w_sub).sort_values(ascending=False).head(15).index
    shap.summary_plot(sv_df[cols].to_numpy(), Xt[cols], feature_names=[rotulo(x) for x in cols],
                      show=False, plot_size=(9, 6), cmap=T.CMAP_DIV)
    plt.title("SHAP por linha: valor alto da feature (vermelho) empurra para NÃO alfabetizado à direita",
              fontsize=10, loc="left")
    P.salvar(plt.gcf(), fig_dir / "shap_beeswarm.png",
             fonte.replace("médias ponderadas pelo peso amostral", "cada ponto é uma linha, sem ponderação"))

    p = perm_df.head(15).set_index("feature")["queda_auc"]
    p.index = [rotulo(x) for x in p.index]
    fig, _ = P.barras_h(p, "Importância por permutação (teste)", "queda média de ROC-AUC ao embaralhar o fator",
                        fmt="{:.4f}", largura="wide")
    P.salvar(fig, fig_dir / "importancia_permutacao.png",
             f"Permutação no teste de 2024: {_milhar(amostra['linhas_permutacao'])} linhas, "
             f"{_milhar(amostra['alunos_permutacao'])} alunos, 3 repetições, AUC ponderada pelo peso amostral.")
