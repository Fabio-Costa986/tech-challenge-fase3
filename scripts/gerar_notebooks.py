"""Gera os notebooks a partir de código (versionável e revisável em PR).

Os notebooks NÃO reimplementam o pipeline: chamam src/ e leem os artefatos publicados
(reports/, images/). Executar: python scripts/gerar_notebooks.py && make notebooks
"""

from __future__ import annotations

from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks"

SETUP = """import json, sys
from pathlib import Path
import pandas as pd
from IPython.display import Image, Markdown, display
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT))
REP, IMG = ROOT / "reports", ROOT / "images"
j = lambda p: json.loads((REP / p).read_text(encoding="utf-8"))
pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", "{:.4f}".format)"""


def md(t: str):
    return nbf.v4.new_markdown_cell(t.strip())


def code(t: str):
    return nbf.v4.new_code_cell(t.strip())


def salvar(nome: str, cells: list) -> None:
    nb = nbf.v4.new_notebook()
    nb["cells"] = cells
    nb["metadata"]["kernelspec"] = {"name": "alfab-ml", "display_name": "Python (alfab-ml)", "language": "python"}
    nbf.write(nb, NB / nome)


def nb01():
    salvar("01_eda.ipynb", [
        md("""
# 01 · Análise exploratória orientada a decisões

**Pergunta:** o que os dados permitem prever, com quais fatores, e quais armadilhas a modelagem precisa evitar?

Cada bloco termina numa **decisão de modelagem**. Os números são recalculados por `python -m src eda`
(`src/visualization/eda.py`) e lidos aqui de `reports/eda/`.

**Só municípios de treino:** a exploração orienta decisões de modelagem, então os municípios do teste final do
modelo de aluno (o mesmo sorteio do treino) ficam de fora, nos dois anos. Única exceção: o histograma da
proficiência (E1), um agregado nacional por ano e rede, sem município."""),
        code(SETUP),
        code("""eda = j("eda/eda_resumo.json")
print("recorte:", eda["recorte"]); eda"""),
        md("""
## E1 · Alvo e o corte de 743 pontos
O aluno é alfabetizado se a proficiência Saeb ≥ 743. A distribuição mostra quanto da população está
perto do corte: perto do corte, pequenas variações de proficiência trocam o rótulo, o que limita a
previsibilidade de qualquer modelo e ao mesmo tempo indica alto retorno de intervenções marginais."""),
        code("""display(pd.read_csv(REP / "eda/e1_alvo_ano_rede.csv"))
print(f"Não alfabetizados (2023-24, treino): {eda['E1_prevalencia_geral_%']:.1f}%  |  "
      f"alunos a ±30 pontos do corte (713 a 773, nacional): {eda['E1_massa_a_30_pontos_do_corte_%']:.1f}%")
display(Image(IMG / "eda_proficiencia_corte.png"))"""),
        md("""**Decisão:** classe positiva = *não alfabetizado* (~42%); classes balanceadas o suficiente para dispensar
reamostragem. Métricas probabilísticas (log loss, Brier, calibração) importam tanto quanto AUC."""),
        md("## E2 · Desigualdade territorial"),
        code("""display(Image(IMG / "eda_uf.png"))
print(f"Amplitude entre UFs: {eda['E2_amplitude_uf_pp']} p.p. | extremos: {eda['E2_uf_extremos']}")"""),
        md("""**Decisão:** UF e região entram como features, o teste é estratificado e a equidade é avaliada por região."""),
        md("""
## E3 · Quanto do desfecho está entre escolas? (o teto do modelo)
O microdado não tem atributos individuais. Tudo o que um modelo pode saber é o **contexto** do aluno.
O ICC mede a fração da variância entre escolas/municípios, e o **AUC‑oráculo** é a AUC que se obteria usando
como escore a taxa real da própria escola (ou município) no mesmo ano: o teto de qualquer modelo contextual.
Com o próprio aluno dentro da taxa, o teto é otimista (o escore contém o rótulo); sem ele, conservador."""),
        code("""pd.DataFrame({
  "ICC": [eda["E3_icc_escola"]["icc"], eda["E3_icc_municipio"]["icc"]],
  "AUC-oráculo": [eda["E3_auc_oraculo_escola"], eda["E3_auc_oraculo_municipio"]],
  "AUC-oráculo sem o próprio aluno": [eda["E3_auc_oraculo_escola_sem_o_proprio_aluno"],
                                      eda["E3_auc_oraculo_municipio_sem_o_proprio_aluno"]]},
  index=["escola", "município"])"""),
        md("""**Decisão:** a régua de sucesso não é AUC 0,9. Um modelo com features municipais deve ser comparado ao
oráculo municipal, calculado **no mesmo teste** (02_modelagem_aluno); a distância até o oráculo da escola mede
o que se perde sem dados da escola (ADR‑005)."""),
        md("## E4 · Relações bivariadas (forma e direção)"),
        code("""display(Image(IMG / "eda_bivariadas.png"))
pd.Series(eda["E4_amplitude_decis_pp"]).sort_values(ascending=False).rename("amplitude entre decis (p.p.)")"""),
        md("""**Leitura:** o histórico do município (t‑1) separa ~40 p.p. entre decis; indicadores de fluxo/docentes
têm relações não monótonas; renda e pobreza quase não separam no agregado nacional. **Decisão:** modelo de
árvores com gradiente (captura não linearidade e interações) e regressão logística como referência linear."""),
        md("""
## E5 · Persistência t‑1 → t e a armadilha do `id_escola`
A primeira versão usava a taxa da escola no ano anterior. A verificação abaixo mostrou que o `id_escola` é
**re‑sorteado a cada edição**: quase nenhum ID repetido cai no mesmo município."""),
        code("""print(f"IDs presentes nos dois anos: {eda['E5_ids_escola_em_2023_e_2024']:,} | "
      f"no mesmo município: {eda['E5_ids_escola_mesmo_municipio_%']}%")
print(f"Persistência municipal 2023→2024: r = {eda['E5_corr_municipio_2023_2024_n>=100']} (≥100 avaliados), "
      f"{eda['E5_corr_municipio_2023_2024']} (todos)")
display(Image(IMG / "eda_persistencia_municipio.png"))"""),
        md("""**Decisão:** sem histórico de escola (o contrato de dados o proíbe); histórico **municipal** t‑1 mantido."""),
        md("## E6 · Correlações e redundância"),
        code("""display(Image(IMG / "eda_correlacoes.png"))
display(pd.read_csv(REP / "eda/e6_pares_mais_correlacionados.csv").head(10))"""),
        md("""**Decisão:** regularização (L2 na logística; subamostragem de colunas e min_child_weight no LightGBM) e
leitura de importâncias por **grupo** de fatores, não por feature isolada."""),
        md("## E7 · Ausências"),
        code("""display(pd.read_csv(REP / "eda/e7_ausencia_por_ano.csv", index_col=0).query("`2024` > 0 or `2023` > 0"))"""),
        md("""**Decisão:** imputação pela mediana **dentro do pipeline** (ajustada só no treino de cada dobra) com
indicador de ausência (`add_indicator=True`), porque a ausência é informativa (ex.: município sem resultado t‑1)."""),
        md("## E8 · Sanidade: o caderno de prova"),
        code("""print(f"Amplitude da taxa entre cadernos: {eda['E8_caderno_amplitude_pp']} p.p.")
pd.read_csv(REP / "eda/e8_taxa_por_caderno.csv").head()"""),
        md("""**Decisão:** cadernos são formas equivalentes (TRI); excluídos das features. Isso também permite a
compressão sem perda do grão aluno (ADR‑006)."""),
        md("""## E9 · Pobreza e UF: o paradoxo de Simpson
Correlação ponderada entre a pobreza infantil do município (Atlas 2010) e o desfecho do aluno: no país, dentro da
UF (as duas variáveis centradas na média da própria UF) e entre as médias das UFs."""),
        code("""display(pd.Series({k: eda[k] for k in ("E9_pobreza_corr_nacional", "E9_pobreza_corr_dentro_da_uf",
                                       "E9_pobreza_corr_entre_ufs")}))
eda["E9_uf_com_menos_nao_alfabetizados"]"""),
        md("""**Decisão:** a associação nacional com a pobreza vem das diferenças entre UFs e some dentro delas. A UF entra
como feature, e a leitura dos fatores é feita por grupo, nunca pela correlação nacional isolada.

## Hipóteses analíticas que seguem para a modelagem
| # | Hipótese | Evidência na EDA | Como será testada |
|---|---|---|---|
| H1 | O desempenho passado do município é o melhor preditor | E4, E5 | SHAP por grupo; ablação sem histórico |
| H2 | Fatores de gestão/fluxo (distorção, formação docente) pesam mais que renda | E4 | SHAP e dependência parcial |
| H3 | Contexto explica pouco do aluno individual (ICC baixo) | E3 | AUC do modelo vs AUC‑oráculo |
| H4 | O modelo generaliza para municípios e UFs não vistos | E2 | holdout por município; teste temporal com SP |
| H5 | Há municípios que superam o contexto (desvios positivos) | E2, E4 | resíduo do modelo estrutural municipal |"""),
    ])


def nb02():
    salvar("02_modelagem_aluno.ipynb", [
        md("""
# 02 · Modelo de aluno: P(não alfabetizado)

Pipeline completo em scikit‑learn, do dado cru à probabilidade calibrada. Treino:
`python -m src train-aluno` (`src/modeling/train_aluno.py`). Aqui inspecionamos o artefato e os resultados."""),
        code(SETUP),
        md("""## O Pipeline que vai para produção
Engenharia de atributos → imputação (mediana + indicador) → escala/one‑hot → LightGBM → calibração isotônica
(OOF), esta só quando o ECE fora‑da‑dobra passa de 0,015. É **um único objeto**: impossível aplicar o
pré‑processamento errado na inferência."""),
        code("""from sklearn import set_config
from src.modeling.registry import load_latest
set_config(display="diagram")
modelo, meta = load_latest("aluno")
display(modelo.pipeline)
print("run_id:", meta["run_id"], "| commit:", meta["git_sha"], "| features:",
      len(meta["features_numericas"]) + len(meta["features_categoricas"]))"""),
        md("""## Como o vazamento foi evitado
| Risco | Controle |
|---|---|
| Alvo dentro das features | proficiência nunca extraída; histórico só t‑1; contrato reprova `proficiencia` e `hist_escola*` |
| Informação do futuro | catálogo com disponibilidade (`t-estrutural`, `t-pre`, `t-1`); INEP com portão de plausibilidade |
| Contexto compartilhado treino/teste | holdout e CV **agrupados por município** (`assert_disjuntos`) |
| Pré‑processamento vendo o teste | imputação/encoding dentro do Pipeline, reajustados a cada dobra |
| Limiar/calibração otimistas | decididos em predições **fora‑da‑dobra** do treino |"""),
        code("""m = j("metricas_aluno.json")
pd.Series(m["split"])"""),
        md("## Busca de hiperparâmetros (Optuna, CV agrupada, log loss)"),
        code("""t = pd.read_csv(REP / "tuning_lgbm_trials.csv")
print(t["state"].value_counts().to_dict())
t.sort_values("value").head(5)"""),
        code("""j("lgbm_best_params.json")"""),
        md("## Validação cruzada agrupada (5 dobras) e gap treino × validação"),
        code("""cv = pd.read_csv(REP / "cv_aluno_dobras.csv")
display(cv.groupby("modelo")[["auc_treino", "auc_validacao"]].agg(["mean", "std"]))
display(Image(IMG / "aluno_gap_overfitting.png"))"""),
        md("## Teste final (municípios nunca vistos)"),
        code("""te = pd.DataFrame(m["teste"]).T
cols = ["roc_auc", "pr_auc", "log_loss", "brier", "ece", "precisao", "recall", "especificidade", "f1",
        "acuracia", "acuracia_balanceada", "lift"]
display(te[cols])
print("IC95% AUC LightGBM:", m["teste"]["lgbm"]["roc_auc_ic95"])
print("Diferença pareada AUC LightGBM - logística:", m["teste"]["lgbm"]["diff_auc_vs_logreg"])
print("Diferença AUC sem histórico - completo:", m["teste"]["lgbm_estrutural"]["diff_auc_vs_completo"])
print("Limiares (todos das predições OOF do treino):", m["limiares"])"""),
        code("""for f in ["aluno_comparacao_modelos.png", "aluno_roc_pr.png", "aluno_calibracao.png"]:
    display(Image(IMG / f))"""),
        md("""## Decisão: matriz de confusão e escolha do limiar
Positivo = não alfabetizado; sinalizado = p ≥ limiar. Unidade: alunos estimados pelo peso amostral.
Os limiares por capacidade são calculados nas predições OOF do **treino** e aplicados ao teste."""),
        code("""mc = j("aluno_matriz_confusao.json")["matriz_confusao"]
display(pd.DataFrame(mc).T[["limiar", "vp", "fp", "fn", "vn", "recall", "especificidade", "precisao", "acuracia"]])
display(Image(IMG / "aluno_matriz_confusao.png"))
pd.read_csv(REP / "aluno_limiares.csv")[["capacidade", "fracao_sinalizada", "precisao", "recall",
                                         "especificidade", "f1", "lift"]].round(3)"""),
        md("""## Contra o teto: quanto do alcançável o modelo captura?
O oráculo usa como escore a taxa **real** do grupo no **mesmo teste**. Com o próprio aluno na taxa, o teto é
otimista; sem ele, conservador: o teto verdadeiro fica entre os dois. Fração capturada = (AUC − 0,5) / (teto − 0,5)."""),
        code("""auc = m["teste"]["lgbm"]["roc_auc"]
teto = pd.DataFrame({g: {"teto otimista": t["auc_com_o_proprio_aluno"], "teto conservador": t["auc_sem_o_proprio_aluno"],
                         "fração (teto otimista)": t["fracao_capturada_pelo_lgbm"]["teto_otimista"],
                         "fração (teto conservador)": t["fracao_capturada_pelo_lgbm"]["teto_conservador"]}
                     for g, t in m["teto_oraculo_teste"].items()}).T
print(f"AUC LightGBM no teste: {auc:.4f}")
teto"""),
        md("## Generalização no tempo (treina 2023 → testa 2024, conjunto estrutural)"),
        code("""pd.DataFrame(m["temporal"]).T"""),
        md("## Equidade: o modelo funciona igual para todos?"),
        code("""for g in ["regiao", "rede_canonica", "capital_uf", "amazonia_legal", "porte_escola"]:
    p = REP / f"equidade_{g}.csv"
    if p.exists():
        display(Markdown(f"**{g}**")); display(pd.read_csv(p))
display(Image(IMG / "aluno_equidade_regiao.png"))"""),
    ])


def nb03():
    salvar("03_interpretabilidade.ipynb", [
        md("""
# 03 · Interpretabilidade: quais fatores mais pesam?

Três lentes: **ganho** do LightGBM, **permutação** no teste (queda de AUC) e **SHAP** (direção e magnitude por
aluno). Gerado por `python -m src interpret`. Atenção: são associações aprendidas, não efeitos causais."""),
        code(SETUP),
        md("""Médias de |SHAP|, correlações de direção e a AUC da permutação são **ponderadas pelo peso amostral**: no grão
comprimido cada linha (escola × desfecho) representa um número diferente de alunos."""),
        code("""it = j("interpretabilidade.json")
print(it["amostra"])
pd.Series(it["grupos"]).rename("participação no |SHAP|").sort_values(ascending=False)"""),
        code("""display(Image(IMG / "shap_grupos.png")); display(Image(IMG / "shap_top_fatores.png"))"""),
        md("""## Direção dos efeitos
Correlação entre o valor da feature e seu SHAP: positivo = valores altos **aumentam** o risco de não alfabetização."""),
        code("""pd.Series(it["direcao_corr_valor_shap"]).sort_values().rename("corr(valor, SHAP)")"""),
        code("""display(Image(IMG / "shap_beeswarm.png"))"""),
        md("## Permutação (agnóstica ao modelo) e ganho"),
        code("""display(pd.read_csv(REP / "importancia_permutacao.csv").head(15))
display(Image(IMG / "importancia_permutacao.png"))
pd.read_csv(REP / "importancia_ganho.csv").head(15)"""),
    ])


def nb04():
    salvar("04_risco_municipal_metas.ipynb", [
        md("""
# 04 · Quais municípios podem não atingir a meta?

Regressão da taxa em t+1 (rede municipal) com incerteza heterocedástica e distribuição preditiva conformal.
A meta **não é feature**: entra só como limiar, `P(taxa_{t+1} < meta_{t+1})` (ADR‑004).
Gerado por `python -m src train-municipio`."""),
        code(SETUP),
        code("""mm = j("metricas_municipio.json")
display(pd.DataFrame(mm["regressao_oof"]).T)
print("campeão:", mm["campeao"])"""),
        md("""## Backtest honesto: dados de 2023 → status real da meta 2024
Ao lado, as referências na mesma amostra e na mesma régua: a classe majoritária (acurácia) e a taxa‑base (Brier),
a persistência e o modelo não campeão com a mesma receita de incerteza. A cobertura do intervalo de 80% é 80% por
construção na amostra que o calibra; a cobertura honesta é a da validação cruzada por região imediata."""),
        code("""display(pd.Series(mm["backtest_meta_2024"]))
display(pd.DataFrame(mm["backtest_referencias"]).T)
pd.Series(mm["cobertura_intervalo_80_por_regiao"]).rename("cobertura do IC 80% (validação cruzada)")"""),
        code("""display(Image(IMG / "municipio_backtest_meta.png")); display(Image(IMG / "municipio_previsto_observado.png"))"""),
        md("## Radar 2025"),
        code("""r = pd.read_csv(REP / "risco_municipios_2025.csv", dtype={"id_municipio": str})
display(r["faixa_risco"].value_counts(dropna=False))
display(r.groupby("sigla_uf")["p_nao_atingir_meta"].mean().sort_values(ascending=False).head(10))
r.head(20)"""),
        code("""display(Image(IMG / "municipio_mapa_risco_2025.png"))"""),
        md("""## Desvios positivos: quem faz mais com menos
Diferença entre a taxa de 2024 e a taxa esperada só pelo contexto (sem histórico de desempenho). Municípios com
desvio alto e contexto vulnerável são candidatos a **estudo de boas práticas**."""),
        code("""cols = ["nome_municipio", "sigla_uf", "taxa_2024", "taxa_esperada_contexto", "desvio_positivo_pp"]
display(r.sort_values("desvio_positivo_pp", ascending=False)[cols].head(15))
display(Image(IMG / "municipio_mapa_desvio_positivo.png"))"""),
        md("""## Validação do radar com o resultado oficial de 2025
O resultado de 2025 só existe por UF (rede pública). Agregamos as previsões municipais por UF (ponderadas pelos
avaliados de 2024) e comparamos a **variação** 2024 → 2025 prevista com a observada.
Gerado por `python -m src validar-radar` (etapa `validacao_radar` do pipeline)."""),
        code("""v = j("validacao_radar_2025.json")
display(pd.Series({k: v[k] for k in ("ufs_comparadas", "delta_previsto_medio_pp", "delta_observado_medio_pp")}))
display(pd.Series(v["erro_delta"]))
display(pd.Series({k: x for k, x in v["metas_uf_2025"].items() if k != "referencias"}))
display(pd.DataFrame(v["metas_uf_2025"]["referencias"]).T.rename_axis("referência"))
display(pd.Series(v["ordenacao_nivel_uf"]))
display(Image(IMG / "radar_2025_validacao_uf.png"))
cols = ["sigla_uf", "taxa_2024_agregada", "oficial_municipal_2024", "taxa_2025_prevista", "oficial_publica_2025",
        "delta_previsto_pp", "delta_observado_pp", "erro_delta_pp", "meta_2025", "status_oficial_2025"]
pd.read_csv(REP / "validacao_radar_2025_uf.csv")[cols].sort_values("erro_delta_pp").round(1)"""),
        md("""### Sensibilidade: radar atualizado pelo erro de cada UF
Desloca a previsão de cada município pelo erro da sua UF e recalcula P(não atingir) com a mesma regra do radar.
Não é métrica do modelo: mostra quanto a leitura do radar muda com a informação de 2025."""),
        code("""sa = v["sensibilidade_ajuste_uf"]
display(pd.DataFrame({"publicado": sa["faixas_publicadas"], "ajustado": sa["faixas_ajustadas"]}))
print("municípios que mudam de faixa:", sa["municipios_que_mudam_de_faixa"])
pd.DataFrame(sa["transicao"]).T.rename_axis("publicado (linhas) × ajustado (colunas)")"""),
    ])


def nb05():
    salvar("05_perfis_territoriais.ipynb", [
        md("""
# 05 · Quais regiões têm padrões semelhantes?

Perfis de municípios por desempenho, vulnerabilidade, território e rede escolar:
QuantileTransformer → PCA (90%) → KMeans, com k escolhido por silhueta **e estabilidade bootstrap**.
Gerado por `python -m src clusters`."""),
        code(SETUP),
        code("""c = j("clusters.json")
print("k escolhido:", c["k_escolhido"], "| variância PCA:", round(c["variancia_pca"], 3))
display(pd.DataFrame(c["selecao"]))
display(Image(IMG / "clusters_selecao_k.png"))"""),
        code("""display(pd.read_csv(REP / "clusters_perfis.csv"))
display(pd.read_csv(REP / "clusters_x_regiao.csv", index_col=0))"""),
        code("""display(Image(IMG / "clusters_mapa.png")); display(Image(IMG / "clusters_taxa.png"))"""),
        md("""## Como usar
Perfis orientam **o tipo** de política (ex.: transporte e material em redes rurais vulneráveis; formação docente
em redes urbanas de desempenho médio), enquanto o radar de risco orienta **onde** e **quando**."""),
    ])


if __name__ == "__main__":
    NB.mkdir(exist_ok=True)
    for f in (nb01, nb02, nb03, nb04, nb05):
        f()
    print("notebooks gerados em", NB)
