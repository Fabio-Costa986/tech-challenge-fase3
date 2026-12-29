# Hipóteses da EDA → testes na modelagem

Os números da evidência vêm de `reports/eda/eda_resumo.json` (gerado por `python -m src eda`), calculados **só nos
municípios de treino**: os 989 municípios do teste final ficam de fora. Cada hipótese tem um teste definido **antes**
do treino, para que a modelagem confirme ou refute, e não só descreva. Os resultados vêm de `metricas_aluno.json`,
`interpretabilidade.json` e `risco_municipios_2025.csv` (teste: 302.601 alunos, SHAP ponderado pelo peso amostral).

| # | Hipótese | Evidência na EDA | Teste na modelagem | Resultado |
|---|---|---|---|---|
| H1 | O desempenho passado do município (t‑1) é o preditor isolado mais forte | amplitude de 41,1 p.p. entre decis de `hist_mun_taxa_t1`; correlação municipal 2023→2024 de 0,76 (≥100 avaliados) | SHAP por grupo; ablação estrutural × completo (diferença pareada de AUC) | **Confirmada.** A média de português t‑1 é o 1º fator do SHAP e a taxa t‑1 o 3º; o grupo histórico soma 33%. Sem ele, a AUC cai 0,016 (IC 95% de −0,024 a −0,007) |
| H2 | Fatores de fluxo e de formação docente pesam mais do que renda | distorção idade‑série 24,3 p.p.; docentes com superior 16,0 p.p.; pobreza 6,7 p.p. | ranking de grupos no SHAP; direção valor × SHAP | **Confirmada para o fluxo; fraca para a formação docente.** Indicadores educacionais 14% contra socioeconômico 9%; abandono (4º fator) e distorção (5º) aumentam o risco. Docentes com superior: 14º fator, direção fraca (−0,30) |
| H3 | Paradoxo de Simpson na renda: o efeito nacional da pobreza some dentro da UF | correlação pobreza × desfecho de +0,03 no país, −0,001 dentro da UF e +0,33 entre as UFs; o CE, com 46% de pobreza infantil (Brasil: 22%), tem a melhor taxa | SHAP de `sigla_uf` e da pobreza; desvio positivo municipal | **Confirmada.** A UF é o 2º fator (território: 22% do SHAP); a pobreza infantil é só o 27º de 53 |
| H4 | O contexto explica uma parte limitada do desfecho individual | ICC escola 0,144, município 0,091; AUC‑oráculo 0,735 (escola) e 0,674 (município), 0,708 e 0,666 sem o próprio aluno na taxa | AUC do modelo comparada aos oráculos **no mesmo teste** | **Confirmada.** AUC 0,660 contra o teto municipal de 0,674–0,682 (88% a 92% do ganho alcançável); com a taxa da escola, o teto seria 0,711–0,738 |
| H5 | O modelo generaliza para municípios não vistos e para o ano seguinte | 49,0 p.p. de amplitude entre UFs | holdout de 20% dos municípios; treino 2023 → teste 2024 (inclui SP) | **Confirmada, com ressalva.** Holdout: AUC 0,660 (CV 0,658). Treino 2023 → 2024: AUC 0,631, mas 0,55 em SP, ausente em 2023 |
| H6 | Há municípios que superam o que o contexto prevê | dispersão grande da taxa dentro de cada decil socioeconômico | resíduo do modelo municipal estrutural (desvio positivo) | **Confirmada.** Desvio positivo de até 38 p.p. (Alagoa Nova/PB, Brasil Novo/PA, União dos Palmares/AL), em `risco_municipios_2025.csv` |

## Armadilhas encontradas e tratadas

1. **`id_escola` re‑sorteado a cada edição**: dos 24.266 IDs presentes em 2023 e 2024 nos municípios de treino, só
   3,0% caem no mesmo município (2,4% na base inteira, ADR‑005). O histórico de escola seria ruído com aparência de
   sinal. Removido e proibido pelo contrato.
2. **INEP 2023/2024 desalinhado na Base dos Dados**: valores fora de faixa plausível. Portão de plausibilidade e uso
   do último ano válido ≤ t‑1 (ADR‑008).
3. **Ausência informativa**: 1,9% dos alunos de 2024 estão em municípios sem resultado em 2023. Imputação com
   indicador, dentro do pipeline.
4. **Caderno de prova**: amplitude de 1,86 p.p. entre cadernos, sem sinal. Excluído das features, o que permite a
   compressão sem perda (ADR‑006).
5. **Exploração olhando o teste**: a EDA passou a usar só os municípios de treino, com o teste definido pela mesma
   função do treino (`splits.recorte_aluno`). Única exceção: o histograma nacional da proficiência, sem município.
