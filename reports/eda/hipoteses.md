# Hipóteses da EDA → testes na modelagem

Os números vêm de `reports/eda/eda_resumo.json` (gerado por `python -m src eda`). Cada hipótese tem um teste
definido **antes** do treino, para que a modelagem confirme ou refute, e não só descreva.

| # | Hipótese | Evidência na EDA | Teste na modelagem | Resultado |
|---|---|---|---|---|
| H1 | O desempenho passado do município (t‑1) é o preditor isolado mais forte | amplitude de 41,8 p.p. entre decis de `hist_mun_taxa_t1`; correlação municipal 2023→2024 de 0,77 (≥100 avaliados) | SHAP por grupo; ablação estrutural × completo (diferença pareada de AUC) | ver `metricas_aluno.json` e `interpretabilidade.json` |
| H2 | Fatores de fluxo e de formação docente pesam mais do que renda | distorção idade‑série 24,7 p.p.; docentes com superior 16,2 p.p.; pobreza 7,4 p.p. | ranking de grupos no SHAP; direção valor × SHAP | idem |
| H3 | Paradoxo de Simpson na renda: o efeito nacional da pobreza some dentro da UF | correlação pobreza × desfecho de +0,036 nacional e −0,002 intra‑UF; no nível UF, 0,32, e o CE, com 46% de pobreza infantil, tem a melhor taxa | SHAP de `sigla_uf` e da pobreza; desvio positivo municipal | idem |
| H4 | O contexto explica uma parte limitada do desfecho individual | ICC escola 0,145, município 0,093; AUC‑oráculo 0,736 (escola) e 0,675 (município) | AUC do modelo comparada aos oráculos | idem |
| H5 | O modelo generaliza para municípios não vistos e para o ano seguinte | 49,4 p.p. de amplitude entre UFs | holdout de 20% dos municípios; treino 2023 → teste 2024 (inclui SP) | idem |
| H6 | Há municípios que superam o que o contexto prevê | dispersão grande da taxa dentro de cada decil socioeconômico | resíduo do modelo municipal estrutural (desvio positivo) | `risco_municipios_2025.csv` |

## Armadilhas encontradas e tratadas

1. **`id_escola` re‑sorteado a cada edição**: só 2,4% dos IDs repetidos caem no mesmo município. O histórico de
   escola seria ruído com aparência de sinal. Removido e proibido pelo contrato (ADR‑005).
2. **INEP 2023/2024 desalinhado na Base dos Dados**: valores fora de faixa plausível. Portão de plausibilidade e uso
   do último ano válido ≤ t‑1 (ADR‑008).
3. **Ausência informativa**: 1,9% dos alunos de 2024 estão em municípios sem resultado em 2023. Imputação com
   indicador, dentro do pipeline.
4. **Caderno de prova**: amplitude de 1,75 p.p. entre cadernos, sem sinal. Excluído das features, o que permite a
   compressão sem perda (ADR‑006).
