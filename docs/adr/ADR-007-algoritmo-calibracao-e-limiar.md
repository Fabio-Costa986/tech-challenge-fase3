# ADR-007: Algoritmo, calibração e limiar operacional

**Status:** aceito · **Data:** 2026-12-19

## Contexto
A EDA mostrou relações não lineares e com limiares (ex.: distorção idade-série, taxa municipal t-1),
interações território × rede, 18 a 20 pares de features com |ρ| > 0,8 e ausências informativas. O uso é
priorização: o gestor precisa de **probabilidades confiáveis** e de uma lista do tamanho da sua
capacidade de atendimento, não de um corte em 0,5.

## Decisão
- **Três candidatos no mesmo protocolo:** baseline de prevalência (piso), regressão logística
  regularizada (referência interpretável e linear) e **LightGBM** (campeão esperado: não linearidade,
  interações, robustez a escala e colinearidade, rápido no grão comprimido).
- **Seleção** por AUC na CV agrupada e confirmação no teste com diferença pareada de AUC e IC 95%.
- **Calibração isotônica ajustada em predições OOF** se o ECE OOF passar de 1,5 p.p.; o calibrador
  nunca vê o teste.
- **Limiar por capacidade:** o limiar sinaliza os 30% de alunos de maior risco (parâmetro
  `capacidade_intervencao`), calculado nas predições OOF do treino. Reportamos precisão, recall e
  lift nesse ponto; a curva precisão × recall permite outro ponto de operação.

## Consequências
- O artefato publicado é `CalibratedPipeline` (pré-processamento + LightGBM + calibrador).
- A logística continua registrada (`models/aluno_logreg`) como modelo de referência para auditoria.

## Resultado (execução de 2026-12-29, revisão da avaliação) e decisão final
| Teste (989 municípios nunca vistos) | Logística | LightGBM |
|---|---|---|
| ROC-AUC (IC 95% por cluster) | 0,661 (0,644–0,678) | 0,660 (0,643–0,677) |
| Log loss / Brier | 0,6340 / 0,2226 | 0,6336 / 0,2225 |
| ECE | 0,019 | 0,014 |
| Precisão / recall / lift no limiar de capacidade | 0,567 / 0,392 / 1,39 | 0,576 / 0,361 / 1,42 |
| Fração sinalizada no teste | 28,2% | 25,5% |

A diferença pareada de AUC (LightGBM − logística) é −0,0005, IC 95% [−0,005; +0,003]: **empate estatístico**
(nas execuções de 2026-12-19 e 2026-12-21, com outros hiperparâmetros do Optuna, foi −0,001 [−0,006; +0,002] e
−0,0002 [−0,004; +0,003]). O "campeão esperado" não venceu. Isso é informação: o sinal disponível é de nível
municipal e quase aditivo em log-odds; não há interação forte a capturar com as variáveis atuais.

**Decisão:** o LightGBM segue como artefato publicado, porque tem calibração melhor, trata ausências nativamente
e dá SHAP exato (TreeExplainer). No ponto de operação os dois se equivalem: o LightGBM sinaliza menos alunos,
com precisão maior e recall menor. A logística fica registrada como **modelo equivalente** para auditoria e
como alternativa se a explicabilidade por coeficientes for exigida. O ECE OOF bruto foi 0,009, abaixo de
1,5 p.p., então o calibrador isotônico não foi ativado (o pipeline o ativa sozinho se um re-treino mudar isso).

**Revisitar quando:** entrarem variáveis de escola/turma ou de trajetória do aluno, que é onde interações
não lineares devem aparecer.
