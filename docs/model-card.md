# Model card: risco de não alfabetização (aluno) e risco de não atingir a meta (município)

Formato inspirado em *Model Cards for Model Reporting* (Mitchell et al., 2019). Os números vêm de
`reports/metricas_aluno.json`, `reports/metricas_municipio.json` e `reports/interpretabilidade.json`.

## 1. Modelo A: probabilidade de um aluno não estar alfabetizado

| Item | Descrição |
|---|---|
| Tarefa | Classificação binária. Classe positiva: `nao_alfabetizado` (proficiência Saeb < 743 no 2º ano EF) |
| Algoritmo | `Pipeline` sklearn: engenharia de atributos → imputação (mediana + indicador) / one‑hot → LightGBM (`CalibratedPipeline`, calibrador isotônico ativado automaticamente se ECE OOF > 1,5 p.p.) |
| Hiperparâmetros | Optuna TPE, 40 trials, CV agrupada de 3 dobras em 60% dos municípios do treino, log loss ponderada. Melhor: 900 árvores, lr 0,020, 16 folhas, `min_child_weight` 6,7, subsample 0,74, colsample 0,61, λ 16,4 |
| Dados | Indicador Criança Alfabetizada 2024 (Gold Fase 2), redes municipal e estadual; 1,85 milhão de alunos avaliados, comprimidos sem perda em 83 mil linhas (ADR‑006) |
| Features | 54 de contexto (51 numéricas, 3 categóricas): território, perfil da rede (Censo Escolar), indicadores INEP t‑1, FUNDEB, IBGE/Atlas, porte da escola e histórico do município t‑1. Nenhum atributo individual do aluno existe na base |
| Versão | `models/aluno/<run_id>` com o hash do commit e os hashes dos dados de entrada (`metadata.json`) |

### Desempenho (teste: 20% dos municípios, 302.601 alunos, nunca vistos)

| Métrica | Baseline (prevalência) | Logística | **LightGBM** |
|---|---|---|---|
| ROC‑AUC | 0,500 | 0,661 | **0,661** (IC 95%: 0,643–0,678) |
| PR‑AUC | 0,407 | 0,550 | 0,552 |
| Log loss | 0,691 | 0,634 | 0,633 |
| Brier | 0,249 | 0,223 | 0,222 |
| ECE | – | 0,019 | 0,017 |
| Precisão / recall / lift no limiar de capacidade (30%) | – | 0,567 / 0,392 / 1,39 | 0,571 / 0,367 / 1,40 |
| Especificidade / acurácia / acurácia balanceada (30%) | – | 0,794 / 0,631 / 0,593 | 0,810 / 0,630 / 0,589 |
| Matriz de confusão (mil alunos: VP / FP / FN / VN) | – | 54,8 / 41,9 / 85,0 / 161,7 | 51,3 / 38,6 / 88,5 / 165,0 |

O limiar de 30% vem do treino (OOF) e sinaliza 26% dos alunos do teste. A tabela por capacidade (10% a 50%)
está em `reports/aluno_limiares.csv` e é regenerada sem retreino por `python -m src avaliar-aluno`.

- **Teto:** o AUC‑oráculo municipal (taxa real do próprio município como escore) é 0,675 e o da escola 0,736.
  O modelo captura cerca de 92% do ganho sobre o acaso alcançável com informação municipal.
- **Overfitting:** AUC na CV de 0,677 no treino contra 0,657 na validação (gap de 0,020, desvio-padrão de 0,013 entre dobras).
- **Ablação:** sem o histórico do município, a AUC cai 0,017 (IC 95% de −0,023 a −0,010).
- **Tempo:** treinado em 2023 e aplicado a 2024 (só features estruturais), AUC de 0,628 e ECE de 0,012. Em **SP**,
  ausente em 2023, a AUC é de 0,55 e a prevalência fica subestimada em 4,7 p.p.

### Equidade (teste)

| Subgrupo | AUC | Viés de calibração (p.p.) | Observação |
|---|---|---|---|
| Nordeste | 0,717 | −0,2 | melhor desempenho |
| Sudeste / Sul | 0,641 / 0,633 | +0,5 / −1,5 | |
| Centro‑Oeste | 0,621 | −0,8 | só 7% sinalizados no limiar nacional |
| Norte / Amazônia Legal | 0,574 / 0,583 | −0,6 / −1,6 | menor discriminação |
| Capitais (4 no teste) | 0,576 | **−6,5** | risco subestimado: a capital é heterogênea e o modelo só vê a média municipal |
| Rede estadual | 0,634 | +2,1 | |

### Fatores (SHAP, 20 mil alunos do teste)
Participação no |SHAP|: histórico municipal 38%, território (UF/região) 23%, perfil da rede 17%,
indicadores educacionais 14%, socioeconômico 7% e porte da escola 2%. Aumentam o risco: menor média de
português e menor taxa do município em t‑1, abandono e distorção idade‑série, rede rural, maior população
indígena. Reduzem: esgoto da rede pública, tempo integral, aprovação no 1º ano, frequência escolar aos 4‑5 anos.

### Uso pretendido
Priorizar **escolas e municípios** para apoio pedagógico (formação, material, tutoria), em listas do
tamanho da capacidade de atendimento. A probabilidade é calibrada: a soma das probabilidades de uma escola
estima quantos alunos dela precisam de apoio.

### Usos fora do escopo
- **Decisão sobre um aluno individual** (retenção, encaminhamento, rótulo). O modelo não tem nenhum atributo
  do aluno: todos os alunos de uma mesma escola recebem a mesma probabilidade.
- Ranking punitivo de escolas ou de profissionais, ou alocação de recursos que reduza o apoio a quem tem
  risco alto.
- Inferência causal: os SHAP são associações. "Distorção idade‑série alta aumenta o risco" não quer dizer que
  reduzi‑la, sozinha, alfabetize.

## 2. Modelo B: probabilidade de o município não atingir a meta de 2025

| Item | Descrição |
|---|---|
| Tarefa | Regressão da taxa de alfabetização da rede municipal em t+1; a meta é usada só como limiar (ADR‑004) |
| Algoritmo | LightGBM (campeão entre persistência, ridge e LightGBM), variância heterocedástica σ² = a + b/n (a 74,0, b 4.729) e quantis conformais dos resíduos normalizados fora‑da‑dobra |
| Validação | Dobras espaciais por região imediata, 5×5. MAE: persistência 12,5 p.p., ridge 9,0, **LightGBM 8,8** (29% de ganho) |
| Backtest | Dados de 2023 → status real da meta de 2024 (5.232 municípios): AUC 0,791, Brier 0,185 (regra ingênua: 0,515), acurácia 0,712 (regra ingênua: 0,485), cobertura do IC 80% de 0,800 |
| Validação 2025 | Contra o resultado oficial de 2025 por UF (ADR‑011): variação média prevista +2,2 p.p. × observada +9,3 p.p.; 21 de 25 UFs subestimadas. Das 16 UFs previstas abaixo da meta, 6 não atingiram; nenhuma prevista acima falhou |
| Saída | `reports/risco_municipios_2025.csv`: taxa prevista, IC 80%, P(não atingir), faixa (baixo < 25% ≤ moderado < 50% ≤ alto < 75% ≤ crítico) e desvio positivo encolhido (ADR‑009) |

**Limitação crítica (RS):** a taxa média dos municípios gaúchos caiu de 72,7% (2023) para 52,5% (2024), ano das
enchentes. O modelo, treinado com uma única transição anual, projeta persistência, e por isso 50% dos municípios do Sul
estão na faixa crítica. Em 2025 a rede pública do RS recuperou 7 p.p., mais do que o previsto, e ainda ficou
17 p.p. abaixo da meta. Recomenda-se ler o RS à parte.

**Limitação confirmada em 2025:** o modelo previu quase persistência e o país teve a maior melhora da série. O
radar ordena bem o risco, mas superestima seu nível. Ajustado pelo erro de cada UF, a faixa crítica cai de 1.481
para 760 municípios (`reports/radar_2025_ajustado_uf.csv`). Re‑treinar com o resultado municipal de 2025 assim
que estiver na Gold.

## 3. Dados, privacidade e ética
- Microdado de aluno pseudonimizado; o `id_escola` é re‑sorteado a cada edição (ADR‑005), e nenhuma tentativa de
  reidentificação foi feita. A proficiência nunca é extraída do BigQuery (só o desfecho binário).
- Saídas publicadas são agregadas (município/escola anônima). Nenhuma saída identifica aluno.
- Variáveis de raça/cor entram só **agregadas por rede** (proporção de matrículas). Elas melhoram a
  calibração territorial e ajudam a medir desigualdade, mas não devem ser usadas para tratar redes de forma diferente.

## 4. Manutenção
Re‑treinar a cada nova edição do indicador (`make all`). Monitorar: AUC e ECE por região, drift das features
(o portão de plausibilidade do INEP já pegou um desalinhamento na fonte; ADR‑008), cobertura do IC 80% do
modelo municipal. O contrato de dados (`src/data/contracts.py`) bloqueia o treino se o vazamento voltar
(proficiência ou histórico de escola).
