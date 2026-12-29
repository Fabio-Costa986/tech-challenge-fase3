# Model card: risco de não alfabetização (aluno) e risco de não atingir a meta (município)

Formato inspirado em *Model Cards for Model Reporting* (Mitchell et al., 2019). Os números vêm de
`reports/metricas_aluno.json`, `reports/metricas_municipio.json` e `reports/interpretabilidade.json`.

## 1. Modelo A: probabilidade de um aluno não estar alfabetizado

| Item | Descrição |
|---|---|
| Tarefa | Classificação binária. Classe positiva: `nao_alfabetizado` (proficiência Saeb < 743 no 2º ano EF) |
| Algoritmo | `Pipeline` sklearn: engenharia de atributos → imputação (mediana + indicador) / one‑hot → LightGBM (`CalibratedPipeline`, calibrador isotônico ativado automaticamente se ECE OOF > 1,5 p.p.) |
| Hiperparâmetros | Optuna TPE, 40 trials, CV agrupada de 3 dobras em 60% dos municípios do treino, log loss ponderada. Melhor: 900 árvores, lr 0,021, 38 folhas, `min_child_weight` 5,2, subsample 0,87, colsample 0,82, λ 29,8, `min_split_gain` 0,36 |
| Dados | Indicador Criança Alfabetizada 2024 (Gold Fase 2), redes municipal e estadual; 1,85 milhão de alunos avaliados, comprimidos sem perda em 83 mil linhas (ADR‑006) |
| Features | 53 de contexto (50 numéricas, 3 categóricas): território, perfil da rede (Censo Escolar), indicadores INEP t‑1, FUNDEB, IBGE/Atlas, porte da escola e histórico do município t‑1. Nenhum atributo individual do aluno existe na base. A razão computadores/aluno saiu: vinha vazia na origem e valia 0 em todas as redes |
| Versão | `models/aluno/<run_id>` com o hash do commit e os hashes dos dados de entrada (`metadata.json`) |

### Desempenho (teste: 20% dos municípios, 302.601 alunos, nunca vistos)

| Métrica | Baseline (prevalência) | Logística | **LightGBM** |
|---|---|---|---|
| ROC‑AUC | 0,500 | 0,661 (IC 95%: 0,644–0,678) | **0,660** (IC 95%: 0,643–0,677) |
| PR‑AUC | 0,407 | 0,550 | 0,549 |
| Log loss | 0,691 | 0,634 | 0,634 |
| Brier | 0,249 | 0,223 | 0,223 |
| ECE | – | 0,019 | 0,014 |
| Precisão / recall / lift no limiar de capacidade (30%) | – | 0,567 / 0,392 / 1,39 | 0,576 / 0,361 / 1,42 |
| Especificidade / acurácia / acurácia balanceada (30%) | – | 0,794 / 0,631 / 0,593 | 0,818 / 0,632 / 0,590 |
| Matriz de confusão (mil alunos: VP / FP / FN / VN) | – | 54,8 / 41,9 / 85,0 / 161,7 | 50,5 / 37,1 / 89,2 / 166,4 |

O limiar de 30% vem do treino (OOF) e sinaliza 25,5% dos alunos do teste. A tabela por capacidade (10% a 50%)
está em `reports/aluno_limiares.csv` e é regenerada sem retreino por `python -m src avaliar-aluno`. O calibrador
isotônico não foi ativado: o ECE fora‑da‑dobra do treino foi de 0,009, abaixo do gatilho de 0,015.

- **Teto, no mesmo teste:** o AUC‑oráculo usa como escore a taxa real do grupo. Para o município, fica entre 0,674
  (sem o próprio aluno na taxa, conservador) e 0,682 (com ele, otimista); o modelo captura de 88% a 92% do ganho
  sobre o acaso alcançável com informação municipal. Para a escola, o teto é 0,711–0,738 (67% a 76% capturados).
- **Overfitting:** AUC na CV de 0,684 no treino contra 0,658 na validação (gap de 0,026, desvio-padrão de 0,013 entre dobras).
- **Ablação:** sem o histórico do município (limiar também tirado das predições OOF do treino), a AUC cai 0,016
  (IC 95% de −0,024 a −0,007).
- **Tempo:** treinado em 2023 e aplicado a 2024 (só features estruturais), AUC de 0,631 e ECE de 0,011. Em **SP**,
  ausente em 2023, a AUC é de 0,55 e a prevalência fica subestimada em 4,6 p.p.

### Equidade (teste)

| Subgrupo | AUC | Viés de calibração (p.p.) | Observação |
|---|---|---|---|
| Nordeste | 0,718 | +0,1 | melhor desempenho |
| Sudeste / Sul | 0,643 / 0,632 | +0,4 / −1,5 | |
| Centro‑Oeste | 0,605 | −1,0 | só 4% sinalizados no limiar nacional |
| Norte / Amazônia Legal | 0,576 / 0,585 | −0,6 / −1,8 | menor discriminação |
| Capitais (4 no teste) | 0,577 | **−6,9** | risco subestimado: a capital é heterogênea e o modelo só vê a média municipal |
| Rede estadual | 0,636 | +2,1 | |

### Fatores (SHAP no teste inteiro: 13.968 linhas, 302.601 alunos, médias ponderadas pelo peso amostral)
Participação no |SHAP|: histórico municipal 33%, território (UF/região) 22%, perfil da rede 18,5%,
indicadores educacionais 14%, socioeconômico 9% e porte da escola 3,5%. Aumentam o risco: menor média de
português e menor taxa do município em t‑1, abandono e distorção idade‑série, rede rural, maior população
indígena; entre as UFs, RS e BA. Reduzem: esgoto da rede pública, tempo integral, aprovação no 1º ano, frequência
escolar aos 4‑5 anos; entre as UFs, MG, GO e CE.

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
| Backtest | Dados de 2023 → status real da meta de 2024 (5.232 municípios): AUC 0,791, Brier 0,185, acurácia 0,712. Referências na mesma amostra: ridge 0,780 / 0,190 / 0,699; persistência 0,509 / 0,261 / 0,480; taxa‑base (Brier) 0,249 e classe mais comum (acurácia) 0,533; regra ingênua 0,515 / 0,485 |
| Cobertura do IC 80% | 0,798 fora da amostra que calibra o intervalo (validação cruzada por região imediata). Por região: Nordeste 0,754, Norte 0,755, Centro‑Oeste 0,799, Sudeste 0,826, Sul 0,844 |
| Validação 2025 | Contra o resultado oficial de 2025 por UF (ADR‑011): variação média prevista +2,2 p.p. × observada +9,3 p.p.; 21 de 25 UFs subestimadas. Das 16 UFs previstas abaixo da meta, 6 não atingiram; nenhuma prevista acima falhou (acurácia 0,60; "todas atingem": 0,76, sem apontar nenhuma). Ordenação dos níveis das UFs: Spearman 0,85, contra 0,86 de repetir 2024 |
| Saída | `reports/risco_municipios_2025.csv`: taxa prevista, IC 80%, P(não atingir), faixa (baixo < 25% ≤ moderado < 50% ≤ alto < 75% ≤ crítico) e desvio positivo encolhido (ADR‑009) |

**Limitação crítica (RS):** a taxa média dos municípios gaúchos caiu de 72,7% (2023) para 52,5% (2024), ano das
enchentes. O modelo, treinado com uma única transição anual, projeta persistência, e por isso 50% dos municípios do Sul
estão na faixa crítica. Em 2025 a rede pública do RS recuperou 7 p.p., mais do que o previsto, e ainda ficou
17 p.p. abaixo da meta. Recomenda-se ler o RS à parte.

**Limitação confirmada em 2025:** o modelo previu quase persistência e o país teve a maior melhora da série. A
ordenação do risco por município é validada pelo backtest de 2024 (AUC 0,79 contra 0,51 da persistência); no grão
UF, em 2025, o radar ordena tanto quanto repetir 2024 e superestima o nível do risco. O intervalo de 80% é estreito
demais no Norte e no Nordeste. Ajustado pelo erro de cada UF, a faixa crítica cai de 1.481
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
