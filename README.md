# Inteligência analítica para a alfabetização · Tech Challenge Fase 3

Modelos de *machine learning* sobre a camada Gold da Fase 2 (Indicador Criança Alfabetizada) para apoiar
políticas públicas: **quem tem maior risco de não se alfabetizar, onde, por quê e quais municípios
podem não atingir a meta**.

> **Resumo executivo**
> - Prevemos a probabilidade de um aluno do 2º ano **não** estar alfabetizado com AUC de **0,66** em municípios
>   nunca vistos, perto do teto de **0,675** que qualquer modelo com informação só do município alcançaria.
>   As probabilidades são calibradas (erro médio de 1,6 p.p.).
> - O que mais pesa: **desempenho passado do município (38%)**, **UF/região (23%)**, perfil da rede escolar
>   (17%) e fluxo escolar (abandono e distorção idade‑série, 14%). Renda e pobreza pesam só 8%: o Ceará, com
>   46% de crianças pobres, tem a melhor taxa do país. **Gestão pesa mais que renda.**
> - Radar 2025: dos 5.448 municípios, **1.481 têm risco crítico** (≥ 75%) de não atingir a meta. O modelo
>   acertou 71% dos status de 2024 no backtest (regra ingênua: 49%). **Validado com o resultado oficial de 2025
>   por UF**, o radar acerta a direção, mas subestimou a melhora (+2 p.p. previstos contra +9 observados).
>   Atualizado com esse dado, a faixa crítica cai para cerca de 760 municípios (§7.2).
> - 4 perfis territoriais e uma lista de **desvios positivos** (municípios que superam o próprio contexto em
>   até 38 p.p.) para orientar a troca de boas práticas.

| | |
|---|---|
| Painel | `make app` (Streamlit: visão geral, radar 2025, fatores, perfis, modelos) |
| Notebooks | [notebooks/](notebooks/) 01 EDA → 05 perfis, executados e com saídas |
| Arquitetura | [docs/arquitetura.md](docs/arquitetura.md) (C4 nos níveis 1 a 4) · [docs/design-system.md](docs/design-system.md) |
| Decisões | [docs/adr/](docs/adr/) ADR‑001 a ADR‑011 |
| Operação | [docs/operacao.md](docs/operacao.md) (aviso de mudança na origem, atualização dos dados, credenciais) |
| Modelo | [docs/model-card.md](docs/model-card.md) · dados: [docs/dados.md](docs/dados.md) |
| Vídeo | roteiro em [docs/roteiro_video.md](docs/roteiro_video.md) |

---

## 1. Contexto
A Fase 2 construiu um lakehouse no BigQuery com os microdados do **Indicador Criança Alfabetizada**
(INEP/Saeb, 2º ano do ensino fundamental, 2023‑2024) e as metas do Compromisso Nacional Criança
Alfabetizada. Em 2024, 41% dos alunos avaliados das redes públicas **não** atingiram o padrão de alfabetização
(743 pontos), com 49 p.p. de distância entre a melhor e a pior UF. Saber *onde* e *por quê* isso ocorre é
o primeiro passo para direcionar formação docente, material e acompanhamento.

## 2. Objetivo
1. Classificar a probabilidade de um aluno **não** estar alfabetizado a partir de variáveis educacionais,
   territoriais e socioeconômicas (requisito central).
2. Responder às perguntas de negócio:

| Pergunta | Onde está a resposta |
|---|---|
| Quais fatores têm maior impacto? | §7, SHAP por grupo e por fator, [03_interpretabilidade](notebooks/03_interpretabilidade.ipynb) |
| Quais municípios apresentam maior risco? | radar 2025, `reports/risco_municipios_2025.csv`, painel |
| Quais regiões têm padrões semelhantes? | perfis territoriais (§7.3 e §9), [05_perfis_territoriais](notebooks/05_perfis_territoriais.ipynb) |
| Quais municípios podem não atingir metas futuras? | modelo municipal com backtest (§6.3), [04_risco_municipal_metas](notebooks/04_risco_municipal_metas.ipynb) |
| Quais variáveis mais influenciam o modelo? | ganho, permutação e SHAP (§8) |

## 3. Base de dados
| Fonte | Conteúdo | Uso |
|---|---|---|
| Fase 2 Silver/Gold (BigQuery) | 3,35 milhões de alunos avaliados (2023‑24), desfecho, peso amostral, rede, escola e município; taxas e metas municipais | alvo, histórico t‑1, metas |
| Censo Escolar 2022‑2024 | infraestrutura, tempo integral, zona rural, transporte, cor/raça, educação especial, docentes | perfil da rede (agregado por município × rede) |
| Indicadores INEP | distorção idade‑série, abandono, aprovação, formação e regularidade docente | educacional municipal t‑1 |
| IBGE (Censo 2022, PIB), Atlas/PNUD, FUNDEB | densidade, população indígena, IDHM, Gini, pobreza infantil, investimento por aluno | socioeconômico |

Detalhes, filtros e qualidade em [docs/dados.md](docs/dados.md). A extração é por SQL versionado
([src/data/sql/](src/data/sql/)), com *dry‑run* de custo, limite de bytes e manifesto com SHA‑256.

**Duas armadilhas encontradas e tratadas:**
- O `id_escola` dos microdados é **re‑sorteado a cada edição**: só 2,4% dos IDs repetidos caem no mesmo
  município. Um "histórico da escola" seria ruído com cara de sinal. Ele foi removido, e o contrato de dados
  passou a proibi‑lo (ADR‑005).
- Os indicadores INEP 2023/2024 na Base dos Dados têm **colunas desalinhadas** (valores fora de faixa
  plausível). Criamos um portão de plausibilidade que usa o último ano válido ≤ t‑1 (ADR‑008).

## 4. Análise exploratória
[01_eda](notebooks/01_eda.ipynb) e [hipóteses](reports/eda/hipoteses.md). Cada achado vira uma decisão:

| Achado | Decisão |
|---|---|
| 50,5% dos alunos estão a ±30 pontos do corte | o alvo é ruidoso perto do corte; avaliamos probabilidades (log loss, Brier, ECE), não só acerto |
| ICC escola 0,145, município 0,093; AUC‑oráculo escola 0,736, município 0,675 | **o teto de um modelo contextual é baixo**; comparamos o modelo com o oráculo, não com "AUC 0,9" |
| Histórico municipal t‑1 separa 42 p.p. entre decis; correlação 2023→2024 de 0,77 | histórico municipal **t‑1** como feature, com teste de ablação |
| Pobreza: +0,036 nacional, −0,002 dentro da UF (paradoxo de Simpson) | UF como feature; leitura de fatores por grupo |
| 18 pares com \|ρ\| > 0,8 | regularização e importâncias por grupo |
| Ausência informativa (1,9% sem histórico) | imputação com indicador, dentro do pipeline |
| Caderno sem efeito (1,75 p.p.) | excluído, o que permite compressão sem perda: 3,35 milhões → 154 mil linhas (ADR‑006) |

## 5. Arquitetura e engenharia
```
data/raw ──build──► data/processed ──train──► models/<run_id> ──► reports/ · images/ · app/
   ▲  SQL versionado        contratos de dados        registry (commit + hash dos dados)
BigQuery (Fase 2 + Base dos Dados)
```
- **C4** do contexto ao código em [docs/arquitetura.md](docs/arquitetura.md); **design system** "Alfab"
  (tokens de cor validados para daltonismo, tipografia, regras de gráficos) em
  [docs/design-system.md](docs/design-system.md) e [src/visualization/theme.py](src/visualization/theme.py).
- **Configuração** em YAML ([config/](config/)): semente, anos, capacidade de intervenção e **catálogo de
  features com disponibilidade temporal** (`t-estrutural`, `t-pre`, `t-1`) e lista de proibidas.
- **Pipeline orquestrado** (`python -m src pipeline`) com ingestão incremental, contratos, cache e linhagem
  (§5.1 a §5.3); **80 testes**, `ruff` e CI no GitHub Actions (§5.5).

```bash
python -m venv .venv && .venv\Scripts\activate      # Linux/macOS: source .venv/bin/activate
make setup                                          # dependências + kernel "alfab-ml"
cp .env.example .env                                # ALFAB_GCP_PROJECT=<seu projeto GCP>
make extract-dry                                    # estima o custo das consultas (não baixa nada)
make pipeline                                       # BigQuery -> validação -> bases -> treino/teste -> relatórios
make test && make app
```

### 5.1 Pipeline de ingestão e treino
Um comando, `python -m src pipeline`, leva a origem no BigQuery até os modelos testados, registrados e
documentados ([ADR‑010](docs/adr/ADR-010-pipeline-de-ingestao-e-treino.md)). É um DAG em Python puro: cada etapa
declara dependências, arquivos de entrada, código e seções da configuração, e só roda de novo quando algo disso muda.

```mermaid
flowchart LR
  BQ[("BigQuery<br/>gold · silver · Base dos Dados")] --> I["ingestao"]
  I --> V["validar"] --> B["build"]
  B --> E["eda"]
  B --> TA["treino_aluno"] --> X["interpretabilidade"]
  B --> TM["treino_municipio"] --> VR["validacao_radar"]
  B --> C["clusters"]
  V --> VR
  E & X & TM & C & VR --> N["notebooks"]
```

| Etapa | O que faz | Roda de novo quando |
|---|---|---|
| `ingestao` | lê gold, silver e fontes públicas do BigQuery para `data/raw`, gravando em lotes | uma tabela de origem mudou (metadados gratuitos) ou o SQL mudou; regravação da Fase 2 com a mesma linhagem é pulada |
| `validar` | contratos da camada raw (esquema, chave, domínios, faixas, colunas proibidas) | um arquivo raw mudou de conteúdo |
| `build` | bases analíticas com regras temporais (lê 8 tabelas raw, declaradas explicitamente) | uma dessas tabelas, o código ou a configuração mudaram |
| `eda` | análise exploratória, hipóteses e figuras | base, código ou configuração mudaram |
| `treino_aluno` → `interpretabilidade` | tuning, CV agrupada, teste, ablação, equidade, matriz de confusão, registro; SHAP | base, features ou hiperparâmetros mudaram |
| `treino_municipio`, `clusters` | modelo de metas com backtest e radar 2025; perfis territoriais | base, código ou configuração mudaram |
| `validacao_radar` | radar 2025 contra o resultado oficial de 2025 por UF (ADR‑011) | radar ou resultado oficial mudaram |
| `notebooks` | gera e executa os 5 notebooks com as saídas atuais | qualquer relatório ou figura mudou |

**Garantias de execução**
- **Cache por assinatura:** SHA‑256 de entradas, código, configuração e parâmetros. Sem mudanças, uma nova
  execução termina em segundos. A mudança se propaga só para as etapas dependentes.
- **Isolamento:** cada etapa roda num processo próprio, para devolver a memória ao sistema entre etapas.
  Uma etapa que falha bloqueia só as que dependem dela.
- **Execução única:** uma segunda execução simultânea falha com mensagem clara. A trava fica em
  `reports/pipeline/.trava` e é descartada sozinha se o processo dono morreu.
- **Registro:** cada execução grava `reports/pipeline/ultima_execucao.json`, com o status de cada tabela, os
  tempos, os modelos produzidos e a linhagem até o `_run_id` da Fase 2.

Opções: `--plano` (mostra o que rodaria), `--ate ETAPA`, `--desde ETAPA`, `--forcar ETAPA`, `--sem-ingestao`
(sem GCP), `--forcar-ingestao`, `--trials N` e `--skip-tuning`.

### 5.2 Ingestão em detalhe
A ingestão ([src/data/extract.py](src/data/extract.py)) executa 10 extrações, cada uma um SQL versionado em
[src/data/sql/](src/data/sql/):

| Extração | Origem | Uso |
|---|---|---|
| `alunos` | silver da Fase 2 (3,35 milhões de alunos, sem a proficiência) | alvo e peso amostral |
| `historico_municipio`, `metas_municipio` | gold da Fase 2 | histórico t‑1, metas (só como limiar) |
| `resultado_uf` | gold da Fase 2 (resultado e meta por UF) | só validação do radar 2025 |
| `porte_escola`, `censo_escola`, `municipio_inep` | INEP e Censo Escolar (Base dos Dados) | perfil da rede, indicadores t‑1 |
| `municipio_socioeconomico`, `municipio_economia` | IBGE, Atlas/PNUD, PIB, FUNDEB (Base dos Dados) | contexto socioeconômico |
| `eda_proficiencia` | silver da Fase 2, agregada | só EDA |

**Passos para cada tabela**
1. **Monta o SQL** com os parâmetros da configuração e calcula o hash dele.
2. **Impressão digital da origem:** data de modificação, número de linhas e, para views, o hash da definição.
   Vem da API de metadados do BigQuery, que **não fatura bytes**.
3. **Decide sem custo:** se o SQL, a impressão digital e o arquivo local (SHA‑256) batem com o manifesto, a
   extração é pulada.
4. **Regravação sem mudança:** se a impressão digital mudou, mas todas as tabelas alteradas são da Fase 2 e
   a linhagem (`_run_id`, `_processed_at`) é a mesma, a extração também é pulada. Essa consulta lê só as
   duas colunas, alguns MB.
5. **Consulta e grava em lotes:** o resultado vai lote a lote para um arquivo temporário, com os mesmos tipos
   do `to_dataframe()`. O pico de memória da `alunos` caiu de 1.078 MB para cerca de 530 MB.
6. **Compara o conteúdo, não os bytes:** um hash independente da ordem das linhas decide se o arquivo muda.
   Dado igual não reescreve o arquivo e não dispara retreino.
7. **Manifesto** (`data/raw/_manifest.json`, versionado): hash do SQL, impressões digitais, linhas, colunas,
   hashes, bytes faturados e a linhagem até a Fase 2. O projeto GCP aparece sempre como `{project}`.

| Status | Quando | Custo |
|---|---|---|
| `inalterada` | SQL, origem e arquivo iguais ao manifesto | zero |
| `linhagem_igual` | origem regravada pela Fase 2 com o mesmo dado | poucos MB |
| `conteudo_igual` | consultou, mas o conteúdo é o mesmo; arquivo intacto | consulta completa |
| `atualizada` | o conteúdo mudou; arquivo substituído, etapas dependentes rodam | consulta completa |

Todas as consultas rodam com teto de bytes (`maximum_bytes_billed`) e rótulos de custo por etapa. `--dry-run`
estima o custo sem baixar nada; `--force` ignora os atalhos dos passos 3 e 4.

Depois da ingestão, a etapa `validar` aplica os **contratos da camada raw**, lendo em lotes: esquema, chave
única, ID IBGE, domínios, faixas e colunas proibidas (por exemplo, `proficiencia`). Um contrato violado para o
pipeline antes do build.

### 5.3 Aviso de mudança na origem
- **Sob demanda:** `python -m src extract --verificar` compara a origem com o manifesto usando só metadados
  (**custo zero**) e lista o que a próxima ingestão baixaria. `--markdown` gera um resumo, e
  `--falhar-se-mudou` devolve o código 3 quando algo mudou.
- **Diário:** o workflow [verificar-origem](.github/workflows/verificar-origem.yml) roda às 08:00 de Brasília
  e abre uma issue `origem-atualizada` (ou comenta na que está aberta) quando a gold ou a silver mudam.
- **Credencial:** Workload Identity Federation, sem chave JSON, restrita a este repositório e só à leitura
  de metadados. Sem os secrets, o workflow termina verde com um aviso.
- **Retreino manual:** publicar um modelo novo continua sendo uma decisão humana. A rotina e a configuração
  estão em [docs/operacao.md](docs/operacao.md).

### 5.4 Comandos
| Comando | O que faz |
|---|---|
| `python -m src pipeline` | pipeline completo, com cache (atalho: `make pipeline`) |
| `python -m src pipeline --plano` | mostra o que rodaria, sem executar (`make pipeline-plano`) |
| `python -m src all` | pipeline sem ingestão (usa `data/raw`; `make all`) |
| `python -m src extract [--only T ...] [--force] [--dry-run]` | só a ingestão |
| `python -m src extract --verificar [--sem-arquivos] [--markdown F] [--falhar-se-mudou]` | origem × manifesto, sem custo |
| `python -m src build` · `eda` · `train-aluno` · `interpret` · `train-municipio` · `clusters` | etapas avulsas |
| `python -m src avaliar-aluno` | matriz de confusão, limiares e equidade a partir das predições salvas (~10 s, sem retreino) |
| `python -m src validar-radar` | radar 2025 × resultado oficial por UF (~5 s) |
| `make test` · `make lint` · `make notebooks` · `make app` | testes, lint, notebooks, painel |

### 5.5 Qualidade e automação
- **80 testes** ([tests/](tests/)): vazamento, contratos, pipeline sklearn, orquestração e cache, trava,
  ingestão com um BigQuery falso (custo, linhagem, lotes, verificação), métricas, validação do radar e build.
- **CI** ([ci.yml](.github/workflows/ci.yml)): todo PR para a `main` passa por lint (`ruff`), testes e smoke
  test do pipeline, sem credenciais GCP. O smoke test também reprova qualquer arquivo versionado que atribua o projeto GCP (`ALFAB_GCP_PROJECT=...`).
- **Segurança:** o projeto GCP só existe no `.env` (não versionado); manifesto, relatórios e logs usam
  `{project}`.

## 6. Etapas da modelagem

### 6.1 Prevenção de *data leakage*
| Risco | Controle |
|---|---|
| Alvo dentro das features | proficiência nunca extraída; contrato reprova `proficiencia`, `alfabetizado` e `hist_escola*` |
| Informação do futuro | catálogo temporal; indicadores INEP/FUNDEB/PIB só de t‑1; histórico só t‑1 |
| Contexto compartilhado treino/teste | **holdout e CV agrupados por município** (`StratifiedGroupKFold`), com checagem de disjunção |
| Pré‑processamento vendo validação | imputação, escala e one‑hot **dentro do `Pipeline`**, reajustados a cada dobra |
| Limiar e calibração otimistas | decididos só em predições **fora‑da‑dobra** do treino |

### 6.2 Modelo de aluno (requisito central)
- **Universo e alvo:** alunos avaliados de 2024 nas redes municipal e estadual; `nao_alfabetizado = 1` se a
  proficiência < 743 (ADR‑001). Tudo ponderado pelo peso amostral do INEP.
- **Separação:** 80% dos municípios para treino (1,55 milhão de alunos, 4.528 municípios) e 20% para teste
  (302 mil alunos, 989 municípios, nunca vistos). Prevalência de 40,8% em ambos.
- **Pipeline sklearn:** `FeatureEngineer` → `ColumnTransformer` (mediana + indicador de ausência; escala na
  logística; one‑hot com categorias raras agrupadas) → estimador → calibrador condicional.
- **Candidatos:** baseline de prevalência, regressão logística (L2) e LightGBM.
- **Otimização:** Optuna (TPE + poda por mediana), 40 trials, log loss ponderada em CV agrupada.
- **Anti‑overfitting:** validação agrupada, regularização (λ, `min_child_weight`, subamostragem), poda de
  trials e comparação treino × validação por dobra.
- **Limiar operacional por capacidade:** sinaliza os 30% de maior risco (parâmetro de política, não de
  estatística), calculado nas predições OOF.

### 6.3 Modelo municipal (metas futuras)
Regressão da taxa de alfabetização da rede municipal em t+1 (treino 2023→2024), com incerteza que depende
do nº de avaliados (σ² = a + b/n) e quantis conformais. A meta **não é feature**: entra só como limiar de
`P(taxa 2025 < meta 2025)` (ADR‑004). Validação com **dobras espaciais por região imediata**.

## 7. Escolha do algoritmo e métricas
### 7.1 Modelo de aluno · teste em municípios nunca vistos
| Modelo | ROC‑AUC (IC 95%) | PR‑AUC | Log loss | Brier | ECE | Precisão / lift @30% |
|---|---|---|---|---|---|---|
| Baseline | 0,500 | 0,407 | 0,691 | 0,249 | – | – |
| Logística | 0,661 (0,643–0,678) | 0,550 | 0,634 | 0,223 | 0,019 | 0,567 / 1,39 |
| **LightGBM** | **0,661** (0,643–0,678) | 0,552 | 0,633 | 0,222 | **0,017** | **0,571 / 1,40** |
| LightGBM sem histórico | 0,644 | 0,533 | 0,642 | 0,226 | 0,017 | 0,544 / 1,34 |

![Comparação](images/aluno_comparacao_modelos.png)

**No ponto de operação** (sinalizar os 30% de maior risco; limiar definido nas predições OOF do treino e
aplicado uma única vez ao teste). Positivo = não alfabetizado; unidade = alunos estimados pelo peso amostral
(343 mil no teste):

| Modelo | VP | FP | FN | VN | Recall | Especificidade | Precisão | Acurácia | Acurácia balanceada |
|---|---|---|---|---|---|---|---|---|---|
| Logística | 54,8 mil | 41,9 mil | 85,0 mil | 161,7 mil | 0,39 | 0,79 | 0,57 | 0,631 | 0,593 |
| **LightGBM** | 51,3 mil | 38,6 mil | 88,5 mil | 165,0 mil | 0,37 | **0,81** | **0,57** | 0,630 | 0,589 |

![Matriz de confusão](images/aluno_matriz_confusao.png)

A acurácia simples (0,63) aparece só como referência: com 41% de positivos, um modelo que diz "todos
alfabetizados" já acerta 59%. Para decidir, as métricas que importam são recall, precisão e lift no limiar
escolhido pela capacidade de atendimento. A tabela abaixo mostra esse compromisso (LightGBM,
[reports/aluno_limiares.csv](reports/aluno_limiares.csv)):

| Capacidade (treino) | Sinalizados no teste | Precisão | Recall | Especificidade | F1 | Lift |
|---|---|---|---|---|---|---|
| 10% | 7,4% | 0,65 | 0,12 | 0,96 | 0,20 | 1,59 |
| 20% | 18,0% | 0,60 | 0,26 | 0,88 | 0,37 | 1,47 |
| **30%** | **26,2%** | **0,57** | **0,37** | **0,81** | **0,45** | **1,40** |
| 40% | 36,7% | 0,55 | 0,49 | 0,72 | 0,52 | 1,34 |
| 50% | 48,1% | 0,51 | 0,61 | 0,61 | 0,56 | 1,26 |

Mais capacidade compra recall ao custo de precisão. Repare que o limiar de "30%", calculado no treino,
sinaliza 26% dos alunos no teste: os municípios do teste têm, em média, risco previsto um pouco menor.
Na operação, o limiar deve ser recalculado sobre a população que será atendida (por exemplo, a rede do ano
corrente), não reaproveitado do treino.

**Por que LightGBM, se empatou?** A diferença pareada de AUC contra a logística é −0,0002 (IC 95% de −0,004 a
+0,003), um empate. Publicamos o LightGBM por ter calibração e precisão no ponto de operação um pouco melhores,
tratar ausências nativamente e dar SHAP exato. A logística fica registrada como modelo equivalente para
auditoria (ADR‑007). O empate também diz algo: com variáveis de nível municipal, o sinal é quase aditivo.

**Por que AUC 0,66 é um bom resultado aqui:** a base não tem *nenhum* atributo do aluno (nem frequência, nem
idade, nem notas anteriores). O máximo que um modelo pode fazer com informação do município é o AUC‑oráculo
de **0,675**. Chegamos a 0,661, ou seja, **92% do ganho alcançável**. O ganho adicional exige dados de escola e de
turma (§11).

| Validação | Resultado |
|---|---|
| Gap de overfitting (CV) | AUC 0,677 no treino contra 0,657 na validação; desvio-padrão de 0,013 entre dobras |
| Calibração | pontos sobre a diagonal de 13% a 65% ![](images/aluno_calibracao.png) |
| Tempo (treino 2023 → teste 2024) | AUC 0,628, ECE 0,012; **SP (ausente em 2023): AUC 0,55** |
| Equidade | NE 0,72 · SE 0,64 · S 0,63 · CO 0,62 · N 0,57; capitais com risco subestimado em 6,5 p.p. |

### 7.2 Modelo municipal
| | MAE (p.p.) | Ganho vs. persistência |
|---|---|---|
| Persistência (taxa 2024 = 2023) | 12,5 | – |
| Ridge | 9,0 | 28% |
| **LightGBM** | **8,8** | **29%** |

**Backtest honesto** (dados de 2023 → status real da meta de 2024, 5.232 municípios): AUC 0,79; Brier 0,185
contra 0,515 da regra ingênua ("não atinge se hoje está abaixo da meta"); acurácia 71% contra 49%; o
intervalo de 80% cobriu 80,0% dos casos.

**Validação com o resultado oficial de 2025** (ADR‑011). O resultado de 2025 só existe por UF e para a rede
pública. Agregamos as previsões municipais por UF, ponderadas pelos avaliados; a mesma agregação reproduz o
resultado municipal oficial de 2024 com erro médio de 0,3 p.p. Comparamos a variação 2024 → 2025:

| 25 UFs | Resultado |
|---|---|
| Variação média prevista × observada | +2,2 p.p. × **+9,3 p.p.**; 21 UFs subestimadas, erro médio −7,1 p.p. (BA: −18,5) |
| Metas das UFs | das 16 previstas abaixo da meta, 6 não atingiram e 10 atingiram; nenhuma prevista acima falhou |
| Radar ajustado pelo erro da UF (sensibilidade) | crítico 1.481 → 760; baixo 1.621 → 2.456; 2.719 municípios mudam de faixa |

![Validação 2025](images/radar_2025_validacao_uf.png)

Com uma única transição anual para aprender, o modelo previu quase persistência, e 2025 trouxe a maior melhora
da série (Brasil: 59,2% → 66,0%). O radar acerta **onde** está o risco, mas **superestima o quanto**. O
`risco_municipios_2025.csv` fica como foi previsto (é o que se valida); a versão ajustada está em
`reports/radar_2025_ajustado_uf.csv` e usa informação de 2025.

### 7.3 Perfis territoriais (não supervisionado)
| k | Silhueta ↑ | Calinski‑Harabasz ↑ | Davies‑Bouldin ↓ | Estabilidade (ARI) ↑ |
|---|---|---|---|---|
| **4** | **0,252** | **1.610** | **1,41** | **0,89** |
| 5 | 0,269 | 1.517 | 1,41 | 0,96 |
| 6 | 0,273 | 1.406 | 1,51 | 0,87 |
| 7 | 0,280 | 1.327 | 1,37 | 0,87 |
| 8 | 0,225 | 1.242 | 1,44 | 0,68 |

Regra: entre os k estáveis (ARI ≥ 0,80), o menor k com silhueta a até 0,03 da melhor. As métricas internas
variam pouco entre 4 e 7, então menos perfis tornam a política mais acionável. A estrutura é moderada
(silhueta ≈ 0,25): os perfis são faixas de um contínuo, não grupos isolados.

## 8. Interpretação dos resultados
![Grupos de fatores](images/shap_grupos.png)

1. **Trajetória do município é destino, mas não sentença.** A média de português e a taxa de t‑1 são os dois
   fatores mais fortes (o grupo histórico soma 38%): onde já se alfabetizava pouco, o risco segue alto. Mesmo assim, há
   municípios que superam o próprio contexto em até 38 p.p.
2. **UF importa além do contexto socioeconômico.** RS e BA elevam o risco; CE e MG reduzem, com o mesmo perfil
   de renda. Isso é consistente com o regime de colaboração estado‑municípios (ex.: o PAIC no Ceará), uma hipótese que o modelo sugere mas não prova.
3. **Fluxo escolar é alavanca de gestão.** Abandono e distorção idade‑série nos anos iniciais aumentam o risco;
   aprovação no 1º ano, tempo integral e frequência na pré‑escola o reduzem.
4. **Infraestrutura e ruralidade.** Escolas sem esgoto da rede pública e redes mais rurais e dispersas
   (mais escolas pequenas) aumentam o risco.
5. **Renda explica pouco depois do território.** O grupo socioeconômico inteiro (pobreza, IDHM, Gini, PIB) soma 7% da explicação.

![Fatores](images/shap_top_fatores.png)

## 9. Principais insights para gestão
- **Risco 2025:** 1.481 municípios críticos, 990 altos, 1.260 moderados e 1.621 baixos. Norte (44% críticos) e
  Sul (50%) concentram o risco crítico. Atualizado pelo resultado de 2025 das UFs, ficam 760 críticos, com o Sul
  à frente (39%), seguido do Norte (15%); no Nordeste, a forte melhora de 2025 derruba a fração crítica de 35% para 8%.
- **Alerta RS:** os municípios gaúchos caíram de 72,7% (2023) para 52,5% (2024), ano das enchentes. O modelo
  projeta persistência. Em 2025 a rede pública gaúcha recuperou 7 p.p. (44,7% → 52,0%), mais do que o modelo
  previa, mas ainda 17 p.p. abaixo da meta estadual. Recomendamos ler o RS em separado e com apoio de
  recuperação, não com metas punitivas.
- **Perfis territoriais** (k = 4, escolhido por estabilidade e silhueta):

| Perfil | Municípios | Taxa mediana | Política sugerida |
|---|---|---|---|
| P1 · desempenho baixo, vulnerabilidade alta, rede rural, pouca biblioteca (NE) | 884 | 55% | transporte, bibliotecas/salas de leitura, material estruturado, tutoria |
| P2 · desempenho médio, vulnerabilidade alta, rede urbana | 2.063 | 60% | formação docente em alfabetização, avaliação formativa, combate ao abandono |
| P3 · desempenho médio, vulnerabilidade baixa, rede urbana (Sul) | 1.509 | 68% | foco em fluxo e recomposição pós‑crise |
| P4 · desempenho alto, vulnerabilidade baixa, rede urbana (SE) | 992 | 70% | papel de mentoria em arranjos regionais |

- **Desvios positivos** (ex.: Alagoa Nova/PB, União dos Palmares/AL, Brasil Novo/PA): candidatos a estudo de
  boas práticas. O índice é encolhido pelo nº de avaliados para não premiar acaso (ADR‑009).

![Mapa de risco](images/municipio_mapa_risco_2025.png)

## 10. Limitações
- **Sem atributos individuais:** todos os alunos de uma escola recebem a mesma probabilidade. O modelo prioriza
  **territórios e escolas**, não decide sobre crianças.
- **Teto baixo e ruído perto do corte:** 50% dos alunos estão a ±30 pontos de 743.
- **Uma única transição temporal** (2023→2024) para o modelo municipal. Choques como o do RS não são
  separáveis de tendência, e a melhora generalizada de 2025 não foi antecipada: o radar subestimou a variação
  em 7 p.p. por UF, em média (ADR‑011). Use o radar como ordenação de prioridade, não como contagem.
- **Generalização para UFs ausentes no treino** (SP em 2023): AUC 0,55. Capitais com risco subestimado.
- **Fontes externas com defasagem:** Atlas/PNUD de 2010, Censo de 2022, INEP com o desalinhamento tratado.
- **Associação ≠ causalidade:** os SHAP orientam hipóteses de política, não estimam efeitos.

## 11. Aplicação em políticas públicas
1. **Focalização:** uma lista de escolas e municípios do tamanho da capacidade de atendimento (limiar por
   capacidade), com a probabilidade calibrada para estimar quantos alunos precisam de apoio.
2. **Monitoramento de metas:** radar anual com probabilidade e intervalo, priorizando apoio técnico antes do
   resultado.
3. **Desenho por perfil:** o perfil territorial indica *o tipo* de ação; o risco indica *onde* e *quando*.
4. **Aprendizagem entre pares:** desvios positivos como casos para visita técnica e documentação.
5. **Salvaguardas:** sem uso punitivo nem decisão individual; equidade monitorada por região, rede e porte.

## 12. Evoluções futuras
- Re‑treinar com o resultado **municipal** de 2025 assim que estiver na Gold (hoje só há UF): duas transições
  permitem aprender tendência e choques (RS) explicitamente.
- Dados de escola e turma (frequência, rotatividade docente, avaliações formativas) para ultrapassar o teto
  municipal. Chave de escola estável via acordo com o INEP.
- Modelo hierárquico (aluno ⊂ escola ⊂ município) e limiar por UF para equilibrar o recall entre regiões.
- Avaliação causal de programas (diferenças em diferenças nos municípios que aderiram a políticas).
- Orquestração (Airflow/Cloud Composer), registro em MLflow e monitoramento de drift.

## 13. Estrutura do repositório
```
config/            settings.yaml, features.yaml (catálogo temporal + proibidas)
data/raw|processed extrações (não versionadas) e bases de modelagem
docs/              arquitetura C4, design system, dados, model card, ADRs, operação, roteiro do vídeo
.github/workflows  ci.yml (lint, testes, smoke) e verificar-origem.yml (aviso diário de mudança na gold)
notebooks/         01_eda … 05_perfis (gerados por scripts/gerar_notebooks.py e executados)
src/data           SQL, ingestão incremental (verificação, linhagem, lotes), build, contratos
src/pipeline.py    orquestrador (DAG, cache por assinatura, isolamento, trava, registro de execução)
src/preprocessing  catálogo de features, engenharia, ColumnTransformer
src/modeling       splits, tuning, calibração, registry, treino aluno/município, clusters
src/evaluation     métricas (matriz de confusão, ECE, bootstrap, limiares), interpretabilidade, validação do radar
src/visualization  tema (design system), gráficos, EDA
reports/ images/   métricas, tabelas e figuras geradas
app/               painel Streamlit
tests/             80 testes (vazamento, contratos, pipeline sklearn, orquestração, ingestão, métricas, radar, build)
```

## 14. Fluxo de Git
`main` protegida; uma branch por entrega, PR com template (checklist de vazamento, testes e ADR) e CI verde
antes do merge. Commits no padrão *Conventional Commits*. Veja [CONTRIBUTING.md](CONTRIBUTING.md).

| PR | Entrega |
|---|---|
| #1 | Fase 3: modelos de alfabetização, radar de metas, pipeline de ingestão e treino, CI |
| #2 | Pipeline sem falta de memória (etapas isoladas, leitura em lotes), ingestão robusta, métricas de decisão (matriz de confusão, limiares, Davies‑Bouldin) |
| #3 | Validação do radar 2025 com o resultado oficial por UF (ADR‑011) e trava de execução única |
| #4 | Ingestão: aviso diário de mudança na origem, atalho por linhagem da Fase 2 e download em lotes |
