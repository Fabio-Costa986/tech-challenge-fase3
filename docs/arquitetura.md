# Arquitetura da solução (modelo C4)

A solução da Fase 3 consome a camada Gold (e a Silver de alunos) da Fase 2 e entrega três produtos
analíticos: um **modelo de risco por aluno**, um **radar de risco municipal de não atingir a meta** e
**perfis territoriais**. Os diagramas seguem o [modelo C4](https://c4model.com/), do contexto ao código.
Decisões e alternativas descartadas estão nos [ADRs](adr/).

## Nível 1: Contexto

Quem usa a solução e de quais sistemas ela depende.

```mermaid
C4Context
  title Contexto: Inteligência Analítica para Alfabetização
  Person(gestor, "Gestor(a) público(a)", "Secretarias municipais e estaduais de educação; MEC")
  Person(analista, "Analista / cientista de dados", "Mantém, re-treina e audita os modelos")
  System(alfab, "alfab-ml", "Modelos de risco (aluno e município), perfis territoriais, painel e relatórios")
  System_Ext(fase2, "Lakehouse Fase 2 (GCP)", "BigQuery: Silver de alunos e Gold do Indicador Criança Alfabetizada e metas")
  System_Ext(bd, "Base dos Dados (BigQuery público)", "Censo Escolar, indicadores INEP, IBGE, Atlas/PNUD, FUNDEB")
  Rel(gestor, alfab, "Consulta risco e prioriza ações", "Painel / relatório")
  Rel(analista, alfab, "Executa pipeline, avalia, publica", "CLI / notebooks")
  Rel(alfab, fase2, "Lê Gold e Silver", "BigQuery SQL")
  Rel(alfab, bd, "Lê fontes de enriquecimento", "BigQuery SQL")
```

## Nível 2: Contêineres

```mermaid
C4Container
  title Contêineres do alfab-ml
  Person(gestor, "Gestor(a) público(a)")
  Person(analista, "Analista de dados")
  System_Ext(bq, "BigQuery", "Gold/Silver Fase 2 + Base dos Dados")
  Container_Boundary(b, "alfab-ml") {
    Container(orq, "Orquestrador", "Python (src/pipeline.py)", "DAG de etapas, cache por assinatura, registro de execução e linhagem")
    Container(extract, "Ingestão incremental", "Python, SQL", "Impressão digital da origem, hash de conteúdo, contratos raw, manifesto")
    ContainerDb(raw, "data/raw", "Parquet ZSTD", "Cópia fiel e imutável das fontes")
    Container(build, "Construção de bases", "pandas", "Joins com regras temporais e contratos de dados")
    ContainerDb(proc, "data/processed", "Parquet", "base_aluno, base_municipio")
    Container(train, "Treino e avaliação", "scikit-learn, LightGBM, Optuna, SHAP", "Pipelines, CV agrupada, calibração, interpretabilidade")
    ContainerDb(reg, "models/", "joblib + JSON", "Registro local: modelo, métricas, hashes de dados, versões")
    ContainerDb(rep, "reports/ e images/", "CSV, JSON, PNG", "Métricas, rankings, figuras")
    Container(app, "Painel", "Streamlit", "Risco por município, perfis, fatores")
  }
  Rel(analista, orq, "python -m src pipeline")
  Rel(orq, extract, "1. ingestão e validação")
  Rel(orq, build, "2. bases")
  Rel(orq, train, "3. treino e teste")
  Rel(extract, bq, "SQL (maximum_bytes_billed)")
  Rel(extract, raw, "grava")
  Rel(build, raw, "lê")
  Rel(build, proc, "grava")
  Rel(train, proc, "lê")
  Rel(train, reg, "registra modelo")
  Rel(train, rep, "publica métricas e figuras")
  Rel(app, rep, "lê")
  Rel(app, reg, "lê modelo (LATEST)")
  Rel(gestor, app, "consulta")
```

## Nível 3: Componentes do contêiner de treino

```mermaid
flowchart LR
  subgraph preprocessing["src/preprocessing"]
    FE["FeatureEngineer<br/>(sem estado: razões, índices, logs)"] --> CT["ColumnTransformer<br/>num: SimpleImputer(mediana)+indicador → StandardScaler*<br/>cat: SimpleImputer → OneHotEncoder(infrequent)"]
  end
  subgraph modeling["src/modeling"]
    SP["splits<br/>holdout e CV agrupados por município"]
    TU["tuning<br/>Optuna TPE + poda, log loss"]
    TR["train_aluno<br/>baseline × logística × LightGBM"]
    CA["calibration<br/>isotônica em OOF"]
    MU["municipal<br/>taxa t+1 + incerteza conformal"]
    CL["clustering<br/>Quantile → PCA → KMeans"]
    RG["registry"]
  end
  subgraph evaluation["src/evaluation"]
    ME["metrics<br/>ponderadas, bootstrap por cluster, equidade"]
    IN["interpretability<br/>SHAP, permutação, ganho"]
  end
  subgraph visualization["src/visualization"]
    TH["theme (design system)"] --> PL["plots"]
    EDA["eda"]
  end
  SP --> TU --> TR
  CT --> TR
  TR --> CA --> RG
  TR --> ME
  RG --> IN
  MU --> ME
  TR & MU & CL & IN & EDA --> PL
```

`*` escala só no modelo linear; árvores não precisam.

## Nível 4: Código (o Pipeline que vai para produção)

O artefato salvo é **um único objeto** que recebe a base analítica crua e devolve probabilidade.
Pré-processamento e modelo nunca se separam:

```text
CalibratedPipeline
└── Pipeline
    ├── features    FeatureEngineer(conjunto="completo")      # deriva 60+ atributos, sem estado
    ├── preprocess  ColumnTransformer                         # ajustado só no treino de cada dobra
    │   ├── num     SimpleImputer(median, add_indicator=True)
    │   └── cat     SimpleImputer("ausente") → OneHotEncoder(handle_unknown="infrequent_if_exist")
    └── model       LGBMClassifier(**params Optuna)
└── calibrator      IsotonicRegression (ajustada em predições fora-da-dobra)
```

## Fluxo de dados e regras temporais

```mermaid
flowchart TB
  subgraph F2["Fase 2 (BigQuery)"]
    SA["silver.alunos<br/>3,9 mi registros"]
    GM["gold.fct_alfabetizacao_municipio"]
    MV["gold.meta_vs_resultado"]
  end
  subgraph EXT["Base dos Dados"]
    CE["Censo Escolar (escola) · ano t"]
    IN["INEP indicadores · t-1"]
    EC["PIB, população, FUNDEB · t-1"]
    SO["Atlas 2010, Censo 2022 · estrutural"]
  end
  SA -->|"avaliados, SEM proficiência<br/>(comprimido sem perda, ADR-006)"| BA[("base_aluno<br/>escola × rede × desfecho")]
  GM -->|"taxa do município em t-1"| BA
  CE --> BA
  IN & EC & SO --> BA
  GM -->|"features em t, alvo em t+1"| BM[("base_municipio<br/>município × ano")]
  MV -->|"meta t+1: só limiar de decisão"| BM
  CE & IN & EC & SO --> BM
  BA --> M1["Modelo 1<br/>P(não alfabetizado)"]
  BM --> M2["Modelo 2<br/>taxa t+1 e P(não atingir meta)"]
  BM --> M3["Modelo 3<br/>perfis territoriais"]
```

| Fonte | Momento usado | Por quê |
|---|---|---|
| Censo Escolar (escola) | t | Data de referência em maio, antes da prova (out-nov). Descreve a escola, não o desfecho |
| Indicadores INEP (rendimento, docentes) | t-1 | Aprovação e abandono de t se fecham depois da prova |
| PIB, FUNDEB | t-1 | Publicados depois do ano de referência |
| Atlas 2010, Censo 2022 | estrutural | Anteriores ao período avaliado |
| Taxa do município | t-1 | Outra coorte de alunos; nunca o mesmo ano (vazamento de alvo). Histórico de escola não é usado: `id_escola` é re-sorteado por edição (ADR-005) |
| Proficiência | **nunca** | Define o alvo (≥ 743). Não sai do BigQuery no grão de aluno |
| Meta pactuada | só como limiar | Sem data de publicação comprovada (ADR-009 da Fase 2) |

## Pipeline de ingestão e treino

Um comando (`python -m src pipeline`) leva a origem no BigQuery até os modelos testados e registrados.
O orquestrador ([src/pipeline.py](../src/pipeline.py)) é um DAG em Python puro (ADR-010); a única dependência própria é o `psutil`, da trava de execução.

```mermaid
flowchart LR
  BQ[("BigQuery<br/>gold · silver · Base dos Dados")] --> I["ingestao<br/>incremental"]
  I --> V["validar<br/>contratos raw"]
  V --> B["build<br/>bases analíticas"]
  B --> E["eda"]
  B --> TA["treino_aluno<br/>tuning · CV · teste"]
  TA --> X["interpretabilidade"]
  B --> TM["treino_municipio<br/>backtest da meta"]
  B --> C["clusters"]
  TM --> VR["validacao_radar<br/>× resultado 2025 (UF)"]
  V --> VR
  E & X & TM & C & VR --> N["notebooks"]
  TA & TM -.-> R[("models/&lt;run_id&gt;<br/>+ linhagem")]
```

| Mecanismo | Como funciona |
|---|---|
| Ingestão incremental | Para cada tabela citada no SQL, a API de metadados (gratuita) devolve `modified` e `num_rows`. SQL e impressão digital iguais aos do manifesto + arquivo íntegro: a extração é pulada, sem nenhuma consulta |
| Regravação sem mudança | Impressão digital mudou, mas todas as tabelas alteradas são da Fase 2 e `_run_id`/`_processed_at` são os do manifesto: extração pulada (`linhagem_igual`). A consulta lê só essas 2 colunas |
| Download em lotes | O resultado é gravado lote a lote (Arrow → Parquet), com os mesmos tipos do `to_dataframe()`. Pico de memória da `alunos`: 1.078 MB → cerca de 530 MB |
| Aviso de mudança | `extract --verificar` (só metadados) + workflow diário `verificar-origem`, que abre issue. Credencial por Workload Identity Federation, só `bigquery.metadataViewer` (docs/operacao.md) |
| Conteúdo, não bytes | Quando a consulta roda, o hash de conteúdo (independente da ordem das linhas) decide se o arquivo muda. Dado igual não dispara re-treino |
| Contratos raw | Esquema, chave única, ID IBGE, domínios, faixas e colunas proibidas (`proficiencia`, `taxa_*_ERRADA`) antes do build |
| Cache por etapa | Assinatura = SHA-256 de entradas + código + seções da configuração + parâmetros. Igual à última execução bem-sucedida e saídas presentes: etapa pulada. A mudança se propaga só para as dependentes |
| Falha | A etapa que falha não grava cache; as dependentes ficam bloqueadas; o comando sai com código 1 |
| Execução única | `reports/pipeline/.trava`, criada de forma atômica com o PID e o instante de criação do processo. Uma segunda execução falha com mensagem clara; trava de processo morto (ou PID reaproveitado) é descartada |
| Entradas explícitas do build | O build declara as 8 tabelas raw que lê. Uma tabela só de validação (`resultado_uf`) não invalida o build nem, em cascata, os modelos |
| Linhagem | Manifesto: tabelas de origem e `_run_id` da Fase 2. `metadata.json` do modelo: hashes dos dados + linhagem. `reports/pipeline/ultima_execucao.json`: etapas, tempos, status por tabela e run_ids dos modelos |

## Atributos de qualidade

| Atributo | Como é garantido |
|---|---|
| Reprodutibilidade | seed única, versões fixadas, manifesto com SHA-256 e hash de conteúdo dos dados, linhagem até o `_run_id` da Fase 2, `run_id` com commit, `python -m src pipeline` |
| Ausência de vazamento | proficiência fora da extração; histórico só t-1; split por município; pré-processamento dentro do Pipeline; limiar e calibração decididos em OOF; testes automáticos (`tests/test_leakage.py`) |
| Generalização | teste em municípios nunca vistos, CV agrupada, teste temporal 2023→2024, gap treino×validação, regularização na busca |
| Custo | dry-run antes da extração (0,75 GiB no total), `maximum_bytes_billed`, Parquet ZSTD |
| Transparência | SHAP, permutação, model card, equidade por região/rede/localização |
| Evolução | troca de algoritmo = um parâmetro; nova fonte = um SQL + uma linha no catálogo de features |
