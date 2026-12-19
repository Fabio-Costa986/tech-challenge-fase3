# Base de dados (data card)

## Origem
| Camada | Fonte | Tabela | Papel |
|---|---|---|---|
| Fase 2 · Silver | INEP, Indicador Criança Alfabetizada (microdado) | `silver.alunos` | alvo e universo do modelo de aluno; porte da escola |
| Fase 2 · Gold | INEP (resultado oficial municipal) | `gold.fct_alfabetizacao_municipio` | histórico t-1; alvo do modelo municipal |
| Fase 2 · Gold | MEC (metas pactuadas) | `gold.meta_vs_resultado` | limiar de decisão e rótulo do backtest |
| Externa | INEP, Censo Escolar | `br_inep_censo_escolar.escola` | perfil da rede local (infraestrutura, docentes, turmas, composição) |
| Externa | INEP, indicadores educacionais | `br_inep_indicadores_educacionais.municipio` | distorção, aprovação, formação e regularidade docente |
| Externa | IBGE | `br_ibge_pib.municipio`, `br_ibge_populacao.municipio` | PIB per capita |
| Externa | IBGE, Censo 2022 | `br_ibge_censo_2022.municipio` | alfabetização de adultos, densidade, população indígena/quilombola |
| Externa | PNUD, Atlas do Desenvolvimento Humano | `mundo_onu_adh.municipio` (2010) | IDHM, pobreza infantil, Gini, frequência na pré-escola |
| Externa | FNDE, FUNDEB (SIOPE) | `br_fnde_fundeb.indicador_municipal` | investimento e despesa com professores por aluno |
| Externa | IBGE, diretório | `br_bd_diretorios_brasil.municipio` | região, região imediata, capital, Amazônia Legal, centróide |

Todas as fontes externas são lidas da [Base dos Dados](https://basedosdados.org) no BigQuery público,
na mesma região (US) da Fase 2: sem egress. Custo total da extração: **0,75 GiB** processados.

## Extração registrada (`data/raw/_manifest.json`)
| Extração | Descrição | Linhas | GiB faturados | SHA-256 (12) |
|---|---|---:|---:|---|
| alunos | Alunos avaliados (Silver Fase 2), sem proficiência | 3.354.637 | 0,232 | 96f3130724c5 |
| porte_escola | Inscritos por escola no ano t | 79.273 | 0,104 | ff1c71f4fd83 |
| historico_municipio | Resultado oficial municipal (Gold Fase 2) | 23.995 | 0,010 | 83b9bd395bf9 |
| metas_municipio | Metas pactuadas municipais (Gold Fase 2) | 37.560 | 0,010 | 63d225726e3e |
| censo_escola | Censo Escolar: escolas públicas com anos iniciais (2022–2025) | 318.062 | 0,223 | a7f22517970c |
| municipio_inep | Indicadores educacionais INEP (2021–2024) | 22.280 | 0,030 | 3fae05ee1b39 |
| municipio_socioeconomico | Atlas 2010 + Censo 2022 + diretório | 5.571 | 0,029 | d5a58750f0a4 |
| municipio_economia | PIB, população e FUNDEB (2021–2024) | 22.280 | 0,000 | ad718d9d27ed |
| eda_proficiencia | Histograma agregado de proficiência (só EDA) | 129 | 0,122 | a1ecae620dd2 |

## Bases analíticas (`data/processed`)
| Base | Grão | Linhas | Alvo |
|---|---|---:|---|
| `base_aluno` | escola × ano × rede × desfecho (compressão sem perda de 3.354.637 alunos, ADR-006) | 154.067 | `nao_alfabetizado` (peso = soma de `peso_aluno`) |
| `base_municipio` | município (rede municipal) × ano t | 10.896 | `taxa_t_mais_1` (5.396 com alvo em 2023→2024) |

## Qualidade e limitações conhecidas da origem
| Tema | Situação | Tratamento |
|---|---|---|
| `id_escola` do microdado | pseudonimizado e **re-sorteado a cada edição**; não casa com o Censo Escolar | sem histórico de escola; Censo como perfil da rede (ADR-005) |
| Indicadores INEP 2023–2024 | colunas desalinhadas na Base dos Dados | portão de plausibilidade; último ano válido ≤ t-1 (ADR-008) |
| Componentes setoriais do PIB | só 2021 disponível | removidos; PIB per capita mantido |
| Proporção por nível de desempenho | nula em 2023 na Gold | não usada |
| Microdado 2023 | sem São Paulo (herdado da Fase 2) | SP vira teste de generalização para UF não vista |
| Atributos individuais do aluno | inexistentes (sexo, cor/raça, NSE) | modelo de risco contextual (ADR-001) |
| Resultado municipal 2025 | não publicado | inferência 2025; backtest em 2024 |
| 216 municípios sem meta pactuada | herdado da Fase 2 | sem probabilidade de não atingir; aparecem como "sem meta" |

## Privacidade
O projeto trabalha com microdados pseudonimizados pelo INEP e não tenta reidentificar escolas ou
alunos. Os artefatos publicados (rankings, painel) são agregados por município.
