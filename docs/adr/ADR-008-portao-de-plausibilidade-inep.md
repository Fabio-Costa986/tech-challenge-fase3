# ADR-008: Portão de plausibilidade para os indicadores INEP (colunas desalinhadas na fonte)

**Status:** aceito · **Data:** 2026-12-19

## Contexto
A tabela pública `basedosdados.br_inep_indicadores_educacionais.municipio` apresenta, em 2023 e 2024,
valores incompatíveis com a definição dos indicadores. Medianas nacionais (rede pública, total):

| Indicador | 2021 | 2022 | 2023 | 2024 | Esperado |
|---|---:|---:|---:|---:|---|
| Horas-aula diárias (anos iniciais) | 4,3 | 4,5 | **0,0** | **0,0** | 4–5 |
| % docentes com curso superior | 94,4 | 94,2 | **18,3** | **16,7** | > 85 |
| Taxa de abandono (anos iniciais) | 0,0 | 0,0 | **28,6** | **27,7** | < 2 |
| Distorção idade-série (anos iniciais) | 5,6 | 4,8 | **20,0** | **20,0** | 5–10 |
| Complexidade de gestão níveis 1–2 | 60,0 | 60,0 | **3,4** | **3,0** | estável |

O padrão é de colunas deslocadas no carregamento desses anos, não de mudança real. A primeira
versão do modelo usaria 2023 como t-1 para 2024 e aprenderia ruído.

## Decisão
- **Portão de plausibilidade** (`src/data/build.py::anos_inep_validos`): um ano só é aceito se as
  medianas nacionais de quatro indicadores-sentinela caem em faixas plausíveis. Anos reprovados
  geram `WARNING` no log e não são usados.
- **Defasagem "último ano válido ≤ t-1"** (`_lag_ultimo_valido`): hoje, 2023 usa 2022 (t-1) e 2024
  usa 2022 (t-2). A coluna `inep_ano_ref` registra o ano efetivamente usado. A regra continua sem
  vazamento e passa a usar 2023/2024 automaticamente se a fonte for corrigida.
- Testes: `tests/test_build.py::test_portao_reprova_ano_com_colunas_desalinhadas` e
  `test_lag_usa_ultimo_ano_valido_anterior`.

## Consequências
- Indicadores INEP dos alunos de 2024 têm dois anos de defasagem. São características lentas (formação
  docente, distorção), então a perda é pequena; o custo de usar dado corrompido seria muito maior.
- **Ação recomendada:** reportar a inconsistência aos mantenedores da Base dos Dados.
- Na Fase 2 os portões de qualidade cobriam só as fontes do indicador; esta é a primeira regra de
  qualidade sobre fontes de enriquecimento. Evolução: generalizar o portão para todas as fontes
  externas (PIB, FUNDEB, Censo Escolar) com faixas versionadas em YAML.
