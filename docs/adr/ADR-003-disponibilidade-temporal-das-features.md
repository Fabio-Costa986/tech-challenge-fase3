# ADR-003: Disponibilidade temporal das features (anti-vazamento temporal)

**Status:** aceito · **Data:** 2026-12-19

## Contexto
A avaliação de alfabetização do ano t é aplicada em outubro/novembro de t. Uma feature só é legítima
se a informação existia **antes** da prova e **não é derivada do desfecho**. Várias fontes públicas
do ano t são fechadas ou publicadas depois disso.

## Decisão
Cada feature declara sua disponibilidade em `config/features.yaml`; só três valores são aceitos
(teste automático `test_catalogo_nao_tem_feature_posterior_a_prova`):

| Disponibilidade | Fontes | Justificativa |
|---|---|---|
| `t-estrutural` | Atlas 2010 (PNUD), Censo 2022, diretório IBGE | anteriores ao período avaliado |
| `t-pre` | Censo Escolar de t (referência: última quarta-feira de maio), lista de inscritos | conhecidos antes da prova, não dependem do desempenho |
| `t-1` | indicadores INEP (aprovação, abandono, distorção, docentes), PIB, FUNDEB, resultado oficial do município | o rendimento de t se fecha no fim do ano letivo; PIB e FUNDEB de t são publicados depois |

A regra é aplicada num único lugar (`src/data/build.py::_lag`), que desloca o ano das fontes t-1.

## Excluídos de propósito
- **Proficiência** e qualquer derivado (nível de desempenho do próprio ano, taxa da própria escola
  no mesmo ano): definem ou contêm o alvo.
- **Presença e participação do ano t:** acontecem no dia da prova.
- **Meta pactuada como feature:** sem data de publicação comprovada (ADR-009 da Fase 2). Ela entra
  apenas como limiar de decisão no modelo municipal (ADR-004).

## Consequências
O desempenho medido é o que se obteria na prática, prevendo o ano t com o que se sabe até maio de t.
