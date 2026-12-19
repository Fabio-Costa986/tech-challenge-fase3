# ADR-001: Alvo, classe positiva e universo do modelo de aluno

**Status:** aceito · **Data:** 2026-12-19

## Contexto
O enunciado pede um modelo supervisionado que preveja se um aluno será alfabetizado. O Indicador
Criança Alfabetizada considera alfabetizado o aluno com proficiência ≥ 743 na escala Saeb, entre os
alunos **avaliados** (presentes e com caderno preenchido), ponderados pelo peso amostral.

## Decisão
- **Classe positiva = NÃO alfabetizado** (`nao_alfabetizado = 1`). O uso é encontrar quem precisa
  de apoio; recall e precisão passam a falar da população de risco.
- **Universo = alunos avaliados** das redes municipal e estadual (mesmo denominador do indicador
  oficial, garantido pela Silver da Fase 2, ADR-008 de lá). Ausentes não são imputados.
- **Rede privada fora:** 25 alunos em uma escola (2024). Sem suporte estatístico.
- **Peso amostral (`peso_aluno`) em tudo:** treino (`sample_weight`), métricas, limiar e calibração.
  Sem ele, as métricas descreveriam a amostra, não a população de alunos.
- **Proficiência nunca é extraída no grão de aluno** (`src/data/sql/alunos.sql`): ela define o alvo.

## Consequências
- Prevalência ≈ 41,6% (2023–2024): classes razoavelmente balanceadas; sem reamostragem.
- O modelo estima o **risco contextual** do aluno (ver ADR-005): o microdado não tem atributos
  individuais. A comunicação dos resultados precisa deixar isso explícito.
