# ADR-009: Desvio positivo com encolhimento bayesiano empírico

**Status:** aceito · **Data:** 2026-12-19

## Contexto
O índice de desvio positivo (taxa observada − taxa esperada só pelo contexto) serve para achar municípios
que "fazem mais com menos" e estudar suas práticas. Na primeira versão o topo da lista era de municípios
com 6 a 23 alunos avaliados e taxa de 100%: ruído amostral, não boa prática.

## Decisão
Multiplicar o desvio por `tau² / (tau² + s_i²)`, em que `s_i² = p(1−p)/n_i · 100²` é a variância amostral da
taxa do município (com p = taxa esperada, a hipótese nula) e `tau²` é a variância entre municípios do desvio
verdadeiro (variância observada dos desvios menos a média das variâncias amostrais).

## Consequências
- Municípios grandes mantêm quase todo o desvio; os muito pequenos vão para perto de zero.
- O topo passa a ter municípios com 77 a 633 avaliados.
- Alternativa descartada: corte fixo de n mínimo. É arbitrário e descarta informação em vez de ponderá-la.
- Um desvio positivo é **hipótese para visita técnica**, não prova de boa prática: vários desses municípios
  têm risco alto de não atingir a meta em 2025 (o modelo espera regressão à média).
