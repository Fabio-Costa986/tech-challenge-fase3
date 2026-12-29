# ADR-004: Risco de não atingir a meta = regressão da taxa t+1 + limiar, com incerteza conformal

**Status:** aceito · **Data:** 2026-12-19

## Contexto
Pergunta de negócio: "como prever municípios que podem não atingir metas futuras?". Há uma única
transição observada no grão municipal (2023 → 2024) e o resultado municipal de 2025 ainda não foi
publicado. A Fase 2 retirou a meta de t+1 da base de ML por falta de data de publicação (ADR-009).

## Decisão
1. **Modelar a taxa de t+1** (regressão) com o que se sabe em t, em vez de classificar "atingiu".
   A meta não é feature; ela entra **depois**, como limiar: `P(taxa_{t+1} < meta_{t+1})`.
2. **Incerteza heterocedástica:** municípios pequenos oscilam muito mais. Estimamos
   `σ²(n) = a + b/n` (mínimos quadrados não negativos) sobre os resíduos fora-da-dobra.
3. **Distribuição preditiva conformal:** quantis empíricos dos resíduos normalizados OOF; sem supor
   normalidade. Intervalo de 80%. Na mesma amostra que define os quantis, a cobertura é 80% por
   construção e não prova nada; a cobertura que vale é conferida **fora** dela: para cada dobra espacial,
   σ(n) e os quantis são ajustados nas outras dobras e o intervalo é conferido na dobra deixada de fora,
   também por região (`cobertura_validacao_cruzada`).
4. **Validação espacial:** dobras por região imediata do IBGE (vizinhos não vazam informação).
5. **Backtest honesto:** com features de 2023, estimar P(não atingir meta 2024) e comparar com o
   status real de 2024 (AUC, Brier, calibração). As referências ficam na **mesma amostra e na mesma régua**:
   a classe majoritária (acurácia) e a taxa‑base (Brier), a regra ingênua "taxa atual < meta" e as demais
   regressões (persistência, ridge) passadas pela mesma receita de incerteza do campeão
   (`p_meta_por_residuos`). Comparar o campeão probabilístico com uma regra 0/1 no Brier exagera o ganho.
6. **Baseline de persistência** (taxa_{t+1} = taxa_t) como referência obrigatória (skill score).

## Alternativas descartadas
- *Classificador direto de "atingiu meta":* usa a meta implicitamente e não produz intervalo de taxa.
- *Intervalo normal homocedástico:* subcobre municípios pequenos e supercobre capitais.

## Consequências
Saída acionável para o gestor: taxa prevista, intervalo e probabilidade de não atingir a meta, com
faixa de risco (baixo < 25% ≤ moderado < 50% ≤ alto < 75% ≤ crítico).
