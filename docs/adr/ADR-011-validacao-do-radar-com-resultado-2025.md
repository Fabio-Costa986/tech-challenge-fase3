# ADR-011: Validação do radar 2025 com o resultado oficial por UF

**Status:** aceito · **Data:** 2026-12-21

## Contexto
O radar de metas (ADR-004) prevê a taxa de 2025 da rede municipal de cada município, a partir de uma única
transição anual (2023 → 2024). O resultado oficial de 2025 já está na Gold da Fase 2, mas só no grão **UF** e
para a rede **pública** (`resultado_oficial` e `meta_vs_resultado`). O resultado municipal de 2025 ainda não existe.

## Decisão
1. **Validar no grão disponível.** As previsões municipais são agregadas por UF, ponderadas pelos avaliados
   de 2024. A mesma agregação aplicada às taxas de 2024 reproduz o resultado oficial municipal da UF (erro
   médio de 0,3 p.p.), o que torna legítima a comparação.
2. **Comparar variações, não níveis.** Δ previsto (2025 previsto − 2024 agregado) contra Δ observado (pública
   2025 − pública 2024). No 2º ano, a rede pública e a municipal quase coincidem (diferença mediana de 0,03 p.p.
   em 2024), e a variação neutraliza o que sobra dessa diferença.
3. **Não alterar o radar publicado.** O modelo e `risco_municipios_2025.csv` continuam como estão: são a
   previsão feita sem conhecer 2025, e é isso que se valida. O ajuste pelo erro de cada UF é publicado à parte
   (`radar_2025_ajustado_uf.csv`) como **análise de sensibilidade**, com a mesma regra de P(não atingir) do
   radar (resíduos OOF e σ heterocedástico); o código confere que, sem ajuste, reproduz o radar publicado.
4. **Tabela própria e só para validação.** A extração `resultado_uf` passa pelos contratos da camada raw, mas
   não é lida pelo build: as entradas do build passam a ser listadas explicitamente, para que uma tabela de
   validação não invalide o cache de todos os modelos.

## Resultado (execução de 2026-12-21)
| | Valor |
|---|---|
| UFs comparadas | 25 |
| Δ médio previsto x observado | +2,2 p.p. x **+9,3 p.p.** |
| Erro médio do Δ (MAE) | −7,1 p.p. (8,0); 21 de 25 UFs subestimadas; maior erro na BA (−18,5) |
| Ordenação das UFs pelo Δ (Spearman) | 0,19 |
| Metas das UFs | 16 UFs previstas abaixo da meta: 6 não atingiram e 10 atingiram. Nenhuma UF prevista acima ficou abaixo |
| Sensibilidade | faixa crítica cai de 1.481 para 760 municípios; 2.719 mudam de faixa |

**Leitura.** 2025 foi um ano de melhora generalizada e forte, que um modelo de uma transição não tinha como
antecipar: ele aprendeu persistência com pequenos ajustes. O radar acerta a direção do risco (nenhuma UF que
ele colocou acima da meta falhou), mas **superestima o risco em nível**. Exceções no outro sentido: SC, SP, MG e
CE melhoraram menos que o previsto. O RS recuperou 7 p.p. (o modelo previa estabilidade) e mesmo assim ficou
17 p.p. abaixo da meta.

## Consequências
- O radar de 2025 deve ser lido como **ordenação de prioridade**, não como contagem de municípios que vão falhar.
- Quando o resultado municipal de 2025 chegar à Gold: re-treinar com duas transições (2023→2024 e 2024→2025),
  o que permite aprender tendência e choques.
- Até lá, para dimensionar apoio, usar o radar ajustado por UF, explicitando que ele usa informação de 2025.
