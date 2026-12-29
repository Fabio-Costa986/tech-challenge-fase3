# ADR-012: Revisão da avaliação: exploração sem o teste, teto no mesmo teste e referências na mesma régua

**Status:** aceito · **Data:** 2026-12-29

## Contexto
Uma revisão criteriosa do projeto não encontrou vazamento grave, mas encontrou pontos em que a avaliação ou a sua
apresentação favoreciam o modelo:

| Ponto | Por que distorce |
|---|---|
| A EDA usava todos os municípios, inclusive os 989 do teste final | decisões de modelagem (features, transformações, imputação) foram orientadas por dados do teste |
| O teto (AUC‑oráculo) vinha da EDA, em outra amostra, e só com o próprio aluno na taxa | a fração "92% do alcançável" comparava números de amostras diferentes; com o aluno na taxa, o escore contém o rótulo |
| O limiar da ablação (modelo sem histórico) saía do **teste** | acerta a fração sinalizada por construção e deixa precisão, recall e lift otimistas |
| Médias de \|SHAP\| e correlações de direção sem peso | no grão comprimido, uma linha de 1 aluno contava como uma de 100 |
| Cobertura do intervalo de 80% medida na amostra que define os quantis | é 80% por construção; não prova nada |
| Backtest de metas comparado só à "regra ingênua" (0/1) | o Brier de uma regra 0/1 é alto por construção e exagera o ganho |
| Validação das metas das UFs sem referência | uma acurácia de 60% não diz nada sem a da classe majoritária e a da persistência |
| `rede_computadores_por_aluno` | vinha vazia na origem e valia 0 em todas as redes |

## Decisão
1. **A EDA olha só os municípios de treino.** O teste é definido por uma única função
   (`splits.recorte_aluno`), usada pelo treino e pela EDA; a etapa `eda` do pipeline depende de `splits.py` e da
   semente, então mudar o split invalida o cache dela. Exceção: o histograma nacional da proficiência, um agregado
   sem município, que descreve a régua do alvo.
2. **Teto no mesmo teste** (`metrics.auc_oraculo`), por município, município × rede e escola, em duas versões:
   com o próprio aluno na taxa (otimista) e sem ele (conservador). A fração capturada é reportada contra as duas.
3. **Todo limiar sai das predições fora‑da‑dobra do treino**, inclusive o da ablação (CV agrupada do conjunto
   estrutural).
4. **Interpretabilidade ponderada pelo peso amostral:** AUC da permutação, médias de \|SHAP\| e correlações de direção.
5. **Cobertura conferida fora da amostra** (`cobertura_validacao_cruzada`): para cada dobra espacial, σ(n) e os
   quantis são ajustados nas outras dobras; a cobertura é reportada no total e por região.
6. **Referências na mesma régua** no backtest (classe majoritária, taxa‑base, persistência e ridge com a mesma
   receita de incerteza do campeão; ADR‑004) e na validação de 2025 (todas atingem, persistência de 2024, radar
   lido como variação; ordenação dos níveis contra a da persistência; ADR‑011).
7. **`rede_computadores_por_aluno` sai do catálogo e do build** (a coluna continua extraída).

## Alternativas descartadas
- *Manter o teto da EDA e só trocar o texto:* continuaria comparando amostras diferentes.
- *Tirar a EDA do repositório e refazê‑la depois do teste:* perderia a ligação EDA → decisão que o projeto documenta.

## Consequências (execução de 2026-12-29)
- Modelo de aluno praticamente igual: AUC 0,660 (IC 95% 0,643–0,677), empate com a logística; ECE 0,014.
- Teto municipal no teste: 0,674–0,682; o modelo captura de 88% a 92% do ganho alcançável (antes, "92%").
- Ablação sem histórico, com limiar do treino: −0,016 (IC 95% de −0,024 a −0,007).
- SHAP ponderado: histórico 33% (antes 38%), território 22%, perfil da rede 18,5%, educacional 14%,
  socioeconômico 9%, porte da escola 3,5%. A ordem dos três fatores principais não muda.
- Backtest: o ganho em Brier sobre a taxa‑base é de 26% (0,249 → 0,185), não de 64% sobre a regra ingênua; o ridge
  fica perto do campeão (AUC 0,780 × 0,791). Cobertura do IC 80%: 79,8% fora da amostra, mas 75% a 76% no Norte e
  no Nordeste e 83% a 84% no Sul e no Sudeste.
- 2025 por UF: "todas atingem" acerta mais (0,76) que o radar (0,60), sem apontar nenhuma UF em risco; o radar
  não ordena os níveis das UFs melhor que repetir 2024 (Spearman 0,85 × 0,86).
- 14 testes novos (94 no total) cobrem o oráculo, a cobertura, as referências, a ponderação e a EDA sem o teste.
