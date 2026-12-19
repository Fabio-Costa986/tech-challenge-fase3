# ADR-006: Compressão sem perda do grão aluno

**Status:** aceito · **Data:** 2026-12-19

## Contexto
São 3,35 milhões de alunos avaliados. A máquina de desenvolvimento tem 7,9 GB de RAM (cerca de 1 GB
livre); a primeira construção da base estourou memória. Ao mesmo tempo, depois do ADR-005, **todas as
features são constantes dentro de (ano, escola, rede)**.

## Decisão
Agregar os alunos em `ano × escola × rede × desfecho`, com `peso_aluno` = soma dos pesos amostrais e
`n_alunos` = contagem. São no máximo duas linhas por escola (154.067 linhas no total).

Para qualquer estimador com perda ponderada, a verossimilhança é idêntica:

```
Σ_i w_i · ℓ(y_i, p_escola)  =  W₁ · ℓ(1, p_escola) + W₀ · ℓ(0, p_escola)
```

AUC, log loss, Brier, calibração e recall ponderados também são idênticos, porque alunos da mesma
escola recebem o mesmo escore. A previsão continua sendo **por aluno**.

Ajuste necessário: no LightGBM, a regularização de tamanho de folha passa a usar a soma de
hessianas (`min_child_weight`, proporcional a alunos × p(1−p)) em vez da contagem de linhas
(`min_child_samples`), que deixou de significar "alunos".

## Consequências
- Treino ~20× mais rápido e dentro da memória disponível; a busca de hiperparâmetros fica viável.
- Se no futuro houver atributo individual (sexo, cor/raça, NSE do aluno), a compressão deixa de
  valer; o pipeline aceita o grão de aluno sem mudança (o catálogo de features decide).
