# ADR-002: Validação agrupada por município, teste temporal e bootstrap por cluster

**Status:** aceito · **Data:** 2026-12-19

## Contexto
Alunos da mesma escola e do mesmo município compartilham todas as features de contexto. Um sorteio
aleatório de alunos colocaria "gêmeos" do mesmo lugar no treino e no teste: a métrica mediria
memorização do lugar, não generalização. Além disso, alunos do mesmo município não são observações
independentes, o que torna ingênuos os intervalos de confiança por bootstrap de alunos.

## Decisão
1. **Teste final = 20% dos municípios** (`StratifiedGroupKFold`, estratificado pelo alvo), separado
   antes de qualquer decisão e usado uma única vez.
2. **Validação cruzada agrupada (5 dobras) por município** no treino, para comparar modelos, medir
   o gap treino × validação e gerar predições fora-da-dobra (OOF).
3. **Busca de hiperparâmetros** (Optuna, TPE + poda) em amostra de municípios inteiros do treino,
   com CV agrupada de 3 dobras e log loss ponderada como objetivo (regra de pontuação própria).
4. **Limiar operacional e calibração decididos com OOF do treino**, nunca com o teste.
5. **Teste temporal:** modelo estrutural treinado em 2023 e avaliado em 2024 (inclusive SP, ausente
   no microdado de 2023: generalização para UF não vista).
6. **IC 95% por bootstrap de municípios** (cluster bootstrap) e **diferença pareada de AUC** entre
   modelos com as mesmas reamostras.
7. Asserções em código (`assert_disjuntos`) e testes (`tests/test_leakage.py`) garantem a separação.

## Alternativas descartadas
- *KFold de alunos:* otimista por construção (vazamento de contexto).
- *GroupKFold por escola:* insuficiente, pois as features são majoritariamente municipais.
- *Split só temporal:* só há 2 edições; o histórico t-1 não existe para 2023.

## Consequências
Métricas mais baixas e honestas. O número reportado é o desempenho esperado em municípios onde o
modelo nunca foi treinado, que é o uso real (priorizar redes ainda não acompanhadas).
