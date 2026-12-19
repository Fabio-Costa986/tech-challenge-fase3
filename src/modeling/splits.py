"""Divisões treino/validação/teste que impedem vazamento.

Por que agrupar por MUNICÍPIO e não sortear alunos:
  alunos da mesma escola/município compartilham TODAS as features de contexto. Num sorteio
  simples, o modelo veria no treino "vizinhos idênticos" de cada aluno de teste e a métrica
  mediria memorização do lugar, não generalização. Com grupos, o teste contém apenas
  municípios nunca vistos, que é a situação real de uso (priorizar redes novas ou ainda sem
  acompanhamento).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def holdout_grupos(df: pd.DataFrame, target: str, group: str, test_size: float, seed: int
                   ) -> tuple[np.ndarray, np.ndarray]:
    """Separa ~test_size dos GRUPOS para teste final, estratificando pela taxa do alvo."""
    n_splits = max(2, round(1 / test_size))
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, test_idx = next(sgkf.split(df, df[target], df[group]))
    assert_disjuntos(df, train_idx, test_idx, group)
    return train_idx, test_idx


def cv_grupos(n_splits: int, seed: int) -> StratifiedGroupKFold:
    return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def assert_disjuntos(df: pd.DataFrame, a: np.ndarray, b: np.ndarray, group: str) -> None:
    inter = set(df[group].iloc[a]) & set(df[group].iloc[b])
    if inter:
        raise AssertionError(f"{len(inter)} grupos ({group}) em treino e teste ao mesmo tempo")


def amostra_grupos(df: pd.DataFrame, group: str, frac: float, seed: int) -> pd.DataFrame:
    """Amostra de grupos inteiros (para busca de hiperparâmetros com custo controlado)."""
    rng = np.random.default_rng(seed)
    grupos = df[group].unique()
    escolhidos = rng.choice(grupos, size=max(1, int(len(grupos) * frac)), replace=False)
    return df[df[group].isin(escolhidos)]
