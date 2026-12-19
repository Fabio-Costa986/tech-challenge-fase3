"""Pipelines scikit-learn: engenharia -> imputação -> transformação/encoding -> estimador.

Todo o pré-processamento vive DENTRO do Pipeline. Consequências:
  * imputação, escala e encoding são ajustados só com o fold de treino (sem vazamento);
  * o artefato salvo (joblib) recebe a base analítica crua e devolve probabilidade;
  * cross_validate / Optuna reajustam tudo a cada fold automaticamente.
"""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing.features import FeatureEngineer, catalog

MODELOS = ("dummy", "logreg", "lgbm")


def preprocessor(num: list[str], cat: list[str], escalar: bool) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [
        # Mediana: robusta a caudas longas (porte, PIB). add_indicator preserva o sinal de "ausente"
        # (ex.: escola sem histórico t-1 = escola nova ou fora da avaliação anterior).
        ("imputar", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
    ]
    if escalar:
        num_steps.append(("escalar", StandardScaler()))
    cat_pipe = Pipeline([
        ("imputar", SimpleImputer(strategy="constant", fill_value="ausente")),
        # min_frequency agrupa categorias raras; handle_unknown evita quebra com categoria nova
        # em produção (ex.: UF ausente no treino, como SP em 2023).
        ("codificar", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50,
                                    sparse_output=False)),
    ])
    return ColumnTransformer(
        [("num", Pipeline(num_steps), num), ("cat", cat_pipe, cat)],
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")


def estimador(nome: str, params: dict | None, seed: int):
    params = dict(params or {})
    if nome == "dummy":
        return DummyClassifier(strategy="prior")
    if nome == "logreg":
        return LogisticRegression(max_iter=3000, C=params.pop("C", 0.5), solver="lbfgs", **params)
    if nome == "lgbm":
        # Grão comprimido (ADR-006): cada linha soma vários alunos. A regularização por tamanho de
        # folha usa a SOMA DE HESSIANAS (min_child_weight, ~ alunos * p(1-p)), não a contagem de linhas.
        base = dict(objective="binary", n_estimators=600, learning_rate=0.05, num_leaves=31,
                    min_child_samples=5, min_child_weight=50.0, subsample=0.8, subsample_freq=1,
                    colsample_bytree=0.8, reg_lambda=1.0, random_state=seed, n_jobs=-1, verbose=-1)
        base.update(params)
        return LGBMClassifier(**base)
    raise ValueError(f"modelo desconhecido: {nome}")


def build_pipeline(modelo: str, conjunto: str, params: dict | None = None, seed: int = 42) -> Pipeline:
    num, cat = catalog().features(conjunto)
    return Pipeline([
        ("features", FeatureEngineer(conjunto)),
        ("preprocess", preprocessor(num, cat, escalar=(modelo == "logreg"))),
        ("model", estimador(modelo, params, seed)),
    ])


def build_regression_pipeline(num: list[str], cat: list[str], modelo: str, params: dict | None = None,
                              seed: int = 42) -> Pipeline:
    """Pipeline do modelo municipal (regressão da taxa em t+1)."""
    params = dict(params or {})
    if modelo == "ridge":
        est = Ridge(alpha=params.pop("alpha", 10.0))
    elif modelo == "lgbm":
        base = dict(n_estimators=400, learning_rate=0.03, num_leaves=15, min_child_samples=30,
                    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0,
                    random_state=seed, n_jobs=-1, verbose=-1)
        base.update(params)
        est = LGBMRegressor(**base)
    else:
        raise ValueError(modelo)
    return Pipeline([("preprocess", preprocessor(num, cat, escalar=(modelo == "ridge"))), ("model", est)])
