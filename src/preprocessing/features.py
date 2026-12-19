"""Catálogo de features e engenharia de atributos.

`FeatureEngineer` é um transformador SEM ESTADO (não aprende nada dos dados): só deriva colunas
linha a linha. Por isso pode ficar dentro do Pipeline sem risco de vazamento entre folds, e
garante que treino e inferência apliquem exatamente as mesmas transformações.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
import yaml
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import ROOT


@dataclass(frozen=True)
class Catalog:
    target: str
    weight: str
    proibidas: tuple[str, ...]
    categoricas: dict
    numericas: dict
    conjuntos: dict

    def features(self, conjunto: str) -> tuple[list[str], list[str]]:
        grupos = set(self.conjuntos[conjunto])
        num = [f for f, m in self.numericas.items() if m["grupo"] in grupos]
        cat = [f for f, m in self.categoricas.items() if m["grupo"] in grupos]
        return num, cat

    def grupo(self, feature: str) -> str:
        meta = self.numericas.get(feature) or self.categoricas.get(feature)
        return meta["grupo"] if meta else "outro"

    def disponibilidade(self, feature: str) -> str:
        meta = self.numericas.get(feature) or self.categoricas.get(feature)
        return meta["disponibilidade"]


@lru_cache(maxsize=1)
def catalog() -> Catalog:
    with open(ROOT / "config" / "features.yaml", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return Catalog(raw["target"], raw["weight"], tuple(raw["proibidas"]), raw["categoricas"],
                   raw["numericas"], raw["conjuntos"])


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    if col not in df:
        return pd.Series(np.nan, index=df.index, dtype="float64")
    return pd.to_numeric(df[col], errors="coerce").astype("float64")


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    """Deriva as features do catálogo a partir das colunas brutas da base analítica."""
    out = pd.DataFrame(index=df.index)
    passthrough = [c for c in catalog().numericas if catalog().numericas[c].get("derivada") is not True]
    for c in passthrough:
        out[c] = _num(df, c)

    # Porte da escola: log suaviza a cauda longa (escolas com 5 a 500+ inscritos no 2º ano).
    out["escola_log_inscritos_t"] = np.log1p(_num(df, "escola_inscritos_t"))
    out["censo22_log_densidade"] = np.log1p(_num(df, "censo22_densidade"))
    out["log_pib_per_capita_t1"] = np.log(_num(df, "pib_per_capita_t1").where(lambda s: s > 0))

    for c in catalog().categoricas:
        out[c] = df[c].astype("object").where(df[c].notna(), np.nan) if c in df else np.nan
    return out


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Primeira etapa do Pipeline: base analítica -> colunas do catálogo do conjunto escolhido."""

    def __init__(self, conjunto: str = "completo"):
        self.conjunto = conjunto

    def fit(self, X: pd.DataFrame, y=None):
        num, cat = catalog().features(self.conjunto)
        self.numeric_features_ = num
        self.categorical_features_ = cat
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        proibidas = set(catalog().proibidas)
        feats = engineer(X)[self.numeric_features_ + self.categorical_features_]
        assert not proibidas & set(feats.columns), "feature proibida no conjunto"
        return feats

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.numeric_features_ + self.categorical_features_, dtype=object)
