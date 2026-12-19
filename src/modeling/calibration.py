"""Calibração pós-treino com regressão isotônica ajustada em predições FORA-DA-DOBRA (OOF).

Ajustar o calibrador nas predições do próprio treino reintroduziria otimismo (vazamento).
Com OOF, cada predição usada para calibrar veio de um modelo que não viu aquele município.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.isotonic import IsotonicRegression


class CalibratedPipeline(BaseEstimator, ClassifierMixin):
    """Pipeline treinado + calibrador isotônico. Recebe a base analítica crua."""

    def __init__(self, pipeline, calibrator: IsotonicRegression | None = None):
        self.pipeline = pipeline
        self.calibrator = calibrator

    @property
    def classes_(self):
        return self.pipeline.classes_

    def fit(self, X, y, **fit_params):
        self.pipeline.fit(X, y, **fit_params)
        return self

    def predict_proba(self, X):
        p = self.pipeline.predict_proba(X)[:, 1]
        if self.calibrator is not None:
            p = self.calibrator.predict(p)
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return np.column_stack([1 - p, p])

    def predict(self, X, limiar: float = 0.5):
        return (self.predict_proba(X)[:, 1] >= limiar).astype(int)


def fit_isotonic(p_oof: np.ndarray, y: np.ndarray, w: np.ndarray) -> IsotonicRegression:
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(p_oof, y, sample_weight=w)
    return iso
