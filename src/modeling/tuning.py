"""Busca de hiperparâmetros (Optuna/TPE) com validação cruzada AGRUPADA por município.

Objetivo: log loss ponderada média nas dobras de validação (regra de pontuação própria: premia
probabilidades bem calibradas, não só ordenação). Poda (MedianPruner) interrompe configurações
ruins já nas primeiras dobras. O espaço de busca privilegia regularização (folhas mínimas,
L2, subamostragem) porque o risco principal aqui é decorar o contexto de municípios grandes.
"""

from __future__ import annotations

import logging

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import log_loss, roc_auc_score

from src.modeling.splits import cv_grupos
from src.preprocessing.pipeline import build_pipeline

log = logging.getLogger(__name__)


def espaco_lgbm(trial: optuna.Trial) -> dict:
    return {
        "n_estimators": trial.suggest_int("n_estimators", 200, 900, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 7, 63, log=True),
        "min_child_weight": trial.suggest_float("min_child_weight", 5.0, 500.0, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 30.0, log=True),
        "min_split_gain": trial.suggest_float("min_split_gain", 0.0, 0.5),
    }


def tune_lgbm(df: pd.DataFrame, target: str, weight: str, group: str, conjunto: str, n_trials: int,
              folds: int, seed: int) -> tuple[dict, pd.DataFrame]:
    X, y, w, g = df, df[target].to_numpy(), df[weight].to_numpy(), df[group].to_numpy()
    splits = list(cv_grupos(folds, seed).split(X, y, g))

    def objective(trial: optuna.Trial) -> float:
        params = espaco_lgbm(trial)
        losses, aucs = [], []
        for k, (tr, va) in enumerate(splits):
            pipe = build_pipeline("lgbm", conjunto, params, seed)
            pipe.fit(X.iloc[tr], y[tr], model__sample_weight=w[tr])
            p = pipe.predict_proba(X.iloc[va])[:, 1]
            losses.append(log_loss(y[va], p, sample_weight=w[va]))
            aucs.append(roc_auc_score(y[va], p, sample_weight=w[va]))
            trial.report(float(np.mean(losses)), k)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("auc", float(np.mean(aucs)))
        return float(np.mean(losses))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=seed),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
                                study_name=f"lgbm-{conjunto}")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=False)
    hist = study.trials_dataframe(attrs=("number", "value", "params", "user_attrs", "state"))
    log.info("melhor log loss %.4f | params %s", study.best_value, study.best_params)
    return study.best_params, hist
