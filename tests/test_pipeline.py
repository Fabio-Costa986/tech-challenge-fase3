"""Pipeline de ponta a ponta em dados sintéticos: treina, prevê, aguenta categoria nova e ausências."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from src.evaluation import metrics as M
from src.modeling.calibration import CalibratedPipeline, fit_isotonic
from src.preprocessing.features import engineer
from src.preprocessing.pipeline import build_pipeline


@pytest.mark.parametrize("modelo", ["dummy", "logreg", "lgbm"])
def test_pipeline_treina_e_preve(base_aluno_sintetica, modelo):
    df = base_aluno_sintetica
    pipe = build_pipeline(modelo, "completo", {"n_estimators": 30} if modelo == "lgbm" else None)
    kw = {} if modelo == "dummy" else {"model__sample_weight": df["peso_aluno"].to_numpy()}
    pipe.fit(df, df["nao_alfabetizado"], **kw)
    p = pipe.predict_proba(df)[:, 1]
    assert p.shape == (len(df),) and np.all((p >= 0) & (p <= 1))
    if modelo != "dummy":
        assert roc_auc_score(df["nao_alfabetizado"], p) > 0.6  # há sinal no contexto sintético


def test_pipeline_aceita_uf_nunca_vista_e_coluna_toda_nula(base_aluno_sintetica):
    df = base_aluno_sintetica
    pipe = build_pipeline("logreg", "completo").fit(df, df["nao_alfabetizado"])
    novo = df.head(50).assign(sigla_uf="SP", hist_mun_taxa_t1=np.nan)
    assert np.isfinite(pipe.predict_proba(novo)).all()


def test_engineer_deriva_logs(base_aluno_sintetica):
    f = engineer(base_aluno_sintetica)
    assert np.allclose(f["escola_log_inscritos_t"], np.log1p(base_aluno_sintetica["escola_inscritos_t"]))
    assert f["log_pib_per_capita_t1"].notna().all()
    # colunas do catálogo ausentes na entrada viram NaN (tratadas pelo imputador), não erro
    assert f["inep_docentes_superior_t1"].isna().all()


def test_calibrador_isotonico_monotonico():
    rng = np.random.default_rng(1)
    p = rng.uniform(size=5000)
    y = (rng.uniform(size=5000) < p**2).astype(int)
    iso = fit_isotonic(p, y, np.ones_like(p))
    grid = np.linspace(0, 1, 50)
    assert np.all(np.diff(iso.predict(grid)) >= -1e-12)
    assert M.ece(y, iso.predict(p), np.ones_like(p)) < M.ece(y, p, np.ones_like(p))


def test_calibrated_pipeline_repassa_probabilidades(base_aluno_sintetica):
    df = base_aluno_sintetica
    pipe = build_pipeline("logreg", "completo").fit(df, df["nao_alfabetizado"])
    cal = CalibratedPipeline(pipe, None)
    assert np.allclose(cal.predict_proba(df)[:, 1], np.clip(pipe.predict_proba(df)[:, 1], 1e-6, 1 - 1e-6))
