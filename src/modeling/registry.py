"""Registro local de execuções: modelo + metadados suficientes para reproduzir o resultado."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from src.config import ROOT, settings

LIBS = ["scikit-learn", "lightgbm", "pandas", "numpy", "shap", "optuna"]


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:
        return "sem-git"


def new_run_id(prefix: str) -> str:
    return f"{prefix}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}-{_git_sha()}"


def _jsonable(o: Any):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def write_json(obj: Any, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_jsonable), encoding="utf-8")
    return path


def save_run(experimento: str, run_id: str, model: Any, meta: dict) -> Path:
    s = settings()
    d = s.path("models") / experimento / run_id
    d.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, d / "model.joblib", compress=3)
    manifest = s.path("raw") / "_manifest.json"
    man = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {}
    meta = {
        "run_id": run_id,
        "experimento": experimento,
        "criado_em": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": _git_sha(),
        "seed": s.seed,
        "python": platform.python_version(),
        "bibliotecas": {lib: version(lib) for lib in LIBS},
        "dados": {k: v.get("file_sha256") for k, v in man.items() if isinstance(v, dict) and "file_sha256" in v},
        # Linhagem até a origem: impressão digital das tabelas no BigQuery e _run_id da Fase 2 (gold/silver).
        "linhagem": {k: {"fontes": v.get("fontes"), "fase2_run_id": v.get("linhagem_fase2")}
                     for k, v in man.items() if isinstance(v, dict) and "fontes" in v},
        **meta,
    }
    write_json(meta, d / "metadata.json")
    # ponteiro do último modelo aprovado do experimento (consumido pelo app e pelo scoring)
    (s.path("models") / experimento / "LATEST").write_text(run_id, encoding="utf-8")
    return d


def load_latest(experimento: str):
    s = settings()
    run_id = (s.path("models") / experimento / "LATEST").read_text(encoding="utf-8").strip()
    d = s.path("models") / experimento / run_id
    meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
    return joblib.load(d / "model.joblib"), meta
