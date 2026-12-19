"""Fonte única de configuração: config/settings.yaml (versionado) + .env (local, não versionado)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _load_dotenv(path: Path) -> None:
    """Carrega KEY=VALUE do .env sem sobrescrever o ambiente (sem dependência extra)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip())


@dataclass(frozen=True)
class Settings:
    raw: dict[str, Any]

    def __getitem__(self, key: str) -> Any:
        return self.raw[key]

    @property
    def seed(self) -> int:
        return int(self.raw["project"]["seed"])

    def path(self, name: str) -> Path:
        p = ROOT / self.raw["paths"][name]
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def gcp_project(self) -> str:
        project = os.environ.get("ALFAB_GCP_PROJECT")
        if not project:
            raise RuntimeError(
                "Defina ALFAB_GCP_PROJECT no .env (projeto GCP com a Gold da Fase 2). "
                "Sem nuvem, use os Parquet já extraídos em data/raw."
            )
        return project


@lru_cache(maxsize=1)
def settings() -> Settings:
    _load_dotenv(ROOT / ".env")
    with open(ROOT / "config" / "settings.yaml", encoding="utf-8") as fh:
        return Settings(yaml.safe_load(fh))
