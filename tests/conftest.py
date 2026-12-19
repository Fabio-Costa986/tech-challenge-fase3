"""Fixtures sintéticas: os testes rodam sem nuvem e sem os dados reais."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def base_aluno_sintetica() -> pd.DataFrame:
    rng = np.random.default_rng(0)
    n_mun, por_mun = 40, 60
    n = n_mun * por_mun
    mun = np.repeat([f"{2900000 + i:07d}" for i in range(n_mun)], por_mun)
    contexto = np.repeat(rng.normal(0, 1, n_mun), por_mun)
    hist = 50 + 15 * contexto + rng.normal(0, 5, n)
    logit = -0.1 - 0.9 * contexto + rng.normal(0, 1, n)
    df = pd.DataFrame({
        "ano": 2024,
        "id_escola": [f"E{i}" for i in range(n)],
        "n_alunos": rng.integers(1, 40, n),
        "id_municipio": mun,
        "sigla_uf": np.where(contexto > 0, "SC", "BA"),
        "regiao": np.where(contexto > 0, "Sul", "Nordeste"),
        "rede_canonica": rng.choice(["municipal", "estadual"], n, p=[0.85, 0.15]),
        "caderno": rng.choice(["1", "2"], n),
        "peso_aluno": rng.uniform(0.8, 1.5, n),
        "nao_alfabetizado": (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype("int8"),
        "escola_inscritos_t": rng.integers(5, 200, n),
        "rede_prop_matricula_escola_rural": rng.uniform(0, 1, n),
        "hist_mun_taxa_t1": np.clip(hist, 0, 100),
        "idhm": 0.65 + 0.05 * contexto,
        "rede_indice_infraestrutura": rng.uniform(0.3, 1, n),
        "pib_per_capita_t1": rng.lognormal(10, 0.5, n),
    })
    df.loc[rng.choice(n, 200, replace=False), "hist_mun_taxa_t1"] = np.nan  # municípios sem histórico
    return df
