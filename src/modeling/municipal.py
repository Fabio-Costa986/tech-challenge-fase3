"""Risco municipal de NÃO atingir a meta pactuada em t+1 (rede municipal).

Desenho (ADR-004):
  * Regressão da taxa em t+1 a partir do que se sabe em t. A META NÃO É FEATURE (ADR-009 da Fase 2):
    ela entra só depois, como limiar de decisão: P(taxa_t+1 < meta_t+1).
  * Incerteza heterocedástica: o resultado de um município com 30 alunos oscila muito mais do que o
    de uma capital. Modelamos sigma(x)^2 = a + b / n_avaliados a partir dos resíduos fora-da-dobra.
  * Distribuição preditiva conformal: quantis empíricos dos resíduos normalizados OOF (sem supor
    normalidade). Intervalos de 80%; a cobertura é conferida fora da amostra que calibra o intervalo
    (validação cruzada por região imediata) e por região.
  * Validação espacial: dobras por REGIÃO IMEDIATA (IBGE), para que vizinhos não vazem informação.
  * Backtest honesto: features de 2023 -> P(não atingir meta 2024) comparada ao status REAL de 2024, ao lado
    de referências na mesma régua (classe majoritária, taxa-base, persistência e o modelo não campeão).
  * Inferência: features de 2024 -> previsão 2025 (resultado ainda não publicado no grão municipal).
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, mean_absolute_error, r2_score, roc_auc_score

from src.config import settings
from src.data.build import load_processed
from src.modeling.registry import new_run_id, save_run, write_json
from src.preprocessing.pipeline import build_regression_pipeline
from src.visualization import plots as P
from src.visualization import theme as T

log = logging.getLogger(__name__)

NUM = [
    "taxa_t", "media_portugues_t", "log_alunos_avaliados_t", "proficiencia_media_t",
    "rede_n_escolas_ai", "rede_matriculas_por_escola", "rede_prop_matricula_escola_rural", "rede_prop_integral",
    "rede_alunos_por_turma", "rede_alunos_por_docente", "rede_indice_infraestrutura",
    "rede_prop_biblioteca_ou_sala_leitura", "rede_prop_internet_aprendizagem", "rede_prop_esgoto_rede_publica",
    "rede_prop_material_pedagogico_infantil", "rede_prop_pretos_pardos_indigenas", "rede_prop_transporte_publico",
    "inep_distorcao_idade_serie_t1", "inep_aprovacao_1_ano_t1", "inep_docentes_superior_t1",
    "inep_adequacao_docente_g1_t1", "inep_regularidade_docente_baixa_t1", "inep_horas_aula_diarias_t1",
    "log_pib_per_capita_t1", "fundeb_invest_por_aluno_t1", "fundeb_desp_professor_por_aluno_t1",
    "idhm", "idhm_e", "idhm_r", "indice_gini", "prop_pobreza_criancas", "atlas_freq_escola_4_5",
    "censo22_alfabetizacao_15_mais", "censo22_log_densidade", "censo22_prop_indigena",
    "capital_uf", "amazonia_legal",
]
CAT = ["regiao", "sigla_uf"]
# Contexto sem desempenho passado (para o índice de desvio positivo): exclui tudo que termina em _t.
ESTRUTURAIS = [f for f in NUM if not f.endswith("_t")]
RISCO_FAIXAS = [(0.25, "baixo"), (0.50, "moderado"), (0.75, "alto"), (1.01, "critico")]


def preparar(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["log_alunos_avaliados_t"] = np.log1p(d["alunos_avaliados_t"].astype(float))
    d["log_pib_per_capita_t1"] = np.log(d["pib_per_capita_t1"].astype(float).where(lambda s: s > 0))
    d["censo22_log_densidade"] = np.log1p(d["censo22_densidade"].astype(float))
    for c in CAT:
        d[c] = d[c].astype("object")
    return d


def dobras_espaciais(grupos: pd.Series, k: int, seed: int):
    uniq = grupos.dropna().unique()
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    for parte in np.array_split(uniq, k):
        va = grupos.isin(parte).to_numpy()
        yield np.where(~va)[0], np.where(va)[0]


def oof_regressao(df, y, modelo, num, folds, repeats, seed, grupo="regiao_imediata"):
    preds = np.zeros((repeats, len(df)))
    for r in range(repeats):
        for tr, va in dobras_espaciais(df[grupo], folds, seed + r):
            if modelo == "persistencia":
                preds[r, va] = df["taxa_t"].to_numpy()[va]
                continue
            pipe = build_regression_pipeline(num, CAT, modelo, seed=seed)
            pipe.fit(df.iloc[tr][num + CAT], y[tr])
            preds[r, va] = pipe.predict(df.iloc[va][num + CAT])
    return preds.mean(axis=0)


def sigma_hetero(resid: np.ndarray, n: np.ndarray) -> tuple[float, float]:
    """Ajusta resid^2 ~ a + b/n por mínimos quadrados não negativos."""
    from scipy.optimize import nnls
    A = np.column_stack([np.ones(len(n)), 1.0 / np.maximum(_n_valido(n), 1)])
    (a, b), _ = nnls(A, resid**2)
    return float(a), float(b)


def _n_valido(n) -> np.ndarray:
    """n de avaliados para a incerteza; ausente -> mediana (conservador para o município típico)."""
    n = np.asarray(n, dtype=float)
    return np.where(np.isfinite(n) & (n > 0), n, np.nanmedian(n))


def desvio_encolhido(taxa: np.ndarray, esperado: np.ndarray, n: np.ndarray) -> np.ndarray:
    """Desvio (taxa - esperado) com encolhimento bayesiano empírico.

    Um município com 6 avaliados e taxa 100% não é um "desvio positivo": é ruído amostral. A variância
    amostral de uma taxa em p.p. é ~ p(1-p)/n * 100^2, com p = taxa esperada (a observada perto de
    100% subestimaria o ruído); a variância do desvio verdadeiro entre municípios
    (tau^2) é a variância observada menos a média da amostral. Cada desvio é multiplicado por
    tau^2 / (tau^2 + s_i^2): perto de 1 para municípios grandes, perto de 0 para os muito pequenos."""
    d = taxa - esperado
    pq = np.clip(esperado / 100, 0.02, 0.98)  # variância sob a hipótese nula (taxa = esperada)
    s2 = pq * (1 - pq) / np.maximum(n, 1) * 1e4
    ok = np.isfinite(d) & np.isfinite(s2)
    tau2 = max(np.nanvar(d[ok]) - np.nanmean(s2[ok]), 1e-6)
    return d * tau2 / (tau2 + s2)


def _sigma(a, b, n):
    return np.sqrt(a + b / np.maximum(_n_valido(n), 1))


def p_abaixo(meta, yhat, sig, z_oof):
    """P(Y < meta) pela distribuição empírica dos resíduos normalizados OOF."""
    zc = (np.asarray(meta, float) - yhat) / sig
    zs = np.sort(z_oof)
    return np.searchsorted(zs, zc, side="left") / len(zs)


def p_meta_por_residuos(y: np.ndarray, yhat: np.ndarray, n: np.ndarray, idx: np.ndarray, meta) -> np.ndarray:
    """P(não atingir a meta) para os municípios `idx` com a receita do radar (sigma heterocedástico e quantis
    empíricos de z) aplicada a uma previsão qualquer. Põe referências e campeão na MESMA régua."""
    resid = y - yhat
    a, b = sigma_hetero(resid, n)
    sig = _sigma(a, b, n)
    return p_abaixo(meta, yhat[idx], sig[idx], resid / sig)


def cobertura_validacao_cruzada(resid: np.ndarray, n: np.ndarray, grupos: pd.Series, alpha: float, folds: int,
                                seed: int) -> np.ndarray:
    """Cobertura do intervalo conformal conferida fora da amostra que o calibra.

    Com os mesmos resíduos que definem os quantis, a cobertura é 1 - alpha por construção. Aqui, para cada
    dobra espacial, sigma (a, b) e os quantis de z são ajustados nas outras dobras, e o intervalo é conferido
    na dobra deixada de fora. Devolve, por município, 1 se o intervalo cobriu, 0 se não, NaN se não avaliado."""
    n = _n_valido(n)  # a mesma imputação de n em todas as dobras
    cobre = np.full(len(resid), np.nan)
    for tr, va in dobras_espaciais(grupos, folds, seed):
        a, b = sigma_hetero(resid[tr], n[tr])
        lo, hi = np.quantile(resid[tr] / _sigma(a, b, n[tr]), [alpha / 2, 1 - alpha / 2])
        z_va = resid[va] / _sigma(a, b, n[va])
        cobre[va] = (z_va >= lo) & (z_va <= hi)
    return cobre


def faixa_risco(p: np.ndarray) -> np.ndarray:
    out = np.empty(len(p), dtype=object)
    for i, v in enumerate(p):
        out[i] = next(nome for lim, nome in RISCO_FAIXAS if v < lim) if not np.isnan(v) else None
    return out


def run() -> dict:
    s = settings()
    cfg, seed = s["municipio"], s.seed
    rep, fig_dir = s.path("reports"), s.path("figures")
    base = preparar(load_processed("base_municipio"))  # já traz nome, região imediata e centróide

    treino = base[(base["ano"] == cfg["ano_features_treino"]) & base["taxa_t_mais_1"].notna()].reset_index(drop=True)
    y = treino["taxa_t_mais_1"].to_numpy(dtype=float)
    log.info("municipal: %d municípios com t=2023 e alvo 2024", len(treino))

    oof = {m: oof_regressao(treino, y, m, NUM, cfg["cv_folds"], cfg["cv_repeats"], seed)
           for m in ("persistencia", "ridge", "lgbm")}
    reg = {}
    for m, p in oof.items():
        reg[m] = {"mae": mean_absolute_error(y, p), "rmse": float(np.sqrt(np.mean((y - p) ** 2))),
                  "r2": r2_score(y, p)}
    for m in ("ridge", "lgbm"):
        reg[m]["skill_mae_vs_persistencia"] = 1 - reg[m]["mae"] / reg["persistencia"]["mae"]
    campeao = min(("ridge", "lgbm"), key=lambda m: reg[m]["mae"])
    log.info("regressão OOF: %s | campeão %s", {k: round(v["mae"], 2) for k, v in reg.items()}, campeao)

    # ---- incerteza e backtest de P(não atingir meta 2024)
    yhat = oof[campeao]
    n = treino["alunos_avaliados_t"].to_numpy(dtype=float)
    resid = y - yhat
    a, b = sigma_hetero(resid, n)
    sig = _sigma(a, b, n)
    z = resid / sig
    # Resíduos normalizados OOF: a distribuição empírica que dá P(não atingir). Salvos para que a validação do
    # radar (src/evaluation/radar_2025.py) recalcule o risco com exatamente a mesma regra.
    pd.DataFrame({"id_municipio": treino["id_municipio"].astype(str), "z": z}).to_csv(
        rep / "municipio_residuos_oof.csv", index=False)
    q_lo, q_hi = np.quantile(z, [cfg["alpha_conformal"] / 2, 1 - cfg["alpha_conformal"] / 2])
    # Na mesma amostra que define os quantis, a cobertura é 1 - alpha por construção: só confere a conta.
    cobertura = float(np.mean((y >= yhat + q_lo * sig) & (y <= yhat + q_hi * sig)))
    cobre = cobertura_validacao_cruzada(resid, n, treino["regiao_imediata"], cfg["alpha_conformal"],
                                        cfg["cv_folds"], seed)
    cobertura_regiao = {str(k): float(v) for k, v in
                        pd.Series(cobre).groupby(treino["regiao"].to_numpy()).mean().items()}

    bt = treino[treino["meta_t_mais_1"].notna() & treino["status_meta_t_mais_1"].isin(["ATINGIU", "NAO_ATINGIU"])]
    idx = bt.index.to_numpy()
    # Leave-one-out da distribuição de z não muda nada material com n~5 mil; mantemos z global OOF.
    p_miss_bt = p_abaixo(bt["meta_t_mais_1"], yhat[idx], sig[idx], z)
    y_miss = (bt["status_meta_t_mais_1"] == "NAO_ATINGIU").astype(int).to_numpy()
    p_ingenuo = (bt["taxa_t"].to_numpy() < bt["meta_t_mais_1"].to_numpy()).astype(float)
    backtest = {
        "n": len(bt), "taxa_nao_atingiu_real": float(y_miss.mean()),
        "roc_auc": roc_auc_score(y_miss, p_miss_bt), "brier": brier_score_loss(y_miss, p_miss_bt),
        "brier_regra_ingenua": brier_score_loss(y_miss, p_ingenuo),
        "acuracia_p50": float(np.mean((p_miss_bt >= 0.5) == y_miss)),
        "acuracia_regra_ingenua": float(np.mean(p_ingenuo == y_miss)),
        "cobertura_intervalo_80_mesma_amostra": cobertura,
        "cobertura_intervalo_80_validacao_cruzada": float(np.nanmean(cobre)),
        "previsto_nao_atingir_medio": float(p_miss_bt.mean()),
    }
    log.info("backtest meta 2024: %s", {k: round(v, 3) for k, v in backtest.items()})

    # Referências na mesma amostra e na mesma régua. "maioria": todos recebem a classe mais comum (acurácia) ou a
    # taxa-base observada (Brier; levemente otimista, pois a taxa de 2024 não era conhecida em 2023). As demais
    # regressões (persistência = taxa_t; o modelo não campeão) passam pela MESMA receita de incerteza do radar.
    taxa_base = float(y_miss.mean())
    referencias = {"maioria": {"acuracia": max(taxa_base, 1 - taxa_base),
                               "brier_taxa_base": brier_score_loss(y_miss, np.full(len(y_miss), taxa_base))}}
    for m in (m for m in oof if m != campeao):
        p_ref = p_meta_por_residuos(y, oof[m], n, idx, bt["meta_t_mais_1"].to_numpy(dtype=float))
        referencias[m] = {"roc_auc": roc_auc_score(y_miss, p_ref), "brier": brier_score_loss(y_miss, p_ref),
                          "acuracia_p50": float(np.mean((p_ref >= 0.5) == y_miss))}
    log.info("referências do backtest: %s", referencias)

    # ---- ajuste final e inferência 2025
    final = build_regression_pipeline(NUM, CAT, campeao, seed=seed).fit(treino[NUM + CAT], y)
    inf = base[base["ano"] == cfg["ano_features_inferencia"]].reset_index(drop=True)
    yh = final.predict(inf[NUM + CAT])
    sg = _sigma(a, b, inf["alunos_avaliados_t"].to_numpy(dtype=float))
    inf["taxa_prevista_t_mais_1"] = np.clip(yh, 0, 100)
    inf["ic80_inf"] = np.clip(yh + q_lo * sg, 0, 100)
    inf["ic80_sup"] = np.clip(yh + q_hi * sg, 0, 100)
    inf["p_nao_atingir_meta"] = np.where(inf["meta_t_mais_1"].notna(),
                                         p_abaixo(inf["meta_t_mais_1"].fillna(0), yh, sg, z), np.nan)
    inf["faixa_risco"] = faixa_risco(inf["p_nao_atingir_meta"].to_numpy())

    # ---- desvio positivo: desempenho acima do esperado pelo CONTEXTO (sem histórico)
    estr = [f for f in NUM if f in ESTRUTURAIS]
    ctx = base[base["ano"] == cfg["ano_features_inferencia"]].reset_index(drop=True)
    esperado = oof_regressao(ctx, ctx["taxa_t"].to_numpy(float), "lgbm", estr, cfg["cv_folds"], 2, seed)
    inf["taxa_esperada_contexto"] = esperado
    inf["desvio_positivo_pp"] = desvio_encolhido(inf["taxa_t"].to_numpy(float), esperado,
                                                 inf["alunos_avaliados_t"].to_numpy(float))

    cols = ["id_municipio", "nome_municipio", "sigla_uf", "regiao", "lat", "lon", "alunos_avaliados_t", "taxa_t",
            "taxa_esperada_contexto", "desvio_positivo_pp", "taxa_prevista_t_mais_1", "ic80_inf", "ic80_sup",
            "meta_t_mais_1", "p_nao_atingir_meta", "faixa_risco"]
    out = inf[cols].rename(columns={"taxa_t": "taxa_2024", "taxa_prevista_t_mais_1": "taxa_prevista_2025",
                                    "meta_t_mais_1": "meta_2025", "alunos_avaliados_t": "alunos_avaliados_2024"})
    out = out.sort_values("p_nao_atingir_meta", ascending=False)
    out.to_csv(rep / "risco_municipios_2025.csv", index=False, encoding="utf-8")

    resumo_faixas = out["faixa_risco"].value_counts().to_dict()
    run_id = new_run_id("municipio")
    summary = {"run_id": run_id, "n_treino": len(treino), "regressao_oof": reg, "campeao": campeao,
               "sigma": {"a": a, "b": b}, "quantis_z": [float(q_lo), float(q_hi)], "backtest_meta_2024": backtest,
               "backtest_referencias": referencias, "cobertura_intervalo_80_por_regiao": cobertura_regiao,
               "inferencia_2025": {"n": len(out), "faixas": resumo_faixas,
                                   "p_medio_nao_atingir": float(out["p_nao_atingir_meta"].mean())}}
    write_json(summary, rep / "metricas_municipio.json")
    save_run("municipio", run_id, final, {"features": NUM + CAT, "sigma": {"a": a, "b": b},
                                          "quantis_z": [float(q_lo), float(q_hi)], "backtest": backtest})
    _figuras(y, oof, campeao, y_miss, p_miss_bt, out, fig_dir)
    return summary


def _figuras(y, oof, campeao, y_miss, p_bt, out, fig_dir):
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve

    fonte = "Gold Fase 2 (INEP), Censo Escolar, IBGE, PNUD. Validação por regiões imediatas."
    fig, ax = plt.subplots(figsize=(T.FIG_WIDTH["half"], 4.6))
    ax.scatter(oof[campeao], y, s=8, color=T.CATEGORICAL[0], alpha=0.35, linewidths=0)
    ax.plot([0, 100], [0, 100], color=T.NEUTRAL, ls="--", lw=1)
    ax.set(xlabel="taxa prevista 2024 (OOF, %)", ylabel="taxa observada 2024 (%)", xlim=(0, 100), ylim=(0, 100))
    ax.set_title("Previsto x observado por município")
    P.salvar(fig, fig_dir / "municipio_previsto_observado.png", fonte)

    obs, prev = calibration_curve(y_miss, p_bt, n_bins=10, strategy="quantile")
    fig, _ = P.curva_calibracao({campeao: (prev, obs)}, "Backtest: P(não atingir meta 2024)",
                                "probabilidade prevista com dados de 2023 x desfecho real")
    P.salvar(fig, fig_dir / "municipio_backtest_meta.png", fonte)

    d = out.dropna(subset=["p_nao_atingir_meta", "lat"])
    fig, _ = P.dispersao_territorial(d, "p_nao_atingir_meta", "Risco de não atingir a meta de 2025",
                                     "probabilidade por município (rede municipal)", cmap=T.CMAP_SEQ,
                                     cbar_label="P(não atingir)", s=5)
    P.salvar(fig, fig_dir / "municipio_mapa_risco_2025.png", fonte)

    d = out.dropna(subset=["desvio_positivo_pp", "lat"])
    lim = float(np.nanpercentile(np.abs(d["desvio_positivo_pp"]), 95))
    fig, ax = P.dispersao_territorial(d.assign(dv=d["desvio_positivo_pp"].clip(-lim, lim)), "dv",
                                      "Desempenho acima ou abaixo do esperado pelo contexto",
                                      "taxa 2024 menos a esperada pelo contexto (p.p., encolhido pelo nº de avaliados)",
                                      cmap=T.CMAP_DIV.reversed(), cbar_label="p.p.", s=5)
    for coll in ax.collections:
        coll.set_clim(-lim, lim)
    P.salvar(fig, fig_dir / "municipio_mapa_desvio_positivo.png", fonte)
