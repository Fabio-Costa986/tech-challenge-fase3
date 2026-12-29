"""Treino e validação do modelo de aluno: P(não alfabetizado | escola, município, histórico t-1).

Desenho experimental (docs/adr/ADR-002 e ADR-003):
  1. Ano de modelagem 2024 (único com histórico t-1). Teste final = 20% dos MUNICÍPIOS, intocado
     até o fim. Toda decisão (hiperparâmetros, limiar, calibração) usa só o treino.
  2. Busca de hiperparâmetros (Optuna) em amostra de municípios do treino, CV agrupada.
  3. CV agrupada 5 dobras no treino completo: baseline (prior), regressão logística, LightGBM.
     Produz predições OOF (para limiar e calibração) e o gap treino x validação (overfitting).
  4. Ajuste final no treino, avaliação única no teste com IC por bootstrap de municípios. No mesmo teste,
     o teto de referência: a AUC de um oráculo que conhece a taxa real do município e da escola.
  5. Ablação (sem histórico, com limiar também tirado das predições OOF do treino) e teste temporal
     (treina 2023 -> testa 2024, conjunto estrutural).
  6. Equidade: desempenho e calibração por região, rede, localização e área diferenciada.
  7. Decisão: matriz de confusão no limiar operacional e tabela de limiares por capacidade
     (limiares calculados nas predições OOF do treino, aplicados ao teste).
"""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from src.config import settings
from src.data.build import load_processed
from src.evaluation import metrics as M
from src.modeling.calibration import CalibratedPipeline, fit_isotonic
from src.modeling.registry import new_run_id, save_run, write_json
from src.modeling.splits import amostra_grupos, assert_disjuntos, cv_grupos, recorte_aluno
from src.modeling.tuning import tune_lgbm
from src.preprocessing.features import catalog
from src.preprocessing.pipeline import build_pipeline
from src.visualization import plots as P
from src.visualization import theme as T

log = logging.getLogger(__name__)

SUBGRUPOS = ["regiao", "rede_canonica", "capital_uf", "amazonia_legal", "porte_escola"]
CAPACIDADES = (0.10, 0.20, 0.30, 0.40, 0.50)


def _xyw(df: pd.DataFrame):
    c = catalog()
    return df, df[c.target].to_numpy(), df[c.weight].to_numpy(dtype="float64")


def _fit(modelo: str, conjunto: str, params: dict | None, X, y, w, seed: int):
    pipe = build_pipeline(modelo, conjunto, params, seed)
    if modelo == "dummy":
        return pipe.fit(X, y)
    return pipe.fit(X, y, model__sample_weight=w)


def cv_oof(modelo: str, conjunto: str, params: dict | None, df: pd.DataFrame, group: str, folds: int,
           seed: int) -> tuple[np.ndarray, pd.DataFrame]:
    """CV agrupada: predições OOF + métricas por dobra em treino e validação."""
    X, y, w = _xyw(df)
    oof = np.full(len(df), np.nan)
    rows = []
    for k, (tr, va) in enumerate(cv_grupos(folds, seed).split(X, y, df[group])):
        assert_disjuntos(df, tr, va, group)
        t0 = time.time()
        pipe = _fit(modelo, conjunto, params, X.iloc[tr], y[tr], w[tr], seed)
        oof[va] = pipe.predict_proba(X.iloc[va])[:, 1]
        # AUC de treino numa amostra (custo) para medir o gap de generalização
        rng = np.random.default_rng(seed + k)
        sub = rng.choice(tr, size=min(len(tr), 200_000), replace=False)
        p_tr = pipe.predict_proba(X.iloc[sub])[:, 1]
        rows.append({
            "modelo": modelo, "conjunto": conjunto, "dobra": k,
            "auc_treino": roc_auc_score(y[sub], p_tr, sample_weight=w[sub]) if modelo != "dummy" else 0.5,
            "auc_validacao": roc_auc_score(y[va], oof[va], sample_weight=w[va]) if modelo != "dummy" else 0.5,
            "segundos": round(time.time() - t0, 1),
        })
        log.info("  %s/%s dobra %d  AUC val %.4f  (%.0fs)", modelo, conjunto, k, rows[-1]["auc_validacao"],
                 rows[-1]["segundos"])
    return oof, pd.DataFrame(rows)


def run(n_trials: int | None = None, skip_tuning: bool = False) -> dict:
    s = settings()
    cfg = s["aluno"]
    seed, group, cap = s.seed, cfg["group"], cfg["capacidade_intervencao"]
    rep_dir, fig_dir = s.path("reports"), s.path("figures")
    run_id = new_run_id("aluno")
    c = catalog()

    base = load_processed("base_aluno")
    df, tr_idx, te_idx = recorte_aluno(base, cfg, c.target, seed)
    train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
    split_info = {
        "ano": cfg["ano_modelagem"], "alunos_treino": int(train["n_alunos"].sum()),
        "alunos_teste": int(test["n_alunos"].sum()), "linhas_treino": len(train), "linhas_teste": len(test),
        "municipios_treino": int(train[group].nunique()), "municipios_teste": int(test[group].nunique()),
        "prevalencia_treino": float(np.average(train[c.target], weights=train[c.weight])),
        "prevalencia_teste": float(np.average(test[c.target], weights=test[c.weight])),
    }
    log.info("split: %s", split_info)
    write_json(sorted(test[group].astype(str).unique().tolist()), rep_dir / "split_municipios_teste.json")

    # ------------------------------------------------------------ 1. tuning
    salvos = rep_dir / "lgbm_best_params.json"
    if skip_tuning:
        # reaproveita a busca anterior (mesmo split, mesma semente) se existir; senão, padrões do pipeline
        best_params = json.loads(salvos.read_text(encoding="utf-8")) if salvos.exists() else {}
        log.info("tuning pulado; parâmetros: %s", best_params or "padrão")
    else:
        amostra = amostra_grupos(train, group, cfg["tuning_sample_municipios"], seed)
        log.info("tuning em %d alunos (%d linhas) / %d municípios", amostra["n_alunos"].sum(), len(amostra),
                 amostra[group].nunique())
        best_params, hist = tune_lgbm(amostra, c.target, c.weight, group, "completo",
                                      n_trials or cfg["optuna_trials"], 3, seed)
        hist.to_csv(rep_dir / "tuning_lgbm_trials.csv", index=False)
    write_json(best_params, rep_dir / "lgbm_best_params.json")

    # ------------------------------------------------------------ 2. CV agrupada no treino completo
    candidatos = {"dummy": None, "logreg": {"C": 0.5}, "lgbm": best_params}
    oofs, cv_rows = {}, []
    for nome, params in candidatos.items():
        log.info("CV %s", nome)
        oofs[nome], rows = cv_oof(nome, "completo", params, train, group, cfg["cv_folds"], seed)
        cv_rows.append(rows)
    cv_df = pd.concat(cv_rows)

    _, y_tr, w_tr = _xyw(train)
    # Limiar operacional e calibração decididos SÓ com OOF do treino.
    ece_raw = M.ece(y_tr, oofs["lgbm"], w_tr)
    calibrator = fit_isotonic(oofs["lgbm"], y_tr, w_tr) if ece_raw > 0.015 else None
    oof_cal = calibrator.predict(oofs["lgbm"]) if calibrator is not None else oofs["lgbm"]
    limiar = M.limiar_capacidade(oof_cal, w_tr, cap)
    log.info("ECE OOF bruto %.4f | calibrador: %s | limiar(%.0f%%) %.4f", ece_raw, calibrator is not None,
             100 * cap, limiar)

    # ------------------------------------------------------------ 3. ajuste final + teste
    X_te, y_te, w_te = _xyw(test)
    g_te = test[group].to_numpy()
    modelos, preds = {}, {}
    for nome, params in candidatos.items():
        log.info("ajuste final %s", nome)
        modelos[nome] = _fit(nome, "completo", params, *_xyw(train), seed)
    modelos["lgbm"] = CalibratedPipeline(modelos["lgbm"], calibrator)
    for nome, m in modelos.items():
        preds[nome] = m.predict_proba(X_te)[:, 1]

    lim_por_modelo = {n: M.limiar_capacidade(oofs[n] if n != "lgbm" else oof_cal, w_tr, cap) for n in modelos}
    resultados = {}
    for nome, p in preds.items():
        r = M.classificacao(y_te, p, w_te, lim_por_modelo[nome])
        if nome != "dummy":
            r["roc_auc_ic95"] = M.bootstrap_cluster(y_te, p, w_te, g_te, cfg["bootstrap_reps"], seed)
        resultados[nome] = r
    resultados["lgbm"]["diff_auc_vs_logreg"] = M.bootstrap_cluster(
        y_te, preds["lgbm"], w_te, g_te, cfg["bootstrap_reps"], seed, p_ref=preds["logreg"])

    # Teto no MESMO teste: oráculo que conhece a taxa real do grupo (metrics.auc_oraculo). Sem dado individual
    # do aluno, um modelo de contexto não separa alunos dentro do grupo em que suas features deixam de variar.
    auc_lgbm = resultados["lgbm"]["roc_auc"]
    teto = {}
    for nome, chave in {"municipio": test[group].astype(str),
                        "municipio_rede": test[group].astype(str) + "|" + test["rede_canonica"].astype(str),
                        "escola": test["id_escola"].astype(str)}.items():
        otimista = M.auc_oraculo(y_te, w_te, chave)
        conservador = M.auc_oraculo(y_te, w_te, chave, n=test["n_alunos"].to_numpy(), sem_o_proprio=True)
        teto[nome] = {"auc_com_o_proprio_aluno": otimista, "auc_sem_o_proprio_aluno": conservador,
                      "fracao_capturada_pelo_lgbm": {"teto_otimista": (auc_lgbm - 0.5) / (otimista - 0.5),
                                                     "teto_conservador": (auc_lgbm - 0.5) / (conservador - 0.5)}}
    log.info("teto (oráculo) no teste: %s", {k: round(v["auc_sem_o_proprio_aluno"], 4) for k, v in teto.items()})

    # ------------------------------------------------------------ 4. ablação e teste temporal
    # O limiar da ablação segue a regra do modelo completo: sai das predições OOF do TREINO (CV agrupada do
    # conjunto estrutural), nunca do teste. Tirado do teste, ele acertaria a fração sinalizada por construção e
    # deixaria a comparação de precisão, recall e lift otimista para o modelo sem histórico.
    log.info("ablação: lgbm estrutural (sem histórico)")
    oofs["lgbm_estrutural"], cv_estr = cv_oof("lgbm", "estrutural", best_params, train, group, cfg["cv_folds"],
                                              seed)
    cv_todos = pd.concat([cv_df, cv_estr.assign(modelo="lgbm_estrutural")])
    cv_todos.to_csv(rep_dir / "cv_aluno_dobras.csv", index=False)
    lim_por_modelo["lgbm_estrutural"] = M.limiar_capacidade(oofs["lgbm_estrutural"], w_tr, cap)
    m_estr = _fit("lgbm", "estrutural", best_params, *_xyw(train), seed)
    p_estr = m_estr.predict_proba(X_te)[:, 1]
    resultados["lgbm_estrutural"] = M.classificacao(y_te, p_estr, w_te, lim_por_modelo["lgbm_estrutural"])
    resultados["lgbm_estrutural"]["diff_auc_vs_completo"] = M.bootstrap_cluster(
        y_te, p_estr, w_te, g_te, cfg["bootstrap_reps"], seed, p_ref=preds["lgbm"])

    log.info("teste temporal: estrutural treinado em 2023 -> 2024")
    d23 = base[base["ano"] == cfg["ano_modelagem"] - 1].reset_index(drop=True)
    m_temp = _fit("lgbm", "estrutural", best_params, *_xyw(d23), seed)
    temporal = {}
    for nome, alvo in {"teste_municipios": test, "2024_completo": df,
                       "2024_SP (UF ausente em 2023)": df[df["sigla_uf"] == "SP"]}.items():
        X_a, y_a, w_a = _xyw(alvo)
        p_a = m_temp.predict_proba(X_a)[:, 1]
        temporal[nome] = {"roc_auc": roc_auc_score(y_a, p_a, sample_weight=w_a),
                          "ece": M.ece(y_a, p_a, w_a), "n": len(alvo),
                          "prev_obs": float(np.average(y_a, weights=w_a)),
                          "prev_prevista": float(np.average(p_a, weights=w_a))}

    # ------------------------------------------------------------ 5. equidade
    test["porte_escola"] = pd.cut(test["escola_inscritos_t"].astype(float), [0, 20, 50, 100, 1e9],
                                  labels=["até 20", "21-50", "51-100", "mais de 100"])
    te_pred = test[["ano", "id_escola", "id_municipio", "sigla_uf", "n_alunos", c.weight, c.target,
                    *[g for g in SUBGRUPOS if g in test]]].copy()
    te_pred["p_lgbm"] = preds["lgbm"]
    te_pred["p_logreg"] = preds["logreg"]
    equidade = avaliar_equidade(te_pred, lim_por_modelo["lgbm"], rep_dir, fig_dir)
    avaliar_decisao(te_pred, lim_por_modelo, oof_cal, w_tr, cap, rep_dir, fig_dir)
    te_pred.to_parquet(rep_dir / "predicoes_teste_aluno.parquet", index=False)

    # ------------------------------------------------------------ 6. predições fora-da-amostra p/ 2024 inteiro
    # (OOF no treino + teste) -> base do ranking municipal/escolar e dos "desvios positivos".
    full = pd.concat([
        train[["id_escola", "id_municipio", "n_alunos", c.weight, c.target]].assign(
            p=calibrator.predict(oofs["lgbm"]) if calibrator is not None else oofs["lgbm"], origem="oof"),
        test[["id_escola", "id_municipio", "n_alunos", c.weight, c.target]].assign(p=preds["lgbm"], origem="teste"),
    ])
    full.to_parquet(rep_dir / "predicoes_fora_amostra_2024.parquet", index=False)

    # ------------------------------------------------------------ 7. salvar e figuras
    summary = {"run_id": run_id, "split": split_info, "capacidade_intervencao": cap,
               "limiares": lim_por_modelo, "ece_oof_bruto": ece_raw, "calibrado": calibrator is not None,
               "cv": {m: {f"{col}_{stat}": float(v) for (col, stat), v in linha.items()} for m, linha in
                      cv_todos.groupby("modelo")[["auc_treino", "auc_validacao"]].agg(["mean", "std"]).round(4)
                      .iterrows()}, "teste": resultados, "teto_oraculo_teste": teto, "temporal": temporal,
               "params_lgbm": best_params}
    write_json(summary, rep_dir / "metricas_aluno.json")
    num, cat = c.features("completo")
    save_run("aluno", run_id, modelos["lgbm"], {
        "modelo": "LightGBM + isotônica (OOF)" if calibrator is not None else "LightGBM",
        "conjunto": "completo", "features_numericas": num, "features_categoricas": cat,
        "limiar_operacional": lim_por_modelo["lgbm"], "capacidade_intervencao": cap,
        "metricas_teste": {k: v for k, v in resultados["lgbm"].items() if not isinstance(v, dict)},
        "split": split_info, "params": best_params,
    })
    save_run("aluno_logreg", run_id, modelos["logreg"], {"modelo": "LogisticRegression", "conjunto": "completo"})
    _figuras(y_te, w_te, preds, p_estr, oofs, oof_cal, y_tr, w_tr, cv_df, resultados, equidade, fig_dir)
    log.info("AUC teste lgbm %.4f | logreg %.4f", resultados["lgbm"]["roc_auc"], resultados["logreg"]["roc_auc"])
    return summary


def avaliar_equidade(te_pred: pd.DataFrame, limiar: float, rep_dir, fig_dir) -> dict[str, pd.DataFrame]:
    """Métricas por subgrupo no teste (CSV por subgrupo) + figura por região. Reexecutável a partir de
    reports/predicoes_teste_aluno.parquet, sem re-treinar."""
    c = catalog()
    equidade = {g: M.por_subgrupo(te_pred, c.target, "p_lgbm", c.weight, g, limiar)
                for g in SUBGRUPOS if g in te_pred}
    for g, tab in equidade.items():
        tab.to_csv(rep_dir / f"equidade_{g}.csv", index=False)
    if "regiao" in equidade and not equidade["regiao"].empty:
        e = equidade["regiao"].set_index("regiao")["roc_auc"]
        fig, _ = P.barras_h(e, "AUC por região (teste)", "equidade: o modelo funciona igual em todo o país?",
                            cores=[T.REGIAO.get(r, T.NEUTRAL) for r in e.sort_values().index], fmt="{:.3f}",
                            ref=0.5)
        P.salvar(fig, fig_dir / "aluno_equidade_regiao.png",
                 "Teste: 20% dos municípios, 2024. Linha tracejada: acaso (0,5).")
    return equidade


def avaliar_decisao(te_pred: pd.DataFrame, limiares: dict[str, float], p_oof: np.ndarray, w_oof: np.ndarray,
                    cap: float, rep_dir, fig_dir) -> dict:
    """Matriz de confusão (alunos ponderados) no limiar operacional de cada modelo e tabela de limiares
    do LightGBM por capacidade de intervenção. Os limiares vêm do treino (OOF), nunca do teste.
    Reexecutável a partir das predições salvas, sem re-treinar."""
    c = catalog()
    y, w = te_pred[c.target].to_numpy(), te_pred[c.weight].to_numpy()
    matrizes = {nome: M.matriz_confusao(y, te_pred[f"p_{nome}"].to_numpy(), w, limiares[nome])
                for nome in ("lgbm", "logreg") if f"p_{nome}" in te_pred}
    capacidades = sorted({*CAPACIDADES, cap})
    tab = M.tabela_limiares(y, te_pred["p_lgbm"].to_numpy(), w, capacidades, p_ref=p_oof, w_ref=w_oof)
    tab.to_csv(rep_dir / "aluno_limiares.csv", index=False)
    saida = {"positivo": "não alfabetizado", "previsto_positivo": "sinalizado (p >= limiar)",
             "unidade": "alunos estimados (soma do peso amostral) no teste", "capacidade_operacional": cap,
             "matriz_confusao": matrizes}
    write_json(saida, rep_dir / "aluno_matriz_confusao.json")
    fig, _ = P.matriz_confusao(matrizes, "Matriz de confusão no teste",
                               f"limiar operacional: {100 * cap:.0f}% dos alunos de maior risco (definido no treino)")
    P.salvar(fig, fig_dir / "aluno_matriz_confusao.png",
             "Teste: 20% dos municípios, 2024. Alunos estimados pelo peso amostral.")
    return {"matriz_confusao": matrizes, "limiares": tab}


def reavaliar() -> dict:
    """Recalcula as métricas de decisão e equidade a partir das predições salvas pelo último treino
    (reports/predicoes_*.parquet), sem re-treinar. Atualiza metricas_aluno.json só nas chaves derivadas
    das predições (mesmos números, mais métricas)."""
    s = settings()
    rep_dir, fig_dir = s.path("reports"), s.path("figures")
    c = catalog()
    resumo = json.loads((rep_dir / "metricas_aluno.json").read_text(encoding="utf-8"))
    te_pred = pd.read_parquet(rep_dir / "predicoes_teste_aluno.parquet")
    oof = pd.read_parquet(rep_dir / "predicoes_fora_amostra_2024.parquet").query("origem == 'oof'")
    cap, limiares = resumo["capacidade_intervencao"], resumo["limiares"]
    avaliar_equidade(te_pred, limiares["lgbm"], rep_dir, fig_dir)
    dec = avaliar_decisao(te_pred, limiares, oof["p"].to_numpy(), oof[c.weight].to_numpy(), cap, rep_dir, fig_dir)
    y, w = te_pred[c.target].to_numpy(), te_pred[c.weight].to_numpy()
    for nome in ("lgbm", "logreg"):
        resumo["teste"][nome].update(M.classificacao(y, te_pred[f"p_{nome}"].to_numpy(), w, limiares[nome]))
    write_json(resumo, rep_dir / "metricas_aluno.json")
    log.info("reavaliação: matriz de confusão e %d limiares a partir de %s", len(dec["limiares"]), resumo["run_id"])
    return dec


def _figuras(y_te, w_te, preds, p_estr, oofs, oof_cal, y_tr, w_tr, cv_df, res, equidade, fig_dir):
    fonte = "INEP/Fase 2 (Gold), Censo Escolar, IBGE, PNUD. Teste: 20% dos municípios, 2024."
    curvas = {}
    for nome in ("logreg", "lgbm"):
        fpr, tpr, _ = roc_curve(y_te, preds[nome], sample_weight=w_te)
        prec, rec, _ = precision_recall_curve(y_te, preds[nome], sample_weight=w_te)
        curvas[nome] = {"fpr": fpr, "tpr": tpr, "prec": prec, "rec": rec, "auc": res[nome]["roc_auc"],
                        "ap": res[nome]["pr_auc"]}
    fig, _ = P.curvas_roc_pr(curvas, "Desempenho no teste (municípios nunca vistos)")
    P.salvar(fig, fig_dir / "aluno_roc_pr.png", fonte)

    cal = {}
    for nome, p in (("logreg", preds["logreg"]), ("lgbm", preds["lgbm"])):
        cal[nome] = M.curva_calibracao_ponderada(y_te, p, w_te, 12)
    fig, _ = P.curva_calibracao(cal, "Calibração no teste",
                                "prevista x observada, 12 faixas com o mesmo nº de alunos (ponderado)")
    P.salvar(fig, fig_dir / "aluno_calibracao.png", fonte)

    s = pd.Series({"baseline (prior)": res["dummy"]["roc_auc"], "regressão logística": res["logreg"]["roc_auc"],
                   "LightGBM sem histórico": res["lgbm_estrutural"]["roc_auc"],
                   "LightGBM completo": res["lgbm"]["roc_auc"]})
    cores = [T.NEUTRAL, T.CATEGORICAL[0], T.CATEGORICAL[2], T.CATEGORICAL[1]]
    order = s.sort_values().index
    fig, _ = P.barras_h(s, "ROC-AUC no teste por modelo", "classe positiva: não alfabetizado",
                        cores=[cores[list(s.index).index(i)] for i in order], fmt="{:.3f}", ref=0.5)
    P.salvar(fig, fig_dir / "aluno_comparacao_modelos.png", fonte)

    g = cv_df[cv_df["modelo"] != "dummy"].groupby("modelo")[["auc_treino", "auc_validacao"]].mean()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(T.FIG_WIDTH["half"], 3.2))
    x = np.arange(len(g))
    ax.bar(x - 0.18, g["auc_treino"], width=0.34, color=T.CATEGORICAL[0], label="treino")
    ax.bar(x + 0.18, g["auc_validacao"], width=0.34, color=T.CATEGORICAL[1], label="validação (CV)")
    for i, (a, b) in enumerate(g.values):
        ax.text(i - 0.18, a + 0.003, f"{a:.3f}", ha="center", fontsize=8)
        ax.text(i + 0.18, b + 0.003, f"{b:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x, g.index)
    ax.set_ylim(min(g.min()) - 0.05, max(g.max()) + 0.03)
    ax.legend(loc="upper left")
    ax.set_title("Gap treino x validação (overfitting)")
    P.salvar(fig, fig_dir / "aluno_gap_overfitting.png", fonte)

