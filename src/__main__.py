"""CLI única do projeto: python -m src <comando>.

Pipeline completo, com ingestão incremental, contratos, cache por etapa e linhagem:
  python -m src pipeline            (BigQuery -> data/raw -> bases -> modelos -> relatórios -> notebooks)
  python -m src pipeline --plano    (mostra o que rodaria, sem executar)

Etapas individuais (debug): extract, build, eda, train-aluno, avaliar-aluno, interpret, train-municipio, clusters, validar-radar.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract", help="Gold/Silver Fase 2 + fontes externas -> data/raw (BigQuery)")
    ex.add_argument("--dry-run", action="store_true", help="só estima bytes processados (custo)")
    ex.add_argument("--only", nargs="*", help="nomes das extrações")
    ex.add_argument("--force", action="store_true", help="baixa mesmo se a origem não mudou")
    ex.add_argument("--verificar", action="store_true",
                    help="só compara a origem com o manifesto (metadados, sem custo); não baixa nada")
    ex.add_argument("--sem-arquivos", action="store_true",
                    help="com --verificar: não avalia data/raw (CI, onde os Parquet não existem)")
    ex.add_argument("--saida", help="com --verificar: grava o resultado em JSON neste caminho")
    ex.add_argument("--markdown", help="com --verificar: grava um resumo em Markdown (corpo de issue)")
    ex.add_argument("--falhar-se-mudou", action="store_true",
                    help="com --verificar: sai com código 3 se alguma origem mudou")
    sub.add_parser("build", help="data/raw -> data/processed (bases analíticas + contratos)")
    sub.add_parser("eda", help="análise exploratória -> reports/eda + images/eda_*")
    tr = sub.add_parser("train-aluno", help="modelo de aluno (tuning, CV, teste, ablação, equidade)")
    tr.add_argument("--trials", type=int, default=None)
    tr.add_argument("--skip-tuning", action="store_true")
    sub.add_parser("avaliar-aluno", help="matriz de confusão, limiares e equidade a partir das predições salvas")
    sub.add_parser("interpret", help="SHAP, permutação e ganho do modelo de aluno")
    sub.add_parser("train-municipio", help="taxa t+1, incerteza e risco de não atingir meta")
    sub.add_parser("clusters", help="perfis territoriais de municípios")
    sub.add_parser("validar-radar", help="radar 2025 x resultado oficial 2025 por UF")
    pl = sub.add_parser("pipeline", help="ingestão -> validação -> build -> treino/teste -> relatórios (com cache)")
    pl.add_argument("--plano", action="store_true", help="só mostra o que executaria")
    pl.add_argument("--ate", help="executa até esta etapa (inclusive), com as anteriores necessárias")
    pl.add_argument("--desde", help="força esta etapa e todas as que dependem dela")
    pl.add_argument("--forcar", nargs="*", default=[], help="força etapas específicas")
    pl.add_argument("--sem-ingestao", action="store_true", help="não consulta o BigQuery (usa data/raw)")
    pl.add_argument("--forcar-ingestao", action="store_true", help="baixa todas as tabelas de novo")
    pl.add_argument("--trials", type=int, default=None, help="trials do Optuna (padrão: settings.yaml)")
    pl.add_argument("--skip-tuning", action="store_true", help="reaproveita os hiperparâmetros salvos")
    pl.add_argument("--sem-isolamento", action="store_true",
                    help="roda todas as etapas no mesmo processo (depuração; usa mais memória)")
    et = sub.add_parser("etapa", help="(interno) executa uma etapa do pipeline em processo isolado")
    et.add_argument("nome")
    et.add_argument("--ctx", default="{}")
    et.add_argument("--saida", required=True)
    sub.add_parser("all", help="atalho: pipeline --sem-ingestao")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s | %(message)s",
                        datefmt="%H:%M:%S")
    t0 = time.time()
    if args.cmd == "extract" and args.verificar:
        import json
        from pathlib import Path

        from src.data.extract import relatorio_markdown, verificar
        res = verificar(only=args.only, checar_arquivos=not args.sem_arquivos)
        for nome, r in res["tabelas"].items():
            estado = "ERRO" if "erro" in r else ("MUDOU" if r["mudou_na_origem"] else "igual")
            logging.getLogger("src").info("%-26s %-6s %s", nome, estado,
                                          r.get("erro") or ", ".join(r.get("fontes_alteradas", {})))
        if args.saida:
            Path(args.saida).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        if args.markdown:
            Path(args.markdown).write_text(relatorio_markdown(res), encoding="utf-8")
        if res["erros"]:
            return 2
        if args.falhar_se_mudou and res["mudou_na_origem"]:
            return 3
    elif args.cmd == "extract":
        from src.data.extract import run
        run(only=args.only, dry_run=args.dry_run, force=args.force)
    elif args.cmd == "build":
        from src.data.build import build_base_aluno, build_base_municipio
        build_base_aluno()
        build_base_municipio()
    elif args.cmd == "eda":
        from src.visualization.eda import run
        run()
    elif args.cmd == "train-aluno":
        from src.modeling.train_aluno import run
        run(n_trials=args.trials, skip_tuning=args.skip_tuning)
    elif args.cmd == "avaliar-aluno":
        from src.modeling.train_aluno import reavaliar
        reavaliar()
    elif args.cmd == "interpret":
        from src.evaluation.interpretability import run
        run()
    elif args.cmd == "train-municipio":
        from src.modeling.municipal import run
        run()
    elif args.cmd == "clusters":
        from src.modeling.clustering import run
        run()
    elif args.cmd == "validar-radar":
        from src.evaluation.radar_2025 import run
        run()
    elif args.cmd == "etapa":
        import json
        import os
        from pathlib import Path

        from src.pipeline import ENV_LOG, executar_etapa_no_processo
        if os.environ.get(ENV_LOG):  # mesmo arquivo de log da execução do orquestrador
            fh = logging.FileHandler(os.environ[ENV_LOG], encoding="utf-8")
            fh.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s | %(message)s"))
            logging.getLogger().addHandler(fh)
        return executar_etapa_no_processo(args.nome, json.loads(args.ctx), Path(args.saida))
    elif args.cmd in ("pipeline", "all"):
        from src.pipeline import PipelineError, run
        try:
            if args.cmd == "all":
                run(sem_ingestao=True)
            else:
                run(plano=args.plano, ate=args.ate, desde=args.desde, forcar=args.forcar,
                    sem_ingestao=args.sem_ingestao, forcar_ingestao=args.forcar_ingestao, trials=args.trials,
                    skip_tuning=args.skip_tuning, isolar=not args.sem_isolamento)
        except PipelineError as err:
            logging.getLogger("src").error("%s", err)
            return 1
    logging.getLogger("src").info("%s concluído em %.1f min", args.cmd, (time.time() - t0) / 60)
    return 0


if __name__ == "__main__":
    sys.exit(main())
