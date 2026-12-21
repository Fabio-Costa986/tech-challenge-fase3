# Pipeline reproduzível. Windows sem make: rode os comandos python equivalentes.
PY ?= python

.PHONY: setup test lint pipeline pipeline-plano extract-dry extract build eda train-aluno avaliar-aluno interpret train-municipio clusters all notebooks app

setup:            ## ambiente
	$(PY) -m pip install -r requirements.txt
	$(PY) -m ipykernel install --sys-prefix --name alfab-ml --display-name "Python (alfab-ml)"
test:             ## testes (anti-vazamento, contratos, pipeline, métricas)
	$(PY) -m pytest
lint:
	$(PY) -m ruff check src tests app
pipeline:         ## ingestão incremental (BigQuery) -> validação -> bases -> treino/teste -> relatórios
	$(PY) -m src pipeline
pipeline-plano:   ## mostra o que o pipeline executaria, sem executar
	$(PY) -m src pipeline --plano
extract-dry:      ## estima custo das consultas no BigQuery (não baixa dados)
	$(PY) -m src extract --dry-run
extract:          ## Gold/Silver Fase 2 + fontes externas -> data/raw
	$(PY) -m src extract
build:            ## data/raw -> data/processed
	$(PY) -m src build
eda:
	$(PY) -m src eda
train-aluno:
	$(PY) -m src train-aluno
avaliar-aluno:  ## matriz de confusão, limiares e equidade a partir das predições salvas (sem re-treino)
	$(PY) -m src avaliar-aluno
interpret:
	$(PY) -m src interpret
train-municipio:
	$(PY) -m src train-municipio
clusters:
	$(PY) -m src clusters
all:              ## pipeline sem consultar o BigQuery (usa data/raw)
	$(PY) -m src all
notebooks:        ## executa os notebooks e grava as saídas
	$(PY) -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=alfab-ml notebooks/*.ipynb
app:
	$(PY) -m streamlit run app/app.py
