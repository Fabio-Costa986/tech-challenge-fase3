# ADR-010: Pipeline de ingestão e treino com cache por assinatura

**Status:** aceito · **Data:** 2026-12-19

## Contexto
O fluxo era manual: `extract` baixava todas as tabelas a cada chamada, e `all` rodava as etapas em sequência,
sem validar a camada raw, sem saber o que tinha mudado e sem ligar o modelo à execução da Fase 2 que produziu
os dados. Para treinar com a gold atualizada, era preciso saber quais comandos rodar e em que ordem.

## Decisão
Um comando, `python -m src pipeline`, executa um DAG de etapas (`ingestao → validar → build → eda /
treino_aluno → interpretabilidade / treino_municipio / clusters → notebooks`), com:

1. **Ingestão incremental, sem custo para decidir.** A impressão digital de cada tabela de origem (`modified`,
   `num_rows`, definição de views) vem da API de metadados do BigQuery, que não fatura bytes. A consulta só roda
   se o SQL ou a origem mudarem.
2. **Hash de conteúdo independente da ordem das linhas.** O BigQuery não garante ordem. Se o conteúdo baixado for
   igual ao atual, o arquivo não é reescrito e nada a jusante roda de novo.
3. **Contratos da camada raw** antes do build (esquema, chave, domínio, faixas, colunas proibidas).
4. **Cache por assinatura** (entradas + código + configuração + parâmetros), no mesmo espírito do `make`, mas
   com hash de conteúdo em vez de data de modificação.
5. **Linhagem** de ponta a ponta: o `_run_id` da Fase 2 vai para o manifesto e para o `metadata.json` de cada modelo.
6. **Registro de cada execução** (`reports/pipeline/`): etapas, status, tempos e modelos produzidos.

## Alternativas consideradas
| Alternativa | Por que não agora |
|---|---|
| Airflow / Cloud Composer | Custo e operação de um cluster para um DAG de 9 etapas que roda uma vez por edição do indicador |
| Prefect / Dagster | Bons candidatos para agendar e monitorar, mas acrescentam dependências e um servidor. O DAG atual migra direto: cada `Etapa` vira uma task |
| DVC | Resolve o cache de dados, mas não a ingestão incremental do BigQuery nem a linhagem até o `_run_id` |
| `make` com datas de arquivo | Re-treinaria a cada extração (o arquivo muda mesmo com o mesmo conteúdo) |

## Consequências
- Rodar de novo sem mudanças leva segundos (só a verificação de metadados).
- Uma nova carga da gold atualiza apenas as tabelas afetadas e re-treina apenas o que depende delas.
- `python -m src pipeline --plano` mostra o que rodaria; `--desde`, `--ate` e `--forcar` dão controle fino;
  `--sem-ingestao` roda sem credenciais GCP (CI, revisão).
- O estado do cache é local (`reports/pipeline/estado.json`, fora do git). Em outra máquina, a primeira execução
  roda tudo.

## Evolução (2026-12-22)
- **Regravação sem mudança:** quando a impressão digital muda, mas a linhagem da Fase 2 (`_run_id`,
  `_processed_at`) das tabelas alteradas é a do manifesto, a extração é pulada (`linhagem_igual`). A consulta
  de linhagem lê só duas colunas (o BigQuery é colunar), em vez de pagar a consulta completa.
- **Download em lotes:** Arrow → Parquet, convertendo cada lote com os mesmos tipos do `to_dataframe()`
  (inteiros e booleanos anuláveis, db-dtypes). Arquivos byte a byte iguais aos do método antigo; pico de
  memória da `alunos` de 1.078 MB para cerca de 530 MB.
- **Aviso automático:** `extract --verificar` (só metadados, custo zero) e o workflow agendado
  `verificar-origem`, que abre uma issue quando a origem muda. Credencial por Workload Identity Federation,
  restrita a este repositório e a `bigquery.metadataViewer` ([operação](../operacao.md)). O retreino segue manual.
