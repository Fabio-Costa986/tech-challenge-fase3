# Operação: aviso de mudança na origem e atualização dos dados

## Rotina
1. **Todo dia, automático:** o workflow [verificar-origem](../.github/workflows/verificar-origem.yml) compara a
   origem no BigQuery com o `data/raw/_manifest.json` versionado. Usa só a API de metadados (custo zero).
2. **Se algo mudou:** abre uma issue com o rótulo `origem-atualizada` (ou comenta na que já está aberta), com a
   tabela de origem, a data de modificação e o número de linhas antes e agora.
3. **Quem recebe a issue:**
   ```bash
   python -m src pipeline            # ingestão incremental, contratos e retreino só do que mudou
   git add data/raw/_manifest.json reports models notebooks images
   git commit -m "chore(dados): ingestão da origem atualizada" && # PR para a main
   ```
   Fechar a issue depois do merge. O próximo agendamento compara com o manifesto novo.

## Verificar localmente (sem custo)
```bash
python -m src extract --verificar                     # origem x manifesto x arquivos locais
python -m src extract --verificar --markdown saida.md  # resumo no formato da issue
```
Códigos de saída com `--falhar-se-mudou`: `0` nada mudou, `3` a origem mudou, `2` falha ao ler metadados.

## O que a ingestão decide em cada tabela
| Status | Quando | Custo |
|---|---|---|
| `inalterada` | SQL, impressão digital da origem e arquivo local iguais ao manifesto | zero (só metadados) |
| `linhagem_igual` | a origem foi regravada, mas `_run_id` e `_processed_at` da Fase 2 são os mesmos | poucos MB (2 colunas) |
| `conteudo_igual` | consultou, mas o conteúdo é o mesmo: o arquivo não é reescrito | consulta completa |
| `atualizada` | o conteúdo mudou: o arquivo é substituído e as etapas dependentes rodam | consulta completa |

`linhagem_igual` só vale quando **todas** as tabelas que mudaram são da Fase 2. Fontes externas (Base dos
Dados) não têm `_run_id`; para elas, a consulta completa roda. `--force` ignora os dois atalhos.

## Configurar as credenciais do workflow (uma vez)
Sem chave JSON: o GitHub troca um token OIDC por uma credencial temporária do GCP (Workload Identity
Federation). Substitua `<projeto>` e `<owner>/<repo>`.

```bash
PROJETO=<projeto>
NUM=$(gcloud projects describe $PROJETO --format='value(projectNumber)')
SA=alfab-verificador@$PROJETO.iam.gserviceaccount.com

# 1. Conta de serviço que só lê metadados do BigQuery (não roda consultas, não lê dados)
gcloud iam service-accounts create alfab-verificador --project $PROJETO \
  --display-name "Verificação de origem (GitHub Actions)"
gcloud projects add-iam-policy-binding $PROJETO \
  --member "serviceAccount:$SA" --role roles/bigquery.metadataViewer
#    Mais restrito: conceder o papel só nos datasets gold e silver (Console > BigQuery > dataset > Compartilhar).

# 2. Pool e provedor OIDC aceitando SOMENTE este repositório
gcloud iam workload-identity-pools create github --project $PROJETO --location global \
  --display-name "GitHub Actions"
gcloud iam workload-identity-pools providers create-oidc tech-challenge --project $PROJETO \
  --location global --workload-identity-pool github \
  --issuer-uri https://token.actions.githubusercontent.com \
  --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository" \
  --attribute-condition "assertion.repository=='<owner>/<repo>'"

# 3. O repositório pode assumir a conta de serviço
gcloud iam service-accounts add-iam-policy-binding $SA --project $PROJETO \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$NUM/locations/global/workloadIdentityPools/github/attribute.repository/<owner>/<repo>"

# 4. Secrets do repositório
gh secret set ALFAB_GCP_PROJECT --body "$PROJETO"
gh secret set GCP_WIF_PROVIDER --body "projects/$NUM/locations/global/workloadIdentityPools/github/providers/tech-challenge"
gh secret set GCP_SERVICE_ACCOUNT --body "$SA"
```

Teste com **Actions > verificar-origem > Run workflow**. Sem os secrets, o workflow termina verde com um aviso.

**Por que só metadados:** a conta não precisa de `bigquery.jobUser` nem de leitura de dados. Mesmo que o
repositório público fosse comprometido, a credencial só enxerga nomes, datas e contagens de linhas. O
identificador do projeto é mascarado nos logs pelo GitHub, e o relatório usa `{project}` no lugar dele.
