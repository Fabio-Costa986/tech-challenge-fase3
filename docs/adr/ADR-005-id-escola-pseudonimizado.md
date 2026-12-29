# ADR-005: id_escola pseudonimizado e re-sorteado a cada edição: sem histórico de escola, Censo como perfil da rede

**Status:** aceito · **Data:** 2026-12-19

## Contexto
O plano inicial ligava cada aluno à sua escola no Censo Escolar (infraestrutura, docentes, turmas) e
usava a taxa da escola no ano anterior como feature. A verificação dos dados mostrou que:

| Verificação | Resultado |
|---|---|
| Faixa de `id_escola` no microdado | 60000001–60042811 (sequencial) |
| `id_escola` do microdado presente em algum Censo Escolar 2022–2025 | **0%** |
| IDs presentes em 2023 e 2024 | 36.050 |
| ... desses, no **mesmo município** nos dois anos | **2,4%** |

O INEP pseudonimiza a escola e **re-sorteia o pseudônimo a cada edição**. A junção por ID entre anos
ligaria escolas diferentes. A feature "taxa da escola em t-1" seria ruído com aparência de sinal
(correlação 2023→2024 de 0,25, puxada só pelo efeito do município).

## Decisão
- **Remover todo histórico de escola.** O contrato de dados reprova qualquer coluna `hist_escola*`
  (`tests/test_leakage.py::test_contrato_rejeita_historico_de_escola`).
- **Não tentar reidentificar escolas** (por porte, município e rede, por exemplo). A pseudonimização
  é uma proteção deliberada do INEP; contorná-la seria inadequado do ponto de vista ético e da LGPD.
- **Censo Escolar como perfil da rede:** agregamos as escolas com anos iniciais por
  município × rede × ano, ponderando por matrícula de anos iniciais (`perfil_rede`). O aluno recebe o
  perfil da rede que frequenta naquele município. Match de 100% dos alunos.
- **O que fica da escola:** o porte (inscritos no ano t, contados no próprio microdado).

## Consequências
- O modelo de aluno é um modelo de **risco contextual**. Teto de desempenho medido no mesmo teste do modelo
  (`metricas_aluno.json`, `teto_oraculo_teste`): AUC-oráculo de 0,711 a 0,738 com a taxa real da escola e de
  0,674 a 0,682 com a do município (o menor valor tira o próprio aluno da taxa; o maior o mantém). O modelo,
  com AUC 0,660, captura de 88% a 92% do ganho alcançável com informação municipal.
- Evolução futura: com acesso ao microdado identificado (sala segura do INEP), o mesmo pipeline
  aceitaria features de escola sem mudanças de arquitetura.
