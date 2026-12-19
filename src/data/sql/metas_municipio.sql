-- Metas pactuadas municipais (Gold da Fase 2, ADR-007: somente PACTUADA).
-- Uso restrito (ADR-009 da Fase 2 + ADR-004 desta fase): a meta é LIMIAR DE DECISÃO e rótulo
-- de avaliação; nunca entra como feature.
SELECT
  m.id_local AS id_municipio,
  m.nome_local AS nome_municipio,
  m.sigla_uf,
  m.rede_canonica,
  m.ano,
  m.taxa_alfabetizacao,
  m.meta_pactuada_pct,
  m.status_meta
FROM `{project}.{gold}.meta_vs_resultado` m
WHERE m.nivel = 'MUN'
  AND m.tipo_meta = 'PACTUADA'
  AND m.origem_dado = 'OFICIAL'
