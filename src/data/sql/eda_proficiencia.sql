-- SOMENTE PARA EDA. Distribuição agregada da proficiência (histograma ponderado) por ano e rede.
-- A proficiência define o alvo (>= 743): ela nunca sai do BigQuery no grão de aluno.
SELECT
  ano,
  rede_canonica,
  CAST(FLOOR(proficiencia / 10) * 10 AS INT64) AS faixa_proficiencia,
  COUNT(*) AS n_alunos,
  SUM(peso_aluno) AS peso
FROM `{project}.{silver}.alunos`
WHERE avaliado AND proficiencia IS NOT NULL AND ano IN UNNEST({anos})
  AND rede_canonica IN UNNEST({redes})
GROUP BY 1, 2, 3
