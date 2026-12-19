-- Economia e financiamento educacional por município e ano.
-- Uso SEMPRE em t-1: PIB e FUNDEB do ano t só são publicados depois do ano t.
-- FUNDEB (SIOPE, bimestre 6 = exercício completo):
--   57 investimento educacional por aluno | 45 investimento por aluno do EF
--   58 despesa com professores por aluno da educação básica | 47 material didático por aluno
WITH pib AS (
  SELECT p.id_municipio, p.ano,
         SAFE_DIVIDE(p.pib, pop.populacao) AS pib_per_capita,
         SAFE_DIVIDE(p.va_agropecuaria, p.va) AS pib_share_agro,
         SAFE_DIVIDE(p.va_adespss, p.va) AS pib_share_adm_publica
  FROM `{public}.br_ibge_pib.municipio` p
  JOIN `{public}.br_ibge_populacao.municipio` pop USING (id_municipio, ano)
  WHERE p.ano IN UNNEST({anos})
),
fundeb AS (
  SELECT id_municipio, ano,
    MAX(IF(id_indicador = '57', valor_real, NULL)) AS fundeb_invest_por_aluno,
    MAX(IF(id_indicador = '45', valor_real, NULL)) AS fundeb_invest_por_aluno_ef,
    MAX(IF(id_indicador = '58', valor_real, NULL)) AS fundeb_desp_professor_por_aluno,
    MAX(IF(id_indicador = '47', valor_real, NULL)) AS fundeb_material_didatico_por_aluno
  FROM `{public}.br_fnde_fundeb.indicador_municipal`
  WHERE ano IN UNNEST({anos}) AND bimestre = 6
  GROUP BY 1, 2
),
pop AS (
  SELECT id_municipio, ano, populacao AS populacao_estimada
  FROM `{public}.br_ibge_populacao.municipio`
  WHERE ano IN UNNEST({anos})
)
SELECT pop.id_municipio, pop.ano, pop.populacao_estimada,
       pib.* EXCEPT (id_municipio, ano), fundeb.* EXCEPT (id_municipio, ano)
FROM pop
LEFT JOIN pib USING (id_municipio, ano)
LEFT JOIN fundeb USING (id_municipio, ano)
