-- Indicadores educacionais INEP por município (rede pública, localização total).
-- Grão: município x ano. Uso SEMPRE em t-1 (o rendimento do ano t se fecha depois da avaliação).
SELECT
  i.ano,
  i.id_municipio,
  i.atu_ef_anos_iniciais        AS inep_alunos_por_turma,
  i.had_ef_anos_iniciais        AS inep_horas_aula_diarias,
  i.tdi_ef_anos_iniciais        AS inep_distorcao_idade_serie,
  i.tdi_ef_3_ano                AS inep_distorcao_3_ano,
  i.taxa_aprovacao_ef_1_ano     AS inep_aprovacao_1_ano,
  i.taxa_aprovacao_ef_2_ano     AS inep_aprovacao_2_ano,
  i.taxa_reprovacao_ef_anos_iniciais AS inep_reprovacao_anos_iniciais,
  i.taxa_abandono_ef_anos_iniciais   AS inep_abandono_anos_iniciais,
  i.dsu_ef_anos_iniciais        AS inep_docentes_superior,
  i.afd_ef_anos_iniciais_grupo_1 AS inep_adequacao_docente_g1,
  i.ird_baixa_regularidade      AS inep_regularidade_docente_baixa,
  i.ied_ef_anos_iniciais_nivel_5 + i.ied_ef_anos_iniciais_nivel_6 AS inep_esforco_docente_alto,
  i.icg_nivel_1 + i.icg_nivel_2 AS inep_gestao_baixa_complexidade
FROM `{public}.br_inep_indicadores_educacionais.municipio` i
WHERE i.ano IN UNNEST({anos})
  -- A fonte muda a caixa e o acento entre anos ('total'/'Total', 'publica'/'Pública').
  AND LOWER(i.localizacao) = 'total'
  AND LOWER(i.rede) IN ('publica', 'pública')
