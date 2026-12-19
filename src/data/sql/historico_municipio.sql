-- Resultado OFICIAL do município (Gold da Fase 2) por rede e ano, para uso como t-1 e na
-- modelagem municipal t -> t+1. Grão: município x rede x ano.
SELECT
  f.ano,
  f.id_municipio,
  f.nome_municipio,
  f.sigla_uf,
  f.regiao,
  f.capital_uf,
  f.rede_canonica,
  f.taxa_alfabetizacao,
  f.media_portugues,
  f.proporcao_aluno_nivel_0, f.proporcao_aluno_nivel_1, f.proporcao_aluno_nivel_2,
  f.proporcao_aluno_nivel_3, f.proporcao_aluno_nivel_4, f.proporcao_aluno_nivel_5,
  f.proporcao_aluno_nivel_6, f.proporcao_aluno_nivel_7, f.proporcao_aluno_nivel_8,
  f.alunos_avaliados,
  f.alunos_avaliados_ponderado,
  f.proficiencia_media_ponderada
FROM `{project}.{gold}.fct_alfabetizacao_municipio` f
WHERE f.origem_dado = 'OFICIAL'
