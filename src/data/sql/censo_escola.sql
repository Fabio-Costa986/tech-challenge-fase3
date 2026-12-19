-- Censo Escolar (INEP), cadastro de escolas públicas que ofertam anos iniciais do EF.
-- Grão: escola x ano.
-- DISPONIBILIDADE TEMPORAL: a data de referência do Censo é a última quarta-feira de maio do ano t,
-- antes da aplicação da avaliação de alfabetização (out-nov de t). Descreve a escola antes do
-- desfecho e não é derivado dele: uso em t é legítimo (ADR-003). Indicadores de RENDIMENTO
-- (aprovação/abandono), que se fecham no fim do ano letivo, só entram em t-1 (municipio_inep.sql).
SELECT
  e.ano,
  e.id_escola,
  e.id_municipio,
  e.sigla_uf,
  e.rede AS rede_codigo,
  e.tipo_localizacao,
  e.tipo_localizacao_diferenciada,
  e.tipo_situacao_funcionamento,
  -- infraestrutura básica
  e.agua_potavel, e.energia_rede_publica, e.esgoto_rede_publica, e.esgoto_inexistente, e.banheiro,
  -- ambiente de leitura e aprendizagem
  e.biblioteca, e.biblioteca_sala_leitura, e.sala_leitura, e.laboratorio_informatica,
  e.quadra_esportes, e.parque_infantil, e.material_pedagogico_jogo, e.material_pedagogico_infantil,
  -- conectividade
  e.internet, e.internet_alunos, e.internet_aprendizagem, e.banda_larga, e.quantidade_computador_aluno,
  -- gestão e organização
  e.alimentacao, e.orgao_conselho_escolar, e.organizacao_fundamental_ciclo, e.educacao_indigena,
  e.profissional_bibliotecario, e.quantidade_funcionario,
  -- porte e composição
  e.quantidade_sala_utilizada,
  e.quantidade_matricula_educacao_basica,
  e.quantidade_matricula_fundamental_anos_iniciais,
  e.quantidade_matricula_fundamental_2_ano,
  e.quantidade_matricula_fundamental_anos_iniciais_integral,
  e.quantidade_docente_fundamental_anos_iniciais,
  e.quantidade_turma_fundamental_anos_iniciais,
  e.quantidade_matricula_zona_residencia_rural,
  e.quantidade_matricula_utiliza_transporte_publico,
  e.quantidade_matricula_branca, e.quantidade_matricula_preta, e.quantidade_matricula_parda,
  e.quantidade_matricula_indigena, e.quantidade_matricula_nao_declarada,
  e.quantidade_matricula_especial
FROM `{public}.br_inep_censo_escolar.escola` e
WHERE e.ano IN UNNEST({anos})
  AND e.rede IN ('2', '3')                                   -- estadual, municipal
  AND COALESCE(e.quantidade_matricula_fundamental_anos_iniciais, 0) > 0
