-- Alunos AVALIADOS (presentes e com caderno preenchido) da Silver da Fase 2.
-- Grão: aluno x ano. Universo idêntico ao denominador oficial do Indicador Criança Alfabetizada.
--
-- ANTI-VAZAMENTO POR CONSTRUÇÃO: `proficiencia` NÃO é extraída. O alvo é definido por
-- proficiencia >= 743; qualquer transformação dela entregaria o rótulo ao modelo.
-- Presença e preenchimento também ficam de fora: são o filtro do universo, não atributos.
SELECT
  a.ano,
  a.id_aluno,
  a.id_escola,
  a.id_municipio,
  a.sigla_uf,
  a.rede_canonica,
  a.caderno,
  a.peso_aluno,
  a.alfabetizado
FROM `{project}.{silver}.alunos` a
WHERE a.avaliado
  AND a.alfabetizado IS NOT NULL
  AND a.ano IN UNNEST({anos})
  AND a.rede_canonica IN UNNEST({redes})
