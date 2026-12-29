-- Porte da escola no ano t: alunos INSCRITOS na avaliação (presentes ou não).
-- A lista de inscritos existe antes da prova e não depende do desempenho: uso em t é legítimo.
-- (Presença e participação do próprio ano NÃO entram: acontecem no dia da prova.)
-- O id_escola do microdado é pseudonimizado pelo INEP e re-sorteado a cada edição (ADR-005): o porte
-- descreve a escola no próprio ano t e não serve para ligar a mesma escola entre anos.
SELECT
  a.ano,
  a.id_escola,
  a.rede_canonica,
  COUNT(*) AS escola_inscritos_t
FROM `{project}.{silver}.alunos` a
WHERE a.ano IN UNNEST({anos})
GROUP BY 1, 2, 3
