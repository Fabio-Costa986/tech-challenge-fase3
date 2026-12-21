-- Resultado oficial e meta pactuada por UF (Gold da Fase 2).
-- Uso exclusivo de VALIDAÇÃO do radar de metas: o resultado de 2025 só existe no grão UF (rede pública);
-- nada desta tabela entra como feature nem no treino.
-- Quando a mesma UF/rede/ano aparece nas duas fontes da Gold, prevalece a tabela do indicador.
WITH resultado AS (
  SELECT sigla_uf, rede_canonica, ano, taxa_alfabetizacao, fonte_resultado
  FROM `{project}.{gold}.resultado_oficial`
  WHERE nivel = 'UF'
    AND origem_dado = 'OFICIAL'
    AND rede_canonica IN ('municipal', 'estadual', 'publica')
  QUALIFY ROW_NUMBER() OVER (
    PARTITION BY sigla_uf, rede_canonica, ano
    ORDER BY IF(fonte_resultado = 'tabela_indicador', 0, 1)) = 1
),
meta AS (
  SELECT sigla_uf, rede_canonica, ano, meta_pactuada_pct, status_meta
  FROM `{project}.{gold}.meta_vs_resultado`
  WHERE nivel = 'UF'
    AND tipo_meta = 'PACTUADA'
    AND origem_dado = 'OFICIAL'
    AND ano <= 2025
)
SELECT
  COALESCE(r.sigla_uf, m.sigla_uf) AS sigla_uf,
  COALESCE(r.rede_canonica, m.rede_canonica) AS rede_canonica,
  COALESCE(r.ano, m.ano) AS ano,
  r.taxa_alfabetizacao,
  r.fonte_resultado,
  m.meta_pactuada_pct,
  m.status_meta
FROM resultado r
FULL OUTER JOIN meta m USING (sigla_uf, rede_canonica, ano)
