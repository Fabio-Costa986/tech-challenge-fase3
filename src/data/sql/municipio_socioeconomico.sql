-- Contexto socioeconômico e territorial por município (estrutural, sem dimensão de ano).
-- Fontes: Atlas do Desenvolvimento Humano (PNUD, Censo 2010), Censo Demográfico 2022 (IBGE)
-- e Diretório de Municípios. Todas anteriores ao período avaliado (2023-2024): sem vazamento.
WITH atlas AS (
  SELECT
    id_municipio,
    idhm, idhm_e, idhm_r, idhm_l,
    indice_gini,
    renda_pc,
    prop_pobreza_criancas,
    prop_pobreza_extrema,
    taxa_analfabetismo_15_mais   AS atlas_analfabetismo_15_mais,
    taxa_freq_4_5                AS atlas_freq_escola_4_5,
    taxa_criancas_dom_sem_fund   AS atlas_criancas_dom_sem_fund,
    taxa_agua_esgoto_inadequados AS atlas_agua_esgoto_inadequados,
    SAFE_DIVIDE(populacao_rural, populacao) AS atlas_prop_rural
  FROM `{public}.mundo_onu_adh.municipio`
  WHERE ano = 2010
),
censo22 AS (
  SELECT
    id_municipio,
    populacao AS censo22_populacao,
    SAFE_DIVIDE(populacao, area) AS censo22_densidade,
    taxa_alfabetizacao AS censo22_alfabetizacao_15_mais,
    idade_mediana AS censo22_idade_mediana,
    SAFE_DIVIDE(populacao_indigena, populacao) AS censo22_prop_indigena,
    SAFE_DIVIDE(populacao_quilombola, populacao) AS censo22_prop_quilombola
  FROM `{public}.br_ibge_censo_2022.municipio`
),
dir AS (
  SELECT id_municipio, nome AS nome_municipio, sigla_uf, nome_regiao AS regiao,
         CAST(capital_uf AS INT64) AS capital_uf,
         CAST(amazonia_legal AS INT64) AS amazonia_legal,
         nome_regiao_imediata AS regiao_imediata,
         ST_Y(centroide) AS lat, ST_X(centroide) AS lon
  FROM `{public}.br_bd_diretorios_brasil.municipio`
)
SELECT d.*, a.* EXCEPT (id_municipio), c.* EXCEPT (id_municipio)
FROM dir d
LEFT JOIN atlas a USING (id_municipio)
LEFT JOIN censo22 c USING (id_municipio)
