# Roteiro do vídeo executivo (até 5 minutos)

**Público:** gestores de secretarias de educação e do MEC, sem formação técnica em ML.
**Formato:** reunião de apresentação de resultados. Tela compartilhada com o painel (`make app`) e figuras de
`images/`. Fala em primeira pessoa do plural, sem jargão (se aparecer, traduzir na hora).
**Regra de ouro:** cada bloco termina com "o que isso significa para a decisão de vocês".

| Tempo | Tela | Fala (essencial) |
|---|---|---|
| **0:00–0:30** · Problema | `eda_uf.png` | "Em 2024, 4 em cada 10 crianças das redes públicas terminaram o 2º ano sem estar alfabetizadas. A diferença entre o melhor e o pior estado é de 49 pontos percentuais. A pergunta que trouxemos: dá para saber **onde** o risco está, **por quê**, e **quem** pode não bater a meta de 2025, a tempo de agir?" |
| **0:30–1:15** · O que fizemos | painel, aba Visão geral | "Usamos os dados do Indicador Criança Alfabetizada da fase anterior, 3,3 milhões de alunos, e cruzamos com o Censo Escolar, o IBGE, o Atlas e o FUNDEB. Construímos três ferramentas: um **modelo de risco por aluno**, um **radar de metas por município** e **perfis de municípios parecidos**. Tudo foi testado em municípios que o modelo **nunca viu**, para garantir que funciona fora da amostra." |
| **1:15–2:00** · Quão confiável é | `aluno_calibracao.png`, `aluno_comparacao_modelos.png` | "Quando o modelo diz 60% de risco, cerca de 60% daquelas crianças de fato não estão alfabetizadas: a probabilidade é confiável. Ele não é uma bola de cristal sobre cada criança, porque não temos dados individuais. Mas ele chega a cerca de 90% do máximo possível com informação de município. No radar de metas, acertou 71% dos casos de 2024; apostar sempre na resposta mais comum acertaria 53%." |
| **2:00–3:00** · O que mais pesa | `shap_grupos.png`, `shap_top_fatores.png` | "Três mensagens. **Um:** a trajetória do município pesa mais que tudo. Onde se alfabetizava pouco, o risco continua, então o apoio precisa ser contínuo, não pontual. **Dois:** o estado importa mais que a renda. O Ceará tem quase metade das crianças em situação de pobreza e tem a melhor taxa do país. Gestão e colaboração entre estado e municípios fazem diferença. **Três:** fluxo escolar é alavanca: abandono e atraso idade‑série nos anos iniciais aumentam o risco; tempo integral e pré‑escola reduzem." |
| **3:00–4:00** · Onde agir | `municipio_mapa_risco_2025.png`, aba Risco 2025 (filtrar por UF) | "Este é o radar de 2025. Ele apontou cerca de 1.500 municípios em risco crítico. O resultado oficial de 2025, por estado, mostrou uma melhora maior do que o modelo esperava; atualizando o radar com ele, cerca de 760 municípios continuam em risco crítico, sobretudo no Sul. O radar ordena bem o risco entre municípios, como o teste com 2024 mostrou, e o resultado de 2025 nos ensinou a calibrar quanto. **Atenção ao Rio Grande do Sul:** os municípios caíram 20 pontos entre 2023 e 2024, o ano das enchentes. Em 2025 eles recuperaram 7 pontos, mas ainda estão longe da meta. Nossa recomendação é apoio de recomposição, não cobrança. A lista pode ser baixada e filtrada pela capacidade de atendimento de cada secretaria." |
| **4:00–4:40** · Como usar | `clusters_mapa.png`, lista de desvios positivos | "Os perfis dizem **que tipo** de ação: redes rurais e vulneráveis do Nordeste precisam de transporte, biblioteca e material; redes urbanas de desempenho médio, de formação docente e acompanhamento. E encontramos municípios que fazem muito mais do que o contexto prevê, como Alagoa Nova, na Paraíba, e União dos Palmares, em Alagoas. São candidatos a visita técnica e troca de experiências." |
| **4:40–5:00** · Cuidados e próximos passos | slide de texto | "Três cuidados: não usar para rotular crianças nem punir escolas; o modelo mostra associação, não causa; e vamos re‑treinar com o resultado municipal de 2025. Próximo passo: dados de escola e turma, para chegar mais perto de cada sala de aula. Obrigado." |

## Checklist de gravação
- [ ] Painel aberto e filtrado antes de começar (aba Visão geral; depois UF = RS e UF = BA para o exemplo).
- [ ] Figuras abertas em abas, na ordem do roteiro.
- [ ] Ensaiar com cronômetro: 130 a 150 palavras por minuto, cerca de 650 palavras no total.
- [ ] Números a falar arredondados (4 em 10; 49 pontos; cerca de 90%; 71% contra 53%; 1.500 e 760 municípios; 20 pontos no RS, 7 de recuperação).
- [ ] Nada de "AUC", "SHAP" ou "log loss" na fala. Se perguntarem, a seção 7 do README tem os detalhes.
