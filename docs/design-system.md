# Design system "Alfab"

Um único conjunto de decisões visuais para figuras, painel (Streamlit) e relatórios. Os tokens vivem
em código ([src/visualization/theme.py](../src/visualization/theme.py)), e todas as figuras passam
por [src/visualization/plots.py](../src/visualization/plots.py). Nenhum gráfico define cor, fonte ou
grade por conta própria.

## Princípios

1. **Cor por função, nunca por decoração.** Quatro funções, cada uma com uma regra:

   | Função | Uso | Regra |
   |---|---|---|
   | Categórica | identidade (região, rede, modelo, grupo de fatores) | ordem fixa; a cor segue a entidade, não a posição no ranking |
   | Sequencial | magnitude (probabilidade de risco, taxa) | um matiz (azul), do claro ao escuro |
   | Divergente | polaridade (acima/abaixo do esperado) | azul ↔ vermelho com cinza neutro no meio |
   | Status | faixa de risco (baixo, moderado, alto, crítico) | reservada; sempre com rótulo, nunca cor sozinha |

2. **Acessível por construção.** A paleta categórica usa uma ordem validada para daltonismo
   (protanopia, deuteranopia, tritanopia) com o validador da skill de dataviz; o par divergente
   passou em todos os testes (ΔE CVD 20,2; contraste ≥ 3:1). Mapas de pontos com mais de três
   categorias viram **pequenos múltiplos** (um painel por perfil), porque nenhum conjunto de quatro
   ou mais matizes passa no teste par a par.
3. **Um eixo y por gráfico.** Duas grandezas de escalas diferentes viram dois painéis.
4. **Marcas finas, grade recessiva, rótulo direto.** Barras com valor na ponta; linhas de 2 px;
   grade cinza-clara atrás dos dados; sem bordas superiores/direitas.
5. **Texto em tinta de texto.** Valores e rótulos usam as cores de texto, nunca a cor da série.
6. **Toda figura tem título (a mensagem), subtítulo (a leitura) e fonte (de onde vem).**

## Tokens

### Superfícies e texto
| Token | Valor | Uso |
|---|---|---|
| `SURFACE` | `#ffffff` | fundo de figura |
| `SURFACE_ALT` | `#f6f7f9` | cartões no painel |
| `TEXT_PRIMARY` | `#191919` | títulos, valores |
| `TEXT_SECONDARY` | `#666666` | eixos, subtítulos, fonte |
| `GRID` | `#e6e6e6` | grade |
| `NEUTRAL` | `#9e9e9e` | baseline, referência, "outros" |

### Categórica (ordem fixa)
| Slot | Hex | Entidades fixas |
|---|---|---|
| 1 | `#257de0` | Norte · rede municipal · regressão logística · fatores de histórico |
| 2 | `#f47230` | Nordeste · rede estadual · LightGBM · rede local |
| 3 | `#00b894` | Centro-Oeste · fatores socioeconômicos |
| 4 | `#f2a600` | Sudeste · educacional municipal |
| 5 | `#ee7fac` | Sul · territorial |
| 6 | `#008a17` | escola |

Os slots 2–5 ficam abaixo de 3:1 de contraste sobre o branco: por isso toda barra leva rótulo
direto e toda série tem legenda (regra de compensação).

### Sequencial e divergente
- Sequencial (azul): `#cce3fd → #9dc8f7 → #6aabf1 → #338ced → #2370cd → #1757ac → #0e3d7e`
- Divergente: `#1757ac` (abaixo/melhor) · `#efefef` (neutro) · `#c8302f` (acima/pior)

### Status de risco
| Faixa | Hex | Regra de corte (P de não atingir a meta) |
|---|---|---|
| Baixo | `#0aac23` | < 25% |
| Moderado | `#fbb315` | 25–50% |
| Alto | `#f18a59` | 50–75% |
| Crítico | `#dc3c3d` | ≥ 75% |

Status sempre aparece como **ícone ou rótulo + cor** (no painel: "● Crítico").

### Tipografia e espaçamento
| Token | Valor |
|---|---|
| Família | Segoe UI → Inter → Helvetica Neue → Arial (fallback) |
| Título / subtítulo / rótulo / tick / anotação | 13 / 10 / 9,5 / 9 / 8,5 pt |
| Largura de figura | 7,2 in (simples) · 10 in (larga) · 4,8 in (meia) |
| Resolução | 160 dpi |
| Linha / marcador | 2 px / ≥ 8 px |

## Componentes

| Componente | Função em `plots.py` | Quando usar |
|---|---|---|
| Barras horizontais ordenadas | `barras_h` | ranking de magnitude (AUC por modelo, SHAP, taxa por UF) |
| Distribuição ponderada | `histograma_ponderado` | proficiência e corte de 743 |
| Calibração | `curva_calibracao` | probabilidade prevista × observada |
| ROC + PR | `curvas_roc_pr` | desempenho de classificação (dois painéis, um eixo cada) |
| Mapa de centróides | `dispersao_territorial` | risco e desvio por município, sem shapefile |
| Pequenos múltiplos | `clustering._figuras` | categorias > 3 no território |

## Anti-padrões proibidos neste projeto
- arco-íris (`jet`, `viridis` em dado divergente), eixo y duplo, pizza com mais de 3 fatias;
- cor de status usada como série; categoria nova ganhando cor gerada;
- número em cada ponto; legenda distante de séries que podem ser rotuladas diretamente.
