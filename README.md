# Marketing Campaign — Customer Personality Analysis

Análise exploratória e segmentação (clustering) de clientes de uma campanha de marketing, com o objetivo de identificar grupos de clientes com perfil de compra semelhante e apoiar decisões de marketing (priorização de orçamento, desenho de campanhas por segmento).

## Dados

- Arquivo: `marketing_campaign.csv`
- Separador: `;`
- 2.240 registros, 29 colunas originais
- Cada linha representa um cliente, com dados demográficos, histórico de compras por categoria de produto, canais de compra utilizados e resposta a campanhas anteriores

Principais colunas:

| Coluna | Descrição |
|---|---|
| `Year_Birth` | Ano de nascimento |
| `Education` | Escolaridade |
| `Marital_Status` | Estado civil |
| `Income` | Renda anual |
| `Kidhome` / `Teenhome` | Nº de crianças/adolescentes em casa |
| `Dt_Customer` | Data de cadastro do cliente |
| `Recency` | Dias desde a última compra |
| `Mnt*` (Wines, Fruits, MeatProducts, FishProducts, SweetProducts, GoldProds) | Gasto por categoria de produto nos últimos 2 anos |
| `Num*Purchases` (Deals, Web, Catalog, Store) | Nº de compras por canal |
| `NumWebVisitsMonth` | Visitas ao site por mês |
| `AcceptedCmp1-5` / `Response` | Aceite de campanhas anteriores / campanha atual |
| `Complain` | Se reclamou nos últimos 2 anos |

## Notebook

Toda a análise está em [`analise.ipynb`](analise.ipynb), dividida em seis partes:

### 1. Análise exploratória (EDA)

- **Limpeza dos dados**
  - Remoção de 24 linhas com `Income` nulo
  - Remoção de colunas constantes (`Z_CostContact`, `Z_Revenue`) — mesmo valor para 100% dos clientes, sem valor analítico
  - Checagem de duplicatas (nenhuma encontrada)
  - Remoção de outliers grosseiros: 1 registro com `Income` ~R$666k e clientes com idade acima de 90 anos (havia um caso de `Year_Birth = 1893`, ou seja, idade > 120 anos) — 4 linhas removidas no total
  - Conversão de `Dt_Customer` para data e criação da coluna `Age` (idade calculada a partir do ano de cadastro mais recente da base)
- **Segmentações exploratórias**
  - `Income_Group`: clientes divididos em 4 faixas de renda (quartis)
  - `Family_group`: clientes agrupados por número de filhos (sem filhos / 1 filho / 2+ filhos)
  - Gasto médio por categoria de produto vs. faixa de renda e vs. tamanho da família
  - Volume de compras por canal (web, catálogo, loja) vs. faixa de renda
  - Distribuição de `Income` e relação `Income` x gasto por categoria (scatterplot)
- **Achado principal da EDA**: quanto maior a renda, maior o gasto em todas as categorias de produto e maior o uso de canais de catálogo/loja física; famílias sem filhos gastam mais que famílias com filhos.

### 2. Clustering (K-Means)

- **Features de entrada**: `Age`, `Income`, `NumChildren` (soma de `Kidhome`+`Teenhome`), `Education_Level` (escolaridade tratada como escala ordinal), `Recency`, `Total_Spending` (soma de todas as categorias `Mnt*`), `Total_Purchases` (soma de todas as compras por canal), `NumWebVisitsMonth`, `Customer_Tenure` (dias desde o cadastro) e `Living_With` (estado civil simplificado em "Partner"/"Single", one-hot encoded)
- **Pré-processamento**: padronização com `StandardScaler`
- **Escolha do número de clusters**: método do cotovelo (inércia) + silhouette score, testados para k de 2 a 10
- **Modelo final**: `KMeans` com `k = 4` (silhouette score ≈ 0,14)
- **Visualizações**: projeção dos clusters em 2 componentes principais (PCA), boxplots comparando métricas-chave entre clusters, "snake plot" (perfil normalizado z-score) para comparar o formato de cada cluster

### 3. Validação estatística dos clusters

- **ANOVA** para as variáveis numéricas do perfil (`Age`, `Income`, `NumChildren`, `Education_Level`, `Recency`, `Total_Spending`, `Total_Purchases`, `NumWebVisitsMonth`, `Customer_Tenure`) entre os 4 clusters
- **Qui-quadrado** para variáveis categóricas (`Education`, `Living_With`, `Income_Group`, `Family_group`) vs. cluster
- **Resultado**: todas as variáveis são estatisticamente diferentes entre clusters (p < 0,001), com exceção de `Recency` (p = 0,39) e `Living_With` (p = 0,21) — os clusters são reais, não ruído do K-Means; `Total_Spending`, `Income` e `Total_Purchases` são os maiores diferenciadores

### 4. Análise RFM (Recency, Frequency, Monetary)

- Segmentação complementar clássica: quartis de `Recency`, `Total_Purchases` (frequência) e `Total_Spending` (monetário), combinados em um score de 3 a 12 e rotulados como Champions / Clientes fiéis / Potenciais / Em risco
- **Resultado**: os segmentos RFM se sobrepõem fortemente aos clusters do K-Means — Clusters 0 e 2 concentram quase todos os "Champions" e quase nenhum "Em risco"; Clusters 1 e 3 é o oposto. RFM confirma a mesma priorização de clientes que o K-Means, que ainda adiciona contexto demográfico (idade, filhos, escolaridade)

### 5. Afinidade entre categorias de produto

- Correlação de gasto entre as 6 categorias `Mnt*`, usada como proxy de cesta de compra (a base não tem dados de transação item a item)
- **Resultado**: `MntFruits`, `MntFishProducts`, `MntSweetProducts` e `MntMeatProducts` são as mais correlacionadas entre si (0,53–0,59) — boas candidatas a bundles/cross-sell. `MntGoldProds` é a categoria mais independente (0,36–0,43 de correlação com as demais), sugerindo um padrão de compra mais pontual (presente/data comemorativa)

### 6. Modelo preditivo de resposta à campanha (`Response`)

- Regressão logística (`class_weight='balanced'`, pela classe minoritária de ~15%) sobre as mesmas features padronizadas do clustering, para identificar o que mais influencia a chance de um cliente aceitar a campanha atual
- **Resultado**: ROC-AUC de 0,82, recall de 71% para quem responde (precisão de 34%, ~2,3x melhor que uma lista aleatória). Maiores fatores que aumentam a chance de resposta: `Total_Spending` (+1,16), `NumWebVisitsMonth` (+0,64) e `Customer_Tenure` (+0,62); `Recency` alta (-0,83) e mais filhos (`NumChildren`, -0,19) reduzem a chance

## Resultado da segmentação

| Cluster | % clientes | % receita | Perfil | Renda média | Gasto total médio | Resposta a campanha | Tenure médio |
|---|---|---|---|---|---|---|---|
| **0** | 24,0% | **52,3%** | Premium / alto valor, quase sem filhos | R$ 77,6k | R$ 1.327 | **25,3%** | 304 dias |
| **1** | 26,8% | 4,5% | Jovens, baixa renda, muita visita ao site e pouca conversão | R$ 29,1k | R$ 102 | 12,3% | 400 dias |
| **2** | 24,4% | 36,3% | Clientes fiéis de médio-alto valor (mais antigos da base) | R$ 59,7k | R$ 904 | 18,6% | **493 dias** |
| **3** | 24,9% | 6,9% | Famílias com mais filhos, cadastro mais recente | R$ 44,4k | R$ 168 | **4,7%** | 216 dias |

### Principais insights

1. **Receita concentrada em metade da base**: os Clusters 0 e 2 somam 48,4% dos clientes mas quase 89% da receita total — são também os grupos com maior taxa de resposta a campanhas. Prioridade de orçamento de marketing e retenção deveria estar concentrada aqui.
2. **Cluster 0 é o segmento mais valioso e mais receptivo**: maior renda, maior gasto, maior taxa de resposta (25,3%) e menor taxa de reclamação — porém com poucas visitas ao site (2,3/mês), sugerindo que compra mais por catálogo/loja física do que pelo canal digital.
3. **Cluster 1 "navega mas não compra"**: é o grupo com mais visitas ao site por mês (7,1) mas o menor gasto e volume de compras, além da maior taxa de reclamação. Indica um problema de conversão (preço, oferta ou experiência), não de tráfego — mais adequado para ações de conversão/remarketing do que campanhas de produtos premium.
4. **Cluster 3 não responde às campanhas atuais**: menor taxa de resposta de todos (4,7%, ~5x menor que o Cluster 0), mesmo tendo maior escolaridade média. É o cluster mais novo na base (tenure de 216 dias) e o que tem mais filhos em casa — sugere que a campanha genérica atual não fala com o perfil de famílias com orçamento dividido entre dependentes; vale testar ofertas voltadas a produtos/tamanhos família.
5. **Cluster 2 é o mais fiel**: maior tempo médio de cadastro (493 dias) e segunda maior receita — bom candidato para programas de fidelidade e cross-sell.
6. **Os clusters são estatisticamente válidos e confirmados por uma segunda técnica** (RFM) — não é um artefato do K-Means. A única variável que não diferencia os clusters é `Recency`, que também não ajuda muito a explicar quem responde a campanhas.
7. **Cross-sell natural entre categorias "gourmet"** (frutas, peixe, doces, carnes) — campanhas que oferecem uma dessas categorias tendem a performar bem também nas demais. `MntGoldProds` (produtos "presente") não segue esse padrão e merece campanha própria.
8. **Um modelo simples já prioriza bem quem vai responder à campanha** (ROC-AUC 0,82): além de mirar nos clusters 0/2 como um todo, dá para usar o modelo para escolher os clientes com maior probabilidade dentro de qualquer cluster, o que deve reduzir o desperdício de campanhas em quem não vai converter.

## Como rodar

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install pandas numpy matplotlib seaborn scikit-learn jupyter ipykernel nbconvert nbformat

# executar o notebook do início ao fim
jupyter nbconvert --to notebook --execute --inplace analise.ipynb

# ou abrir interativamente
jupyter lab analise.ipynb
```
