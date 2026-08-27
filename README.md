# 🌊 Hydrological Time Series & AI Data Pipeline

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://hydro-ai-pipeline.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Pandas](https://img.shields.io/badge/Pandas-2.0%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![Plotly](https://img.shields.io/badge/Plotly-Dashboards-3F4F75?logo=plotly&logoColor=white)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

> **Live Demo:** [https://hydro-ai-pipeline.streamlit.app/](https://hydro-ai-pipeline.streamlit.app/)

---

## 📌 Visão Geral do Projeto

Este projeto consiste em um **pipeline analítico e preditivo end-to-end** construído em Python e Streamlit, projetado para processar, tratar e analisar dados hidrometeorológicos de séries temporais da bacia do Rio Uruguai (Estação Fluviométrica `71200000`).

A aplicação processa **mais de 14.000 observações diárias (1980–2018)**, integrando dados de vazão (`streamflow_m3s`), precipitação, temperatura, evapotranspiração real e anomalias climáticas oceânicas (`ONI - Oceanic Niño Index`), além de calcular métricas de acurácia consagradas na hidrologia (**NSE, KGE, RMSE e MAE**).

---

## 🚀 Arquitetura do Pipeline
[ Ingestão Bruta ] ──> [ Tratamento Temporal & ETL ] ──> [ Feature Engineering ] ──> [ Inferência & Validação ] ──> [ Dashboard Interativo ]

CSV Multivariado     - Ordenação & Tipagem Datetime     - Janelas Móveis (Rolling)     - Benchmark NSE / KGE          - Streamlit + Plotly

14.245 Registros     - Prevenção de Data Leakage        - Lag Features (t-1)           - Métricas de Erro (RMSE)      - Filtros de Treino/Teste

### Principais Etapas:
1. **Ingestão Otimizada:** Carregamento com cacheamento em memória (`@st.cache_data`) de dados meteorológicos e estáticos da bacia (elevação média, declividade e área).
2. **Feature Engineering Dinâmica:** Cálculo em tempo de execução de médias móveis configuráveis e *lag features* temporais.
3. **Métricas Hidrológicas Especializadas:**
   * **NSE (Nash-Sutcliffe Efficiency):** Eficiência preditiva em relação à média dos dados observados.
   * **KGE (Kling-Gupta Efficiency):** Avaliação simultânea de correlação, variabilidade e viés da previsão.
   * **RMSE & MAE:** Medições de desvio absoluto e quadrático em $m^3/s$.
4. **Visualização Analítica:** Gráfico interativo com eixo duplo invertido (precipitação vs. vazão observada) via Plotly.

---

## 📊 Estrutura do Dataset (`71200000_master_dataset.csv`)

| Atributo | Tipo | Descrição |
| :--- | :--- | :--- |
| `date` | `datetime` | Data da observação diária (1980 a 2018) |
| `streamflow_m3s` | `float` | Vazão fluviométrica observada ($m^3/s$) |
| `precipitation` | `float` | Precipitação diária acumulada ($mm$) |
| `temperature` | `float` | Temperatura média diária ($°C$) |
| `actual_evapotransp` | `float` | Evapotranspiração real diária ($mm$) |
| `oni` | `float` | Oceanic Niño Index (ENSO / El Niño / La Niña) |
| `period` | `string` | Divisão temporal metodológica (`Passado`, `Recente`, `Teste`) |
| `static_topography_*` | `float` | Parâmetros fisiográficos estáticos da bacia hidrográfica |

---

## 🛠️ Tecnologias Utilizadas

* **Linguagem:** Python 3.10+
* **Processamento e Estruturação de Dados:** `pandas`, `numpy`
* **Visualização de Dados:** `plotly`
* **Frontend & Deploy:** `streamlit`, Streamlit Community Cloud

---

## ⚙️ Como Executar o Projeto Localmente

### 1. Clonar o repositório
```bash
git clone [https://github.com/Jeffleyg/hydro-ai-pipeline.git](https://github.com/Jeffleyg/hydro-ai-pipeline.git)
cd hydro-ai-pipeline
```
## 2. Criar e ativar um ambiente virtual
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / MacOS
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Instalar as dependências
```bash
pip install -r requirements.txt
```
### 4. Executar a aplicação
```bash
python -m streamlit run app.py
```

Acesse http://localhost:8501 no navegador.

👨‍💻 Autor
Jeffley Garçon

Engenheiro de Dados | Pesquisador em Inteligência Artificial (Mestrado UFSC)

🌐 Portfólio: jeffleyg.github.io/portfolio_jeffley/

💼 LinkedIn: linkedin.com/in/jeffley-garçon

🐙 GitHub: @Jeffleyg
