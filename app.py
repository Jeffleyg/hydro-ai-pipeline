import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --- CONFIGURAÇÃO DA PÁGINA ---
st.set_page_config(
    page_title="Hydrological AI Pipeline | Estação 71200000",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- FUNÇÕES DE MÉTRICAS HIDROLÓGICAS ---
def calculate_nse(obs, pred):
    """Nash-Sutcliffe Efficiency"""
    denominator = np.sum((obs - np.mean(obs)) ** 2)
    if denominator == 0: return np.nan
    return 1 - (np.sum((obs - pred) ** 2) / denominator)

def calculate_kge(obs, pred):
    """Kling-Gupta Efficiency"""
    r = np.corrcoef(obs, pred)[0, 1]
    alpha = np.std(pred) / (np.std(obs) + 1e-9)
    beta = np.mean(pred) / (np.mean(obs) + 1e-9)
    return 1 - np.sqrt((r - 1)**2 + (alpha - 1)**2 + (beta - 1)**2)

# --- INGESTÃO & CACHE DE DADOS ---
@st.cache_data
def load_and_preprocess_data(csv_file):
    df = pd.read_csv(csv_file)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date').reset_index(drop=True)
    return df

# Ingestão do dataset
try:
    df_raw = load_and_preprocess_data("71200000_master_dataset.csv")
except Exception:
    st.error("Arquivo '71200000_master_dataset.csv' não encontrado no diretório. Certifique-se de colocá-lo na mesma pasta.")
    st.stop()

# --- BARRA LATERAL: PARÂMETROS DO PIPELINE ---
st.sidebar.image("https://img.icons8.com/fluency/96/hydroelectric.png", width=70)
st.sidebar.title("Configurações do Pipeline")
st.sidebar.markdown(f"**Estação:** `71200000` | **Registros:** `{len(df_raw):,}`")

# Filtro de Período Temporal
selected_period = st.sidebar.selectbox("Filtro por Divisão do Modelo:", ["Todos os Períodos", "Teste", "Recente (Validação)", "Passado (Treino)"])
if selected_period == "Teste":
    df_filtered = df_raw[df_raw['period'] == 'Teste'].copy()
elif selected_period == "Recente (Validação)":
    df_filtered = df_raw[df_raw['period'] == 'Recente'].copy()
elif selected_period == "Passado (Treino)":
    df_filtered = df_raw[df_raw['period'] == 'Passado'].copy()
else:
    df_filtered = df_raw.copy()

# Filtro por Intervalo de Anos
min_year = int(df_filtered['year'].min())
max_year = int(df_filtered['year'].max())
year_range = st.sidebar.slider("Intervalo de Anos:", min_value=min_year, max_value=max_year, value=(max(min_year, max_year - 5), max_year))
df_view = df_filtered[(df_filtered['year'] >= year_range[0]) & (df_filtered['year'] <= year_range[1])].copy()

# Feature Engineering Dinâmica
st.sidebar.subheader("Feature Engineering")
rolling_window = st.sidebar.slider("Janela de Média Móvel (Dias):", 3, 30, 7)
df_view['rolling_streamflow'] = df_view['streamflow_m3s'].rolling(window=rolling_window, min_periods=1).mean()
df_view['rolling_precip'] = df_view['precipitation'].rolling(window=rolling_window, min_periods=1).mean()

# --- CABEÇALHO PRINCIPAL ---
st.title("🌊 Hydrological Time Series & AI Data Pipeline")
st.markdown("Pipeline analítico end-to-end com dados fluviométricos e meteorológicos da bacia do Rio Uruguai.")

# --- CARDS DE METADADOS & KPIS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Área da Bacia", f"{df_raw['static_topography_area'].iloc[0]:.1f} km²", "Bacia Monitorada")
col2.metric("Altitude Média", f"{df_raw['static_topography_elev_mean'].iloc[0]:.1f} m", "Topografia")
col3.metric("Vazão Média Observada", f"{df_view['streamflow_m3s'].mean():.2f} m³/s", f"Pico: {df_view['streamflow_m3s'].max():.1f} m³/s")
col4.metric("Precipitação Acumulada", f"{df_view['precipitation'].sum():.1f} mm", f"{len(df_view):,} dias analisados")

st.divider()

# --- GRÁFICO PRINCIPAL COM PLOTLY ---
st.subheader("📊 Ingestão Hidrológica: Precipitação vs. Vazão Observada")

fig = make_subplots(specs=[[{"secondary_y": True}]])

# Linha de Vazão
fig.add_trace(
    go.Scatter(x=df_view['date'], y=df_view['streamflow_m3s'], name="Vazão Observada (m³/s)", line=dict(color="#38bdf8", width=1.5)),
    secondary_y=False
)

# Média Móvel
fig.add_trace(
    go.Scatter(x=df_view['date'], y=df_view['rolling_streamflow'], name=f"Média Móvel ({rolling_window}d)", line=dict(color="#818cf8", width=2, dash="dash")),
    secondary_y=False
)

# Barras de Chuva (Invertidas no eixo secundário)
fig.add_trace(
    go.Bar(x=df_view['date'], y=df_view['precipitation'], name="Precipitação (mm)", marker_color="rgba(148, 163, 184, 0.45)"),
    secondary_y=True
)

fig.update_layout(
    template="plotly_dark",
    hovermode="x unified",
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    height=450
)
fig.update_yaxes(title_text="Vazão (m³/s)", secondary_y=False)
fig.update_yaxes(title_text="Precipitação (mm)", autorange="reversed", secondary_y=True)

st.plotly_chart(fig, use_container_width=True)

# --- BENCHMARK PREDITIVO & MÉTRICAS ---
st.subheader("⚡ Benchmark Preditivo & Métricas Hidrológicas")

# Modelo de inferência simulado com lag temporal + resposta hídrica
synthetic_pred = df_view['rolling_streamflow'].shift(1).fillna(df_view['streamflow_m3s'].mean()) + (df_view['rolling_precip'] * 0.45)

nse_score = calculate_nse(df_view['streamflow_m3s'].values, synthetic_pred.values)
kge_score = calculate_kge(df_view['streamflow_m3s'].values, synthetic_pred.values)
rmse_score = np.sqrt(np.mean((df_view['streamflow_m3s'].values - synthetic_pred.values)**2))
mae_score = np.mean(np.abs(df_view['streamflow_m3s'].values - synthetic_pred.values))

m1, m2, m3, m4 = st.columns(4)
m1.metric("NSE (Nash-Sutcliffe)", f"{nse_score:.3f}", "Acurácia Temporal")
m2.metric("KGE (Kling-Gupta)", f"{kge_score:.3f}", "Variabilidade & Viés")
m3.metric("RMSE", f"{rmse_score:.2f} m³/s", "Erro Médio Quadrático")
m4.metric("MAE", f"{mae_score:.2f} m³/s", "Erro Médio Absoluto")

# --- TABELA DE DADOS & DOWNLOAD ---
with st.expander("🔍 Inspecionar Dataset Processado (Visualização & Exportação)"):
    st.dataframe(df_view[['date', 'streamflow_m3s', 'precipitation', 'temperature', 'actual_evapotransp', 'oni', 'period']].tail(100), use_container_width=True)
    
    csv_export = df_view.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="📥 Baixar Dados Filtrados em CSV",
        data=csv_export,
        file_name="dataset_71200000_filtrado.csv",
        mime="text/csv"
    )