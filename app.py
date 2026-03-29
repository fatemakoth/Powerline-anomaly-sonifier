import streamlit as st
import pandas as pd
import plotly.graph_objects as go

from powerline_anomaly_sonifier.src.preprocess import load_data, clean_data
from powerline_anomaly_sonifier.src.anomaly import train, predict, FEATURE_COLS
from powerline_anomaly_sonifier.src.forecast import resample_hourly, moving_average_forecast
from powerline_anomaly_sonifier.src.utils import anomaly_to_sound_params

st.set_page_config(page_title="Powerline Anomaly Sonifier", layout="wide")
st.title("Powerline Anomaly Sonifier")

# --- Load & clean data ---
@st.cache_data
def get_data():
    raw = load_data(nrows=10000)
    return clean_data(raw)

df = get_data()

# --- Anomaly detection ---
st.sidebar.header("Settings")
contamination = st.sidebar.slider("Anomaly contamination", 0.001, 0.1, 0.01, step=0.001)

if st.sidebar.button("Train & Detect"):
    scaler, model = train(df, contamination=contamination)
    st.session_state['results'] = predict(df, scaler, model)

results = st.session_state.get('results', None)

# --- Power consumption plot ---
st.subheader("Global Active Power")
fig = go.Figure()
fig.add_trace(go.Scatter(x=df.index, y=df['Global_active_power'], mode='lines', name='Power'))
if results is not None:
    anomalies = results[results['is_anomaly']]
    fig.add_trace(go.Scatter(
        x=anomalies.index, y=anomalies['Global_active_power'],
        mode='markers', marker=dict(color='red', size=4), name='Anomaly'
    ))
st.plotly_chart(fig, use_container_width=True)

# --- Forecast ---
st.subheader("24-Hour Forecast")
hourly = resample_hourly(df)
forecast = moving_average_forecast(hourly)
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=hourly.index[-48:], y=hourly.iloc[-48:], mode='lines', name='Actual'))
fig2.add_trace(go.Scatter(x=forecast.index, y=forecast, mode='lines',
                          line=dict(dash='dash'), name='Forecast'))
st.plotly_chart(fig2, use_container_width=True)

# --- Sonification preview ---
if results is not None:
    st.subheader("Sonification Parameters (latest anomaly)")
    latest = results[results['is_anomaly']]['anomaly_score'].iloc[-1] if results['is_anomaly'].any() else 0
    params = anomaly_to_sound_params(latest)
    st.json(params)
