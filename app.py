import streamlit as st
import pandas as pd
import numpy as np
import tensorflow as tf
import joblib
import os
import plotly.graph_objects as go
from datetime import timedelta

import config
from preprocessing import load_and_clean_data, autoregressive_forecast
from risk_analysis import calculate_heat_risk

# --- Configuration ---
st.set_page_config(page_title="Weather Forecast & Heat Risk", page_icon="🌡️", layout="wide")

# Inject Custom CSS for beautiful UI
st.markdown("""
<style>
/* Main Background with Pleasant Sky Image */
.stApp {
    background-image: url('https://images.unsplash.com/photo-1499346030926-9a72daac6c63?auto=format&fit=crop&w=1920&q=80');
    background-size: cover;
    background-attachment: fixed;
    background-position: center;
    color: #1f2937;
}
[data-testid="stHeader"] {
    background-color: rgba(255, 255, 255, 0.2) !important;
    backdrop-filter: blur(5px) !important;
}

/* Sidebar styling for glassmorphism */
[data-testid="stSidebar"] {
    background-color: rgba(255, 255, 255, 0.8) !important;
    backdrop-filter: blur(10px);
}

/* Headings with shadows for readability */
h1 {
    color: #ffffff !important;
    text-shadow: 2px 2px 4px rgba(0,0,0,0.6);
}
h2, h3 {
    color: #1e3a8a !important;
    text-shadow: 1px 1px 2px rgba(255,255,255,0.8);
}

/* Vibrant Metric Cards using Glassmorphism */
div[data-testid="metric-container"] {
    background-color: rgba(255, 255, 255, 0.85);
    backdrop-filter: blur(12px);
    border: 1px solid rgba(255, 255, 255, 0.6);
    border-radius: 12px;
    padding: 15px;
    box-shadow: 0 8px 16px rgba(0,0,0,0.15);
    color: #111827;
}
div[data-testid="stMetricValue"] {
    color: #db2777; /* Vibrant Pink/Red */
    font-weight: 800;
}

/* Buttons */
.stButton>button {
    background: linear-gradient(135deg, #3b82f6 0%, #8b5cf6 100%);
    color: white;
    border: none;
    border-radius: 8px;
    padding: 10px 24px;
    font-weight: bold;
    box-shadow: 0 4px 15px rgba(139, 92, 246, 0.4);
    transition: all 0.3s ease;
}
.stButton>button:hover {
    box-shadow: 0 6px 20px rgba(139, 92, 246, 0.6);
    transform: translateY(-2px);
    color: white;
    background: linear-gradient(135deg, #60a5fa 0%, #a78bfa 100%);
}

/* Tabs */
.stTabs [data-baseweb="tab-list"] {
    gap: 8px;
    background-color: rgba(255, 255, 255, 0.5);
    padding: 5px;
    border-radius: 10px;
}
.stTabs [data-baseweb="tab"] {
    height: 50px;
    white-space: pre-wrap;
    background-color: rgba(255, 255, 255, 0.7);
    border-radius: 8px;
    border: 1px solid rgba(255, 255, 255, 0.4);
    color: #4b5563;
    font-weight: 600;
}
.stTabs [aria-selected="true"] {
    background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
    color: white !important;
    font-weight: bold;
    border: none;
}
</style>
""", unsafe_allow_html=True)

st.title("🌅 Advanced Weather Forecast & Heat Risk Prediction")
st.markdown("<p style='font-size:18px; color:#ffffff; font-weight:600; text-shadow: 1px 1px 3px rgba(0,0,0,0.8);'>Unlock future weather insights using deep learning (LSTM & Transformers).</p>", unsafe_allow_html=True)

# --- Load Models & Scaler ---
@st.cache_resource
def load_models_and_scaler():
    try:
        lstm = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, "lstm_model.keras"))
        transformer = tf.keras.models.load_model(os.path.join(config.MODEL_DIR, "transformer_model.keras"))
        scaler = joblib.load(os.path.join(config.MODEL_DIR, "scaler.pkl"))
        return lstm, transformer, scaler
    except Exception as e:
        return None, None, None

lstm_model, transformer_model, scaler = load_models_and_scaler()
if not lstm_model:
    st.error("⚠️ Models or Scaler not found. Please run `python train.py` to train the models first.")

# --- Sidebar Configuration UI ---
st.sidebar.image("https://images.unsplash.com/photo-1592210454359-9043f067919b?w=600&q=80", use_container_width=True, caption="Weather Modeling")
st.sidebar.header("1. Upload Data")
uploaded_file = st.sidebar.file_uploader("Upload Weather CSV", type=['csv'])

st.sidebar.header("2. Prediction Settings")
model_choice = st.sidebar.radio("Select Neural Network:", ("LSTM", "Transformer"))
horizon = st.sidebar.selectbox("Forecasting Horizon (Days):", config.SUPPORTED_HORIZONS, index=0)

run_button = st.sidebar.button("Run Prediction 🚀", type="primary", use_container_width=True)

with st.sidebar.expander("ℹ️ Architecture Notes"):
    st.markdown("""
    - **LSTM**: Best for finding long-term dependencies.
    - **Transformer**: High performance using Attention mapping.
    """)

# --- Tab Layout ---
tab_data, tab_results, tab_visuals = st.tabs(["📂 Data Preparation", "📊 Numerical Forecast", "🌐 Heat Risk & Advanced Charts"])

# --- Process Data ---
raw_df = None
try:
    if uploaded_file is not None:
        raw_df = pd.read_csv(uploaded_file)
    else:
        if os.path.exists(config.DATA_FILE):
            raw_df = pd.read_csv(config.DATA_FILE)
except Exception as e:
    st.error(f"Error reading dataset: {e}")

if raw_df is not None:
    # Validate columns
    required_cols = ['Formatted Date', 'Temperature (C)', 'Humidity', 'Wind Speed (km/h)']
    missing_cols = [col for col in required_cols if col not in raw_df.columns]
    
    if missing_cols:
        st.error(f"Missing required columns: {missing_cols}")
        df = None
    else:
        with tab_data:
            st.subheader("Data Overview")
            col1, col2, col3 = st.columns(3)
            col1.metric("Total Records", f"{raw_df.shape[0]:,}")
            col2.metric("Features", raw_df.shape[1])
            col3.metric("Last Recorded", raw_df['Formatted Date'].iloc[-1][:10])
            
            with st.expander("👀 View Raw Dataset snippet"):
                st.dataframe(raw_df.head(100), use_container_width=True)
            
            try:
                df = load_and_clean_data(raw_df)
                if len(df) < config.SEQ_LENGTH:
                    st.warning("Not enough data to run sequence prediction.")
                    df = None
            except Exception as e:
                st.error(f"Error cleaning dataset: {e}")
                df = None
else:
    df = None


# --- Run Prediction Flow ---
if run_button and df is not None and lstm_model is not None:
    with st.spinner(f"Running neural operations for {model_choice}..."):
        
        # 1. Prepare initial sequence
        recent_data = df[config.FEATURES].tail(config.SEQ_LENGTH)
        scaled_recent = scaler.transform(recent_data)
        initial_sequence = np.expand_dims(scaled_recent, axis=0)
        
        active_model = lstm_model if model_choice == "LSTM" else transformer_model
        
        # 2. Forecast
        forecasted_temps = autoregressive_forecast(active_model, initial_sequence, horizon, scaler)
        
        last_date = df.index[-1]
        future_dates = [last_date + timedelta(days=i) for i in range(1, horizon + 1)]
        
        # 3. Risk Analysis
        historical_temps = df.tail(3)[config.TARGET_COL].values
        risk_report = calculate_heat_risk(forecasted_temps, historical_temps)
        
        # Prepare Results DataFrame
        results_df = pd.DataFrame({
            'Date': [d.strftime('%Y-%m-%d') for d in future_dates],
            'Predicted Temperature (C)': [round(float(t), 2) for t in forecasted_temps],
        })
        
        # ---------------------------------
        # Render Results Tab
        # ---------------------------------
        with tab_results:
            st.subheader(f"⏱️ {horizon}-Day Forecast ({model_choice})")
            
            m1, m2, m3 = st.columns(3)
            current_temp = float(df.tail(1)[config.TARGET_COL].values[0])
            avg_pred_temp = float(np.mean(forecasted_temps))
            m1.metric("Current Temp", f"{current_temp:.2f} °C")
            m2.metric("Predicted Avg", f"{avg_pred_temp:.2f} °C", f"{avg_pred_temp - current_temp:.2f} °C vs Current")
            m3.metric("Peak Predicted Temp", f"{np.max(forecasted_temps):.2f} °C")
            
            st.dataframe(results_df, use_container_width=True, hide_index=True)
            
            # Export
            csv = results_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download Forecast Data",
                data=csv,
                file_name=f"forecast_{model_choice.lower()}.csv",
                mime="text/csv",
            )
            
        # ---------------------------------
        # Render Heat Risk & Visuals Tab
        # ---------------------------------
        with tab_visuals:
            # Risk Level Context & Dynamic "Real-Time" Images
            risk_color = "#2ea043" # green
            picture_url = "https://images.unsplash.com/photo-1590059317923-26bb1af80cc1?auto=format&fit=crop&w=800&q=80" # Sunny/Mild
            
            if risk_report["Risk Level"] == "High":
                risk_color = "#f85149" # red
                picture_url = "https://images.unsplash.com/photo-1542282088-fe8426682b8f?auto=format&fit=crop&w=800&q=80" # Heatwave/Desert
            elif risk_report["Risk Level"] == "Medium":
                risk_color = "#d29922" # yellow-orange
                picture_url = "https://images.unsplash.com/photo-1601134467661-3d775b999c8b?auto=format&fit=crop&w=800&q=80" # Warm/Sun
            
            st.markdown(f"## 🚨 Detected Heat Risk: <span style='color:{risk_color};'>{risk_report['Risk Level']}</span>", unsafe_allow_html=True)
            st.info(f"**Rationale:** {risk_report['Rationale']} \n\n**Trend:** {risk_report['Trend']}")
            
            # Real-time Picture display side-by-side with plot
            v_col1, v_col2 = st.columns([1, 2])
            
            with v_col1:
                st.image(picture_url, caption="Current Environment Proxy", use_container_width=True)
            
            with v_col2:
                # Interactive Plotly Chart
                fig = go.Figure()
                history_plot_len = min(21, len(df))
                
                # Historic
                fig.add_trace(go.Scatter(
                    x=df.index[-history_plot_len:], 
                    y=df[config.TARGET_COL].tail(history_plot_len),
                    mode='lines+markers',
                    name='Recent History',
                    smooth=True,
                    line=dict(color='#58a6ff', width=3),
                    marker=dict(size=6)
                ))
                
                # Future
                fig.add_trace(go.Scatter(
                    x=future_dates, 
                    y=forecasted_temps,
                    mode='lines+markers',
                    name=f'Forecast ({model_choice})',
                    line=dict(color='#f85149', width=3, dash='dot'),
                    marker=dict(size=8, symbol='star-diamond')
                ))
                
                fig.update_layout(
                    title="Time Series Interaction Chart",
                    xaxis_title="Date",
                    yaxis_title="Temperature (°C)",
                    template="plotly_white",
                    hovermode="x unified",
                    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
                    margin=dict(l=0, r=0, t=40, b=0),
                    xaxis=dict(
                        rangeselector=dict(
                            buttons=list([
                                dict(count=7, label="1w", step="day", stepmode="backward"),
                                dict(count=14, label="2w", step="day", stepmode="backward"),
                                dict(step="all")
                            ])
                        ),
                        rangeslider=dict(visible=True),
                        type="date"
                    )
                )
                st.plotly_chart(fig, use_container_width=True)
