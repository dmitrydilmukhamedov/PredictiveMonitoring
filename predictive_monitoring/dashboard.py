import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import json
from joblib import load
from pathlib import Path
import tensorflow as tf
from predictive_monitoring import load_or_generate, make_sequences

# Paths
ARTIFACT_DIR = Path("artifacts")
MODEL_PATH = ARTIFACT_DIR / "model.keras"
SCALER_PATH = ARTIFACT_DIR / "scaler.pkl"
THRESHOLD_PATH = ARTIFACT_DIR / "threshold.json"

st.set_page_config(page_title="Predictive System Monitoring", layout="wide")

st.title("🔍 Predictive System Monitoring Dashboard")
st.markdown(
    "Upload your **system metrics CSV** to detect anomalies using an **LSTM Autoencoder** model."
)

# Sidebar upload
uploaded_file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])
use_synthetic = st.sidebar.checkbox("Use synthetic test data (demo)", value=not uploaded_file)

# Load model + scaler + threshold
if not MODEL_PATH.exists() or not SCALER_PATH.exists() or not THRESHOLD_PATH.exists():
    st.error("⚠️ Model artifacts not found. Please train the model first with `python predictive_monitoring.py train`.")
    st.stop()

model = tf.keras.models.load_model(MODEL_PATH)
scaler = load(SCALER_PATH)
with open(THRESHOLD_PATH) as f:
    threshold = json.load(f)["threshold"]

window = model.input_shape[1]
features = ["cpu", "memory", "disk", "network"]

# Load data
if use_synthetic:
    from predictive_monitoring import generate_synthetic
    df = generate_synthetic()
else:
    df = pd.read_csv(uploaded_file)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    else:
        df["timestamp"] = pd.date_range("2025-01-01", periods=len(df), freq="min")
    if "label" not in df.columns:
        df["label"] = 0

# Scale + sequence
X = scaler.transform(df[features].values)
y = df["label"].values if "label" in df.columns else np.zeros(len(df), dtype=int)
X_seq, y_seq = make_sequences(X, y, window)

# Inference
recon = model.predict(X_seq, verbose=0)
errors = np.mean(np.square(X_seq - recon), axis=(1, 2))
pred = (errors > threshold).astype(int)

# Map back to timestamps
end_idx = np.arange(window-1, window-1 + len(pred))
df = df.iloc[: len(end_idx)].copy()
df["recon_error"] = errors
df["anomaly"] = pred

# Summary
n_anoms = df["anomaly"].sum()
pct = 100 * n_anoms / len(df)
st.metric("Detected Anomalies", f"{n_anoms}", f"{pct:.2f}% of data")

# Plot metrics with anomalies highlighted
for col in features:
    fig = px.line(df, x="timestamp", y=col, title=f"{col.upper()} usage over time")
    anoms = df[df["anomaly"] == 1]
    fig.add_scatter(
        x=anoms["timestamp"], y=anoms[col],
        mode="markers", name="Anomaly",
        marker=dict(color="red", size=8, symbol="x")
    )
    st.plotly_chart(fig, use_container_width=True)

# Plot reconstruction error
fig_err = px.line(df, x="timestamp", y="recon_error", title="Reconstruction Error over time")
fig_err.add_hline(y=threshold, line_color="red", annotation_text="Threshold")
st.plotly_chart(fig_err, use_container_width=True)

st.success("✅ Analysis complete. Adjust threshold in training if too many/few anomalies are detected.")
