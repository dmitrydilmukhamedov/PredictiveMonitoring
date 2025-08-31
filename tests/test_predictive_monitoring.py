import pytest
import numpy as np
import pandas as pd
from predictive_monitoring.predictive_monitoring import (
    generate_synthetic,
    load_or_generate,
    make_sequences,
    build_autoencoder
)
import tensorflow as tf

# ----------------------------
# Test synthetic data generation
# ----------------------------
def test_generate_synthetic():
    df = generate_synthetic(n_minutes=100)
    assert isinstance(df, pd.DataFrame)
    assert all(col in df.columns for col in ["cpu", "memory", "disk", "network", "label"])
    assert df.shape[0] == 100

# ----------------------------
# Test loading CSV / synthetic fallback
# ----------------------------
def test_load_or_generate():
    df = load_or_generate(None)  # fallback to synthetic
    assert isinstance(df, pd.DataFrame)
    assert "cpu" in df.columns

# ----------------------------
# Test sequence generation
# ----------------------------
def test_make_sequences():
    df = generate_synthetic(n_minutes=100)
    features = ["cpu", "memory", "disk", "network"]
    X = df[features].values
    y = df["label"].values
    window = 10
    X_seq, y_seq = make_sequences(X, y, window)
    assert X_seq.shape[0] == 91  # 100 - 10 + 1
    assert X_seq.shape[1] == window
    assert X_seq.shape[2] == len(features)
    assert y_seq.shape[0] == 91

# ----------------------------
# Test autoencoder model creation
# ----------------------------
def test_build_autoencoder():
    window = 10
    n_features = 4
    model = build_autoencoder(window, n_features)
    assert isinstance(model, tf.keras.Model)
    # check input/output shapes
    assert model.input_shape[1:] == (window, n_features)
    assert model.output_shape[1:] == (window, n_features)

# ----------------------------
# Smoke test: forward pass
# ----------------------------
def test_model_forward_pass():
    window = 10
    n_features = 4
    model = build_autoencoder(window, n_features)
    X_dummy = np.random.rand(5, window, n_features).astype(np.float32)
    y_pred = model.predict(X_dummy)
    assert y_pred.shape == X_dummy.shape
