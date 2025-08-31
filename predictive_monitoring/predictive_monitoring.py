# predictive_monitoring.py
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from joblib import dump, load

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"  # quieter TF logs
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers


ARTIFACT_DIR = Path("artifacts")
ARTIFACT_DIR.mkdir(exist_ok=True)
MODEL_PATH = ARTIFACT_DIR / "model.keras"
SCALER_PATH = ARTIFACT_DIR / "scaler.pkl"
THRESHOLD_PATH = ARTIFACT_DIR / "threshold.json"
SPLITS_PATH = ARTIFACT_DIR / "splits.json"  # train/test slice indices


def generate_synthetic(n_minutes=24*60*14, seed=42):
    """
    Generates a 2-week, per-minute synthetic metric dataset with labeled anomalies.
    Columns: timestamp, cpu, memory, disk, network, label (0/1)
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n_minutes)

    # Base signals with daily seasonality + noise
    cpu = 40 + 15*np.sin(2*np.pi*t/1440) + rng.normal(0, 3, n_minutes)
    mem = 50 + 10*np.sin(2*np.pi*(t+180)/1440) + rng.normal(0, 2, n_minutes)
    disk = 30 + 12*np.sin(2*np.pi*(t+360)/1440) + rng.normal(0, 4, n_minutes)
    net = 20 + 8*np.sin(2*np.pi*(t+720)/1440) + rng.normal(0, 2, n_minutes)

    # Inject anomalies: spikes and level shifts
    label = np.zeros(n_minutes, dtype=int)
    for _ in range(12):
        start = rng.integers(60, n_minutes-60)
        dur = rng.integers(5, 30)
        cpu[start:start+dur] += rng.normal(30, 10, dur)
        mem[start:start+dur] += rng.normal(20, 6, dur)
        disk[start:start+dur] += rng.normal(25, 8, dur)
        net[start:start+dur] += rng.normal(18, 5, dur)
        label[start:start+dur] = 1

    # Clamp to practical bounds
    def clamp(x): return np.clip(x, 0, 100)
    df = pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=n_minutes, freq="min"),
        "cpu": clamp(cpu),
        "memory": clamp(mem),
        "disk": clamp(disk),
        "network": clamp(net),
        "label": label
    })
    return df


def load_or_generate(csv_path: str | None):
    if csv_path is None:
        print("[info] No CSV provided; generating synthetic dataset…")
        return generate_synthetic()
    df = pd.read_csv(csv_path)
    if "timestamp" in df.columns:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    # Ensure expected columns exist
    needed = {"cpu", "memory", "disk", "network"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"CSV missing required columns: {missing}")
    # Optional label
    if "label" not in df.columns:
        df["label"] = 0
    return df


def make_sequences(X, y, window):
    """
    Convert row-wise features into overlapping sequences for LSTM.
    X: shape (N, F), y: (N,)
    Returns X_seq (M, window, F), y_seq (M,) taken as label at the window end.
    """
    N = X.shape[0]
    M = N - window + 1
    seq = np.zeros((M, window, X.shape[1]), dtype=np.float32)
    lab = np.zeros(M, dtype=int)
    for i in range(M):
        seq[i] = X[i:i+window]
        lab[i] = int(np.any(y[i:i+window] == 1))  # if any point in window is anomalous
    return seq, lab


def build_autoencoder(window, n_features, latent=32):
    """
    LSTM Autoencoder: Encoder -> Bottleneck -> Decoder
    """
    inp = layers.Input(shape=(window, n_features))
    x = layers.LSTM(64, return_sequences=True)(inp)
    x = layers.LSTM(32)(x)
    z = layers.Dense(latent, activation="relu")(x)

    x = layers.RepeatVector(window)(z)
    x = layers.LSTM(32, return_sequences=True)(x)
    x = layers.LSTM(64, return_sequences=True)(x)
    out = layers.TimeDistributed(layers.Dense(n_features))(x)

    model = keras.Model(inp, out)
    model.compile(optimizer="adam", loss="mse")
    return model


def train(args):
    df = load_or_generate(args.csv)

    # Train/test split by time (last 20% is test)
    split_idx = int(len(df) * 0.8)
    train_df, test_df = df.iloc[:split_idx], df.iloc[split_idx:]
    with open(SPLITS_PATH, "w") as f:
        json.dump({"split_index": split_idx}, f)

    features = ["cpu", "memory", "disk", "network"]
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[features].values)
    y_train = train_df["label"].values.astype(int)

    X_test = scaler.transform(test_df[features].values)
    y_test = test_df["label"].values.astype(int)

    dump(scaler, SCALER_PATH)

    # Build sequences
    Xtr_seq, ytr_seq = make_sequences(X_train, y_train, args.window)
    Xte_seq, yte_seq = make_sequences(X_test, y_test, args.window)

    # Train only on normal windows (y==0)
    normal_idx = np.where(ytr_seq == 0)[0]
    Xtr_norm = Xtr_seq[normal_idx]

    model = build_autoencoder(args.window, len(features))
    cb = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=3, restore_best_weights=True)
    ]
    history = model.fit(
        Xtr_norm, Xtr_norm,
        validation_split=0.1,
        epochs=args.epochs,
        batch_size=args.batch,
        shuffle=True,
        verbose=1,
        callbacks=cb
    )
    model.save(MODEL_PATH)

    # Set threshold from training reconstruction error (normal windows)
    recon = model.predict(Xtr_norm, verbose=0)
    train_errors = np.mean(np.square(Xtr_norm - recon), axis=(1, 2))
    threshold = float(np.quantile(train_errors, 0.99))  # 99th percentile

    with open(THRESHOLD_PATH, "w") as f:
        json.dump({"threshold": threshold}, f)

    print(f"[done] Saved model → {MODEL_PATH}")
    print(f"[done] Saved scaler → {SCALER_PATH}")
    print(f"[done] Saved threshold → {THRESHOLD_PATH} (mse={threshold:.6f})")
    print(f"[info] Train sequences: {len(Xtr_seq)} (normal used: {len(Xtr_norm)}) | Test sequences: {len(Xte_seq)}")


def evaluate():
    with open(SPLITS_PATH) as f:
        split_idx = json.load(f)["split_index"]

    scaler = load(SCALER_PATH)
    with open(THRESHOLD_PATH) as f:
        threshold = json.load(f)["threshold"]
    model = keras.models.load_model(MODEL_PATH)

    # Recreate the same dataset used in training for eval (synthetic here for simplicity)
    # In real use, keep the original CSV and reuse it here.
    df = generate_synthetic()  # Replace with your original CSV path if needed
    test_df = df.iloc[split_idx:]

    features = ["cpu", "memory", "disk", "network"]
    X_test = scaler.transform(test_df[features].values)
    y_test = test_df["label"].values.astype(int)

    # Build sequences
    window = model.input_shape[1]
    Xte_seq, yte_seq = make_sequences(X_test, y_test, window)

    # Predict reconstruction error
    recon = model.predict(Xte_seq, verbose=0)
    errors = np.mean(np.square(Xte_seq - recon), axis=(1, 2))

    y_pred = (errors > threshold).astype(int)

    print("\n[Evaluation]")
    print(classification_report(yte_seq, y_pred, digits=4))
    print("Confusion Matrix:\n", confusion_matrix(yte_seq, y_pred))


def infer(args):
    scaler = load(SCALER_PATH)
    with open(THRESHOLD_PATH) as f:
        threshold = json.load(f)["threshold"]
    model = keras.models.load_model(MODEL_PATH)
    window = model.input_shape[1]

    df = load_or_generate(args.csv)
    features = ["cpu", "memory", "disk", "network"]
    X = scaler.transform(df[features].values)
    y = df["label"].values.astype(int) if "label" in df.columns else np.zeros(len(df), dtype=int)

    X_seq, y_seq = make_sequences(X, y, window)
    recon = model.predict(X_seq, verbose=0)
    errors = np.mean(np.square(X_seq - recon), axis=(1, 2))
    pred = (errors > threshold).astype(int)

    # Map sequence predictions back to row indices (use window end index)
    end_idx = np.arange(window-1, window-1 + len(pred))
    out = pd.DataFrame({
        "index": end_idx,
        "timestamp": df["timestamp"].iloc[end_idx].values if "timestamp" in df.columns else end_idx,
        "anomaly": pred,
        "recon_error": errors
    })
    save_path = ARTIFACT_DIR / "inference_results.csv"
    out.to_csv(save_path, index=False)
    print(f"[done] Inference results saved → {save_path}")
    print(out.head(10).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description="Predictive System Monitoring (TensorFlow + LSTM AE)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Train the LSTM autoencoder")
    p_train.add_argument("--csv", type=str, default=None, help="Path to metrics CSV (optional)")
    p_train.add_argument("--epochs", type=int, default=15)
    p_train.add_argument("--window", type=int, default=60, help="Sequence window size (minutes)")
    p_train.add_argument("--batch", type=int, default=256)
    p_train.set_defaults(func=train)

    p_eval = sub.add_parser("eval", help="Evaluate on held-out split")
    p_eval.set_defaults(func=lambda args: evaluate())

    p_infer = sub.add_parser("infer", help="Run inference on new metrics CSV")
    p_infer.add_argument("--csv", type=str, default=None, help="Path to metrics CSV (optional)")
    p_infer.set_defaults(func=infer)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
