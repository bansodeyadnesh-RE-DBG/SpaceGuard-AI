import os
import ast
import json
import argparse
import joblib
import numpy as np
import pandas as pd

from sklearn.preprocessing import StandardScaler

# ==========================================
# SPACEGUARD AI - MULTI-CHANNEL PREPROCESSING
# ==========================================

BASE_DIR = "datasets/raw"
PROCESSED_ROOT = "datasets/processed"

TRAIN_DIR = os.path.join(BASE_DIR, "data", "data", "train")
TEST_DIR = os.path.join(BASE_DIR, "data", "data", "test")
LABEL_FILE = os.path.join(BASE_DIR, "labeled_anomalies.csv")

SEQUENCE_LENGTH = 50
TRAIN_STRIDE = 1
TEST_STRIDE = 1
TRAIN_RATIO = 0.80


def load_telemetry(path):
    """Load and clean a telemetry channel."""
    data = np.asarray(np.load(path), dtype=np.float64)

    if data.ndim == 1:
        data = data.reshape(-1, 1)

    if data.ndim != 2 or len(data) <= SEQUENCE_LENGTH:
        raise ValueError(f"Invalid telemetry shape: {data.shape}")

    data[~np.isfinite(data)] = np.nan

    frame = pd.DataFrame(data)
    frame = frame.interpolate(method="linear", limit_direction="both")
    frame = frame.fillna(frame.median())
    frame = frame.fillna(0)

    return frame.to_numpy(dtype=np.float32)


def create_windows(data, sequence_length, stride):
    """Convert continuous telemetry into LSTM sequences."""
    if len(data) < sequence_length:
        raise ValueError("Not enough observations for sequences.")

    windows = np.lib.stride_tricks.sliding_window_view(
        data,
        window_shape=sequence_length,
        axis=0
    )
    windows = np.moveaxis(windows, -1, 1)
    return np.ascontiguousarray(windows[::stride])


def process_dataset(spacecraft="SMAP", channel=None):
    print("=" * 55)
    print("       SPACEGUARD AI - PREPROCESSING")
    print("=" * 55)

    labels = pd.read_csv(LABEL_FILE)

    if channel is not None:
        matched = labels[labels["chan_id"] == channel]
        if matched.empty:
            raise ValueError(f"Channel '{channel}' not found in {LABEL_FILE}.")
        row = matched.iloc[0]
        spacecraft = row["spacecraft"]
    else:
        subset = labels[labels["spacecraft"] == spacecraft.upper()]
        if subset.empty:
            raise ValueError(f"No channels found for spacecraft '{spacecraft}'.")
        row = subset.iloc[0]
        channel = row["chan_id"]
        spacecraft = row["spacecraft"]

    output_dir = os.path.join(PROCESSED_ROOT, channel)
    os.makedirs(output_dir, exist_ok=True)

    print(f"\nSpacecraft: {spacecraft} | Channel: {channel}")

    train_path = os.path.join(TRAIN_DIR, f"{channel}.npy")
    test_path = os.path.join(TEST_DIR, f"{channel}.npy")

    train_data = load_telemetry(train_path)
    test_data = load_telemetry(test_path)

    print(f"Original shapes -> Train: {train_data.shape}, Test: {test_data.shape}")

    split_index = int(len(train_data) * TRAIN_RATIO)
    train_part = train_data[:split_index]
    val_part = train_data[split_index:]

    # Fit scaler ONLY on column 0 (continuous telemetry) of training data
    scaler = StandardScaler()

    train_scaled = train_part.copy()
    val_scaled = val_part.copy()
    test_scaled = test_data.copy()

    train_scaled[:, [0]] = scaler.fit_transform(train_part[:, [0]])
    val_scaled[:, [0]] = scaler.transform(val_part[:, [0]])
    test_scaled[:, [0]] = scaler.transform(test_data[:, [0]])

    X_train = create_windows(train_scaled, SEQUENCE_LENGTH, TRAIN_STRIDE)
    X_val = create_windows(val_scaled, SEQUENCE_LENGTH, TEST_STRIDE)
    X_test = create_windows(test_scaled, SEQUENCE_LENGTH, TEST_STRIDE)

    anomaly_sequences = ast.literal_eval(row["anomaly_sequences"])
    point_labels = np.zeros(len(test_scaled), dtype=np.uint8)

    for start, end in anomaly_sequences:
        start = max(0, int(start))
        end = min(len(point_labels) - 1, int(end))
        if start <= end:
            point_labels[start:end + 1] = 1

    window_labels = np.array([
        int(point_labels[i:i + SEQUENCE_LENGTH].any())
        for i in range(0, len(test_scaled) - SEQUENCE_LENGTH + 1, TEST_STRIDE)
    ], dtype=np.uint8)

    np.save(os.path.join(output_dir, "X_train.npy"), X_train)
    np.save(os.path.join(output_dir, "X_val.npy"), X_val)
    np.save(os.path.join(output_dir, "X_test.npy"), X_test)
    np.save(os.path.join(output_dir, "y_test.npy"), window_labels)
    np.save(os.path.join(output_dir, "y_test_points.npy"), point_labels)
    joblib.dump(scaler, os.path.join(output_dir, "scaler.pkl"))

    metadata = {
        "spacecraft": spacecraft,
        "channel": channel,
        "num_features": int(train_data.shape[1]),
        "sequence_length": SEQUENCE_LENGTH,
        "anomaly_sequences": anomaly_sequences
    }
    with open(os.path.join(output_dir, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=4)

    print("\nPREPROCESSING RESULTS")
    print("-" * 40)
    print("Output folder:     ", output_dir)
    print("Training sequences:", X_train.shape)
    print("Validation seqs:   ", X_val.shape)
    print("Testing sequences: ", X_test.shape)
    print("Anomalous windows: ", int(window_labels.sum()))
    print("Normal windows:    ", int((window_labels == 0).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SpaceGuard AI Preprocessing")
    parser.add_argument("--spacecraft", type=str, default="SMAP", choices=["SMAP", "MSL"])
    parser.add_argument("--channel", type=str, default=None, help="Specific channel ID (e.g., P-1, M-1)")
    args = parser.parse_args()

    process_dataset(spacecraft=args.spacecraft, channel=args.channel)