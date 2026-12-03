import os
import json
import argparse
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)
from model import LSTMForecaster


# ==========================================
# SPACEGUARD AI - ANOMALY DETECTION ENGINE
# ==========================================

PROCESSED_ROOT = "datasets/processed"
MODEL_ROOT = "models"
RESULTS_ROOT = "results"

BATCH_SIZE = 64
EWMA_SPAN = 30
ROLLING_STD_WINDOW = 30
THRESHOLD_PERCENTILE = 99.0
MIN_ALERT_DURATION = 3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def forecast_windows(model, X, pred_steps, batch_size=64):
    x_input = X[:, :-pred_steps, :].astype(np.float32)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_input)),
        batch_size=batch_size,
        shuffle=False
    )

    preds = []
    model.eval()
    with torch.no_grad():
        for (batch,) in loader:
            batch = batch.to(device)
            preds.append(model(batch).cpu().numpy())

    return np.concatenate(preds, axis=0)


def aggregate_forecasts(X_windows, pred_windows, pred_steps):
    num_windows, seq_len, _ = X_windows.shape
    input_len = seq_len - pred_steps
    total_len = num_windows + seq_len - 1

    actual_sum = np.zeros(total_len, dtype=np.float64)
    pred_sum = np.zeros(total_len, dtype=np.float64)
    err_sum = np.zeros(total_len, dtype=np.float64)
    counts = np.zeros(total_len, dtype=np.float64)

    y_true = X_windows[:, -pred_steps:, 0]
    abs_err = np.abs(y_true - pred_windows)

    for i in range(num_windows):
        start = i + input_len
        end = i + seq_len
        actual_sum[start:end] += y_true[i]
        pred_sum[start:end] += pred_windows[i]
        err_sum[start:end] += abs_err[i]
        counts[start:end] += 1.0

    valid_slice = slice(input_len, total_len)
    actual_pts = actual_sum[valid_slice] / counts[valid_slice]
    pred_pts = pred_sum[valid_slice] / counts[valid_slice]
    raw_err = err_sum[valid_slice] / counts[valid_slice]
    timesteps = np.arange(input_len, total_len)

    return timesteps, actual_pts, pred_pts, raw_err


def smooth_errors(errors, span=30):
    return pd.Series(errors).ewm(span=span, adjust=False).mean().to_numpy()


def compute_rolling_std(signal, window=30):
    return (
        pd.Series(signal)
        .rolling(window=window, min_periods=max(5, window // 3))
        .std()
        .bfill()
        .fillna(0.0)
        .to_numpy()
    )


def apply_min_duration(binary_flags, min_duration=3):
    if min_duration <= 1:
        return binary_flags.copy()

    filtered = np.zeros_like(binary_flags)
    in_event = False
    start = 0

    for idx, val in enumerate(binary_flags):
        if val == 1 and not in_event:
            start = idx
            in_event = True
        elif val == 0 and in_event:
            if (idx - start) >= min_duration:
                filtered[start:idx] = 1
            in_event = False

    if in_event and (len(binary_flags) - start) >= min_duration:
        filtered[start:] = 1

    return filtered


def extract_intervals(binary_labels, timesteps):
    intervals = []
    in_event = False
    start = 0

    for idx, val in enumerate(binary_labels):
        if val == 1 and not in_event:
            start = idx
            in_event = True
        elif val == 0 and in_event:
            intervals.append((int(timesteps[start]), int(timesteps[idx - 1])))
            in_event = False

    if in_event:
        intervals.append((int(timesteps[start]), int(timesteps[-1])))

    return intervals


def evaluate_events(true_labels, pred_labels, timesteps):
    true_intervals = extract_intervals(true_labels, timesteps)
    pred_intervals = extract_intervals(pred_labels, timesteps)
    offset = int(timesteps[0])

    detected_true = sum(
        1 for t_start, t_end in true_intervals
        if pred_labels[t_start - offset:t_end - offset + 1].any()
    )
    false_alarms = sum(
        1 for p_start, p_end in pred_intervals
        if not true_labels[p_start - offset:p_end - offset + 1].any()
    )

    return {
        "true_events": len(true_intervals),
        "detected_events": detected_true,
        "predicted_events": len(pred_intervals),
        "false_alarm_events": false_alarms,
        "true_intervals": true_intervals,
        "predicted_intervals": pred_intervals
    }


def plot_results(df, channel, spacecraft, threshold, true_intervals, save_path, show_plot=True):
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    timesteps = df["timestep"].to_numpy()

    ax1.plot(timesteps, df["actual_telemetry"], label="Actual Telemetry", color="#1f77b4", linewidth=1.0)
    ax1.plot(timesteps, df["predicted_telemetry"], label="LSTM Forecast", color="#ff7f0e", linewidth=1.0, alpha=0.85)

    for idx, (start, end) in enumerate(true_intervals):
        ax1.axvspan(start, end, color="red", alpha=0.22, label="NASA Ground-Truth Anomaly" if idx == 0 else None)

    ax1.set_title(f"SpaceGuard AI ({spacecraft} / {channel}) - Telemetry & Hybrid Anomaly Detection")
    ax1.set_ylabel("Scaled Telemetry")
    ax1.legend(loc="upper left")
    ax1.grid(True, alpha=0.3)

    ax2.plot(timesteps, df["smoothed_error"], label="Hybrid Anomaly Score", color="#2ca02c", linewidth=1.1)
    ax2.axhline(
        threshold,
        color="crimson",
        linestyle="--",
        linewidth=1.5,
        label=f"Threshold ({THRESHOLD_PERCENTILE}th Val Percentile = {threshold:.4f})"
    )

    for start, end in true_intervals:
        ax2.axvspan(start, end, color="red", alpha=0.22)

    flagged = df[df["predicted_anomaly"] == 1]
    if not flagged.empty:
        ax2.scatter(flagged["timestep"], flagged["smoothed_error"], color="crimson", s=8, zorder=5, label="Flagged Anomalies")

    ax2.set_xlabel("Timestep")
    ax2.set_ylabel("Anomaly Score")
    ax2.legend(loc="upper left")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Saved plot to: {save_path}")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)


def run_detection(channel="P-1", show_plot=True):
    data_dir = os.path.join(PROCESSED_ROOT, channel)
    model_path = os.path.join(MODEL_ROOT, channel, "best_model.pth")
    results_dir = os.path.join(RESULTS_ROOT, channel)
    os.makedirs(results_dir, exist_ok=True)

    meta_path = os.path.join(data_dir, "metadata.json")
    spacecraft = "SMAP"
    if os.path.exists(meta_path):
        with open(meta_path, "r", encoding="utf-8") as f:
            spacecraft = json.load(f).get("spacecraft", "SMAP")

    print("=" * 55)
    print(f"  SPACEGUARD AI - DETECTION ({spacecraft} / {channel})")
    print("=" * 55)

    checkpoint = torch.load(model_path, map_location=device, weights_only=True)
    pred_steps = checkpoint["pred_steps"]
    seq_len = checkpoint["sequence_length"]
    input_len = seq_len - pred_steps

    model = LSTMForecaster(
        input_dim=checkpoint["input_dim"],
        pred_steps=pred_steps,
        hidden_dim=checkpoint["hidden_dim"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint["dropout"]
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    X_val = np.load(os.path.join(data_dir, "X_val.npy"))
    X_test = np.load(os.path.join(data_dir, "X_test.npy"))
    y_test_points = np.load(os.path.join(data_dir, "y_test_points.npy"))

    val_preds = forecast_windows(model, X_val, pred_steps, BATCH_SIZE)
    test_preds = forecast_windows(model, X_test, pred_steps, BATCH_SIZE)

    # 1. Validation baseline (forecast error + flatline variance profile)
    _, val_actual, _, val_raw_err = aggregate_forecasts(X_val, val_preds, pred_steps)
    val_mae = smooth_errors(val_raw_err, span=EWMA_SPAN)
    val_roll_std = compute_rolling_std(val_actual, window=ROLLING_STD_WINDOW)

    val_std_low = float(np.percentile(val_roll_std, 2.0))
    val_mae_p99 = float(np.percentile(val_mae, THRESHOLD_PERCENTILE))
    flatline_enabled = val_std_low > 0.05

    if flatline_enabled:
        val_flat = np.maximum(0.0, (val_std_low - val_roll_std) / val_std_low)
    else:
        val_flat = np.zeros_like(val_mae)

    val_score = val_mae + (val_mae_p99 * val_flat)
    threshold = float(np.percentile(val_score, THRESHOLD_PERCENTILE))
    stat_threshold = float(val_score.mean() + 3.0 * val_score.std())

    # 2. Test scoring
    timesteps, actual_pts, pred_pts, test_raw_err = aggregate_forecasts(X_test, test_preds, pred_steps)
    test_mae = smooth_errors(test_raw_err, span=EWMA_SPAN)
    test_roll_std = compute_rolling_std(actual_pts, window=ROLLING_STD_WINDOW)

    if flatline_enabled:
        test_flat = np.maximum(0.0, (val_std_low - test_roll_std) / val_std_low)
    else:
        test_flat = np.zeros_like(test_mae)

    test_score = test_mae + (val_mae_p99 * test_flat)

    y_true_pts = y_test_points[input_len:input_len + len(test_score)]
    min_len = min(len(test_score), len(y_true_pts))

    timesteps = timesteps[:min_len]
    actual_pts = actual_pts[:min_len]
    pred_pts = pred_pts[:min_len]
    test_raw_err = test_raw_err[:min_len]
    test_score = test_score[:min_len]
    y_true_pts = y_true_pts[:min_len]

    raw_flags = (test_score > threshold).astype(np.uint8)
    y_pred_pts = apply_min_duration(raw_flags, min_duration=MIN_ALERT_DURATION)

    # 3. Metrics
    pt_precision = float(precision_score(y_true_pts, y_pred_pts, zero_division=0))
    pt_recall = float(recall_score(y_true_pts, y_pred_pts, zero_division=0))
    pt_f1 = float(f1_score(y_true_pts, y_pred_pts, zero_division=0))

    try:
        pt_auc = float(roc_auc_score(y_true_pts, test_score))
    except ValueError:
        pt_auc = None

    cm = confusion_matrix(y_true_pts, y_pred_pts, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    events = evaluate_events(y_true_pts, y_pred_pts, timesteps)

    print(f"Flatline Guard Active:  {flatline_enabled} (Val 2nd-pct std: {val_std_low:.4f})")
    print(f"Active Threshold:       {threshold:.6f}")
    print(f"Point Precision/Recall: {pt_precision:.4f} / {pt_recall:.4f}")
    print(f"Point F1 / ROC-AUC:     {pt_f1:.4f} / {pt_auc:.4f}" if pt_auc else f"Point F1: {pt_f1:.4f}")
    print(f"NASA Anomalies Caught:  {events['detected_events']} / {events['true_events']}")
    print(f"False-Alarm Intervals:  {events['false_alarm_events']}")

    predictions_df = pd.DataFrame({
        "timestep": timesteps,
        "actual_telemetry": actual_pts,
        "predicted_telemetry": pred_pts,
        "raw_error": test_raw_err,
        "smoothed_error": test_score,
        "threshold": threshold,
        "predicted_anomaly": y_pred_pts,
        "true_anomaly": y_true_pts
    })

    csv_path = os.path.join(results_dir, "test_predictions.csv")
    predictions_df.to_csv(csv_path, index=False)

    metrics = {
        "spacecraft": spacecraft,
        "channel": channel,
        "model_type": "LSTMForecaster + Hybrid Flatline Guard",
        "pred_steps": pred_steps,
        "ewma_span": EWMA_SPAN,
        "min_alert_duration": MIN_ALERT_DURATION,
        "flatline_guard_active": flatline_enabled,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "threshold_value": threshold,
        "stat_threshold_value": stat_threshold,
        "point_level": {
            "precision": pt_precision,
            "recall": pt_recall,
            "f1_score": pt_f1,
            "roc_auc": pt_auc,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp
        },
        "event_level": {
            "true_events": events["true_events"],
            "detected_events": events["detected_events"],
            "predicted_events": events["predicted_events"],
            "false_alarm_events": events["false_alarm_events"]
        }
    }

    with open(os.path.join(results_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    plot_path = os.path.join(results_dir, "anomaly_plot.png")
    plot_results(predictions_df, channel, spacecraft, threshold, events["true_intervals"], plot_path, show_plot=show_plot)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SpaceGuard AI Anomaly Detection")
    parser.add_argument("--channel", type=str, default="P-1", help="Channel ID to evaluate")
    parser.add_argument("--no-show", action="store_true", help="Save plot without opening window")
    args = parser.parse_args()

    run_detection(channel=args.channel, show_plot=not args.no_show)