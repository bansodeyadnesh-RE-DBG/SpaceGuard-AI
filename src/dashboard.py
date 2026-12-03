import os
import json
import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix


# ==========================================
# SPACEGUARD AI - MULTI-CHANNEL DASHBOARD
# ==========================================

RESULTS_ROOT = "results"
MODELS_ROOT = "models"

st.set_page_config(
    page_title="SpaceGuard AI | Mission Control",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded"
)


def discover_channels():
    """Find all evaluated channels under results/<channel>/."""
    channels = {}
    if os.path.isdir(RESULTS_ROOT):
        for entry in sorted(os.listdir(RESULTS_ROOT)):
            subdir = os.path.join(RESULTS_ROOT, entry)
            csv_path = os.path.join(subdir, "test_predictions.csv")
            metrics_path = os.path.join(subdir, "metrics.json")
            if os.path.isdir(subdir) and os.path.exists(csv_path) and os.path.exists(metrics_path):
                with open(metrics_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                spacecraft = meta.get("spacecraft", "UNKNOWN")
                label = f"{spacecraft} — {entry}"
                channels[label] = {
                    "channel": entry,
                    "spacecraft": spacecraft,
                    "csv": csv_path,
                    "metrics": metrics_path,
                    "history": os.path.join(MODELS_ROOT, entry, "training_history.csv")
                }
    return channels


@st.cache_data
def load_channel_data(csv_path, metrics_path, history_path):
    df = pd.read_csv(csv_path)
    with open(metrics_path, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    history = pd.read_csv(history_path) if os.path.exists(history_path) else None
    return df, metrics, history


def extract_intervals(binary_flags, timesteps):
    intervals = []
    in_event = False
    start_idx = 0

    for idx, val in enumerate(binary_flags):
        if val == 1 and not in_event:
            start_idx = idx
            in_event = True
        elif val == 0 and in_event:
            intervals.append((start_idx, idx - 1, int(timesteps[start_idx]), int(timesteps[idx - 1])))
            in_event = False

    if in_event:
        intervals.append((start_idx, len(binary_flags) - 1, int(timesteps[start_idx]), int(timesteps[-1])))

    return intervals


def apply_min_duration(binary_flags, min_duration):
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


def classify_severity(peak_error, threshold):
    ratio = peak_error / max(threshold, 1e-9)
    if ratio >= 1.25:
        return "CRITICAL"
    if ratio >= 1.0:
        return "WARNING"
    return "NORMAL"


def build_alert_log(df, pred_intervals, threshold):
    rows = []
    for event_id, (s_idx, e_idx, s_step, e_step) in enumerate(pred_intervals, start=1):
        segment = df.iloc[s_idx:e_idx + 1]
        peak_err = float(segment["smoothed_error"].max())
        mean_err = float(segment["smoothed_error"].mean())
        matches_nasa = bool(segment["true_anomaly"].any())

        rows.append({
            "Event ID": f"ALT-{event_id:03d}",
            "Start Step": s_step,
            "End Step": e_step,
            "Duration (steps)": e_step - s_step + 1,
            "Peak Score": round(peak_err, 4),
            "Mean Score": round(mean_err, 4),
            "Severity": classify_severity(peak_err, threshold),
            "Matches NASA Truth": "Yes" if matches_nasa else "False Alarm"
        })

    return pd.DataFrame(rows)


channels = discover_channels()
if not channels:
    st.error(
        "No channel results found under `results/<channel>/`. "
        "Run `python src/detect_anomalies.py --channel P-1` first."
    )
    st.stop()

# ==========================================
# SIDEBAR CONTROLS
# ==========================================

st.sidebar.title("🛰️ SpaceGuard AI")
st.sidebar.caption("NASA SMAP & MSL Telemetry Monitor")
st.sidebar.markdown("---")

selected_label = st.sidebar.selectbox(
    "Spacecraft & Channel",
    options=list(channels.keys())
)
selected = channels[selected_label]

df, saved_metrics, history_df = load_channel_data(
    selected["csv"], selected["metrics"], selected["history"]
)
base_threshold = float(saved_metrics["threshold_value"])

st.sidebar.markdown("---")
st.sidebar.subheader("Detection Controls")
threshold_mult = st.sidebar.slider("Threshold Multiplier", 0.50, 1.50, 1.00, 0.05)
min_duration = st.sidebar.slider(
    "Min Alert Duration (steps)",
    1,
    25,
    int(saved_metrics.get("min_alert_duration", 3)),
    1
)
show_ground_truth = st.sidebar.checkbox("Overlay NASA Ground-Truth Anomalies", value=True)
show_forecast_line = st.sidebar.checkbox("Show LSTM Forecast Overlay", value=True)

st.sidebar.markdown("---")
st.sidebar.subheader("Viewport Window")
min_step = int(df["timestep"].min())
max_step = int(df["timestep"].max())
step_range = st.sidebar.slider("Timestep Range", min_step, max_step, (min_step, max_step), step=50)

# ==========================================
# LIVE RECALCULATION
# ==========================================

active_threshold = base_threshold * threshold_mult
raw_flags = (df["smoothed_error"].to_numpy() > active_threshold).astype(np.uint8)
active_flags = apply_min_duration(raw_flags, min_duration)

timesteps = df["timestep"].to_numpy()
y_true = df["true_anomaly"].to_numpy()

pred_intervals = extract_intervals(active_flags, timesteps)
true_intervals = extract_intervals(y_true, timesteps)

detected_true = sum(
    1 for (s_idx, e_idx, _, _) in true_intervals
    if active_flags[s_idx:e_idx + 1].any()
)
false_alarms = sum(
    1 for (s_idx, e_idx, _, _) in pred_intervals
    if not y_true[s_idx:e_idx + 1].any()
)

live_precision = precision_score(y_true, active_flags, zero_division=0)
live_recall = recall_score(y_true, active_flags, zero_division=0)
live_f1 = f1_score(y_true, active_flags, zero_division=0)

peak_overall_error = float(df["smoothed_error"].max())
system_severity = classify_severity(peak_overall_error, active_threshold)
alert_log_df = build_alert_log(df, pred_intervals, active_threshold)

view_mask = (df["timestep"] >= step_range[0]) & (df["timestep"] <= step_range[1])
view_df = df[view_mask].copy()
view_df["active_anomaly"] = active_flags[view_mask]

# ==========================================
# HEADER & TOP KPI ROW
# ==========================================

st.title(f"🛰️ SpaceGuard AI — {selected['spacecraft']} ({selected['channel']})")
st.caption(
    f"Model: {saved_metrics.get('model_type', 'LSTMForecaster')} | "
    f"Flatline Guard: {'ON' if saved_metrics.get('flatline_guard_active') else 'OFF'} | "
    f"Active Threshold: {active_threshold:.4f}"
)

col1, col2, col3, col4 = st.columns(4)

with col1:
    badge = {"NORMAL": "🟢 NORMAL", "WARNING": "🟡 WARNING", "CRITICAL": "🔴 CRITICAL"}[system_severity]
    st.metric("System Status", badge, delta=f"Peak Score: {peak_overall_error:.3f}")

with col2:
    st.metric(
        "NASA Anomalies Caught",
        f"{detected_true} / {len(true_intervals)}",
        delta=f"{false_alarms} false alarms",
        delta_color="inverse"
    )

with col3:
    st.metric("Point Precision / F1", f"{live_precision:.3f} / {live_f1:.3f}", delta=f"Recall: {live_recall:.3f}")

with col4:
    best_val = f"{history_df['val_loss'].min():.4f}" if history_df is not None else "N/A"
    auc_val = saved_metrics["point_level"].get("roc_auc")
    auc_str = f"ROC-AUC: {auc_val:.4f}" if auc_val is not None else "ROC-AUC: N/A"
    st.metric("Best Validation MSE", best_val, delta=auc_str)

st.markdown("---")

# ==========================================
# TABS
# ==========================================

tab1, tab2, tab3 = st.tabs([
    "📈 Telemetry & Error Monitor",
    "🚨 Anomaly Alert Log",
    "📊 Model Performance"
])

with tab1:
    st.subheader("Spacecraft Telemetry vs. LSTM Forecast")
    fig_tel = go.Figure()
    fig_tel.add_trace(go.Scatter(
        x=view_df["timestep"],
        y=view_df["actual_telemetry"],
        mode="lines",
        name="Actual Telemetry (Scaled)",
        line=dict(color="#38bdf8", width=1.2)
    ))

    if show_forecast_line:
        fig_tel.add_trace(go.Scatter(
            x=view_df["timestep"],
            y=view_df["predicted_telemetry"],
            mode="lines",
            name="LSTM Forecast",
            line=dict(color="#fb923c", width=1.1),
            opacity=0.85
        ))

    if show_ground_truth:
        for _, _, s_step, e_step in true_intervals:
            if e_step >= step_range[0] and s_step <= step_range[1]:
                fig_tel.add_vrect(
                    x0=max(s_step, step_range[0]),
                    x1=min(e_step, step_range[1]),
                    fillcolor="rgba(239, 68, 68, 0.22)",
                    layer="below",
                    line_width=0,
                    annotation_text="NASA Truth",
                    annotation_position="top left",
                    annotation_font_size=10
                )

    fig_tel.update_layout(
        template="plotly_dark",
        height=360,
        margin=dict(l=20, r=20, t=35, b=20),
        xaxis_title="Timestep",
        yaxis_title="Scaled Telemetry",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    st.plotly_chart(fig_tel, use_container_width=True)

    st.subheader("Hybrid Anomaly Score & Threshold")
    fig_err = go.Figure()
    fig_err.add_trace(go.Scatter(
        x=view_df["timestep"],
        y=view_df["smoothed_error"],
        mode="lines",
        name="Anomaly Score",
        line=dict(color="#4ade80", width=1.3)
    ))

    flagged_view = view_df[view_df["active_anomaly"] == 1]
    if not flagged_view.empty:
        fig_err.add_trace(go.Scatter(
            x=flagged_view["timestep"],
            y=flagged_view["smoothed_error"],
            mode="markers",
            name="Flagged Anomalies",
            marker=dict(color="#f43f5e", size=6)
        ))

    fig_err.add_hline(
        y=active_threshold,
        line_dash="dash",
        line_color="#f43f5e",
        line_width=1.8,
        annotation_text=f"Threshold ({active_threshold:.4f})",
        annotation_position="top right"
    )

    if show_ground_truth:
        for _, _, s_step, e_step in true_intervals:
            if e_step >= step_range[0] and s_step <= step_range[1]:
                fig_err.add_vrect(
                    x0=max(s_step, step_range[0]),
                    x1=min(e_step, step_range[1]),
                    fillcolor="rgba(239, 68, 68, 0.22)",
                    layer="below",
                    line_width=0
                )

    fig_err.update_layout(
        template="plotly_dark",
        height=340,
        margin=dict(l=20, r=20, t=35, b=20),
        xaxis_title="Timestep",
        yaxis_title="Anomaly Score",
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0)
    )
    st.plotly_chart(fig_err, use_container_width=True)

with tab2:
    st.subheader("Detected Anomaly Incidents")
    if alert_log_df.empty:
        st.info("No anomalies flagged under the current threshold and duration settings.")
    else:
        st.dataframe(alert_log_df, use_container_width=True, hide_index=True)
        st.download_button(
            label=f"Download {selected['channel']} Alert Log (CSV)",
            data=alert_log_df.to_csv(index=False).encode("utf-8"),
            file_name=f"spaceguard_{selected['channel']}_alerts.csv",
            mime="text/csv"
        )

    st.markdown("---")
    st.subheader("NASA Ground-Truth Anomaly Windows")
    gt_rows = [
        {
            "NASA Event": f"GT-{i:02d}",
            "Start Step": s_step,
            "End Step": e_step,
            "Duration (steps)": e_step - s_step + 1,
            "Status": "Detected" if active_flags[s_idx:e_idx + 1].any() else "Missed"
        }
        for i, (s_idx, e_idx, s_step, e_step) in enumerate(true_intervals, start=1)
    ]
    st.dataframe(pd.DataFrame(gt_rows), use_container_width=True, hide_index=True)

with tab3:
    left_col, right_col = st.columns([3, 2])
    with left_col:
        st.subheader("Training vs. Validation Loss")
        if history_df is not None:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                x=history_df["epoch"], y=history_df["train_loss"],
                mode="lines+markers", name="Training MSE", line=dict(color="#38bdf8", width=2)
            ))
            fig_loss.add_trace(go.Scatter(
                x=history_df["epoch"], y=history_df["val_loss"],
                mode="lines+markers", name="Validation MSE", line=dict(color="#fb923c", width=2)
            ))
            fig_loss.update_layout(
                template="plotly_dark", height=360,
                margin=dict(l=20, r=20, t=20, b=20),
                xaxis_title="Epoch", yaxis_title="Mean Squared Error", hovermode="x unified"
            )
            st.plotly_chart(fig_loss, use_container_width=True)
        else:
            st.warning("Training history CSV not found for this channel.")

    with right_col:
        st.subheader("Live Confusion Matrix (Point-Level)")
        cm = confusion_matrix(y_true, active_flags, labels=[0, 1])
        tn, fp, fn, tp = [int(x) for x in cm.ravel()]
        cm_df = pd.DataFrame(
            [[tn, fp], [fn, tp]],
            index=["Actual Normal (0)", "Actual Anomaly (1)"],
            columns=["Pred Normal (0)", "Pred Anomaly (1)"]
        )
        st.dataframe(cm_df, use_container_width=True)

        st.subheader("Summary Metrics")
        summary_df = pd.DataFrame([
            {"Metric": "Precision (Point)", "Value": f"{live_precision:.4f}"},
            {"Metric": "Recall (Point)", "Value": f"{live_recall:.4f}"},
            {"Metric": "F1-Score (Point)", "Value": f"{live_f1:.4f}"},
            {"Metric": "Event Detection Rate", "Value": f"{detected_true}/{len(true_intervals)}"},
            {"Metric": "False-Alarm Events", "Value": str(false_alarms)},
            {"Metric": "Active Threshold", "Value": f"{active_threshold:.4f}"}
        ])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)