# SpaceGuard AI

End-to-end spacecraft telemetry anomaly detection built on real NASA **SMAP** (Soil Moisture Active Passive) and **MSL** (Mars Science Laboratory) telemetry using PyTorch LSTM forecasting and an interactive Streamlit mission-control dashboard.

## Dashboard Preview

### SMAP — P-1 Telemetry & Hybrid Anomaly Detection
![SMAP P-1 Dashboard](docs/smap_p1_Telemetry.png)

### SMAP — P-1 Anomaly Alert Log
![SMAP P-6 Dashboard](docs/smap_p1_AnomalyAlertLog.png)

### SMAP — P-1 Model Performance
![SMAP P-1 Dashboard](docs/smap_p1_ModelPerformance.png)

## System Architecture
- **Preprocessing (`src/preprocessing.py`):** Chronological 80/20 split, continuous-telemetry-only `StandardScaler` (leaving sparse binary spacecraft command channels unscaled), and 50-step sliding windows.
- **Model (`src/model.py`, `src/train.py`):** 2-layer regularized PyTorch `LSTMForecaster` (40-step lookback to 10-step forecast horizon) with Adam + weight decay, gradient clipping, `ReduceLROnPlateau`, and early stopping.
- **Detection Engine (`src/detect_anomalies.py`):** Validation-calibrated hybrid anomaly score combining EWMA-smoothed forecast MAE with a rolling-variance flatline guard and minimum-duration alert pruning.
- **Mission-Control Dashboard (`src/dashboard.py`):** Interactive Streamlit + Plotly interface with live SMAP/MSL channel switching, dynamic threshold calibration, severity badges, incident logs, and confusion matrices.

## Benchmark Results (NASA Ground Truth)

<!-- Paste the table generated in Step 3 right here -->

> **Note on MSL M-1:** Non-stationary amplitude shifts between the training split and the test stream trigger early false alarms, highlighting a known limitation of static validation thresholds on drifting telemetry regimes.

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Preprocess, train, and evaluate any SMAP or MSL channel
python src/preprocessing.py --channel P-1
python src/train.py --channel P-1
python src/detect_anomalies.py --channel P-1

# 3. Launch the interactive dashboard
streamlit run src/dashboard.py

