
import os
import ast
import numpy as np
import pandas as pd

# Dataset locations
BASE_DIR = "datasets/raw"

TRAIN_DIR = os.path.join(BASE_DIR, "data", "data", "train")
TEST_DIR = os.path.join(BASE_DIR, "data", "data", "test")
LABEL_FILE = os.path.join(BASE_DIR, "labeled_anomalies.csv")

print("=" * 55)
print("       SPACEGUARD AI - DATASET INSPECTION")
print("=" * 55)

# Check dataset paths
for path in [TRAIN_DIR, TEST_DIR, LABEL_FILE]:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Missing: {path}\n"
            "Check whether the archive extracted correctly."
        )

# Load anomaly labels
labels = pd.read_csv(LABEL_FILE)

print("\n1. DATASET INFORMATION")
print("-" * 40)

print("Total labelled channels:", len(labels))
print("\nCSV columns:")
print(labels.columns.tolist())

# Count spacecraft channels
print("\nSpacecraft distribution:")
print(labels["spacecraft"].value_counts())

# Select the first SMAP channel
smap_labels = labels[labels["spacecraft"] == "SMAP"]

if smap_labels.empty:
    raise ValueError("No SMAP channels found.")

channel = smap_labels.iloc[0]["chan_id"]

print("\n2. SELECTED TELEMETRY CHANNEL")
print("-" * 40)
print("Channel:", channel)

# Locate corresponding files
train_path = os.path.join(TRAIN_DIR, f"{channel}.npy")
test_path = os.path.join(TEST_DIR, f"{channel}.npy")

if not os.path.exists(train_path):
    raise FileNotFoundError(train_path)

if not os.path.exists(test_path):
    raise FileNotFoundError(test_path)

# Load NumPy arrays
train_data = np.load(train_path)
test_data = np.load(test_path)

print("\n3. TELEMETRY DATA DETAILS")
print("-" * 40)

print("Training shape:", train_data.shape)
print("Testing shape:", test_data.shape)

print("Data type:", train_data.dtype)

print("\nFirst 5 training records:")
print(train_data[:5])

# Extract anomaly labels
row = smap_labels[smap_labels["chan_id"] == channel].iloc[0]

anomalies = ast.literal_eval(row["anomaly_sequences"])

print("\n4. KNOWN ANOMALIES")
print("-" * 40)

print("Anomaly sequences:", anomalies)
print("Number of anomaly sequences:", len(anomalies))

print("\n5. DATASET SUMMARY")
print("-" * 40)

print("Training observations:", len(train_data))
print("Testing observations:", len(test_data))
print("Number of features:", train_data.shape[1]
      if train_data.ndim > 1 else 1)

print("\nDataset inspection completed!")
