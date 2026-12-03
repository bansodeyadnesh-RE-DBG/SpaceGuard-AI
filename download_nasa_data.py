
from huggingface_hub import snapshot_download
from pathlib import Path

# Hugging Face dataset repository
REPO_ID = "appleparan/telemanom"

# Download destination
DOWNLOAD_DIR = Path("datasets/raw")
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 55)
print("       SPACEGUARD AI - NASA DATA DOWNLOADER")
print("=" * 55)

print("\nConnecting to Hugging Face...")
print("Downloading NASA SMAP and MSL telemetry data.")

try:
    downloaded_path = snapshot_download(
        repo_id=REPO_ID,
        repo_type="dataset",
        local_dir=str(DOWNLOAD_DIR),
        allow_patterns=[
            "data/data/train/*.npy",
            "data/data/test/*.npy",
            "labeled_anomalies.csv"
        ]
    )

    print("\nDownload completed!")

    # Verify downloaded files
    train_dir = DOWNLOAD_DIR / "data" / "data" / "train"
    test_dir = DOWNLOAD_DIR / "data" / "data" / "test"
    labels_file = DOWNLOAD_DIR / "labeled_anomalies.csv"

    train_files = list(train_dir.glob("*.npy"))
    test_files = list(test_dir.glob("*.npy"))

    print("\nDOWNLOAD VERIFICATION")
    print("-" * 40)
    print("Training channels:", len(train_files))
    print("Testing channels:", len(test_files))
    print("Labels CSV exists:", labels_file.exists())

    if len(train_files) == 82 and len(test_files) == 82:
        print("\nAll 82 channels downloaded successfully!")
    else:
        print("\nWARNING: Expected 82 channels in each split.")

    if not labels_file.exists():
        print("WARNING: Anomaly labels file is missing.")

    print("\nDataset location:", downloaded_path)

except Exception as error:
    print("\nDOWNLOAD FAILED!")
    print("Error:", error)
