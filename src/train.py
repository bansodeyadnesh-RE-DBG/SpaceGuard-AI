import os
import time
import argparse
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from torch.utils.data import DataLoader, TensorDataset
from model import LSTMForecaster


# ==========================================
# SPACEGUARD AI - MODEL TRAINING ENGINE
# ==========================================

PROCESSED_ROOT = "datasets/processed"
MODEL_ROOT = "models"

EPOCHS = 60
BATCH_SIZE = 32
LEARNING_RATE = 0.001
WEIGHT_DECAY = 1e-4
PATIENCE = 10
PRED_STEPS = 10
HIDDEN_DIM = 48
NUM_LAYERS = 2
DROPOUT = 0.3


def train_channel(channel="P-1"):
    data_dir = os.path.join(PROCESSED_ROOT, channel)
    model_dir = os.path.join(MODEL_ROOT, channel)
    os.makedirs(model_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 55)
    print(f"  SPACEGUARD AI - TRAINING CHANNEL: {channel}")
    print("=" * 55)
    print("Selected device:", device)

    X_train = np.load(os.path.join(data_dir, "X_train.npy"))
    X_val = np.load(os.path.join(data_dir, "X_val.npy"))

    print("Training shape:  ", X_train.shape)
    print("Validation shape:", X_val.shape)

    train_dataset = TensorDataset(torch.from_numpy(X_train.astype(np.float32)))
    val_dataset = TensorDataset(torch.from_numpy(X_val.astype(np.float32)))

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda")
    )

    input_dim = X_train.shape[2]
    seq_len = X_train.shape[1]

    model = LSTMForecaster(
        input_dim=input_dim,
        pred_steps=PRED_STEPS,
        hidden_dim=HIDDEN_DIM,
        num_layers=NUM_LAYERS,
        dropout=DROPOUT
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=3
    )

    print(f"Input features: {input_dim} | Lookback: {seq_len - PRED_STEPS} -> Horizon: {PRED_STEPS}")
    print("Total parameters:", sum(p.numel() for p in model.parameters()))

    best_val_loss = float("inf")
    epochs_without_improvement = 0
    history = []
    start_time = time.time()

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0

        for (batch,) in train_loader:
            batch = batch.to(device, non_blocking=True)
            x = batch[:, :-PRED_STEPS, :]
            y = batch[:, -PRED_STEPS:, 0]

            optimizer.zero_grad(set_to_none=True)
            preds = model(x)
            loss = criterion(preds, y)
            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * batch.size(0)

        train_loss /= len(train_dataset)

        model.eval()
        val_loss = 0.0

        with torch.no_grad():
            for (batch,) in val_loader:
                batch = batch.to(device, non_blocking=True)
                x = batch[:, :-PRED_STEPS, :]
                y = batch[:, -PRED_STEPS:, 0]

                preds = model(x)
                loss = criterion(preds, y)
                val_loss += loss.item() * batch.size(0)

        val_loss /= len(val_dataset)
        scheduler.step(val_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        history.append({
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "val_loss": val_loss
        })

        print(
            f"Epoch [{epoch + 1:02d}/{EPOCHS}] "
            f"Train: {train_loss:.6f} | Val: {val_loss:.6f} | LR: {current_lr:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            epochs_without_improvement = 0

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "channel": channel,
                    "input_dim": input_dim,
                    "pred_steps": PRED_STEPS,
                    "hidden_dim": HIDDEN_DIM,
                    "num_layers": NUM_LAYERS,
                    "dropout": DROPOUT,
                    "sequence_length": seq_len,
                    "best_val_loss": best_val_loss
                },
                os.path.join(model_dir, "best_model.pth")
            )
            print("  -> Best model saved!")
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("\nEarly stopping triggered.")
            break

    history_df = pd.DataFrame(history)
    history_df.to_csv(os.path.join(model_dir, "training_history.csv"), index=False)

    elapsed = time.time() - start_time
    print("\n" + "=" * 55)
    print(f"TRAINING COMPLETED ({channel}) in {elapsed:.2f}s | Best Val MSE: {best_val_loss:.6f}")
    print("=" * 55)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SpaceGuard AI Trainer")
    parser.add_argument("--channel", type=str, default="P-1", help="Channel ID to train")
    args = parser.parse_args()

    train_channel(channel=args.channel)