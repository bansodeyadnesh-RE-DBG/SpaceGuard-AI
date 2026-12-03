
import pandas as pd
import matplotlib.pyplot as plt

history = pd.read_csv("models/training_history.csv")

plt.figure(figsize=(10, 5))

plt.plot(
    history["epoch"],
    history["train_loss"],
    label="Training Loss"
)

plt.plot(
    history["epoch"],
    history["val_loss"],
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Mean Squared Error")
plt.title("SpaceGuard AI - LSTM Training Performance")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig("models/training_loss.png", dpi=150)

plt.show()


