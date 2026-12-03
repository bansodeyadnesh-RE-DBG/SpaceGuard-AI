import torch
import torch.nn as nn


class LSTMForecaster(nn.Module):

    def __init__(
        self,
        input_dim,
        pred_steps=10,
        hidden_dim=80,
        num_layers=2,
        dropout=0.2
    ):
        super().__init__()

        self.input_dim = input_dim
        self.pred_steps = pred_steps
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )

        self.head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, pred_steps)
        )

    def forward(self, x):
        # x: (batch, input_len, input_dim)
        out, _ = self.lstm(x)

        # Use final timestep representation to forecast next pred_steps
        last_hidden = out[:, -1, :]

        # Output shape: (batch, pred_steps)
        return self.head(last_hidden)


if __name__ == "__main__":
    model = LSTMForecaster(input_dim=25, pred_steps=10)
    sample = torch.randn(4, 40, 25)
    result = model(sample)

    print("Model test successful!")
    print("Input shape:", sample.shape)
    print("Output shape:", result.shape)
    print("Parameters:", sum(p.numel() for p in model.parameters()))
