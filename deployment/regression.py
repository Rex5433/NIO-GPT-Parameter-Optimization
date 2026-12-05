
import json
import math
from pathlib import Path
import torch
import torch.nn as nn

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

with open(ARTIFACTS / "metadata.json") as f:
    metadata = json.load(f)

features = metadata["feature_order"]


class TransformerLossRegressor(nn.Module):

    def __init__(self, input_dim, hidden, depth):
        super().__init__()

        layers = []
        d = input_dim

        for _ in range(depth):
            layers += [nn.Linear(d, hidden), nn.SiLU()]
            d = hidden

        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class NIOSurrogate(nn.Module):

    def __init__(self):
        super().__init__()

        config = metadata["model"]

        self.members = nn.ModuleList([
            TransformerLossRegressor(
                len(features),
                config["hidden"],
                config["depth"]
            )
            for _ in range(config["n_models"])
        ])

        for key in ["x_mean", "x_std", "y_mean", "y_std"]:
            self.register_buffer(
                key,
                torch.tensor(metadata[key], dtype=torch.float32)
            )

        self.log_target = metadata["log_target"]

    def forward(self, x, return_std=False):

        xs = (x - self.x_mean) / self.x_std

        preds = torch.stack([
            m(xs) for m in self.members
        ]) * self.y_std + self.y_mean

        if self.log_target:
            preds = torch.exp(preds)

        mean = preds.mean(0)

        if return_std:
            return mean, preds.std(0, unbiased=False)

        return mean


surrogate = NIOSurrogate().to(device)

surrogate.load_state_dict(
    torch.load(
        ARTIFACTS / "model_v1.pt",
        map_location=device,
        weights_only=True
    )
)

surrogate.eval()

for p in surrogate.parameters():
    p.requires_grad_(False)


def predict(config):

    config = config.copy()

    config["log10_learning_rate"] = math.log10(
        config["learning_rate"]
    )

    x = torch.tensor(
        [[float(config[f]) for f in features]],
        dtype=torch.float32,
        device=device
    )

    with torch.no_grad():
        loss, std = surrogate(x, return_std=True)

    return {
        "predicted_val_loss": loss.item(),
        "predicted_perplexity": math.exp(loss.item()),
        "ensemble_std": std.item()
    }


print("Regression model loaded successfully")
print("Device:", device)
print("Model weights frozen:", all(
    not p.requires_grad for p in surrogate.parameters()
))
