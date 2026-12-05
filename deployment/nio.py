
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from regression import surrogate, metadata, features, device

allowed = {
    f: metadata["input_space"][f]["allowed_values"]
    for f in features
}

head_pairs = [
    (float(d), float(h))
    for d in allowed["embed_dim"]
    for h in allowed["heads"]
    if int(d) % int(h) == 0
]

groups = {"embed_heads": head_pairs}

for f in features:
    if f not in ("embed_dim", "heads"):
        groups[f] = [(float(v),) for v in allowed[f]]

choices = {
    k: torch.tensor(v, dtype=torch.float32, device=device)
    for k, v in groups.items()
}


def parameter_count(x):
    d = x["embed_dim"]
    h = d * x["mlp_ratio"]
    layers = x["layers"]
    bias = x["bias"]

    return (
        layers * (4*d**2 + 2*d*h + 2*d)
        + 513*d
        + bias * (layers*(7*d+h) + d)
    )


def get_input(logits, temperature):
    x = {}

    for group, values in choices.items():

        prob = F.softmax(logits[group] / temperature, dim=0)

        hard = F.one_hot(
            prob.argmax(), len(prob)
        ).to(prob.dtype)

        selected = hard + (prob - prob.detach())
        result = selected @ values

        if group == "embed_heads":
            x["embed_dim"], x["heads"] = result
        else:
            x[group] = result[0]

    return x


def optimize(max_parameters=12000000, n_starts=12, steps=250):

    best = None
    history = []

    with torch.enable_grad():

        for start in range(n_starts):

            generator = torch.Generator(device="cpu")
            generator.manual_seed(42 + start)

            logits = {
                k: nn.Parameter(
                    torch.randn(len(v), generator=generator)
                    .to(device) * 0.1
                )
                for k, v in choices.items()
            }

            optimizer = torch.optim.Adam(
                list(logits.values()), lr=0.08
            )

            for step in range(steps):

                optimizer.zero_grad()

                temperature = max(0.45, 1.5 - step / steps)

                x = get_input(logits, temperature)

                inputs = torch.stack([
                    x[f] for f in features
                ]).reshape(1, -1)

                pred, std = surrogate(inputs, return_std=True)

                params = parameter_count(x)

                objective = (
                    pred.mean()
                    + 0.08 * params / max_parameters
                    + 0.08 * x["epoch"] / max(allowed["epoch"])
                    + 0.3 * std.mean()
                    + 2.0 * F.relu(
                        params / max_parameters - 1
                    )**2
                )

                objective.backward()
                optimizer.step()

                row = {
                    k: float(v.detach().item())
                    for k, v in x.items()
                }

                row.update({
                    "objective": objective.item(),
                    "pred_val_loss": pred.item(),
                    "ensemble_std": std.item(),
                    "parameter_count": round(params.item())
                })

                if row["parameter_count"] <= max_parameters:

                    if best is None or row["objective"] < best["objective"]:
                        best = row.copy()

                history.append({
                    "start": start + 1,
                    "step": step + 1,
                    "objective": objective.item(),
                    "pred_val_loss": pred.item()
                })

    if best is None:
        raise ValueError("No feasible configuration found")

    best["learning_rate"] = 10 ** best.pop("log10_learning_rate")
    best["pred_perplexity"] = math.exp(best["pred_val_loss"])

    for key in [
        "layers", "embed_dim", "heads",
        "mlp_ratio", "batch_size", "epoch"
    ]:
        best[key] = round(best[key])

    best["bias"] = bool(round(best["bias"]))

    return {
        "best_configuration": best,
        "history": history,
        "total_steps": n_starts * steps,
        "weights_frozen": all(
            not p.requires_grad for p in surrogate.parameters()
        )
    }
