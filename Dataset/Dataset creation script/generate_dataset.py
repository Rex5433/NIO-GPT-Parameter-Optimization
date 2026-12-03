"""V2: resumable GPT training experiment generator, with a 100,000-row safety cap."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

VOCAB_SIZE = 256  # Fixed UTF-8 byte tokenizer; no tokenizer training required.
FIELDS = [
    "run_id", "seed", "epoch", "layers", "embed_dim", "heads", "mlp_ratio",
    "mlp_hidden_dim", "bias", "learning_rate", "batch_size", "dropout",
    "seq_len", "parameter_count", "train_windows", "val_windows", "optimizer_steps_epoch", "cumulative_optimizer_steps",
    "epoch_train_tokens", "cumulative_train_tokens", "train_loss", "val_loss",
    "val_perplexity", "train_seconds", "eval_seconds", "cumulative_seconds",
    "peak_gpu_memory_mb", "device", "dataset_id", "torch_version",
]


@dataclass(frozen=True)
class Config:
    run_id: str
    seed: int
    layers: int
    embed_dim: int
    heads: int
    mlp_ratio: int
    bias: bool
    learning_rate: float
    batch_size: int
    dropout: float = 0.1


class ByteWindows(Dataset):
    def __init__(self, payload: bytes, seq_len: int):
        self.tokens = torch.tensor(list(payload), dtype=torch.long)
        self.seq_len = seq_len
        self.n_windows = max(0, (len(self.tokens) - 1) // seq_len)
        if not self.n_windows:
            raise ValueError(f"Not enough text for seq_len={seq_len}; supply more data.")

    def __len__(self):
        return self.n_windows

    def __getitem__(self, idx):
        start = idx * self.seq_len
        return self.tokens[start : start + self.seq_len], self.tokens[start + 1 : start + self.seq_len + 1]


class Block(nn.Module):
    def __init__(self, width: int, heads: int, ratio: int, dropout: float, bias: bool):
        super().__init__()
        self.ln1 = nn.LayerNorm(width, elementwise_affine=True, bias=bias)
        self.qkv = nn.Linear(width, 3 * width, bias=bias)
        self.proj = nn.Linear(width, width, bias=bias)
        self.ln2 = nn.LayerNorm(width, elementwise_affine=True, bias=bias)
        self.ff = nn.Sequential(
            nn.Linear(width, width * ratio, bias=bias), nn.GELU(),
            nn.Linear(width * ratio, width, bias=bias), nn.Dropout(dropout),
        )
        self.heads = heads
        self.dropout = dropout

    def forward(self, x):
        b, t, width = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(width, dim=-1)
        q = q.reshape(b, t, self.heads, width // self.heads).transpose(1, 2)
        k = k.reshape(b, t, self.heads, width // self.heads).transpose(1, 2)
        v = v.reshape(b, t, self.heads, width // self.heads).transpose(1, 2)
        a = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0,
        )
        a = a.transpose(1, 2).contiguous().reshape(b, t, width)
        x = x + self.proj(a)
        return x + self.ff(self.ln2(x))


class SmallGPT(nn.Module):
    def __init__(self, cfg: Config, seq_len: int):
        super().__init__()
        if cfg.embed_dim % cfg.heads:
            raise ValueError("Embedding dimension must be divisible by heads")
        self.token = nn.Embedding(VOCAB_SIZE, cfg.embed_dim)
        self.pos = nn.Embedding(seq_len, cfg.embed_dim)
        self.dropout = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList([
            Block(cfg.embed_dim, cfg.heads, cfg.mlp_ratio, cfg.dropout, cfg.bias)
            for _ in range(cfg.layers)
        ])
        self.final_ln = nn.LayerNorm(cfg.embed_dim, bias=cfg.bias)
        self.lm_head = nn.Linear(cfg.embed_dim, VOCAB_SIZE, bias=False)
        self.lm_head.weight = self.token.weight  # Tied input/output embeddings.
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, nn.Linear) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x, targets=None):
        _, t = x.shape
        positions = torch.arange(t, device=x.device)
        h = self.dropout(self.token(x) + self.pos(positions)[None, :, :])
        for block in self.blocks:
            h = block(h)
        logits = self.lm_head(self.final_ln(h))
        loss = None if targets is None else F.cross_entropy(
            logits.reshape(-1, VOCAB_SIZE), targets.reshape(-1)
        )
        return logits, loss


def choose_configs(count: int, seed: int, repeats: int, max_params: int, seq_len: int) -> list[Config]:
    """Sample diverse hyperparameter combinations, then repeat with independent seeds."""
    if repeats < 1:
        raise ValueError("--repeats must be positive")
    pool = []
    for layers in (2, 3, 4, 5, 6):
        for width in (128, 192, 256, 320, 384):
            for heads in (4, 6, 8, 12):
                if width % heads:
                    continue
                for ratio in (2, 3, 4):
                    for lr in (1e-4, 2e-4, 3e-4, 5e-4):
                        for bias in (True, False):
                            for batch in (8, 16):
                                for dropout in (0.0, 0.1, 0.2):
                                    # Exact count, including tied embeddings; no GPU allocation here.
                                    # 256*width token embedding + seq_len*width position
                                    # + 4*width*width attention + 2*ratio*width*width MLP per layer,
                                    # plus LayerNorms and optional biases, final LN.
                                    attn = 4 * width * width + (4 * width if bias else 0)
                                    ff = 2 * ratio * width * width + (width * ratio + width if bias else 0)
                                    ln = (4 if bias else 2) * width
                                    final_ln = width + (width if bias else 0)
                                    n_params = width * (VOCAB_SIZE + seq_len) + layers * (attn + ff + ln) + final_ln
                                    if n_params <= max_params:
                                        pool.append((layers, width, heads, ratio, lr, bias, batch, dropout))
    # Deterministic random ordering across base configurations.
    rng = random.Random(seed)
    rng.shuffle(pool)
    needed = math.ceil(count / repeats)
    if needed > len(pool):
        raise ValueError(f"Requested {count} runs requires {needed} base configurations; only {len(pool)} available. Increase --max-params or lower --repeats.")
    configs = []
    for i in range(count):
        base = pool[i // repeats]
        lay, width, heads, ratio, lr, bias, batch, dropout = base
        configs.append(Config(f"run_{i+1:05d}", seed + i + 1, lay, width, heads, ratio, bias, lr, batch, dropout))
    return configs


def load_text(args):
    if args.text_file:
        payload = Path(args.text_file).read_bytes()
        if len(payload) < 4096:
            raise ValueError("Custom text file needs at least 4,096 bytes")
        cut = int(len(payload) * 0.9)
        # Disjoint contiguous text regions, avoiding random-window leakage.
        train, val = payload[:cut], payload[cut:]
        ds_id = "custom:" + hashlib.sha256(payload).hexdigest()[:16]
    else:
        try:
            from datasets import load_dataset
        except ImportError as e:
            raise RuntimeError("Install requirements.txt, or supply --text-file") from e
        print("Loading WikiText-2 from Hugging Face (first run requires internet)...", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
        train = "\n".join(ds["train"]["text"]).encode("utf-8")
        val = "\n".join(ds["validation"]["text"]).encode("utf-8")
        ds_id = "Salesforce/wikitext:wikitext-2-raw-v1"
    if args.train_tokens:
        train = train[: args.train_tokens]
    if args.val_tokens:
        val = val[: args.val_tokens]
    return train, val, ds_id


def atomic_save(payload, path: Path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def append_row(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    new_file = not path.exists() or path.stat().st_size == 0
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
        file.flush()
        os.fsync(file.fileno())


def read_keys(path: Path):
    if not path.exists():
        return set()
    with path.open(newline="", encoding="utf-8") as file:
        return {(r["run_id"], int(r["epoch"])) for r in csv.DictReader(file)}


def ensure_logged(path: Path, row: dict, logged: set):
    key = (row["run_id"], int(row["epoch"]))
    if key not in logged:
        append_row(path, row)
        logged.add(key)


def loaders(train, val, seq_len, batch_size, seed, epoch):
    # Epoch-specific shuffle makes resuming independent of earlier RNG draws.
    generator = torch.Generator().manual_seed(seed + 10000 * epoch)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, generator=generator, num_workers=0),
        DataLoader(val, batch_size=batch_size, shuffle=False, num_workers=0),
    )


def fit_one_epoch(model, loader, optimizer, device, amp_dtype, scaler):
    model.train()
    total_loss, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss = model(x, y)
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        tokens = y.numel()
        total_loss += loss.item() * tokens
        count += tokens
    return total_loss / count


@torch.no_grad()
def evaluate(model, loader, device, amp_dtype):
    model.eval()
    total_loss, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            _, loss = model(x, y)
        tokens = y.numel()
        total_loss += loss.item() * tokens
        count += tokens
    return total_loss / count


def validate_csv(path: Path, expected_rows: int | None = None) -> dict:
    import collections
    issues = []
    keys = set()
    counts = collections.Counter()
    rows = 0
    if not path.exists():
        return {"rows": 0, "runs": 0, "issues": ["CSV not found"]}
    with path.open(newline="", encoding="utf-8") as f:
        rd = csv.DictReader(f)
        if rd.fieldnames != FIELDS:
            issues.append("Column list differs from V2 schema")
        for row in rd:
            rows += 1
            try:
                key = (row["run_id"], int(row["epoch"]))
                if key in keys:
                    issues.append(f"Duplicate key {key}")
                keys.add(key)
                counts[row["run_id"]] += 1
                if int(row["embed_dim"]) % int(row["heads"]):
                    issues.append(f"Invalid head width: {key}")
                if int(row["mlp_hidden_dim"]) != int(row["embed_dim"]) * int(row["mlp_ratio"]):
                    issues.append(f"Invalid MLP width: {key}")
                for name in ("train_loss", "val_loss", "val_perplexity", "train_seconds", "eval_seconds", "peak_gpu_memory_mb"):
                    if not math.isfinite(float(row[name])):
                        issues.append(f"Non-finite {name}: {key}")
                if abs(float(row["val_loss"]) - math.log(float(row["val_perplexity"]))) > 1e-3:
                    issues.append(f"Perplexity mismatch: {key}")
                if int(row["epoch_train_tokens"]) <= 0:
                    issues.append(f"No train tokens: {key}")
            except (ValueError, TypeError, KeyError, OverflowError) as exc:
                issues.append(f"Malformed row {rows}: {exc}")
            if len(issues) > 30:
                issues.append("Too many errors; stopping validation")
                break
    if expected_rows is not None and rows != expected_rows:
        issues.append(f"Expected {expected_rows} rows; found {rows}")
    return {"rows": rows, "runs": len(counts), "issues": issues}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", type=int, default=5, help="Total planned runs, fixed for a given output directory")
    p.add_argument("--epochs", type=int, default=20, help="Epochs per run, fixed for V2 plan")
    p.add_argument("--repeats", type=int, default=2, help="Training seeds per distinct hyperparameter configuration")
    p.add_argument("--max-params", type=int, default=12_000_000, help="Exclude models above this number of trainable parameters")
    p.add_argument("--stop-after-runs", type=int, default=None, help="Stop after this cumulative number of completed runs; resume later with same plan")
    p.add_argument("--max-rows", type=int, default=100_000, help="Hard safety cap; cannot exceed 100000")
    p.add_argument("--seq-len", type=int, default=256)
    p.add_argument("--train-tokens", type=int, default=150000, help="Max training bytes; zero uses whole split")
    p.add_argument("--val-tokens", type=int, default=30000, help="Max validation bytes; zero uses whole split")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--text-file", type=str, default=None)
    p.add_argument("--out", type=Path, default=Path("results_v2"))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--validate-only", action="store_true", help="Check the current CSV and exit")
    p.add_argument("--keep-checkpoints", action="store_true", help="Keep every completed checkpoint (uses considerable disk space)")
    args = p.parse_args()
    if args.validate_only:
        result = validate_csv(args.out / "epoch_results.csv")
        print(json.dumps(result, indent=2))
        if result["issues"]:
            raise SystemExit(1)
        return
    if min(args.runs, args.epochs, args.seq_len, args.repeats, args.max_params) < 1:
        p.error("Runs, epochs, seq-len, repeats and max-params must be positive")
    if args.max_rows < 1 or args.max_rows > 100_000:
        p.error("--max-rows must be between 1 and 100000")
    if args.runs * args.epochs > args.max_rows:
        p.error(f"Planned {args.runs * args.epochs:,} rows exceeds --max-rows={args.max_rows:,}")
    if args.stop_after_runs is not None and not (1 <= args.stop_after_runs <= args.runs):
        p.error("--stop-after-runs must be between 1 and --runs")
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device))
    if device.type == "cuda" and not torch.cuda.is_available():
        p.error("CUDA requested but PyTorch cannot detect a CUDA GPU")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if device.type == "cuda" else None
    print(f"Device: {device} | CUDA mixed precision: {amp_dtype}", flush=True)
    train_bytes, val_bytes, ds_id = load_text(args)
    train_ds, val_ds = ByteWindows(train_bytes, args.seq_len), ByteWindows(val_bytes, args.seq_len)
    metadata = {
        "schema_version": 2, "dataset_id": ds_id, "seq_len": args.seq_len,
        "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
        "val_sha256": hashlib.sha256(val_bytes).hexdigest(),
        "runs": args.runs, "epochs": args.epochs, "seed": args.seed,
        "repeats": args.repeats, "max_params": args.max_params,
        "torch_version": torch.__version__,
    }
    configs_path = args.out / "configs.json"
    if configs_path.exists():
        saved = json.loads(configs_path.read_text(encoding="utf-8"))
        if saved["metadata"] != metadata:
            raise ValueError("Experiment/data configuration changed; use the same arguments or a new --out directory")
        cfgs = [Config(**v) for v in saved["configs"]]
    else:
        cfgs = choose_configs(args.runs, args.seed, args.repeats, args.max_params, args.seq_len)
        tmp = configs_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"metadata": metadata, "configs": [asdict(c) for c in cfgs]}, indent=2), encoding="utf-8")
        os.replace(tmp, configs_path)
    csv_path = args.out / "epoch_results.csv"
    if csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8") as f:
            if csv.DictReader(f).fieldnames != FIELDS:
                raise ValueError("Existing CSV does not match V2 schema; use a new --out directory")
    logged = read_keys(csv_path)
    print(f"Planned {len(cfgs):,} independent runs x {args.epochs} epochs = {len(cfgs)*args.epochs:,} rows", flush=True)
    completed = sum(all((cfg.run_id, epoch) in logged for epoch in range(1, args.epochs + 1)) for cfg in cfgs)
    stop_at = args.stop_after_runs or args.runs
    for idx, cfg in enumerate(cfgs, 1):
        if idx > stop_at:
            break
        checkpoint_path = args.out / f"{cfg.run_id}_checkpoint.pt"
        if all((cfg.run_id, epoch) in logged for epoch in range(1, args.epochs + 1)):
            if checkpoint_path.exists() and not args.keep_checkpoints:
                checkpoint_path.unlink()
            continue
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(cfg.seed)
        model = SmallGPT(cfg, args.seq_len).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, weight_decay=0.1)
        scaler = torch.amp.GradScaler("cuda") if amp_dtype == torch.float16 else None
        num_params = sum(param.numel() for param in model.parameters())
        start_epoch, cumulative_seconds = 1, 0.0
        if checkpoint_path.exists():
            # Never load checkpoint files from untrusted sources.
            ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
            if ckpt["config"] != asdict(cfg):
                raise ValueError(f"Checkpoint configuration mismatch: {checkpoint_path}")
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if scaler is not None and ckpt["scaler"] is not None:
                scaler.load_state_dict(ckpt["scaler"])
            if ckpt.get("cpu_rng") is not None:
                torch.set_rng_state(ckpt["cpu_rng"])
            if device.type == "cuda" and ckpt.get("cuda_rng") is not None:
                torch.cuda.set_rng_state_all(ckpt["cuda_rng"])
            ensure_logged(csv_path, ckpt["last_row"], logged)
            start_epoch = ckpt["epoch"] + 1
            cumulative_seconds = ckpt["cumulative_seconds"]
        elif any(k[0] == cfg.run_id for k in logged):
            raise RuntimeError(f"Partial CSV for {cfg.run_id} but no checkpoint. Restore checkpoint or start a new experiment output directory.")
        print(f"{cfg.run_id} ({idx}/{args.runs}) | layers={cfg.layers} width={cfg.embed_dim} heads={cfg.heads} ratio={cfg.mlp_ratio} params={num_params:,} | starting epoch={start_epoch}", flush=True)
        for epoch in range(start_epoch, args.epochs + 1):
            tr_loader, va_loader = loaders(train_ds, val_ds, args.seq_len, cfg.batch_size, cfg.seed, epoch)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
                torch.cuda.synchronize(device)
            tic = time.perf_counter()
            tr_loss = fit_one_epoch(model, tr_loader, optimizer, device, amp_dtype, scaler)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            train_seconds = time.perf_counter() - tic
            tic = time.perf_counter()
            va_loss = evaluate(model, va_loader, device, amp_dtype)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            eval_seconds = time.perf_counter() - tic
            cumulative_seconds += train_seconds + eval_seconds
            peak_mem = torch.cuda.max_memory_allocated(device) / 1048576 if device.type == "cuda" else 0.0
            train_steps = len(tr_loader)
            row = {
                "run_id": cfg.run_id, "seed": cfg.seed, "epoch": epoch,
                "layers": cfg.layers, "embed_dim": cfg.embed_dim, "heads": cfg.heads,
                "mlp_ratio": cfg.mlp_ratio, "mlp_hidden_dim": cfg.embed_dim * cfg.mlp_ratio,
                "bias": cfg.bias, "learning_rate": cfg.learning_rate,
                "batch_size": cfg.batch_size, "dropout": cfg.dropout,
                "seq_len": args.seq_len, "parameter_count": num_params,
                "train_windows": len(train_ds), "val_windows": len(val_ds),
                "optimizer_steps_epoch": train_steps, "cumulative_optimizer_steps": epoch * train_steps,
                "epoch_train_tokens": len(train_ds) * args.seq_len,
                "cumulative_train_tokens": epoch * len(train_ds) * args.seq_len,
                "train_loss": tr_loss, "val_loss": va_loss,
                "val_perplexity": math.exp(min(va_loss, 700)),
                "train_seconds": train_seconds, "eval_seconds": eval_seconds,
                "cumulative_seconds": cumulative_seconds,
                "peak_gpu_memory_mb": peak_mem,
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
                "dataset_id": ds_id, "torch_version": torch.__version__,
            }
            checkpoint = {
                "config": asdict(cfg), "epoch": epoch, "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scaler": scaler.state_dict() if scaler is not None else None,
                "cpu_rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "cumulative_seconds": cumulative_seconds, "last_row": row,
            }
            atomic_save(checkpoint, checkpoint_path)
            ensure_logged(csv_path, row, logged)
            print(f"  epoch {epoch:02d} | train={tr_loss:.4f} val={va_loss:.4f} ppl={row['val_perplexity']:.2f} time={train_seconds:.1f}s", flush=True)
        if not args.keep_checkpoints and checkpoint_path.exists():
            checkpoint_path.unlink()
        completed += 1
        if completed % 25 == 0:
            print(f"Progress: {completed:,}/{args.runs:,} completed runs | {len(logged):,}/{args.runs*args.epochs:,} rows", flush=True)
    print(f"Finished invocation. Dataset: {csv_path.resolve()} | logged rows: {len(logged):,}")
    result = validate_csv(csv_path)
    print(f"Validation: rows={result['rows']:,}; runs={result['runs']:,}; issues={len(result['issues'])}")
    if result["issues"]:
        print("Validation issues:", result["issues"][:10])
        raise SystemExit(1)


if __name__ == "__main__":
    main()
