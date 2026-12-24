"""
Train bert-base-cased to predict a 4-number VADW vector in [0, 1].

The targets are Claude's scores. The default file is
dataset-creation/claude-opus5.5-extra/dataset_vadw.csv, saved as bert_vadw.
Pass --annotation and --out to train another copy without replacing it.
Texts that also appear in the v7 SMS or Davidson files are left out, so the
later classification is not scored on messages this model has already fit.

The sentence vector is the mean of the token states, not the CLS token alone.
The encoder learning rate warms up, then decays, and lower layers move less
than the top layer. The loss is Huber (smooth L1), which is less pulled by
a few odd annotations than squared error. Training stops early when the
validation mean squared error rises for three epochs.

Usage (from src/, venv active):
    python v8/trainbert.py
    python v8/trainbert.py --epochs 10 --batch_size 16
    python v8/trainbert.py --annotation dataset-creation/claude-sonnet5.5-extra/dataset_vadw.csv --out bert_vadw2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, BertModel

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ANNOTATION = ROOT / "dataset-creation" / "claude-opus5.5-extra" / "dataset_vadw.csv"
V7_DATA = HERE.parent / "v7" / "data"
MODEL_DIR = HERE / "outputs" / "bert_vadw"
SCORES = ("V", "A", "D", "W")
MODEL_NAME = "bert-base-cased"
HELD_OUT = ("spam", "davidson")


class BertVADW(nn.Module):
    def __init__(self, model_name: str, dropout: float) -> None:
        super().__init__()
        self.encoder = BertModel.from_pretrained(model_name, add_pooling_layer=False)
        hidden = self.encoder.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, len(SCORES))

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return torch.sigmoid(self.head(self.dropout(pooled)))


class EncodedTexts(Dataset):
    def __init__(self, encodings: dict[str, list[list[int]]], targets: np.ndarray) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]
        self.targets = targets.astype(np.float32)

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> dict[str, list[int] | np.ndarray]:
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "target": self.targets[index],
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--head_lr", type=float, default=1e-3)
    parser.add_argument("--layer_decay", type=float, default=0.9)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--huber_beta", type=float, default=0.1)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--annotation", type=Path, default=ANNOTATION)
    parser.add_argument("--out", default="bert_vadw", help="folder name under v8/outputs")
    return parser.parse_args()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def output_dir(name: str) -> Path:
    path = Path(name)
    if path.is_absolute():
        return path
    return HERE / "outputs" / path


def load_training_frame(annotation: Path) -> tuple[pd.DataFrame, int]:
    if not annotation.exists():
        raise SystemExit(f"annotation file not found: {annotation}")
    frame = pd.read_csv(annotation)
    missing = [name for name in ("dataset", "text", *SCORES) if name not in frame.columns]
    if missing:
        raise SystemExit(f"annotation file is missing columns: {', '.join(missing)}")
    frame = frame.dropna(subset=["text", *SCORES]).copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame = frame.loc[frame["text"].ne("")].copy()
    blocked: set[str] = set()
    for name in HELD_OUT:
        path = V7_DATA / f"{name}.csv"
        if not path.exists():
            raise SystemExit(f"v7 file not found: {path}")
        blocked.update(pd.read_csv(path, usecols=["text"])["text"].astype(str))
    before = len(frame)
    frame = frame.loc[~frame["dataset"].isin(HELD_OUT) & ~frame["text"].isin(blocked)].copy()
    return frame.reset_index(drop=True), before - len(frame)


def split_frame(frame: pd.DataFrame, val_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    val_index: list[int] = []
    for dataset, part in frame.groupby("dataset"):
        n_val = max(1, int(round(len(part) * val_fraction)))
        n_val = min(n_val, len(part) - 1)
        chosen = rng.choice(part.index.to_numpy(), size=n_val, replace=False)
        val_index.extend(int(index) for index in chosen)
    val_set = set(val_index)
    val = frame.loc[frame.index.isin(val_set)].copy()
    train = frame.loc[~frame.index.isin(val_set)].copy()
    return train.reset_index(drop=True), val.reset_index(drop=True)


def encode(texts: list[str], tokenizer, max_length: int) -> dict[str, list[list[int]]]:
    encoded = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    return {"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}


def make_collate(pad_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        width = max(len(item["input_ids"]) for item in batch)
        input_ids = []
        attention = []
        targets = []
        for item in batch:
            pad = width - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
            targets.append(item["target"])
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "target": torch.tensor(np.stack(targets), dtype=torch.float32),
        }

    return collate


def run_epoch(model, loader, device, huber_beta: float, optimizer=None, scheduler=None) -> tuple[float, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    total_sq = 0.0
    total_abs = np.zeros(len(SCORES), dtype=np.float64)
    seen = 0
    loss_fn = nn.SmoothL1Loss(beta=huber_beta)
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        target = batch["target"].to(device)
        with torch.set_grad_enabled(training):
            pred = model(input_ids, attention_mask)
            loss = loss_fn(pred, target)
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                if scheduler is not None:
                    scheduler.step()
        diff = pred.detach() - target.detach()
        size = int(target.shape[0])
        total_sq += float((diff * diff).sum().cpu())
        total_abs += np.abs(diff.cpu().numpy()).sum(axis=0)
        seen += size
    return total_sq / (seen * len(SCORES)), total_abs / seen


def parameter_groups(model: BertVADW, lr: float, head_lr: float, layer_decay: float) -> list[dict]:
    groups = []
    layers = list(model.encoder.encoder.layer)
    pieces = [(model.encoder.embeddings.named_parameters(), layer_decay ** len(layers))]
    for index, layer in enumerate(layers):
        pieces.append((layer.named_parameters(), layer_decay ** (len(layers) - 1 - index)))

    def add(named, scale: float) -> None:
        decay, plain = [], []
        for name, param in named:
            if not param.requires_grad:
                continue
            if param.ndim == 1 or name.endswith("bias") or "LayerNorm" in name:
                plain.append(param)
            else:
                decay.append(param)
        if decay:
            groups.append({"params": decay, "lr": lr * scale, "weight_decay": 0.01})
        if plain:
            groups.append({"params": plain, "lr": lr * scale, "weight_decay": 0.0})

    for named, scale in pieces:
        add(named, scale)
    groups.append({"params": list(model.head.parameters()), "lr": head_lr, "weight_decay": 0.0})
    return groups


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()
    annotation = args.annotation if args.annotation.is_absolute() else ROOT / args.annotation
    dest = output_dir(args.out)
    if dest.resolve() == MODEL_DIR.resolve() and annotation.resolve() != ANNOTATION.resolve():
        raise SystemExit("refusing to replace bert_vadw with a different annotation file")
    if (dest / "model.pt").exists() and dest.resolve() != MODEL_DIR.resolve():
        raise SystemExit(f"{dest} already exists; the current model was left in place")
    frame, dropped = load_training_frame(annotation)
    train_frame, val_frame = split_frame(frame, args.val_fraction, args.seed)
    print(f"annotation: {annotation}")
    print(f"save to:   {dest}")
    print(f"device:  {device}")
    print(f"model:   {MODEL_NAME}  mean pool  dropout {args.dropout}")
    print(f"loss:    smooth L1 beta {args.huber_beta}; the printed error is still MSE")
    print(f"lr:      encoder {args.lr}  head {args.head_lr}  layer decay {args.layer_decay}")
    print(f"length:  {args.max_length}  batch {args.batch_size}")
    print(f"epochs:  {args.epochs}  (early stop patience {args.patience})")
    print(f"held out spam and davidson texts: {dropped}")
    print(f"train:   {len(train_frame)}   val: {len(val_frame)}")
    print(train_frame["dataset"].value_counts().to_string())
    print()

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = BertVADW(MODEL_NAME, args.dropout).to(device)
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(
        EncodedTexts(encode(train_frame["text"].tolist(), tokenizer, args.max_length), train_frame[list(SCORES)].to_numpy()),
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        EncodedTexts(encode(val_frame["text"].tolist(), tokenizer, args.max_length), val_frame[list(SCORES)].to_numpy()),
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(parameter_groups(model, args.lr, args.head_lr, args.layer_decay))
    total_steps = max(1, args.epochs * len(train_loader))
    warmup = max(1, int(0.1 * total_steps))

    def lr_scale(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        remain = max(1, total_steps - warmup)
        return max(0.0, 1.0 - (step - warmup) / remain)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    best_state = None
    best_mse = float("inf")
    best_epoch = 0
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_mse, _ = run_epoch(model, train_loader, device, args.huber_beta, optimizer, scheduler)
        val_mse, val_mae = run_epoch(model, val_loader, device, args.huber_beta)
        mae_text = "  ".join(f"{name} {value:.4f}" for name, value in zip(SCORES, val_mae))
        print(f"epoch {epoch}/{args.epochs}  train_mse {train_mse:.4f}  val_mse {val_mse:.4f}  val_mae {mae_text}", flush=True)
        history.append({"epoch": epoch, "train_mse": train_mse, "val_mse": val_mse, "val_mae": val_mae.tolist()})
        if val_mse < best_mse:
            best_mse = val_mse
            best_epoch = epoch
            stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= args.patience:
                print(f"stopped early at epoch {epoch}; best epoch is {best_epoch}")
                break

    if best_state is None:
        raise SystemExit("training produced no checkpoint")
    model.load_state_dict(best_state)
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(dest)
    torch.save(best_state, dest / "model.pt")
    config = {
        "model_name": MODEL_NAME,
        "pooling": "mean",
        "loss": "smooth_l1",
        "huber_beta": args.huber_beta,
        "max_length": args.max_length,
        "batch_size": args.batch_size,
        "dropout": args.dropout,
        "encoder_lr": args.lr,
        "head_lr": args.head_lr,
        "layer_decay": args.layer_decay,
        "schedule": "warmup_then_linear_decay",
        "scores": list(SCORES),
        "best_epoch": best_epoch,
        "best_val_mse": best_mse,
        "epochs_requested": args.epochs,
        "seed": args.seed,
        "train_rows": int(len(train_frame)),
        "val_rows": int(len(val_frame)),
        "held_out_rows": int(dropped),
        "annotation": str(annotation),
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(history).to_csv(dest / "history.csv", index=False)
    print(f"saved {dest}  (best epoch {best_epoch}, val_mse {best_mse:.4f})")


if __name__ == "__main__":
    main()
