"""
Train two case-sensitive models on the Sonnet VADW file and save both.

Dataset:
    /kaggle/input/datasets/vusalshabazov/vadw-sonnet5-5/dataset_vadw.csv

    bert-large-cased     /kaggle/working/bert_large_cased
    xlm-roberta-large    /kaggle/working/xlm_roberta_large

Each folder gets model.pt, the tokenizer, config.json, and history.csv.
Spam and Davidson rows are left out. Mean pooling, Huber loss, 10 epochs,
early stop patience 3. GPU training uses float16. Turn on a GPU and
Internet so the models can download.

    python kaggle.py
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, BertModel

DATA_PATH = Path("/kaggle/input/datasets/vusalshabazov/vadw/dataset_vadw.csv")
WORK_DIR = Path("/kaggle/working")
SCORES = ("V", "A", "D", "W")
HELD_OUT = ("spam", "davidson")
MODELS = (
    {"name": "bert-large-cased", "folder": "bert_large_cased", "batch_size": 8, "accum_steps": 2},
    {"name": "xlm-roberta-large", "folder": "xlm_roberta_large", "batch_size": 4, "accum_steps": 4},
)


def load_encoder(model_name: str) -> nn.Module:
    if model_name.startswith("bert-"):
        return BertModel.from_pretrained(model_name, add_pooling_layer=False)
    return AutoModel.from_pretrained(model_name)


class VadwModel(nn.Module):
    def __init__(self, model_name: str, dropout: float) -> None:
        super().__init__()
        self.encoder = load_encoder(model_name)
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
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--out", type=Path, default=WORK_DIR)
    parser.add_argument("--models", default="bert-large-cased,xlm-roberta-large")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--head_lr", type=float, default=1e-3)
    parser.add_argument("--layer_decay", type=float, default=0.9)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--huber_beta", type=float, default=0.1)
    parser.add_argument("--val_fraction", type=float, default=0.1)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    args, _ = parser.parse_known_args()
    return args


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def find_annotation(folder: Path) -> Path:
    if folder.is_file():
        return folder
    if not folder.exists():
        raise SystemExit(f"dataset folder not found: {folder}")
    named = folder / "dataset_vadw.csv"
    if named.exists():
        return named
    matches = sorted(path for path in folder.rglob("*.csv") if path.is_file())
    preferred = [path for path in matches if path.name == "dataset_vadw.csv"]
    if preferred:
        return preferred[0]
    if len(matches) == 1:
        return matches[0]
    raise SystemExit(f"could not choose a csv in {folder}")


def load_training_frame(annotation: Path) -> tuple[pd.DataFrame, int]:
    frame = pd.read_csv(annotation)
    missing = [name for name in ("dataset", "text", *SCORES) if name not in frame.columns]
    if missing:
        raise SystemExit(f"annotation file is missing columns: {', '.join(missing)}")
    frame = frame.dropna(subset=["text", *SCORES]).copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame = frame.loc[frame["text"].ne("")].copy()
    before = len(frame)
    frame = frame.loc[~frame["dataset"].isin(HELD_OUT)].copy()
    return frame.reset_index(drop=True), before - len(frame)


def split_frame(frame: pd.DataFrame, val_fraction: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    val_index: list[int] = []
    for _, part in frame.groupby("dataset"):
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


def run_epoch(
    model,
    loader,
    device,
    huber_beta: float,
    optimizer=None,
    scheduler=None,
    scaler=None,
    accum_steps: int = 1,
) -> tuple[float, np.ndarray]:
    training = optimizer is not None
    model.train(training)
    use_amp = bool(training and scaler is not None and scaler.is_enabled())
    total_sq = 0.0
    total_abs = np.zeros(len(SCORES), dtype=np.float64)
    seen = 0
    loss_fn = nn.SmoothL1Loss(beta=huber_beta)
    if training:
        optimizer.zero_grad(set_to_none=True)
    for index, batch in enumerate(loader, start=1):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        target = batch["target"].to(device)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                pred = model(input_ids, attention_mask)
                loss = loss_fn(pred, target)
            if training:
                step_loss = loss / accum_steps
                if use_amp:
                    scaler.scale(step_loss).backward()
                else:
                    step_loss.backward()
                if index % accum_steps == 0 or index == len(loader):
                    if use_amp:
                        scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    if use_amp:
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
                    if scheduler is not None:
                        scheduler.step()
        diff = pred.detach().float() - target.detach().float()
        size = int(target.shape[0])
        total_sq += float((diff * diff).sum().cpu())
        total_abs += np.abs(diff.cpu().numpy()).sum(axis=0)
        seen += size
    return total_sq / (seen * len(SCORES)), total_abs / seen


def parameter_groups(model: VadwModel, lr: float, head_lr: float, layer_decay: float) -> list[dict]:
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


def chosen_models(value: str) -> list[dict]:
    wanted = [part.strip() for part in value.split(",") if part.strip()]
    by_name = {spec["name"]: spec for spec in MODELS}
    unknown = [name for name in wanted if name not in by_name]
    if unknown:
        raise SystemExit(f"unknown model: {', '.join(unknown)}")
    return [by_name[name] for name in wanted]


def train_one(spec: dict, args, device, annotation: Path, train_frame: pd.DataFrame, val_frame: pd.DataFrame, dropped: int) -> None:
    dest = args.out / spec["folder"]
    print(f"model:   {spec['name']}  mean pool  dropout {args.dropout}")
    print(f"save to: {dest}")
    print(f"length:  {args.max_length}  batch {spec['batch_size']}  accum {spec['accum_steps']}")
    print()
    tokenizer = AutoTokenizer.from_pretrained(spec["name"])
    model = VadwModel(spec["name"], args.dropout).to(device)
    if device.type == "cuda":
        model.encoder.gradient_checkpointing_enable()
    collate = make_collate(tokenizer.pad_token_id)
    train_loader = DataLoader(
        EncodedTexts(encode(train_frame["text"].tolist(), tokenizer, args.max_length), train_frame[list(SCORES)].to_numpy()),
        batch_size=spec["batch_size"],
        shuffle=True,
        collate_fn=collate,
    )
    val_loader = DataLoader(
        EncodedTexts(encode(val_frame["text"].tolist(), tokenizer, args.max_length), val_frame[list(SCORES)].to_numpy()),
        batch_size=spec["batch_size"],
        shuffle=False,
        collate_fn=collate,
    )
    optimizer = torch.optim.AdamW(parameter_groups(model, args.lr, args.head_lr, args.layer_decay))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    updates = math.ceil(len(train_loader) / max(1, spec["accum_steps"]))
    total_steps = max(1, args.epochs * updates)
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
        train_mse, _ = run_epoch(
            model,
            train_loader,
            device,
            args.huber_beta,
            optimizer,
            scheduler,
            scaler,
            spec["accum_steps"],
        )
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
    dest.mkdir(parents=True, exist_ok=True)
    tokenizer.save_pretrained(dest)
    torch.save(best_state, dest / "model.pt")
    config = {
        "model_name": spec["name"],
        "pooling": "mean",
        "loss": "smooth_l1",
        "huber_beta": args.huber_beta,
        "max_length": args.max_length,
        "batch_size": spec["batch_size"],
        "accum_steps": spec["accum_steps"],
        "precision": "float16" if device.type == "cuda" else "float32",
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
#         "held_out_rows": int(dropped),
        "annotation": str(annotation),
    }
    (dest / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    pd.DataFrame(history).to_csv(dest / "history.csv", index=False)
    print(f"saved {dest}  (best epoch {best_epoch}, val_mse {best_mse:.4f})")
    print()
    del model, optimizer, scaler, train_loader, val_loader
    if device.type == "cuda":
        torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise SystemExit("--epochs must be at least 1")
    specs = chosen_models(args.models)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = pick_device()
    annotation = find_annotation(args.data)
    frame, dropped = load_training_frame(annotation)
    train_frame, val_frame = split_frame(frame, args.val_fraction, args.seed)
    print(f"annotation: {annotation}")
    print(f"device:  {device}")
    print(f"loss:    smooth L1 beta {args.huber_beta}; the printed error is still MSE")
    print(f"lr:      encoder {args.lr}  head {args.head_lr}  layer decay {args.layer_decay}")
    print(f"epochs:  {args.epochs}  (early stop patience {args.patience})")
    print(f"held out spam and davidson rows: {dropped}")
    print(f"train:   {len(train_frame)}   val: {len(val_frame)}")
    print(train_frame["dataset"].value_counts().to_string())
    print()
    for spec in specs:
        train_one(spec, args, device, annotation, train_frame, val_frame, dropped)


if __name__ == "__main__":
    main()
