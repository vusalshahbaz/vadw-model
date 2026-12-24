"""
Score VADW with the trained BERT and save one CSV per dataset.

Spam, Muñoz, HateXplain, DynaHate, ISOT, and LIAR use every row in v7/data.
Davidson uses 30% of each original class, so the full 24k file is not scored.
LIAR is false (1) and true (0). The scored text is the statement only.

Usage (from src/, venv active):
    python v8/extractvadw.py
    python v8/extractvadw.py --data munoz
    python v8/extractvadw.py --data hatexplain
    python v8/extractvadw.py --data dynahate
    python v8/extractvadw.py --data isot
    python v8/extractvadw.py --data liar
    python v8/extractvadw.py --data spam -m bert2
    python v8/extractvadw.py --data spam -m bert-large
    python v8/extractvadw.py --data spam -m xlmroberta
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
from transformers import AutoModel, AutoTokenizer, BertModel

HERE = Path(__file__).resolve().parent
V7_DATA = HERE.parent / "v7" / "data"
MODELS = {
    "bert": (HERE / "outputs" / "bert_vadw", HERE / "outputs"),
    "bert2": (HERE / "outputs" / "bert_vadw2", HERE / "outputs2"),
    "bert-large": (HERE / "outputs" / "bert_vadw_large", HERE / "outputs3"),
    "xlmroberta": (HERE / "outputs" / "xlm-roberta", HERE / "outputs4"),
}
SCORES = ("V", "A", "D", "W")
KEEP = ["id", "text", "label", "label_name", "orig_label"]
DATASETS = ("spam", "davidson", "munoz", "hatexplain", "dynahate", "isot", "liar")
SAMPLED = {"davidson"}


def load_encoder(model_name: str) -> nn.Module:
    if model_name.startswith("bert-"):
        return BertModel.from_pretrained(model_name, add_pooling_layer=False)
    return AutoModel.from_pretrained(model_name)


class BertVADW(nn.Module):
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
    def __init__(self, encodings: dict[str, list[list[int]]]) -> None:
        self.input_ids = encodings["input_ids"]
        self.attention_mask = encodings["attention_mask"]

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return {"input_ids": self.input_ids[index], "attention_mask": self.attention_mask[index]}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", choices=(*DATASETS, "all", "both"), default="all")
    parser.add_argument("-m", "--model", choices=tuple(MODELS), default="bert")
    parser.add_argument("--fraction", type=float, default=0.3, help="share of each Davidson class")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(model_dir: Path, device: torch.device) -> tuple[BertVADW, object, int]:
    config_path = model_dir / "config.json"
    weights = model_dir / "model.pt"
    if not config_path.exists() or not weights.exists():
        raise SystemExit(f"trained model not found in {model_dir}\ntrain it first: python v8/trainbert.py")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = BertVADW(config["model_name"], float(config["dropout"]))
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.to(device)
    model.eval()
    return model, tokenizer, int(config["max_length"])


def sample_classes(frame: pd.DataFrame, fraction: float, seed: int) -> pd.DataFrame:
    if not 0 < fraction <= 1:
        raise SystemExit("--fraction must be between 0 and 1")
    pieces = []
    for label, part in frame.groupby("orig_label", sort=True):
        n = min(len(part), max(1, int(round(len(part) * fraction))))
        pieces.append(part.sample(n=n, random_state=seed))
        print(f"  {label}: {n} of {len(part)}")
    return pd.concat(pieces, ignore_index=True)


def load_source(name: str, fraction: float, seed: int) -> pd.DataFrame:
    path = V7_DATA / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"v7 file not found: {path}")
    frame = pd.read_csv(path, dtype={"label_name": str, "orig_label": str})
    missing = [column for column in KEEP if column not in frame.columns]
    if missing:
        raise SystemExit(f"{path.name} is missing columns: {', '.join(missing)}")
    frame = frame.loc[frame["text"].astype(str).str.strip().ne("")].copy()
    if name in SAMPLED:
        print(f"{name} sample, {fraction:.0%} of each class, seed {seed}")
        frame = sample_classes(frame, fraction, seed)
    else:
        print(f"{name}: all {len(frame)} rows")
    return frame.reset_index(drop=True)


def make_collate(pad_id: int):
    def collate(batch: list[dict]) -> dict[str, torch.Tensor]:
        width = max(len(item["input_ids"]) for item in batch)
        input_ids = []
        attention = []
        for item in batch:
            pad = width - len(item["input_ids"])
            input_ids.append(item["input_ids"] + [pad_id] * pad)
            attention.append(item["attention_mask"] + [0] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
        }

    return collate


def predict(model, tokenizer, texts: list[str], max_length: int, batch_size: int, device: torch.device) -> np.ndarray:
    encoded = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    loader = DataLoader(
        EncodedTexts({"input_ids": encoded["input_ids"], "attention_mask": encoded["attention_mask"]}),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=make_collate(tokenizer.pad_token_id),
    )
    chunks = []
    done = 0
    total = len(texts)
    with torch.no_grad():
        for batch in loader:
            pred = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            chunks.append(pred.detach().cpu().numpy())
            done += int(pred.shape[0])
            if done == total or done % (batch_size * 20) == 0:
                print(f"  scored {done}/{total}", flush=True)
    return np.vstack(chunks)


def score_dataset(name: str, model, tokenizer, max_length: int, batch_size: int, fraction: float, seed: int, device, out_dir: Path) -> None:
    frame = load_source(name, fraction, seed)
    scores = predict(model, tokenizer, frame["text"].astype(str).tolist(), max_length, batch_size, device)
    out = frame[KEEP].copy()
    out["label"] = out["label"].astype(int)
    for index, column in enumerate(SCORES):
        out[column] = scores[:, index]
    dest = out_dir / f"{name}_vadw.csv"
    out.to_csv(dest, index=False)
    print(f"wrote {dest}  ({len(out)} rows)")
    print()


def main() -> None:
    args = parse_args()
    model_dir, out_dir = MODELS[args.model]
    out_dir.mkdir(parents=True, exist_ok=True)
    device = pick_device()
    model, tokenizer, max_length = load_model(model_dir, device)
    print(f"model:  {args.model}  {model_dir}")
    print(f"output: {out_dir}")
    print(f"device: {device}")
    if args.data == "all":
        names = DATASETS
    elif args.data == "both":
        names = ("spam", "davidson")
    else:
        names = (args.data,)
    for name in names:
        score_dataset(name, model, tokenizer, max_length, args.batch_size, args.fraction, args.seed, device, out_dir)


if __name__ == "__main__":
    main()
