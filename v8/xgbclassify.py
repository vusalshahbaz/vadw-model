"""
5-fold XGBoost on BERT scores and a text encoder. Prints metrics only.

The text encoder is chosen with --encoder (tfidf, bow, word2vec, fasttext).
Several encoders can be listed, separated by commas. The blocks are:

    W                      warmth only
    VAD                    valence, arousal, dominance
    VADW                   valence, arousal, dominance, warmth
    <encoder>              text features, fit on each training fold
    <encoder> + VAD
    <encoder> + VADW

TF-IDF and BoW use 1,000 words. Word2Vec and FastText use a 100-dimensional
mean of the word vectors, trained on that fold only. Positive class is label 1.
scale_pos_weight is n_negative / n_positive on each training fold. With three
classes (munoz-original: 0 ham, 1 spam, 2 smishing) the objective is
multi:softprob and each training row is weighted by n / (k * n_class), so every
class has the same total weight. Numeric
VADW scores are z-scored inside each training fold. Text features are not.

Usage (from src/, venv active):
    python v8/xgbclassify.py --data spam
    python v8/xgbclassify.py --data munoz
    python v8/xgbclassify.py --data munoz-original -m xlmroberta   # 3 classes
    python v8/xgbclassify.py --data hatexplain
    python v8/xgbclassify.py --data dynahate
    python v8/xgbclassify.py --data isot
    python v8/xgbclassify.py --data liar
    python v8/xgbclassify.py --data liar-claude   # hand-annotated VADW, -m ignored
    python v8/xgbclassify.py --data spam -m bert2
    python v8/xgbclassify.py --data spam -m bert-large
    python v8/xgbclassify.py --data spam -m xlmroberta
    python v8/xgbclassify.py --data davidson --encoder tfidf,bow,word2vec,fasttext
"""

from __future__ import annotations

import argparse
import logging
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

HERE = Path(__file__).resolve().parent
SCORE_DIRS = {
    "bert": HERE / "outputs",
    "bert2": HERE / "outputs2",
    "bert-large": HERE / "outputs3",
    "xlmroberta": HERE / "outputs4",
}
VAD = ["V", "A", "D"]
VADW = ["V", "A", "D", "W"]
ENCODERS = {
    "tfidf": "TF-IDF",
    "bow": "BoW",
    "word2vec": "Word2Vec",
    "fasttext": "FastText",
}
TOKEN = re.compile(r"(?u)\b\w\w+\b")
DATASETS = ("spam", "davidson", "munoz", "munoz-original", "hatexplain", "dynahate", "isot", "liar", "liar-claude",
            "spam-claude", "munoz-claude", "munoz-original-claude", "davidson-claude", "hatexplain-claude")
# datasets with more than the two classes 0 and 1
DATASET_CLASSES = {"munoz-original": (0, 1, 2), "munoz-original-claude": (0, 1, 2)}
# VADW annotated by Claude (independent of -m): dataset -> file. liar-claude is the whole set,
# the others are the 1,000-text samples from dataset-creation/claude-sonnet5.5-extra
MANUAL_SCORES = {
    "liar-claude": HERE / "outputs4" / "liar-claude_vadw.txt",
    "spam-claude": HERE / "outputs4" / "spam-claude_vadw.csv",
    "munoz-claude": HERE / "outputs4" / "munoz-claude_vadw.csv",
    "munoz-original-claude": HERE / "outputs4" / "munoz-original-claude_vadw.csv",
    "davidson-claude": HERE / "outputs4" / "davidson-claude_vadw.csv",
    "hatexplain-claude": HERE / "outputs4" / "hatexplain-claude_vadw.csv",
}


def score_path(name: str, model: str) -> Path:
    return MANUAL_SCORES.get(name, SCORE_DIRS[model] / f"{name}_vadw.csv")
N_ESTIMATORS = 300
MAX_DEPTH = 6
LEARNING_RATE = 0.05
TEXT_FEATURES = 1000
EMBED_DIM = 100
EMBED_WINDOW = 5
EMBED_EPOCHS = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--data", required=True, choices=DATASETS)
    parser.add_argument("-m", "--model", choices=tuple(SCORE_DIRS), default="bert")
    parser.add_argument("--encoder", default="tfidf", help="comma-separated: tfidf,bow,word2vec,fasttext")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.encoders = parse_encoders(args.encoder)
    return args


def parse_encoders(value: str) -> list[str]:
    names = []
    for part in value.split(","):
        name = part.strip().lower()
        if not name or name in names:
            continue
        if name not in ENCODERS:
            known = ", ".join(ENCODERS)
            raise SystemExit(f"unknown encoder {name!r}. Choose from: {known}")
        names.append(name)
    if not names:
        raise SystemExit("pass at least one encoder: tfidf, bow, word2vec, fasttext")
    return names


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def quiet_gensim():
    """Hide the inner-BLAS message gensim prints while freeing a model."""

    class Quiet:
        def __enter__(self):
            self.previous = sys.unraisablehook
            sys.unraisablehook = lambda _unraisable: None
            return self

        def __exit__(self, *args):
            sys.unraisablehook = self.previous
            return False

    return Quiet()


def fit_text(encoder: str, train_texts: np.ndarray, test_texts: np.ndarray, seed: int):
    if encoder == "tfidf":
        model = TfidfVectorizer(max_features=TEXT_FEATURES)
        return model.fit_transform(train_texts), model.transform(test_texts)
    if encoder == "bow":
        model = CountVectorizer(max_features=TEXT_FEATURES)
        return model.fit_transform(train_texts), model.transform(test_texts)
    train_tokens = [tokenize(text) for text in train_texts]
    test_tokens = [tokenize(text) for text in test_texts]
    logging.getLogger("gensim").setLevel(logging.ERROR)
    with quiet_gensim():
        if encoder == "word2vec":
            from gensim.models import Word2Vec

            model = Word2Vec(
                sentences=train_tokens,
                vector_size=EMBED_DIM,
                window=EMBED_WINDOW,
                min_count=1,
                sg=1,
                negative=5,
                epochs=EMBED_EPOCHS,
                workers=1,
                seed=seed,
            )
        elif encoder == "fasttext":
            from gensim.models import FastText

            model = FastText(
                sentences=train_tokens,
                vector_size=EMBED_DIM,
                window=EMBED_WINDOW,
                min_count=1,
                sg=1,
                negative=5,
                epochs=EMBED_EPOCHS,
                workers=1,
                seed=seed,
                min_n=3,
                max_n=6,
            )
        else:
            raise SystemExit(f"unknown encoder {encoder}")
        train_vectors = embed_documents(model, train_tokens, encoder == "fasttext")
        test_vectors = embed_documents(model, test_tokens, encoder == "fasttext")
        del model
    return train_vectors, test_vectors


def embed_documents(model, documents: list[list[str]], subwords: bool) -> np.ndarray:
    vectors = np.zeros((len(documents), EMBED_DIM), dtype=np.float64)
    keyed = model.wv
    for index, tokens in enumerate(documents):
        rows = []
        for token in tokens:
            if not subwords and token not in keyed:
                continue
            try:
                rows.append(keyed[token])
            except KeyError:
                continue
        if rows:
            vectors[index] = np.mean(rows, axis=0)
    return vectors


def labels_and_names(frame: pd.DataFrame, classes: tuple[int, ...]) -> tuple[np.ndarray, dict[int, str]]:
    if "label" not in frame.columns:
        raise SystemExit("VADW CSV has no label column")
    text = frame["label"].astype(str).str.strip()
    if set(text).issubset({f"{label}{end}" for label in classes for end in ("", ".0")}):
        y = text.str.replace(".0", "", regex=False).astype(int).to_numpy()
    else:
        raise SystemExit(f"expected labels {'/'.join(map(str, classes))}, got {sorted(set(text))}")
    names = {label: str(label) for label in classes}
    if "label_name" in frame.columns:
        for label in classes:
            mode = frame.loc[y == label, "label_name"].astype(str).mode()
            if len(mode):
                names[label] = str(mode.iloc[0])
    return y.astype(np.int32), names


def fold_transform(train: np.ndarray, test: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std = np.where(std < 1e-8, 1.0, std)
    return (train - mean) / std, (test - mean) / std


def fold_scores(y_true: np.ndarray, y_pred: np.ndarray, classes: list[int]) -> dict[str, np.ndarray]:
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=classes, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    total = int(cm.sum())
    accuracy = np.empty(len(classes), dtype=np.float64)
    for i in range(len(classes)):
        tp = int(cm[i, i])
        tn = total - int(cm[i].sum()) - int(cm[:, i].sum()) + tp
        accuracy[i] = (tp + tn) / total
    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "support": support.astype(np.float64),
        "overall": np.array([float(np.trace(cm) / total)]),
        "macro_precision": np.array([float(precision.mean())]),
        "macro_recall": np.array([float(recall.mean())]),
        "macro_f1": np.array([float(f1.mean())]),
    }


def _mean_std(rows: list[dict[str, np.ndarray]], key: str) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.vstack([row[key] for row in rows])
    if len(rows) == 1:
        return stacked.mean(axis=0), np.zeros(stacked.shape[1])
    return stacked.mean(axis=0), stacked.std(axis=0, ddof=1)


def _pct(value: float) -> str:
    return f"{value * 100:.2f}".replace(".", ",")


def _pm(mean: float, std: float, single: bool) -> str:
    if single:
        return _pct(mean)
    return f"{_pct(mean)}±{_pct(std)}"


def print_metrics(name: str, folds: list[dict[str, np.ndarray]], class_names: dict[int, str]) -> None:
    single = len(folds) == 1
    overall_m, overall_s = _mean_std(folds, "overall")
    prec_m, prec_s = _mean_std(folds, "precision")
    rec_m, rec_s = _mean_std(folds, "recall")
    f1_m, f1_s = _mean_std(folds, "f1")
    macro_p_m, macro_p_s = _mean_std(folds, "macro_precision")
    macro_r_m, macro_r_s = _mean_std(folds, "macro_recall")
    macro_f_m, macro_f_s = _mean_std(folds, "macro_f1")
    print(name)
    print(
        f"  accuracy {_pm(overall_m[0], overall_s[0], single)}  "
        f"recall {_pm(macro_r_m[0], macro_r_s[0], single)}  "
        f"precision {_pm(macro_p_m[0], macro_p_s[0], single)}  "
        f"f1 {_pm(macro_f_m[0], macro_f_s[0], single)}"
    )
    for i in class_names:
        print(
            f"  {class_names[i]:<16} precision {_pm(prec_m[i], prec_s[i], single)}  "
            f"recall {_pm(rec_m[i], rec_s[i], single)}  "
            f"f1 {_pm(f1_m[i], f1_s[i], single)}"
        )
    print()


def make_classifier(y_train: np.ndarray, n_classes: int, seed: int) -> XGBClassifier:
    if n_classes == 2:
        objective = {
            "objective": "binary:logistic",
            "eval_metric": "logloss",
            "scale_pos_weight": int((y_train == 0).sum()) / int((y_train == 1).sum()),
        }
    else:
        objective = {"objective": "multi:softprob", "eval_metric": "mlogloss"}
    return XGBClassifier(
        n_estimators=N_ESTIMATORS,
        max_depth=MAX_DEPTH,
        learning_rate=LEARNING_RATE,
        subsample=0.8,
        colsample_bytree=0.8,
        **objective,
        random_state=seed,
        n_jobs=1,
        verbosity=0,
    )


def class_weights(y_train: np.ndarray, n_classes: int) -> np.ndarray | None:
    """Balanced row weights for 3+ classes; two classes use scale_pos_weight instead."""
    if n_classes == 2:
        return None
    counts = np.bincount(y_train, minlength=n_classes)
    return len(y_train) / (n_classes * counts[y_train])


def main() -> None:
    args = parse_args()
    path = score_path(args.data, args.model)
    if not path.exists():
        raise SystemExit(
            f"VADW CSV not found: {path}\n"
            f"extract it first: python v8/extractvadw.py --data {args.data} -m {args.model}"
        )
    frame = pd.read_csv(path, dtype={"label_name": str, "orig_label": str})
    missing = [name for name in ("text", *VADW) if name not in frame.columns]
    if missing:
        raise SystemExit(f"missing columns: {', '.join(missing)}")
    y, class_names = labels_and_names(frame, DATASET_CLASSES.get(args.data, (0, 1)))
    classes = list(class_names)
    if set(np.unique(y)) != set(classes):
        raise SystemExit(f"expected classes {classes}, got {sorted(set(np.unique(y)))}")
    scores = frame[VADW].to_numpy(dtype=np.float64)
    if np.isnan(scores).any():
        raise SystemExit("VADW features contain NaN")
    texts = frame["text"].astype(str).to_numpy()
    chosen = ", ".join(ENCODERS[name] for name in args.encoders)
    print(f"XGBoost  ·  {'claude (manual)' if args.data in MANUAL_SCORES else args.model}  ·  {args.data}  ·  {' vs '.join(class_names.values())}")
    print(f"cv:      {args.folds}-fold stratified  seed={args.seed}")
    print("rows:    " + "  ".join(f"{class_names[label]} {int((y == label).sum())}" for label in classes))
    print(f"encoder: {chosen}")
    if len(classes) == 2:
        print("weight:  scale_pos_weight = n_negative / n_positive on each training fold")
    else:
        print("weight:  balanced row weights n / (k * n_class) on each training fold")
    print()
    splitter = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    folds = list(splitter.split(np.zeros(len(y)), y))
    printed_scores = False
    for encoder in args.encoders:
        label = ENCODERS[encoder]
        blocks = [
            ("W", False, ["W"]),
            ("VAD", False, VAD),
            ("VADW", False, VADW),
            (label, True, []),
            (f"{label} + VAD", True, VAD),
            (f"{label} + VADW", True, VADW),
        ]
        for name, use_text, columns in blocks:
            if not use_text and printed_scores:
                continue
            numeric = scores[:, [VADW.index(column) for column in columns]] if columns else None
            fold_rows = []
            for train_idx, test_idx in folds:
                y_train = y[train_idx]
                if set(np.unique(y_train)) != set(classes):
                    raise SystemExit("a training split is missing one of the classes")
                X_train = None
                X_test = None
                if use_text:
                    X_train, X_test = fit_text(encoder, texts[train_idx], texts[test_idx], args.seed)
                if numeric is not None:
                    vad_train, vad_test = fold_transform(numeric[train_idx], numeric[test_idx])
                    if X_train is None:
                        X_train, X_test = vad_train, vad_test
                    else:
                        X_train = hstack([X_train, csr_matrix(vad_train)])
                        X_test = hstack([X_test, csr_matrix(vad_test)])
                clf = make_classifier(y_train, len(classes), args.seed)
                clf.fit(X_train, y_train, sample_weight=class_weights(y_train, len(classes)))
                fold_rows.append(fold_scores(y[test_idx], clf.predict(X_test), classes))
            print_metrics(name, fold_rows, class_names)
        printed_scores = True


if __name__ == "__main__":
    main()
