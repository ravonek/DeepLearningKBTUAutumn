"""Loading and saving CSVs, the label map, the train/validation split and PyTorch Datasets."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

ROOT = Path(__file__).resolve().parent.parent

TEST_COLUMNS = ["id", "text", "language", "label", "label_id",
                "platform", "source_url", "date_collected"]
TRAIN_COLUMNS = ["id", "text", "language", "label", "label_id", "source", "source_id",
                 "author_id", "suggested_label", "verified_label", "verification_status"]
# group_id is an extra column (not in the base schema): the unit kept inside one split.
# It is the author id when known, otherwise the product id, otherwise the source id.
EXTRA_COLUMNS = ["group_id"]
STATUSES = ["verified", "ai_labeled", "rejected", "ambiguous"]
USABLE_STATUSES = ["verified", "ai_labeled"]


def load_yaml(path):
    """Read a YAML file (path relative to the repo root or absolute) into a dict."""
    with open(ROOT / path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_labels(path="configs/labels.yaml"):
    """Return the ordered list of class names; list index = label_id."""
    return list(load_yaml(path)["labels"])


def load_languages(path="configs/labels.yaml"):
    """Return the allowed language codes (metadata, not a target)."""
    return list(load_yaml(path)["languages"])


def label_maps(labels):
    """Return (label2id, id2label) dictionaries for a list of class names."""
    label2id = {name: i for i, name in enumerate(labels)}
    id2label = {i: name for i, name in enumerate(labels)}
    return label2id, id2label


def platform_group(platform):
    """'kaspi' for Kaspi.kz test reviews, else 'non_kaspi'.

    Kaspi is also the source of most KazSAnDRA training reviews, so test scores are
    reported separately for the two groups (a Kaspi advantage would hint at domain overlap).
    """
    return "kaspi" if "kaspi" in str(platform).lower() else "non_kaspi"


def read_csv(path):
    """Read a UTF-8 CSV with every column as string; empty cells stay '' (not NaN)."""
    return pd.read_csv(ROOT / path, dtype=str, keep_default_na=False, encoding="utf-8")


def write_csv(df, path):
    """Write a DataFrame as UTF-8 CSV without the index, creating parent folders."""
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8")


def usable_rows(df):
    """Keep only rows whose verification_status may be used for training/validation."""
    return df[df["verification_status"].isin(USABLE_STATUSES)].reset_index(drop=True)


def grouped_split(df, val_fraction=0.15, seed=42, group_col="group_id", label_col="label"):
    """Split rows into (train, val) so that one group never appears in both.

    StratifiedGroupKFold with k = round(1 / val_fraction) folds keeps class
    proportions similar in every fold while keeping each group in exactly one fold.
    We take the first fold as validation (about val_fraction of the rows).
    """
    n_splits = max(2, round(1 / val_fraction))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(splitter.split(df, df[label_col], groups=df[group_col]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[val_idx].reset_index(drop=True)


class LSTMDataset(Dataset):
    """Holds token-id lists for the BiLSTM. Item = (ids, label_id)."""

    def __init__(self, id_lists, label_ids):
        self.id_lists = id_lists
        self.label_ids = [int(x) for x in label_ids]

    def __len__(self):
        return len(self.id_lists)

    def __getitem__(self, i):
        return self.id_lists[i], self.label_ids[i]


def lstm_collate(batch):
    """Pad a batch of id lists with 0 (<PAD>) and return ids [B, T], lengths [B], labels [B]."""
    lengths = torch.tensor([max(1, len(ids)) for ids, _ in batch], dtype=torch.long)
    ids = torch.zeros(len(batch), int(lengths.max()), dtype=torch.long)
    for row, (seq, _) in enumerate(batch):
        ids[row, :len(seq)] = torch.tensor(seq, dtype=torch.long)
    labels = torch.tensor([y for _, y in batch], dtype=torch.long)
    return {"input_ids": ids, "lengths": lengths, "labels": labels}


class TransformerDataset(Dataset):
    """Holds tokenizer outputs (without padding) for the Transformer."""

    def __init__(self, encodings, label_ids):
        self.encodings = encodings          # dict: input_ids -> list of lists, attention_mask -> ...
        self.label_ids = [int(x) for x in label_ids]

    def __len__(self):
        return len(self.label_ids)

    def __getitem__(self, i):
        item = {key: values[i] for key, values in self.encodings.items()}
        item["labels"] = self.label_ids[i]
        return item


def worker_init_fn(worker_id):
    """Seed numpy in each DataLoader worker from torch's per-worker seed (reproducibility)."""
    np.random.seed(torch.initial_seed() % 2**32)
