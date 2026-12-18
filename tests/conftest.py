"""Shared pytest fixtures: repo root on sys.path, the synthetic tiny dataset, label list."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LABELS = ["positive", "quality_problem", "delivery_problem", "wrong_item"]


@pytest.fixture
def labels():
    """The four class names in label_id order."""
    return list(LABELS)


@pytest.fixture
def tiny():
    """24 synthetic rows (6 per class, ru + kz) from tests/fixtures/tiny_reviews.csv."""
    df = pd.read_csv(ROOT / "tests/fixtures/tiny_reviews.csv", dtype=str, keep_default_na=False)
    df["label_id"] = df["label_id"].astype(int)
    return df


@pytest.fixture
def tiny_split(tiny):
    """Deterministic train/val split of the tiny data: every 4th row goes to validation."""
    val = tiny.iloc[::4].reset_index(drop=True)
    train = tiny.drop(index=tiny.index[::4]).reset_index(drop=True)
    return train, val


@pytest.fixture
def tiny_hf_dir(tmp_path, tiny):
    """A tiny DistilBERT config + word-level tokenizer saved locally (no internet needed)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import DistilBertConfig, PreTrainedTokenizerFast

    from src.text import tokenize
    specials = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
    words = sorted({w for t in tiny["text"] for w in tokenize(t)})
    vocab = {tok: i for i, tok in enumerate(specials + words)}
    core = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = pre_tokenizers.Whitespace()
    tok = PreTrainedTokenizerFast(tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]",
                                  cls_token="[CLS]", sep_token="[SEP]", do_lower_case=True,
                                  model_input_names=["input_ids", "attention_mask"])
    out = tmp_path / "tiny_hf"
    tok.save_pretrained(out)
    DistilBertConfig(vocab_size=len(vocab), dim=16, n_layers=1, n_heads=2, hidden_dim=32,
                     max_position_embeddings=64, pad_token_id=0).save_pretrained(out)
    return out
