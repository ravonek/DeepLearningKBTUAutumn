"""Tokenizer statistics on TRAIN/VALIDATION only (never test): how each model sees the text.

Usage:  python scripts/tokenizer_stats.py
Writes results/audits/tokenizer_stats.json:
  - Transformer subword fertility (subwords per word) and [UNK] rate, per language;
  - share of texts longer than 64 / 128 / 256 subwords (motivates the max_len study);
  - BiLSTM vocabulary size and validation out-of-vocabulary rate (vocab from train only).
Downloads only the tokenizer (a few MB), not the model weights.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import load_yaml, read_csv, usable_rows  # noqa: E402
from src.text import UNK, build_vocab, encode, load_tokenizer, tokenize  # noqa: E402


def subword_stats(tokenizer, texts):
    """Fertility, [UNK] share and length percentiles for a list of texts."""
    words = [len(t.split()) for t in texts]
    ids = tokenizer(list(texts), add_special_tokens=True, truncation=False)["input_ids"]
    lengths = np.array([len(x) for x in ids])
    unk = sum(x.count(tokenizer.unk_token_id) for x in ids)
    return {"n_texts": len(texts),
            "subwords_per_word": round(float((lengths - 2).sum() / max(sum(words), 1)), 3),
            "unk_share": round(unk / max(int(lengths.sum()), 1), 5),
            "median_len": int(np.median(lengths)), "p95_len": int(np.percentile(lengths, 95)),
            "share_longer_than": {str(k): round(float((lengths > k).mean()), 4) for k in (64, 128, 256)}}


def main():
    """Compute and save the statistics."""
    paths = load_yaml("configs/data.yaml")["paths"]
    tcfg, lcfg = load_yaml("configs/transformer.yaml"), load_yaml("configs/lstm.yaml")
    train = usable_rows(read_csv(paths["train"]))
    val = usable_rows(read_csv(paths["validation"]))
    out = {"note": "computed on train/validation only", "transformer": {}, "lstm": {}}
    tok = load_tokenizer(tcfg["model_name"], tcfg.get("model_revision"))
    out["transformer"]["model"] = tcfg["model_name"]
    for lang in ("ru", "kz"):
        out["transformer"][lang] = subword_stats(tok, train.loc[train["language"] == lang, "text"])
    prep = lcfg["preprocessing"]
    train_tok = [tokenize(t, prep["lowercase"], prep["keep_emoji"]) for t in train["text"]]
    vocab = build_vocab(train_tok, lcfg["vocab"]["max_size"], lcfg["vocab"]["min_freq"])
    out["lstm"]["vocab_size"] = len(vocab)
    for lang in ("ru", "kz"):
        toks = [tokenize(t, prep["lowercase"], prep["keep_emoji"])
                for t in val.loc[val["language"] == lang, "text"]]
        ids = [i for t in toks for i in encode(t, vocab, 10**6)]
        out["lstm"][f"val_oov_rate_{lang}"] = round(ids.count(vocab[UNK]) / max(len(ids), 1), 4)
    path = ROOT / "results" / "audits" / "tokenizer_stats.json"
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
