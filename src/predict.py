"""Load a trained run from results/runs/EXPxx and predict class probabilities for raw text.

Works offline: the LSTM needs vocab.json + preprocessing.json + best.pt; the Transformer
needs the tokenizer and model config saved in the run's hf/ folder + best.pt.
"""
import time
from pathlib import Path

import torch
import yaml

from src.data import ROOT, lstm_collate
from src.models import build_lstm, build_transformer
from src.text import encode, load_lstm_preprocessing, tokenize


def checkpoint_dir(run_dir, cfg):
    """Where best.pt / last.pt live: the configured dir (e.g. Google Drive) or run_dir/checkpoints."""
    if cfg["training"].get("checkpoint_dir"):
        return Path(cfg["training"]["checkpoint_dir"]) / Path(run_dir).name
    return Path(run_dir) / "checkpoints"


def load_pipeline(run_dir, device=None):
    """Return a dict with the model (eval mode), its preprocessing and the label list.

    Raises FileNotFoundError("Model not trained ...") if the weights are missing.
    """
    run_dir = ROOT / run_dir
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    weights = checkpoint_dir(run_dir, cfg) / "best.pt"
    if not weights.exists():
        raise FileNotFoundError(f"Model not trained: {weights} does not exist")
    device = device or torch.device("cpu")
    labels = cfg["labels"]
    pipe = {"cfg": cfg, "labels": labels, "device": device, "type": cfg["model_type"]}
    if cfg["model_type"] == "lstm":
        vocab, settings = load_lstm_preprocessing(run_dir)
        model = build_lstm(len(vocab), len(labels), cfg["model"])
        pipe.update(vocab=vocab, settings=settings)
    else:
        from transformers import AutoTokenizer
        model = build_transformer(run_dir / "hf", labels, pretrained=False)
        pipe["tokenizer"] = AutoTokenizer.from_pretrained(run_dir / "hf")
    model.load_state_dict(torch.load(weights, map_location=device))
    model.to(device).eval()
    pipe["model"] = model
    return pipe


def tokens_for(pipe, text):
    """The tokens the model actually sees for one text (for the demo / error analysis)."""
    if pipe["type"] == "lstm":
        s = pipe["settings"]
        toks = tokenize(text, s["lowercase"], s["keep_emoji"])[: s["max_len"]]
        return [t if t in pipe["vocab"] else f"{t}→<UNK>" for t in toks]
    ids = pipe["tokenizer"](text, truncation=True, max_length=pipe["cfg"]["max_len"])["input_ids"]
    return pipe["tokenizer"].convert_ids_to_tokens(ids)


@torch.no_grad()
def predict_proba(pipe, texts, max_len=None, batch_size=64):
    """Return a list of probability lists (one per text, class order = pipe['labels']).

    max_len can override the training max length at inference (a live-defense exercise).
    """
    max_len = max_len or pipe["cfg"]["max_len"]
    out = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start:start + batch_size])
        if pipe["type"] == "lstm":
            s = pipe["settings"]
            items = [(encode(tokenize(t, s["lowercase"], s["keep_emoji"]), pipe["vocab"], max_len), 0)
                     for t in chunk]
            batch = lstm_collate(items)
            logits = pipe["model"](batch["input_ids"].to(pipe["device"]), batch["lengths"])
        else:
            enc = pipe["tokenizer"](chunk, truncation=True, max_length=max_len,
                                    padding=True, return_tensors="pt")
            inputs = {k: enc[k].to(pipe["device"]) for k in ("input_ids", "attention_mask")}
            logits = pipe["model"](**inputs).logits
        out.extend(torch.softmax(logits.float(), dim=1).cpu().tolist())
    return out


def predict_one(pipe, text):
    """Predict one review: label, max probability, all probabilities, latency in ms."""
    start = time.perf_counter()
    probs = predict_proba(pipe, [text])[0]
    latency_ms = (time.perf_counter() - start) * 1000
    best = max(range(len(probs)), key=lambda i: probs[i])
    return {"label": pipe["labels"][best], "confidence": probs[best],
            "probs": dict(zip(pipe["labels"], probs)), "latency_ms": latency_ms}
