"""One plain-PyTorch training loop for both models: seeds, device, loaders,
early stopping on validation Macro-F1, checkpoints and resume."""
import os
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import LSTMDataset, TransformerDataset, lstm_collate, worker_init_fn
from src.metrics import compute_metrics
from src.text import build_vocab, encode, tokenize, transformer_encode


def set_seed(seed):
    """Seed python, numpy and torch (CPU + all GPUs).

    Note: some cuDNN LSTM kernels are non-deterministic on GPU, so two GPU runs with the
    same seed can still differ slightly. We do not force deterministic algorithms because
    that makes training much slower; the 3-seed spread covers this variation.
    """
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """CUDA if available, else Apple MPS, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def make_lstm_loaders(train_df, val_df, prep, vocab_cfg, batch_size, seed):
    """Tokenize, build the vocabulary from TRAIN ONLY, and return (train_loader, val_loader, vocab)."""
    lower, emoji, max_len = prep["lowercase"], prep["keep_emoji"], prep["max_len"]
    train_tokens = [tokenize(t, lower, emoji) for t in train_df["text"]]
    val_tokens = [tokenize(t, lower, emoji) for t in val_df["text"]]
    vocab = build_vocab(train_tokens, vocab_cfg["max_size"], vocab_cfg["min_freq"])
    train_ds = LSTMDataset([encode(t, vocab, max_len) for t in train_tokens], train_df["label_id"])
    val_ds = LSTMDataset([encode(t, vocab, max_len) for t in val_tokens], val_df["label_id"])
    generator = torch.Generator().manual_seed(seed)   # fixes the shuffle order
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              collate_fn=lstm_collate, generator=generator,
                              worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=lstm_collate)
    return train_loader, val_loader, vocab


def make_transformer_loaders(train_df, val_df, tokenizer, max_len, batch_size, seed, *,
                             padding="longest"):
    """Tokenize with the pretrained tokenizer and pad to the selected sequence length."""
    from transformers import DataCollatorWithPadding
    collate = DataCollatorWithPadding(tokenizer, padding=padding,
                                      max_length=max_len if padding == "max_length" else None)
    train_ds = TransformerDataset(dict(transformer_encode(tokenizer, train_df["text"], max_len)),
                                  train_df["label_id"])
    val_ds = TransformerDataset(dict(transformer_encode(tokenizer, val_df["text"], max_len)),
                                val_df["label_id"])
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, collate_fn=collate,
                              generator=generator, worker_init_fn=worker_init_fn)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, collate_fn=collate)
    return train_loader, val_loader


def batch_logits(model, batch, model_type, device):
    """Forward one batch and return logits [B, C]. The only place the two models differ."""
    if model_type == "lstm":
        return model(batch["input_ids"].to(device), batch["lengths"])
    # Only these two inputs: some tokenizers also return token_type_ids, which DistilBERT rejects.
    inputs = {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}
    return model(**inputs).logits


def class_weights_from(label_ids, num_classes):
    """Inverse-frequency weights w_c = N / (C * n_c), from TRAIN labels only."""
    counts = np.bincount(np.asarray(label_ids, dtype=int), minlength=num_classes)
    counts = np.maximum(counts, 1)
    return torch.tensor(len(label_ids) / (num_classes * counts), dtype=torch.float)


@torch.no_grad()
def evaluate(model, loader, model_type, device, loss_fn):
    """Return (mean loss, true ids, predicted ids, probabilities [N, C]) with dropout off."""
    model.eval()
    total_loss, n = 0.0, 0
    y_true, y_pred, probs = [], [], []
    for batch in loader:
        labels = batch["labels"].to(device)
        logits = batch_logits(model, batch, model_type, device).float()
        total_loss += loss_fn(logits, labels).item() * len(labels)
        n += len(labels)
        p = torch.softmax(logits, dim=1)
        probs.append(p.cpu().numpy())
        y_pred.extend(p.argmax(dim=1).cpu().tolist())
        y_true.extend(labels.cpu().tolist())
    return total_loss / max(n, 1), y_true, y_pred, np.concatenate(probs) if probs else np.zeros((0, 0))


def make_optimizer(model, cfg, steps_total):
    """Adam for the LSTM, AdamW + linear warmup/decay schedule for the Transformer."""
    if cfg["optimizer"] == "adam":
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"],
                                     weight_decay=cfg["weight_decay"])
        return optimizer, None
    from transformers import get_linear_schedule_with_warmup
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    warmup = int(cfg["warmup_ratio"] * steps_total)
    return optimizer, get_linear_schedule_with_warmup(optimizer, warmup, steps_total)


def train_model(model, train_loader, val_loader, cfg, model_type, labels, device, ckpt_dir, log=print):
    """Train with early stopping on validation Macro-F1; resume from ckpt_dir/last.pt if present.

    cfg = the `training:` section of the model config. Saves:
      ckpt_dir/best.pt  model weights of the best validation-Macro-F1 epoch
      ckpt_dir/last.pt  everything needed to resume (model, optimizer, scheduler, history)
    Returns a dict with history (list of per-epoch dicts), best epoch, best val metrics, time.
    """
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    num_classes = len(labels)
    weights = None
    if cfg.get("class_weights"):
        weights = class_weights_from(train_loader.dataset.label_ids, num_classes).to(device)
    # CrossEntropyLoss = log-softmax + negative log-likelihood, applied to raw logits.
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    eval_loss_fn = nn.CrossEntropyLoss()   # unweighted, so val loss is comparable across runs
    optimizer, scheduler = make_optimizer(model, cfg, cfg["max_epochs"] * len(train_loader))
    use_amp = bool(cfg.get("fp16")) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    state = {"epoch": 0, "history": [], "best_f1": -1.0, "best_epoch": 0, "bad_epochs": 0,
             "train_seconds": 0.0}
    last_path = ckpt_dir / "last.pt"
    if last_path.exists():
        saved = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        if scheduler is not None and saved.get("scheduler"):
            scheduler.load_state_dict(saved["scheduler"])
        torch.set_rng_state(saved["torch_rng"])
        train_loader.generator.set_state(saved["loader_rng"])
        state = saved["state"]
        log(f"Resumed from {last_path} after epoch {state['epoch']}")

    while state["epoch"] < cfg["max_epochs"] and state["bad_epochs"] < cfg["patience"]:
        epoch = state["epoch"] + 1
        start = time.time()
        model.train()
        total, n = 0.0, 0
        for batch in train_loader:
            labels_b = batch["labels"].to(device)
            optimizer.zero_grad()
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits = batch_logits(model, batch, model_type, device)
                loss = loss_fn(logits.float(), labels_b)
            scaler.scale(loss).backward()              # backprop: d loss / d every parameter
            scaler.unscale_(optimizer)
            # Clip the global gradient norm to 1.0 to avoid exploding gradients (LSTMs especially).
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            total += loss.item() * len(labels_b)
            n += len(labels_b)
        val_loss, y_true, y_pred, _ = evaluate(model, val_loader, model_type, device, eval_loss_fn)
        val = compute_metrics(y_true, y_pred, labels)
        state["train_seconds"] += time.time() - start
        row = {"epoch": epoch, "train_loss": total / max(n, 1), "val_loss": val_loss,
               "val_accuracy": val["accuracy"], "val_macro_f1": val["macro_f1"],
               "seconds": time.time() - start}
        state["history"].append(row)
        log(f"epoch {epoch}: train_loss={row['train_loss']:.4f} val_loss={val_loss:.4f} "
            f"val_acc={val['accuracy']:.4f} val_macro_f1={val['macro_f1']:.4f}")
        if val["macro_f1"] > state["best_f1"]:
            state.update(best_f1=val["macro_f1"], best_epoch=epoch, bad_epochs=0, best_val=val)
            torch.save(model.state_dict(), ckpt_dir / "best.pt")
        else:
            state["bad_epochs"] += 1
        state["epoch"] = epoch
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict() if scheduler is not None else None,
                    "torch_rng": torch.get_rng_state(),
                    "loader_rng": train_loader.generator.get_state(),
                    "state": state}, last_path)
    if state["bad_epochs"] >= cfg["patience"]:
        log(f"Early stopping: no val Macro-F1 improvement for {cfg['patience']} epochs")
    return state
