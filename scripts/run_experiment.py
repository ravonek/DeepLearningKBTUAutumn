"""Run one or all experiments from configs/experiments.yaml (only after check_ready prints READY).

Usage:
  python scripts/run_experiment.py --exp EXP04
  python scripts/run_experiment.py --all
  python scripts/run_experiment.py --exp EXP04 --force     # new attempt of a COMPLETED run

Each run writes results/runs/EXPxx[_rN]/: config.yaml, history.csv, metrics.json (validation
only), environment.json, training.log, status.json; and appends a row to results/experiments.csv.
A crashed or disconnected run (status RUNNING) is resumed from its last checkpoint.
Completed runs are never overwritten: --force creates a new attempt folder.
"""
import argparse
import copy
import csv
import json
import platform
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402

from src.data import ROOT, load_labels, load_yaml, read_csv, usable_rows  # noqa: E402
from src.models import build_lstm, build_transformer, count_parameters  # noqa: E402
from src.predict import checkpoint_dir  # noqa: E402
from src.text import save_lstm_preprocessing  # noqa: E402
from src.train import (get_device, make_lstm_loaders, make_transformer_loaders,  # noqa: E402
                       set_seed, train_model)

LOG_COLUMNS = ["exp_id", "attempt", "run_dir", "model_type", "model_name", "seed", "max_len",
               "status", "best_epoch", "epochs_run", "val_accuracy", "val_macro_f1",
               "train_seconds", "params", "device", "n_train", "n_val", "started", "finished",
               "command", "error"]


def now():
    """Current UTC time as ISO string."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def build_config(exp_id, exp, labels):
    """Merge the model config with the experiment row (seed, max_len) into one run config."""
    cfg = copy.deepcopy(load_yaml(f"configs/{exp['model']}.yaml"))
    cfg.update(exp_id=exp_id, seed=exp["seed"], max_len=exp["max_len"], labels=labels,
               purpose=exp.get("purpose", ""))
    cfg["preprocessing"]["max_len"] = exp["max_len"]
    return cfg


def resolve_revision(name):
    """Return the exact Hugging Face commit hash of a model (recorded for reproducibility)."""
    from huggingface_hub import model_info
    return model_info(name).sha


def environment(cfg, device, test_sha, started):
    """Collect library versions, hardware, seed, git commit and command for environment.json."""
    import numpy
    import sklearn
    import transformers
    code = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    return {
        "python": sys.version, "platform": platform.platform(),
        "torch": torch.__version__, "transformers": transformers.__version__,
        "numpy": numpy.__version__, "sklearn": sklearn.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "machine": platform.machine(), "processor": platform.processor(),
        "seed": cfg["seed"], "git_commit": code.stdout.strip() or None,
        "test_sha256": test_sha, "model_revision": cfg.get("model_revision"),
        "command": " ".join([sys.executable] + sys.argv), "started": started, "finished": None,
    }


def run_one(cfg, run_dir, train_df, val_df, test_sha=None, pretrained=True, log_extra=print):
    """Train one experiment into run_dir and return the final training state dict.

    pretrained=False is only for unit tests (tiny local Transformer config, no download).
    """
    run_dir.mkdir(parents=True, exist_ok=True)
    log_file = open(run_dir / "training.log", "a", encoding="utf-8")

    def log(msg):
        line = f"[{now()}] {msg}"
        log_file.write(line + "\n")
        log_file.flush()
        log_extra(line)

    set_seed(cfg["seed"])
    device = get_device()
    labels = cfg["labels"]
    t = cfg["training"]
    started = now()
    if cfg["model_type"] == "lstm":
        train_loader, val_loader, vocab = make_lstm_loaders(
            train_df, val_df, cfg["preprocessing"], cfg["vocab"], t["batch_size"], cfg["seed"])
        save_lstm_preprocessing(run_dir, vocab, cfg["preprocessing"])
        model = build_lstm(len(vocab), len(labels), cfg["model"])
    else:
        if pretrained and not cfg.get("model_revision"):
            cfg["model_revision"] = resolve_revision(cfg["model_name"])
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], revision=cfg.get("model_revision"))
        model = build_transformer(cfg["model_name"], labels, cfg.get("model_revision"), pretrained)
        # Reuse one sequence shape on MPS to bound Metal's graph cache across varied reviews.
        padding = "max_length" if device.type == "mps" else "longest"
        cfg["preprocessing"]["padding"] = padding
        train_loader, val_loader = make_transformer_loaders(
            train_df, val_df, tokenizer, cfg["max_len"], t["batch_size"], cfg["seed"], padding=padding)
        # Save tokenizer + architecture config so prediction works offline from best.pt.
        tokenizer.save_pretrained(run_dir / "hf")
        model.config.save_pretrained(run_dir / "hf")
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, allow_unicode=True, sort_keys=False)
    total, trainable = count_parameters(model)
    log(f"{cfg['exp_id']} {cfg['model_type']} seed={cfg['seed']} max_len={cfg['max_len']} "
        f"device={device} params={total} trainable={trainable} n_train={len(train_df)} n_val={len(val_df)}")
    env = environment(cfg, device, test_sha, started)
    state = train_model(model, train_loader, val_loader, t, cfg["model_type"], labels, device,
                        checkpoint_dir(run_dir, cfg), log)
    env["finished"] = now()
    (run_dir / "environment.json").write_text(json.dumps(env, indent=2), encoding="utf-8")
    pd.DataFrame(state["history"]).to_csv(run_dir / "history.csv", index=False)
    metrics = {"split": "validation", "best_epoch": state["best_epoch"],
               "epochs_run": state["epoch"], "train_seconds": state["train_seconds"],
               "params_total": total, "params_trainable": trainable,
               "n_train": len(train_df), "n_val": len(val_df), "best_val": state.get("best_val")}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    log(f"done: best epoch {state['best_epoch']} val_macro_f1={state['best_f1']:.4f}")
    log_file.close()
    state.update(params=total, device=str(device), started=started, finished=env["finished"])
    return state


def append_log(row, path):
    """Append one row to results/experiments.csv (header written if the file is new)."""
    path = ROOT / path
    is_new = not path.exists() or path.stat().st_size == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in LOG_COLUMNS})


def status_of(run_dir):
    """Read status.json of a run folder ('RUNNING', 'COMPLETED', 'FAILED' or None)."""
    path = run_dir / "status.json"
    return json.loads(path.read_text())["status"] if path.exists() else None


def pick_run_dir(runs_dir, exp_id, force):
    """Choose the folder for this attempt.

    RUNNING (interrupted) -> resume in it. COMPLETED -> skip (None) unless force -> new attempt.
    FAILED -> new attempt. Returns (path or None, attempt number).
    """
    attempts = sorted(p for p in runs_dir.glob(f"{exp_id}*") if p.is_dir()
                      and (p.name == exp_id or p.name.startswith(exp_id + "_r")))
    if not attempts:
        return runs_dir / exp_id, 1
    last = max(attempts, key=lambda p: 1 if p.name == exp_id else int(p.name.split("_r")[1]))
    n = 1 if last.name == exp_id else int(last.name.split("_r")[1])
    status = status_of(last)
    if status in (None, "RUNNING"):
        return last, n
    if status == "COMPLETED" and not force:
        return None, n
    return runs_dir / f"{exp_id}_r{n + 1}", n + 1


def main():
    """Parse arguments, enforce the readiness gate, run the requested experiments."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--exp")
    group.add_argument("--all", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    from scripts.check_ready import check_ready
    ready, reasons, info = check_ready()
    if not ready:
        print("BLOCKED - training refused:")
        for r in reasons:
            print("  -", r)
        return 1
    if args.force:
        answer = input("--force starts a NEW attempt of a completed run. Type 'yes' to continue: ")
        if answer.strip() != "yes":
            return 1

    data_cfg = load_yaml("configs/data.yaml")["paths"]
    exps = load_yaml("configs/experiments.yaml")["experiments"]
    labels = load_labels()
    train_df = usable_rows(read_csv(data_cfg["train"]))
    val_df = usable_rows(read_csv(data_cfg["validation"]))
    # label_id is recomputed from the label name so it always follows configs/labels.yaml.
    for df in (train_df, val_df):
        df["label_id"] = df["label"].map({n: i for i, n in enumerate(labels)}).astype(int)
    exp_ids = list(exps) if args.all else [args.exp]
    runs_dir = ROOT / data_cfg["runs_dir"]
    for exp_id in exp_ids:
        run_dir, attempt = pick_run_dir(runs_dir, exp_id, args.force)
        if run_dir is None:
            print(f"{exp_id}: COMPLETED already, skipping (use --force for a new attempt)")
            continue
        cfg = build_config(exp_id, exps[exp_id], labels)
        run_dir.mkdir(parents=True, exist_ok=True)
        (run_dir / "status.json").write_text(json.dumps({"status": "RUNNING"}))
        row = {"exp_id": exp_id, "attempt": attempt, "run_dir": str(run_dir.relative_to(ROOT)),
               "model_type": cfg["model_type"], "model_name": cfg["model_name"],
               "seed": cfg["seed"], "max_len": cfg["max_len"], "n_train": len(train_df),
               "n_val": len(val_df), "command": " ".join(sys.argv)}
        try:
            state = run_one(cfg, run_dir, train_df, val_df, info.get("test_sha256"))
            best = state.get("best_val") or {}
            row.update(status="COMPLETED", best_epoch=state["best_epoch"], epochs_run=state["epoch"],
                       val_accuracy=best.get("accuracy"), val_macro_f1=best.get("macro_f1"),
                       train_seconds=round(state["train_seconds"], 1), params=state["params"],
                       device=state["device"], started=state["started"], finished=state["finished"])
        except Exception as exc:  # log the real error, keep going with the next experiment
            (run_dir / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            row.update(status="FAILED", error=f"{type(exc).__name__}: {exc}"[:500], finished=now())
            print(traceback.format_exc())
        (run_dir / "status.json").write_text(json.dumps({"status": row["status"]}))
        append_log(row, data_cfg["experiments_csv"])
        print(f"{exp_id}: {row['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
