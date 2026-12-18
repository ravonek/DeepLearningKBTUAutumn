"""2-epoch smoke runs on the synthetic fixture, checkpoint save/load, resume, prediction,
prediction export + recompute. Real training is not run here (project rules)."""
import json

import pandas as pd
import pytest
import torch

import scripts.final_eval as final_eval
import scripts.recompute_metrics as recompute
import scripts.run_experiment as run_exp
from src.predict import load_pipeline, predict_one, tokens_for


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    """Tests always run on CPU so they are fast and identical on every machine."""
    monkeypatch.setattr(run_exp, "get_device", lambda: torch.device("cpu"))


def lstm_cfg(labels, epochs=2):
    """Small LSTM config built from the real configs, shrunk for speed."""
    cfg = run_exp.build_config("EXP01", {"model": "lstm", "seed": 1, "max_len": 16}, labels)
    cfg["vocab"]["min_freq"] = 1
    cfg["model"].update(embedding_dim=8, hidden_dim=8)
    cfg["training"].update(max_epochs=epochs, batch_size=8, patience=5)
    return cfg


def test_lstm_smoke_run_writes_all_files(tmp_path, tiny_split, labels):
    train, val = tiny_split
    run_dir = tmp_path / "EXP01"
    state = run_exp.run_one(lstm_cfg(labels), run_dir, train, val, log_extra=lambda m: None)
    assert state["epoch"] == 2 and len(state["history"]) == 2
    for name in ("config.yaml", "history.csv", "metrics.json", "environment.json",
                 "training.log", "vocab.json", "preprocessing.json", "checkpoints/best.pt",
                 "checkpoints/last.pt"):
        assert (run_dir / name).exists(), name
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["split"] == "validation" and metrics["n_val"] == len(val)
    assert list(pd.read_csv(run_dir / "history.csv").columns[:3]) == ["epoch", "train_loss", "val_loss"]


def test_resume_continues_from_last_checkpoint(tmp_path, tiny_split, labels):
    train, val = tiny_split
    run_dir = tmp_path / "EXP01"
    run_exp.run_one(lstm_cfg(labels, epochs=1), run_dir, train, val, log_extra=lambda m: None)
    state = run_exp.run_one(lstm_cfg(labels, epochs=2), run_dir, train, val, log_extra=lambda m: None)
    assert [h["epoch"] for h in state["history"]] == [1, 2]
    assert "Resumed" in (run_dir / "training.log").read_text()


def test_saved_checkpoint_reloads_to_same_predictions(tmp_path, tiny_split, labels):
    train, val = tiny_split
    run_dir = tmp_path / "EXP01"
    run_exp.run_one(lstm_cfg(labels), run_dir, train, val, log_extra=lambda m: None)
    a = predict_one(load_pipeline(run_dir), "Доставка опоздала")
    b = predict_one(load_pipeline(run_dir), "Доставка опоздала")
    assert a["label"] in labels and a["probs"] == b["probs"]
    assert sum(a["probs"].values()) == pytest.approx(1.0, abs=1e-5)
    assert any("<UNK>" in t for t in tokens_for(load_pipeline(run_dir), "абракадабра доставка"))


def test_tiny_transformer_smoke_run(tmp_path, tiny_split, tiny_hf_dir, labels):
    train, val = tiny_split
    cfg = run_exp.build_config("EXP04", {"model": "transformer", "seed": 1, "max_len": 32}, labels)
    cfg["model_name"] = str(tiny_hf_dir)
    cfg["training"].update(max_epochs=2, batch_size=8, fp16=False)
    run_dir = tmp_path / "EXP04"
    state = run_exp.run_one(cfg, run_dir, train, val, pretrained=False, log_extra=lambda m: None)
    assert state["epoch"] == 2
    res = predict_one(load_pipeline(run_dir), "Сапасы нашар")
    assert res["label"] in labels


def test_missing_weights_say_model_not_trained(tmp_path, tiny_split, labels):
    train, val = tiny_split
    run_dir = tmp_path / "EXP01"
    run_exp.run_one(lstm_cfg(labels), run_dir, train, val, log_extra=lambda m: None)
    (run_dir / "checkpoints" / "best.pt").unlink()
    with pytest.raises(FileNotFoundError, match="Model not trained"):
        load_pipeline(run_dir)


def test_prediction_export_and_recompute(tmp_path, monkeypatch, tiny_split, labels):
    train, val = tiny_split
    runs = tmp_path / "runs"
    run_dir = runs / "EXP01"
    run_exp.run_one(lstm_cfg(labels), run_dir, train, val, log_extra=lambda m: None)
    monkeypatch.setattr(final_eval, "PRED_DIR", tmp_path / "pred")
    (tmp_path / "pred").mkdir()
    test = val.astype(str)
    test["platform"] = ["Kaspi.kz" if i % 2 else "Sulpak.kz" for i in range(len(test))]
    metrics = final_eval.evaluate_run(run_dir, test, labels)
    pred = pd.read_csv(tmp_path / "pred" / "EXP01.csv")
    assert len(pred) == len(test) and {"label_id", "pred_id", "confidence", "platform",
                                       "platform_group"} <= set(pred.columns)
    n_kaspi = sum(i % 2 for i in range(len(test)))
    assert metrics["by_platform"]["kaspi"]["n"] == n_kaspi                 # n next to every group
    assert metrics["by_platform"]["non_kaspi"]["n"] == len(test) - n_kaspi
    assert metrics["by_platform"]["kaspi"]["macro_f1"] is None             # n < 20: not scored
    assert recompute.main(tmp_path / "pred", runs) == 0
    with pytest.raises(FileExistsError):              # the test set is evaluated once
        final_eval.evaluate_run(run_dir, test, labels)
    pred.loc[0, "pred_id"] = (pred.loc[0, "pred_id"] + 1) % 4   # tamper -> must be detected
    pred.loc[1, "pred_id"] = (pred.loc[1, "pred_id"] + 1) % 4
    pred.to_csv(tmp_path / "pred" / "EXP01.csv", index=False)
    assert recompute.main(tmp_path / "pred", runs) == 1


def test_completed_runs_are_never_overwritten(tmp_path):
    runs = tmp_path
    assert run_exp.pick_run_dir(runs, "EXP01", False) == (runs / "EXP01", 1)
    (runs / "EXP01").mkdir()
    (runs / "EXP01" / "status.json").write_text('{"status": "RUNNING"}')
    assert run_exp.pick_run_dir(runs, "EXP01", False) == (runs / "EXP01", 1)   # resume
    (runs / "EXP01" / "status.json").write_text('{"status": "COMPLETED"}')
    assert run_exp.pick_run_dir(runs, "EXP01", False) == (None, 1)
    assert run_exp.pick_run_dir(runs, "EXP01", True) == (runs / "EXP01_r2", 2)
    (runs / "EXP01_r2").mkdir()
    (runs / "EXP01_r2" / "status.json").write_text('{"status": "FAILED"}')
    assert run_exp.pick_run_dir(runs, "EXP01", False) == (runs / "EXP01_r3", 3)
