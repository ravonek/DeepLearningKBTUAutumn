"""Final evaluation on the frozen test set. Run ONCE, after all experiments are COMPLETED.

Usage:  python scripts/final_eval.py

For every experiment in configs/experiments.yaml it takes the latest COMPLETED attempt,
predicts the test set with that run's best checkpoint (chosen on validation), and writes:
  results/predictions/<run>.csv        id, language, platform, true label, predicted label, probabilities
  results/runs/<run>/test_metrics.json overall, per-language and Kaspi / non-Kaspi metrics,
                                       each with n (groups with n < 20 are not scored)
  results/summary.json, results/summary.md  mean +- std (ddof=1) over seeds
Existing prediction files are never overwritten: the test set is evaluated once.
"""

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data import load_labels, load_yaml, platform_group, read_csv  # noqa: E402
from src.metrics import mean_std, metrics_with_languages  # noqa: E402
from src.predict import load_pipeline, predict_proba  # noqa: E402

PRED_DIR = ROOT / "results" / "predictions"


def latest_completed(runs_dir, exp_id):
    """Folder of the newest COMPLETED attempt of exp_id, or None."""
    best = None
    for p in sorted(runs_dir.glob(f"{exp_id}*")):
        if not (p.name == exp_id or p.name.startswith(exp_id + "_r")):
            continue
        status = p / "status.json"
        if status.exists() and json.loads(status.read_text())["status"] == "COMPLETED":
            best = p
    return best


def prediction_frame(test, probs, labels):
    """Build the prediction table that recompute_metrics.py reads back."""
    platform = test["platform"] if "platform" in test.columns else ""
    df = pd.DataFrame({"id": test["id"], "language": test["language"], "platform": platform,
                       "label": test["label"]})
    df["platform_group"] = df["platform"].map(platform_group)
    df["label_id"] = df["label"].map({n: i for i, n in enumerate(labels)})
    df["pred_id"] = [max(range(len(p)), key=p.__getitem__) for p in probs]
    df["pred"] = [labels[i] for i in df["pred_id"]]
    df["confidence"] = [max(p) for p in probs]
    for j, name in enumerate(labels):
        df[f"p_{name}"] = [p[j] for p in probs]
    return df


def evaluate_run(run_dir, test, labels):
    """Predict + score one run; write its prediction CSV and test_metrics.json."""
    out = PRED_DIR / f"{run_dir.name}.csv"
    if out.exists():
        raise FileExistsError(f"{out} exists: the test set was already evaluated for this run")
    pipe = load_pipeline(run_dir)
    probs = predict_proba(pipe, test["text"].tolist())
    df = prediction_frame(test, probs, labels)
    df.to_csv(out, index=False, encoding="utf-8")
    metrics = metrics_with_languages(df["label_id"], df["pred_id"], df["language"], labels,
                                     platforms=df["platform"])
    metrics.update(run=run_dir.name, split="test", predictions=f"results/predictions/{out.name}")
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def group_scores(per_run, present, key):
    """mean +- std of macro-F1 per subgroup (key = 'by_language' or 'by_platform'), with n."""
    out = {}
    names = sorted({g for r in present for g in per_run[r].get(key, {})})
    for g in names:
        vals = [per_run[r][key][g]["macro_f1"] for r in present]
        n = per_run[present[0]][key][g]["n"]   # same test set for every run
        if any(v is None for v in vals):
            out[g] = {"mean": None, "std": None, "n": n, "note": "n < 20: analyse examples, no score"}
        else:
            m, s = mean_std(vals)
            out[g] = {"mean": m, "std": s, "n": n}
    return out


def summarize(per_run, groups):
    """mean +- std over the runs of each group: overall, per language, Kaspi / non-Kaspi."""
    summary = {}
    for name, runs in groups.items():
        present = [r for r in runs if r in per_run]
        entry = {"runs": present}
        for key in ("macro_f1", "accuracy", "weighted_f1"):
            m, s = mean_std([per_run[r]["overall"][key] for r in present]) if present else (None, None)
            entry[key] = {"mean": m, "std": s}
        entry["by_language"] = group_scores(per_run, present, "by_language") if present else {}
        entry["by_platform"] = group_scores(per_run, present, "by_platform") if present else {}
        summary[name] = entry
    return summary


def fmt(ms):
    """'0.812 ± 0.010 (n=54)' or 'n=12: not scored' for a {mean, std[, n]} dict."""
    n = f" (n={ms['n']})" if ms.get("n") is not None else ""
    if ms["mean"] is None:
        return f"not scored{n}" if n else "-"
    return f"{ms['mean']:.3f}" + (f" ± {ms['std']:.3f}" if ms["std"] is not None else "") + n


def summary_table(groups, langs, plats):
    """Markdown table: one row per group; subgroup cells show mean ± std (n=...)."""
    head = (["group", "runs", "macro-F1", "accuracy"] + [f"macro-F1 {g}" for g in langs]
            + [f"macro-F1 {g}" for g in plats])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, g in groups.items():
        cells = [name, ", ".join(g["runs"]), fmt(g["macro_f1"]), fmt(g["accuracy"])]
        cells += [fmt(g["by_language"].get(x, {"mean": None})) for x in langs]
        cells += [fmt(g["by_platform"].get(x, {"mean": None})) for x in plats]
        lines.append("| " + " | ".join(cells) + " |")
    return lines


def main():
    """Gate, evaluate every experiment once, write summaries."""
    from scripts.check_ready import check_ready
    ready, reasons, info = check_ready()
    if not ready:
        print("BLOCKED - final evaluation refused:")
        for r in reasons:
            print("  -", r)
        return 1
    labels = load_labels()
    paths = load_yaml("configs/data.yaml")["paths"]
    exp_cfg = load_yaml("configs/experiments.yaml")
    test = read_csv(paths["test"])
    runs_dir = ROOT / paths["runs_dir"]
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    per_exp = {}
    for exp_id in exp_cfg["experiments"]:
        run_dir = latest_completed(runs_dir, exp_id)
        if run_dir is None:
            print(f"{exp_id}: no COMPLETED run, skipped")
            continue
        per_exp[exp_id] = evaluate_run(run_dir, test, labels)
        print(f"{exp_id} ({run_dir.name}): test macro-F1 {per_exp[exp_id]['overall']['macro_f1']:.4f}")
    groups = dict(exp_cfg["main_comparison"])
    groups.update({e: [e] for e in exp_cfg["seq_len_study"]})
    summary = {"test_sha256": info["test_sha256"], "test_commit": info.get("test_commit"),
               "evaluated_at": datetime.now(timezone.utc).isoformat(),
               "std": "sample standard deviation (ddof=1) over seeds",
               "groups": summarize(per_exp, groups)}
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    langs = sorted(set(test["language"]))
    plats = ["kaspi", "non_kaspi"]
    lines = summary_table(summary["groups"], langs, plats)
    (ROOT / "results" / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
