"""Recompute every reported test metric from the saved prediction CSVs only.

Usage:  python scripts/recompute_metrics.py
For each results/predictions/<run>.csv it recomputes the metrics and compares them with
results/runs/<run>/test_metrics.json. Prints OK or MISMATCH per run; exit code 1 on mismatch.
This proves that the numbers in the report come from saved files, not from memory.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data import load_labels  # noqa: E402
from src.metrics import metrics_with_languages  # noqa: E402

KEYS = ("accuracy", "macro_f1", "macro_precision", "macro_recall", "weighted_f1")


def recompute(pred_csv, labels):
    """Metrics from one prediction file."""
    df = pd.read_csv(pred_csv, dtype={"language": str, "platform": str}, keep_default_na=False)
    platforms = df["platform"] if "platform" in df.columns else None
    return metrics_with_languages(df["label_id"].astype(int), df["pred_id"].astype(int),
                                  df["language"], labels, platforms=platforms)


def compare(saved, fresh, tol=1e-9):
    """List of differences between two metrics dicts (overall, per language, per platform group)."""
    diffs = []
    for key in KEYS:
        if abs(saved["overall"][key] - fresh["overall"][key]) > tol:
            diffs.append(f"overall.{key}: saved {saved['overall'][key]} vs {fresh['overall'][key]}")
    for part in ("by_language", "by_platform"):
        for group, s in saved.get(part, {}).items():
            f = fresh.get(part, {}).get(group, {})
            if s.get("n") != f.get("n"):
                diffs.append(f"{part}.{group}: n saved {s.get('n')} vs {f.get('n')}")
            if (s.get("macro_f1") is None) != (f.get("macro_f1") is None):
                diffs.append(f"{part}.{group}: scored/unscored differs")
            elif s.get("macro_f1") is not None and abs(s["macro_f1"] - f["macro_f1"]) > tol:
                diffs.append(f"{part}.{group}.macro_f1: saved {s['macro_f1']} vs {f['macro_f1']}")
    return diffs


def main(pred_dir=ROOT / "results" / "predictions", runs_dir=ROOT / "results" / "runs"):
    """Check all prediction files; return 0 if everything matches."""
    labels = load_labels()
    files = sorted(Path(pred_dir).glob("*.csv"))
    if not files:
        print("No prediction files yet (final evaluation has not been run).")
        return 0
    bad = 0
    for path in files:
        saved_path = Path(runs_dir) / path.stem / "test_metrics.json"
        if not saved_path.exists():
            print(f"{path.stem}: MISSING test_metrics.json")
            bad += 1
            continue
        diffs = compare(json.loads(saved_path.read_text()), recompute(path, labels))
        print(f"{path.stem}: {'OK' if not diffs else 'MISMATCH'}")
        for d in diffs:
            print("   ", d)
        bad += bool(diffs)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
