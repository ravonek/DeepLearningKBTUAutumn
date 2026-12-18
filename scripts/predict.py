"""Command-line prediction for one or more reviews.

Usage:
  python scripts/predict.py --text "Тауар уақытында келмеді"
  python scripts/predict.py "Тауар уақытында келмеді"            # same, positional
  python scripts/predict.py --run results/runs/EXP01 "Пришёл не тот цвет"
  python scripts/predict.py --tokens "..."      # also show the tokens the model sees
Prints "Model not trained" (exit code 2) if the run has no weights yet.
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.predict import load_pipeline, predict_one, tokens_for  # noqa: E402

DEFAULT_RUN = "results/runs/EXP04"


def main(argv=None):
    """Parse arguments, load the model, print one line per review."""
    parser = argparse.ArgumentParser()
    parser.add_argument("texts", nargs="*")
    parser.add_argument("--text", action="append", default=[], help="review text (repeatable)")
    parser.add_argument("--run", default=DEFAULT_RUN)
    parser.add_argument("--tokens", action="store_true")
    args = parser.parse_args(argv)
    texts = args.text + args.texts
    if not texts:
        parser.error("give a review with --text \"...\"")
    try:
        pipe = load_pipeline(args.run)
    except FileNotFoundError as exc:
        print(f"Model not trained: {args.run} has no checkpoint yet ({exc})")
        return 2
    for text in texts:
        res = predict_one(pipe, text)
        probs = ", ".join(f"{k}={v:.2f}" for k, v in res["probs"].items())
        print(f"{res['label']} ({res['confidence']:.2f}) [{probs}] {res['latency_ms']:.1f} ms :: {text}")
        if args.tokens:
            print("   tokens:", tokens_for(pipe, text))
    return 0


if __name__ == "__main__":
    sys.exit(main())
