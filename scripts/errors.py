"""Error analysis on the test predictions of the seed-42 runs (EXP01 BiLSTM, EXP04 Transformer).

Usage:  python scripts/errors.py
Needs results/predictions/EXP01.csv and EXP04.csv (written by final_eval.py). Writes:
  results/errors/errors.csv        every test review either model got wrong, with both
                                   predictions, confidences, word count and BiLSTM <UNK> share
  results/errors/agreement.csv     both right / only BiLSTM right / only Transformer right /
                                   both wrong, overall and per language
  results/errors/confused_pairs.csv most frequent (true -> predicted) pairs per model
  results/errors/selected.md       errors to discuss, separately for kz / ru / mix (>= 10 in
                                   total): confident Transformer mistakes + shared mistakes
The *why* of each error is written by a human in the report; this script only collects evidence.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402

from src.data import load_yaml, read_csv  # noqa: E402
from src.predict import load_pipeline, tokens_for  # noqa: E402

PRED = ROOT / "results" / "predictions"
OUT = ROOT / "results" / "errors"
LSTM_RUN, TRF_RUN = "EXP01", "EXP04"


def load_pair(test):
    """Join the test set with both runs' predictions (suffixes _lstm / _trf)."""
    a = pd.read_csv(PRED / f"{LSTM_RUN}.csv", dtype={"id": str})
    b = pd.read_csv(PRED / f"{TRF_RUN}.csv", dtype={"id": str})
    df = test[["id", "text", "language", "label"]].merge(
        a[["id", "pred", "confidence"]].rename(columns={"pred": "pred_lstm", "confidence": "conf_lstm"}), on="id")
    df = df.merge(b[["id", "pred", "confidence"]].rename(columns={"pred": "pred_trf", "confidence": "conf_trf"}), on="id")
    df["lstm_ok"] = df["pred_lstm"] == df["label"]
    df["trf_ok"] = df["pred_trf"] == df["label"]
    df["n_words"] = df["text"].str.split().str.len()
    return df


def unk_share(df):
    """Share of the BiLSTM's tokens that are <UNK> for each review (vocabulary from train)."""
    try:
        pipe = load_pipeline(Path("results/runs") / LSTM_RUN)
    except FileNotFoundError:
        return [None] * len(df)
    shares = []
    for text in df["text"]:
        toks = tokens_for(pipe, text)
        shares.append(round(sum("<UNK>" in t for t in toks) / max(len(toks), 1), 3))
    return shares


def agreement_table(df):
    """Counts of the four right/wrong combinations, overall and per language."""
    def outcome(r):
        if r.lstm_ok and r.trf_ok:
            return "both right"
        if r.lstm_ok:
            return "only BiLSTM right"
        if r.trf_ok:
            return "only Transformer right"
        return "both wrong"
    df = df.assign(outcome=df.apply(outcome, axis=1))
    table = pd.crosstab(df["outcome"], df["language"], margins=True, margins_name="all")
    order = ["both right", "only BiLSTM right", "only Transformer right", "both wrong", "all"]
    return table.reindex([o for o in order if o in table.index])


def confused_pairs(df):
    """(true, predicted) pairs ranked by frequency for each model."""
    rows = []
    for model, col in (("BiLSTM", "pred_lstm"), ("Transformer", "pred_trf")):
        wrong = df[df[col] != df["label"]]
        for (t, p), n in wrong.groupby(["label", col]).size().sort_values(ascending=False).items():
            rows.append({"model": model, "true": t, "predicted": p, "count": int(n)})
    return pd.DataFrame(rows)


CAUSES = ("quality_vs_wrong_item", "damage_on_receipt", "praise_plus_minor", "code_switching",
          "too_short", "typos_translit", "several_issues", "label_doubt")


def selected_markdown(errors, per_language=4):
    """Errors to discuss, per model family and grouped by language (kz / ru / mix).

    For each family: per language its most confident wrong predictions, shared mistakes
    first, up to per_language rows, so each family gets >= 10 errors on this test set.
    The `cause` column stays empty: a human fills it in.
    """
    lines = ["# Selected test errors (per model family, by language)", "",
             "Columns: true label, BiLSTM prediction (confidence), Transformer prediction "
             "(confidence), words, BiLSTM <UNK> share. `cause` is filled in by a human.", "",
             "Suggested cause categories: " + ", ".join(CAUSES) + ".", ""]
    errors = errors.assign(both_wrong=~errors["lstm_ok"] & ~errors["trf_ok"])
    for family, ok_col, conf_col in (("BiLSTM", "lstm_ok", "conf_lstm"),
                                     ("Transformer", "trf_ok", "conf_trf")):
        wrong = errors[~errors[ok_col]]
        lines += [f"# {family}: {len(wrong)} wrong test reviews", ""]
        for lang, group in wrong.groupby("language"):
            pick = group.sort_values(["both_wrong", conf_col], ascending=[False, False]).head(per_language)
            lines += [f"## {family}, {lang} ({len(group)} wrong, {len(pick)} shown)", "",
                      "| id | true | BiLSTM | Transformer | words | UNK | text | cause |",
                      "|---|---|---|---|---|---|---|---|"]
            for r in pick.itertuples():
                text = r.text.replace("|", "/").replace("\n", " ")[:180]
                lines.append(f"| {r.id} | {r.label} | {r.pred_lstm} ({r.conf_lstm:.2f}) | "
                             f"{r.pred_trf} ({r.conf_trf:.2f}) | {r.n_words} | {r.unk_share} | {text} | |")
            lines.append("")
    return "\n".join(lines) + "\n"


def main():
    """Write all error-analysis files."""
    if not ((PRED / f"{LSTM_RUN}.csv").exists() and (PRED / f"{TRF_RUN}.csv").exists()):
        print(f"skip: results/predictions/{LSTM_RUN}.csv / {TRF_RUN}.csv missing "
              "(final evaluation not run yet)")
        return 0
    test = read_csv(load_yaml("configs/data.yaml")["paths"]["test"])
    df = load_pair(test)
    df["unk_share"] = unk_share(df)
    OUT.mkdir(parents=True, exist_ok=True)
    errors = df[~df["lstm_ok"] | ~df["trf_ok"]].assign(cause="")   # cause: filled in by hand
    errors.to_csv(OUT / "errors.csv", index=False, encoding="utf-8")
    agreement_table(df).to_csv(OUT / "agreement.csv", encoding="utf-8")
    confused_pairs(df).to_csv(OUT / "confused_pairs.csv", index=False, encoding="utf-8")
    (OUT / "selected.md").write_text(selected_markdown(errors), encoding="utf-8")
    print(agreement_table(df).to_string())
    print(f"{len(errors)} reviews with at least one model wrong -> {OUT / 'errors.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
