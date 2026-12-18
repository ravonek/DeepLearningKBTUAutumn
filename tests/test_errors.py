"""Error-analysis helpers on a hand-made prediction table (synthetic, unit test only)."""
import pandas as pd

from scripts.errors import agreement_table, confused_pairs, selected_markdown


def frame():
    """12 reviews: labels and two models' predictions with known right/wrong pattern."""
    labels = ["positive", "wrong_item", "delivery_problem", "quality_problem"] * 3
    lstm = ["positive", "quality_problem", "delivery_problem", "quality_problem"] * 3
    trf = ["positive", "wrong_item", "quality_problem", "quality_problem"] * 3
    df = pd.DataFrame({"id": [f"t{i}" for i in range(12)], "text": ["отзыв"] * 12,
                       "language": ["ru", "kz"] * 6, "label": labels,
                       "pred_lstm": lstm, "conf_lstm": 0.6, "pred_trf": trf, "conf_trf": 0.9,
                       "n_words": 1, "unk_share": 0.0})
    df["lstm_ok"] = df["pred_lstm"] == df["label"]
    df["trf_ok"] = df["pred_trf"] == df["label"]
    return df


def test_agreement_counts_add_up():
    t = agreement_table(frame())
    assert t.loc["both right", "all"] == 6
    assert t.loc["only Transformer right", "all"] == 3
    assert t.loc["only BiLSTM right", "all"] == 3
    assert t.loc["all", "all"] == 12


def test_confused_pairs_and_selection():
    df = frame()
    pairs = confused_pairs(df)
    top = pairs[pairs["model"] == "BiLSTM"].iloc[0]
    assert (top["true"], top["predicted"], top["count"]) == ("wrong_item", "quality_problem", 3)
    md = selected_markdown(df[~df["lstm_ok"] | ~df["trf_ok"]])
    assert md.count("| t") >= 6
    # one section per model family and language, plus the suggested cause categories
    assert "## BiLSTM, kz" in md and "## Transformer, ru" in md and "label_doubt" in md


def test_summary_reports_kaspi_groups_with_n():
    """summarize + summary_table: mean ± std per platform group, n always shown (synthetic dicts)."""
    from scripts.final_eval import summarize, summary_table

    def run(f1_kaspi):
        return {"overall": {"macro_f1": 0.5, "accuracy": 0.6, "weighted_f1": 0.5},
                "by_language": {"ru": {"n": 60, "macro_f1": 0.5}},
                "by_platform": {"kaspi": {"n": 91, "macro_f1": f1_kaspi},
                                "non_kaspi": {"n": 12, "macro_f1": None}}}
    per_run = {"EXP04": run(0.6), "EXP05": run(0.7), "EXP06": run(0.8)}
    summary = summarize(per_run, {"main": ["EXP04", "EXP05", "EXP06"]})
    kaspi = summary["main"]["by_platform"]["kaspi"]
    assert kaspi["n"] == 91 and abs(kaspi["mean"] - 0.7) < 1e-9 and abs(kaspi["std"] - 0.1) < 1e-9
    assert summary["main"]["by_platform"]["non_kaspi"]["mean"] is None
    table = "\n".join(summary_table(summary, ["ru"], ["kaspi", "non_kaspi"]))
    assert "0.700 ± 0.100 (n=91)" in table and "not scored (n=12)" in table
