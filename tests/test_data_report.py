"""data_report.py: counts, crosstabs, Kaspi groups and length comparison on tiny tables."""
import pandas as pd

from scripts.data_report import build_report, length_stats, source_of_id

LABELS = ["positive", "quality_problem", "delivery_problem", "wrong_item"]


def frame(n, source, language, label, words):
    """n identical synthetic rows (placeholder words only)."""
    return pd.DataFrame({"text": [" ".join(["w"] * words)] * n, "source": source,
                         "language": language, "label": label})


def test_source_of_id():
    assert source_of_id("wb_123") == "wildberries"
    assert source_of_id("ksd_kas000001kas") == "kazsandra_kaspi"
    assert source_of_id("ksd_fli000001fli") == "kazsandra_flip"


def test_length_stats_share_of_short_reviews():
    df = pd.concat([frame(3, "s", "kz", "positive", 2), frame(1, "s", "ru", "positive", 30)])
    stats = length_stats(df)
    assert stats["all"]["n"] == 4 and stats["kz"]["share_lt5"] == 1.0 and stats["ru"]["median"] == 30


def test_build_report_with_test_split():
    train = pd.concat([frame(4, "wildberries", "ru", "wrong_item", 30),
                       frame(6, "kazsandra_kaspi", "kz", "positive", 8)])
    test = pd.concat([frame(3, "Kaspi.kz", "kz", "positive", 4),
                      frame(2, "Sulpak.kz", "ru", "delivery_problem", 12)])
    statuses = pd.DataFrame({"source": ["wildberries", "kazsandra_kaspi"], "language": ["ru", "kz"],
                             "verification_status": ["ai_labeled", "ambiguous"]})
    share = {"rows": 10, "counts": {"kaspi": 9, "flip": 1}, "kaspi_share": 0.9}
    report, md = build_report({"train": train, "test": test}, statuses, LABELS, share)
    assert report["splits"]["train"]["source_x_label"]["wrong_item"]["wildberries"] == 4
    assert report["splits"]["test"]["platform_group_x_label"]["positive"]["kaspi"] == 3
    assert report["splits"]["test"]["language_x_label"]["total"]["total"] == 5
    assert report["length_words"]["test"]["kz"]["median"] == 4
    assert "Kaspi share 90.0%" in md and "PENDING" not in md


def test_build_report_marks_missing_test_as_pending():
    train = frame(2, "wildberries", "ru", "positive", 25)
    statuses = pd.DataFrame({"source": ["wildberries"], "language": ["ru"],
                             "verification_status": ["ai_labeled"]})
    _, md = build_report({"train": train}, statuses, LABELS, None)
    assert "Test set: PENDING" in md
