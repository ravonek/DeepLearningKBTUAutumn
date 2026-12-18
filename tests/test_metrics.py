"""Metrics against sklearn, confusion matrix, zero_division, mean/std, language groups."""
import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.data import platform_group
from src.metrics import compute_metrics, manual_prf, mean_std, metrics_by_group, metrics_with_languages


def test_manual_f1_equals_sklearn_on_random_data(labels):
    rng = np.random.default_rng(0)
    y_true, y_pred = rng.integers(0, 4, 200), rng.integers(0, 4, 200)
    manual = manual_prf(list(y_true), list(y_pred), 4)
    assert manual["macro_f1"] == pytest.approx(f1_score(y_true, y_pred, average="macro"))
    assert compute_metrics(y_true, y_pred, labels)["macro_f1"] == pytest.approx(manual["macro_f1"])


def test_confusion_matrix_rows_are_true_labels(labels):
    m = compute_metrics([0, 0, 1, 2, 3], [0, 1, 1, 2, 2], labels)
    cm = np.array(m["confusion_matrix"])
    assert cm.sum() == 5 and cm[0, 1] == 1 and cm[3, 2] == 1
    assert m["accuracy"] == pytest.approx(3 / 5)


def test_never_predicted_class_gets_zero_not_error(labels):
    m = compute_metrics([0, 1, 2, 3], [0, 0, 0, 0], labels)
    assert m["per_class"]["wrong_item"]["precision"] == 0.0
    assert m["zero_division"] == 0


def test_mean_std_uses_sample_std():
    mean, std = mean_std([0.70, 0.72, 0.74])
    assert mean == pytest.approx(0.72)
    assert std == pytest.approx(0.02)          # ddof=1; population std would be 0.0163
    assert mean_std([0.5]) == (0.5, None)


def test_small_language_groups_are_not_scored(labels):
    y = [0, 1, 2, 3] * 10
    langs = ["ru"] * 25 + ["kz"] * 12 + ["mix"] * 3
    res = metrics_with_languages(y, y, langs, labels)
    assert res["by_language"]["ru"]["macro_f1"] == pytest.approx(1.0)
    assert res["by_language"]["kz"]["macro_f1"] is None
    assert res["overall"]["n"] == 40


def test_platform_group():
    assert platform_group("Kaspi.kz") == "kaspi" and platform_group(" kaspi ") == "kaspi"
    for other in ("Sulpak.kz", "Technodom.kz", "Halyk Market", ""):
        assert platform_group(other) == "non_kaspi"


def test_metrics_by_platform_scores_only_groups_with_n_at_least_20(labels):
    y = [0, 1, 2, 3] * 10                         # 40 reviews
    platforms = ["Kaspi.kz"] * 25 + ["Sulpak.kz"] * 10 + ["Halyk Market"] * 5
    res = metrics_with_languages(y, y, ["ru"] * 40, labels, platforms=platforms)
    assert res["by_platform"]["kaspi"]["n"] == 25
    assert res["by_platform"]["kaspi"]["macro_f1"] == pytest.approx(1.0)
    assert res["by_platform"]["non_kaspi"] == {"n": 15, "macro_f1": None, "note": "n < 20: not scored"}
    assert "by_platform" not in metrics_with_languages(y, y, ["ru"] * 40, labels)


def test_metrics_by_group_equals_metrics_on_the_subset(labels):
    y_true = [0, 1, 2, 3, 0, 1] * 5
    y_pred = [0, 1, 1, 3, 2, 1] * 5
    groups = ["a", "a", "a", "b", "b", "b"] * 5
    sub = [i for i, g in enumerate(groups) if g == "a"]
    by = metrics_by_group(y_true, y_pred, groups, labels, min_group=10)
    expected = compute_metrics([y_true[i] for i in sub], [y_pred[i] for i in sub], labels)
    assert by["a"]["macro_f1"] == pytest.approx(expected["macro_f1"]) and by["a"]["n"] == 15
