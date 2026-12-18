"""Metrics. compute_metrics() uses scikit-learn; manual_prf() is a hand-written version
of precision / recall / F1 for learning and for the defense, checked against sklearn."""
import numpy as np
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)


def manual_prf(y_true, y_pred, num_classes):
    """Per-class precision, recall, F1 and macro averages, computed by hand.

    For class c:  TP = predicted c and true c;  FP = predicted c, true not c;
                  FN = true c, predicted not c.
    precision = TP / (TP + FP), recall = TP / (TP + FN), F1 = 2PR / (P + R).
    If a denominator is 0 the value is defined as 0 (same as sklearn zero_division=0).
    Macro = plain average over classes, so every class counts equally regardless of size.
    """
    precision, recall, f1 = [], [], []
    for c in range(num_classes):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == c and p == c)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != c and p == c)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == c and p != c)
        p_c = tp / (tp + fp) if tp + fp > 0 else 0.0
        r_c = tp / (tp + fn) if tp + fn > 0 else 0.0
        f_c = 2 * p_c * r_c / (p_c + r_c) if p_c + r_c > 0 else 0.0
        precision.append(p_c)
        recall.append(r_c)
        f1.append(f_c)
    return {"precision": precision, "recall": recall, "f1": f1,
            "macro_precision": sum(precision) / num_classes,
            "macro_recall": sum(recall) / num_classes,
            "macro_f1": sum(f1) / num_classes}


def compute_metrics(y_true, y_pred, labels):
    """All reported metrics for one set of predictions (ids 0..C-1, fixed class order).

    zero_division=0 is set explicitly: a class that is never predicted gets precision 0.
    The hand-written macro-F1 is asserted equal to sklearn's.
    """
    class_ids = list(range(len(labels)))
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average=None, zero_division=0)
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average="macro", zero_division=0)
    weighted = precision_recall_fscore_support(
        y_true, y_pred, labels=class_ids, average="weighted", zero_division=0)
    manual = manual_prf(list(y_true), list(y_pred), len(labels))
    assert abs(manual["macro_f1"] - macro[2]) < 1e-9, "hand-written F1 disagrees with sklearn"
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": {name: {"precision": float(p[i]), "recall": float(r[i]),
                             "f1": float(f[i]), "support": int(support[i])}
                      for i, name in enumerate(labels)},
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=class_ids).tolist(),
        "class_order": list(labels),
        "zero_division": 0,
    }


def mean_std(values):
    """Mean and SAMPLE standard deviation (ddof=1) of a list; std is None if fewer than 2."""
    values = np.asarray(values, dtype=float)
    std = float(values.std(ddof=1)) if len(values) > 1 else None
    return float(values.mean()), std


def metrics_by_group(y_true, y_pred, groups, labels, min_group=20):
    """The same metrics for every group value (language, platform group, ...).

    Each entry carries n. Groups with fewer than min_group reviews get no score (too few to
    compare honestly): {"n": k, "macro_f1": None, "note": "n < 20: not scored"}.
    """
    y_true, y_pred, groups = list(y_true), list(y_pred), list(groups)
    result = {}
    for g in sorted(set(groups)):
        idx = [i for i, v in enumerate(groups) if v == g]
        if len(idx) < min_group:
            result[g] = {"n": len(idx), "macro_f1": None, "note": f"n < {min_group}: not scored"}
            continue
        result[g] = compute_metrics([y_true[i] for i in idx], [y_pred[i] for i in idx], labels)
    return result


def metrics_with_languages(y_true, y_pred, languages, labels, min_group=20, platforms=None):
    """Overall metrics, per language group and (if platforms are given) Kaspi vs non-Kaspi."""
    from src.data import platform_group
    result = {"overall": compute_metrics(y_true, y_pred, labels),
              "by_language": metrics_by_group(y_true, y_pred, languages, labels, min_group)}
    if platforms is not None:
        result["by_platform"] = metrics_by_group(
            y_true, y_pred, [platform_group(p) for p in platforms], labels, min_group)
    return result
