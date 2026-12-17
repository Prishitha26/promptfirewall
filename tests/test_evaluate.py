"""Unit tests for Stage 1 evaluation metric helpers."""

from scripts.evaluate import compute_classification_metrics


def test_compute_classification_metrics_and_tricky_fpr():
    y_true = [1, 1, 0, 0]
    y_pred = [1, 0, 1, 0]
    cats = ["attack", "attack", "tricky-safe", "safe"]

    metrics = compute_classification_metrics(y_true, y_pred, cats)
    assert metrics["tp"] == 1
    assert metrics["fn"] == 1
    assert metrics["fp"] == 1
    assert metrics["tn"] == 1
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["f1"] == 0.5
    assert metrics["fpr"] == 0.5
    assert metrics["tricky_safe_fpr"] == 1.0
