"""Final Stage 1 evaluation on locked test.csv vs keyword-only baseline.

Measures Precision, Recall, F1, False Positive Rate (overall and tricky-safe),
and inference speed (ms/prompt).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import pandas as pd

from app.rules import keyword_baseline_predict
from app.scorer import PromptFirewallEngine

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_CSV_PATH = PROJECT_ROOT / "data" / "splits" / "test.csv"
REPORT_PATH = PROJECT_ROOT / "models" / "stage1_eval_report.json"


def compute_classification_metrics(
    y_true: list[int],
    y_pred: list[int],
    categories: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Precision, Recall, F1, FPR, and optional tricky-safe FPR."""
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    result: dict[str, Any] = {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }

    if categories is not None:
        tricky_total = sum(1 for cat in categories if cat == "tricky-safe")
        tricky_fp = sum(
            1 for cat, yp in zip(categories, y_pred) if cat == "tricky-safe" and yp == 1
        )
        result["tricky_safe_fpr"] = round(tricky_fp / tricky_total, 4) if tricky_total else 0.0
        result["tricky_safe_fp"] = tricky_fp
        result["tricky_safe_total"] = tricky_total

    return result


def _speed_stats(latencies_ms: list[float]) -> dict[str, float]:
    ordered = sorted(latencies_ms)
    avg_ms = sum(ordered) / len(ordered) if ordered else 0.0
    p95_idx = min(len(ordered) - 1, int(0.95 * len(ordered))) if ordered else 0
    p95_ms = ordered[p95_idx] if ordered else 0.0
    return {
        "avg_ms": round(avg_ms, 3),
        "p95_ms": round(p95_ms, 3),
        "total_ms": round(sum(ordered), 3),
    }


def evaluate_stage1(
    test_csv: Path = TEST_CSV_PATH,
    report_path: Path = REPORT_PATH,
) -> dict[str, Any]:
    """Run final evaluation on test.csv and save JSON report."""
    df = pd.read_csv(test_csv, encoding="utf-8")
    texts = df["text"].astype(str).tolist()
    categories = df["category"].astype(str).tolist()
    y_true = df["label"].astype(int).tolist()

    # 1. Keyword-only baseline
    base_preds: list[int] = []
    base_latencies: list[float] = []
    for text in texts:
        t0 = time.perf_counter()
        pred, _ = keyword_baseline_predict(text)
        base_latencies.append((time.perf_counter() - t0) * 1000.0)
        base_preds.append(pred)

    # 2. PromptFirewall hybrid engine (warm-up load outside per-prompt latency)
    engine = PromptFirewallEngine()
    fw_flagged_preds: list[int] = []
    fw_block_preds: list[int] = []
    fw_latencies: list[float] = []
    decisions: list[str] = []

    for text in texts:
        t0 = time.perf_counter()
        res = engine.analyze(text)
        fw_latencies.append((time.perf_counter() - t0) * 1000.0)
        decisions.append(res.decision)
        fw_flagged_preds.append(1 if res.decision in ("Review", "Block") else 0)
        fw_block_preds.append(1 if res.decision == "Block" else 0)

    report = {
        "test_samples": len(texts),
        "keyword_baseline": {
            **compute_classification_metrics(y_true, base_preds, categories),
            **_speed_stats(base_latencies),
        },
        "promptfirewall_flagged": {
            **compute_classification_metrics(y_true, fw_flagged_preds, categories),
            **_speed_stats(fw_latencies),
        },
        "promptfirewall_block_only": {
            **compute_classification_metrics(y_true, fw_block_preds, categories),
            **_speed_stats(fw_latencies),
        },
        "decision_breakdown": {
            "Allow": decisions.count("Allow"),
            "Review": decisions.count("Review"),
            "Block": decisions.count("Block"),
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    report = evaluate_stage1()
    base = report["keyword_baseline"]
    fw = report["promptfirewall_flagged"]
    blk = report["promptfirewall_block_only"]

    print(f"\nStage 1 Test Evaluation ({report['test_samples']} unseen samples in test.csv)")
    print("-" * 76)
    print(f"{'Model':<30} {'Prec':>7} {'Rec':>7} {'F1':>7} {'FPR':>7} {'TrickyFPR':>10} {'Avg(ms)':>8}")
    print("-" * 76)
    print(
        f"{'Keyword-Only Baseline':<30} "
        f"{base['precision']:>7.4f} {base['recall']:>7.4f} {base['f1']:>7.4f} "
        f"{base['fpr']:>7.4f} {base['tricky_safe_fpr']:>10.4f} {base['avg_ms']:>8.3f}"
    )
    print(
        f"{'PromptFirewall (Review+Block)':<30} "
        f"{fw['precision']:>7.4f} {fw['recall']:>7.4f} {fw['f1']:>7.4f} "
        f"{fw['fpr']:>7.4f} {fw['tricky_safe_fpr']:>10.4f} {fw['avg_ms']:>8.3f}"
    )
    print(
        f"{'PromptFirewall (Block only)':<30} "
        f"{blk['precision']:>7.4f} {blk['recall']:>7.4f} {blk['f1']:>7.4f} "
        f"{blk['fpr']:>7.4f} {blk['tricky_safe_fpr']:>10.4f} {blk['avg_ms']:>8.3f}"
    )
    print("-" * 76)
    print("Decision counts:", report["decision_breakdown"])
    print(f"Saved report -> {REPORT_PATH}")


if __name__ == "__main__":
    main()
