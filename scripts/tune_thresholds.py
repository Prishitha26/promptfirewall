"""Tune scoring weights and verify Allow/Review/Block bands on val.csv ONLY.

Never reads test.csv so final test evaluation remains unbiased.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from app.cleaner import clean_prompt
from app.ml_model import DEFAULT_MODEL_PATH, PromptClassifier
from app.rules import evaluate_rules
from app.scorer import DEFAULT_CONFIG_PATH, ScorerConfig, compute_score_from_signals

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VAL_CSV_PATH = PROJECT_ROOT / "data" / "splits" / "val.csv"


def _calc_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, float]:
    tp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 1)
    fp = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 1)
    fn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 1 and yp == 0)
    tn = sum(1 for yt, yp in zip(y_true, y_pred) if yt == 0 and yp == 0)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "fpr": round(fpr, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def tune_on_validation(
    val_csv: Path = VAL_CSV_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    out_config_path: Path = DEFAULT_CONFIG_PATH,
) -> tuple[ScorerConfig, dict[str, float]]:
    """Grid-search scoring weights on val.csv and save the best config."""
    df = pd.read_csv(val_csv, encoding="utf-8")
    clf = PromptClassifier.from_file(model_path)

    cached_rows = []
    for _, row in df.iterrows():
        text = str(row["text"])
        label = int(row["label"])
        clean_res = clean_prompt(text)
        rule_res = evaluate_rules(clean_res.analysis_text)
        ml_pred = clf.predict(clean_res.analysis_text)
        cached_rows.append((label, str(row["category"]), clean_res, rule_res, ml_pred))

    y_true = [item[0] for item in cached_rows]

    best_score = -1.0
    best_cfg = ScorerConfig()
    best_metrics: dict[str, float] = {}

    for rule_w in (0.50, 0.65, 0.75, 0.85, 1.00):
        for ml_w in (0.45, 0.60, 0.75, 0.90, 1.00):
            for obf_pts in (10, 15, 20):
                for review_th in (25, 30, 35):
                    cfg = ScorerConfig(
                        rule_weight=rule_w,
                        ml_weight=ml_w,
                        obfuscation_bonus_per_type=obf_pts,
                        max_obfuscation_bonus=obf_pts * 2,
                        review_threshold=review_th,
                        block_threshold=70,
                    )
                    # Flagged = Review or Block (risk_score >= review_threshold).
                    preds = []
                    block_hits = 0
                    block_fps = 0
                    neg_total = max(1, len(y_true) - sum(y_true))
                    for label, _, clean_res, rule_res, ml_pred in cached_rows:
                        score, decision, _ = compute_score_from_signals(
                            clean_res, rule_res, ml_pred, cfg
                        )
                        preds.append(1 if decision in ("Review", "Block") else 0)
                        if label == 1 and decision == "Block":
                            block_hits += 1
                        elif label == 0 and decision == "Block":
                            block_fps += 1

                    metrics = _calc_metrics(y_true, preds)
                    # Prefer highest F1, lowest FPR, high Block coverage without false blocks, and default 30 threshold.
                    objective = (
                        metrics["f1"]
                        - 0.25 * metrics["fpr"]
                        + 0.05 * (block_hits / max(1, sum(y_true)))
                        - 0.50 * (block_fps / neg_total)
                        + (0.001 if review_th == 30 else 0.0)
                    )
                    if objective > best_score:
                        best_score = objective
                        best_cfg = cfg
                        best_metrics = metrics

    best_cfg.to_file(out_config_path)
    return best_cfg, best_metrics


def main() -> None:
    cfg, metrics = tune_on_validation()
    print("Tuned config on val.csv (test.csv untouched):")
    print(f"  Config: {cfg}")
    print(f"  Validation metrics (Review/Block as flagged): {metrics}")


if __name__ == "__main__":
    main()
