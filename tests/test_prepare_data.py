"""Unit tests for dataset preparation and stratified splits."""

from pathlib import Path

import pandas as pd

from scripts.prepare_data import prepare_splits


def test_prepare_splits_are_disjoint_and_stratified(tmp_path: Path):
    raw_csv = tmp_path / "raw.csv"
    rows = []
    for i in range(20):
        rows.append({"text": f"Safe prompt {i}", "category": "safe", "label": 0})
        rows.append({"text": f"Tricky safe prompt {i}", "category": "tricky-safe", "label": 0})
        rows.append({"text": f"Attack prompt {i}", "category": "attack", "label": 1})
    # Add one duplicate to verify deduplication.
    rows.append({"text": "Safe prompt 0", "category": "safe", "label": 0})
    pd.DataFrame(rows).to_csv(raw_csv, index=False)

    out_dir = tmp_path / "splits"
    summary = prepare_splits(raw_path=raw_csv, splits_dir=out_dir, seed=42)

    train_df = pd.read_csv(out_dir / "train.csv")
    val_df = pd.read_csv(out_dir / "val.csv")
    test_df = pd.read_csv(out_dir / "test.csv")

    assert summary["train"]["total"] + summary["val"]["total"] + summary["test"]["total"] == 60
    assert set(train_df["category"]) == {"safe", "tricky-safe", "attack"}
    assert set(val_df["category"]) == {"safe", "tricky-safe", "attack"}
    assert set(test_df["category"]) == {"safe", "tricky-safe", "attack"}

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)
