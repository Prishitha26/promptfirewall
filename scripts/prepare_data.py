"""Prepare clean, deterministic train/val/test splits for PromptFirewall.

Reads data/raw/prompts_raw.csv, removes empty rows and duplicate prompts,
and performs a stratified split (70% train, 15% val, 15% test) without
printing test set examples so test data remains unseen during development.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import random

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RAW_DIR = PROJECT_ROOT / "data" / "raw"
DEFAULT_SPLITS_DIR = PROJECT_ROOT / "data" / "splits"


def stratified_split_df(
    df: pd.DataFrame,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a dataframe into train, val, and test preserving category ratios."""
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be strictly between 0 and 1.")

    rng = random.Random(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    test_indices: list[int] = []

    for _, group in df.groupby("category", sort=True):
        indices = list(group.index)
        rng.shuffle(indices)
        total = len(indices)
        n_train = max(1, int(round(total * train_ratio)))
        n_val = max(1, int(round(total * val_ratio)))
        if n_train + n_val >= total:
            n_train = max(1, total - 2)
            n_val = 1

        train_indices.extend(indices[:n_train])
        val_indices.extend(indices[n_train : n_train + n_val])
        test_indices.extend(indices[n_train + n_val :])

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    return (
        df.loc[train_indices].reset_index(drop=True),
        df.loc[val_indices].reset_index(drop=True),
        df.loc[test_indices].reset_index(drop=True),
    )


def prepare_splits(
    raw_path: Path = DEFAULT_RAW_DIR,
    splits_dir: Path = DEFAULT_SPLITS_DIR,
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """Load raw prompt CSV(s), deduplicate, split, write CSVs, and return counts only."""
    if raw_path.is_dir():
        csv_files = sorted(raw_path.glob("*.csv"))
        if not csv_files:
            raise FileNotFoundError(f"No CSV files found in {raw_path}")
        df = pd.concat((pd.read_csv(f, encoding="utf-8") for f in csv_files), ignore_index=True)
    else:
        df = pd.read_csv(raw_path, encoding="utf-8")
    df["text"] = df["text"].astype(str).str.strip()
    df["category"] = df["category"].astype(str).str.strip()
    df["label"] = df["label"].astype(int)

    df = df[df["text"] != ""].drop_duplicates(subset=["text"]).reset_index(drop=True)

    train_df, val_df, test_df = stratified_split_df(df, seed=seed)

    splits_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(splits_dir / "train.csv", index=False, encoding="utf-8")
    val_df.to_csv(splits_dir / "val.csv", index=False, encoding="utf-8")
    test_df.to_csv(splits_dir / "test.csv", index=False, encoding="utf-8")

    summary: dict[str, dict[str, int]] = {}
    for split_name, split_df in (("train", train_df), ("val", val_df), ("test", test_df)):
        counts = split_df["category"].value_counts().to_dict()
        counts["total"] = int(len(split_df))
        summary[split_name] = {str(k): int(v) for k, v in counts.items()}
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Create stratified train/val/test CSV splits.")
    parser.add_argument("--raw", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_SPLITS_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    summary = prepare_splits(raw_path=args.raw, splits_dir=args.out_dir, seed=args.seed)
    print("Dataset split summary (test.csv rows kept hidden):")
    for split_name, counts in summary.items():
        print(f"  {split_name}: {counts}")


if __name__ == "__main__":
    main()
