"""Exploratory Data Analysis (EDA) script for Quora question pairs."""

from __future__ import annotations

from pathlib import Path
import pandas as pd

from src.data_generator import generate_quora_dataset
from src.features import FEATURE_NAMES, build_feature_matrix

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "quora_sample_pairs.csv"
EDA_OUT_PATH = BASE_DIR / "docs" / "eda_summary.md"


def run_eda() -> None:
    if not DATA_PATH.exists():
        df = generate_quora_dataset(DATA_PATH)
    else:
        df = pd.read_csv(DATA_PATH)

    X_feat = build_feature_matrix(df)
    feat_df = pd.DataFrame(X_feat, columns=FEATURE_NAMES)
    feat_df["is_duplicate"] = df["is_duplicate"].values

    dup_rate = df["is_duplicate"].mean() * 100.0
    avg_q1_words = feat_df["q1_num_words"].mean()
    avg_q2_words = feat_df["q2_num_words"].mean()
    dup_word_share = feat_df.loc[feat_df["is_duplicate"] == 1, "word_share"].mean()
    nondup_word_share = feat_df.loc[feat_df["is_duplicate"] == 0, "word_share"].mean()

    EDA_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    md = f"""# Quora Question Pairs — EDA & Feature Summary

## Dataset Overview
- **Total Question Pairs:** `{len(df):,}`
- **Duplicate Pairs (`is_duplicate = 1`):** `{int(df['is_duplicate'].sum()):,}` (`{dup_rate:.1f}%`)
- **Non-Duplicate Pairs (`is_duplicate = 0`):** `{int((1 - df['is_duplicate']).sum()):,}` (`{100.0 - dup_rate:.1f}%`)
- **Average Question Length (Words):** Q1 = `{avg_q1_words:.2f}` | Q2 = `{avg_q2_words:.2f}`

## Key Discriminative Signal
- **Mean `word_share` (Duplicates):** `{dup_word_share:.4f}`
- **Mean `word_share` (Non-Duplicates):** `{nondup_word_share:.4f}`

## 22 Engineered Features
{', '.join(f'`{name}`' for name in FEATURE_NAMES)}
"""
    EDA_OUT_PATH.write_text(md, encoding="utf-8")
    print(f"[EDA] Dataset: {len(df):,} pairs | Duplicate rate: {dup_rate:.1f}% | Exported {EDA_OUT_PATH}")


if __name__ == "__main__":
    run_eda()
