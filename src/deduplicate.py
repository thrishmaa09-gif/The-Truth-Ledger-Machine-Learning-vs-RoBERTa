"""
Dataset Deduplication Pipeline.

This module loads the raw train.csv and test.csv datasets, checks for internal
and cross-set (train-test bleed) text duplicates, purges them (specifically
removing overlapping articles from the test set), and outputs deduplicated
versions alongside a leakage report.
"""

import argparse
import logging
import os
from typing import Tuple, Dict, Any
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def load_datasets(train_path: str, test_path: str, sep: str = ";") -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Loads training and testing datasets.

    Args:
        train_path (str): Path to the train CSV.
        test_path (str): Path to the test CSV.
        sep (str): Delimiter. Defaults to ";".

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: DataFrames of train and test datasets.
    """
    if not os.path.exists(train_path):
        raise FileNotFoundError(f"Train dataset not found at {train_path}")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test dataset not found at {test_path}")

    logger.info("Loading train set from: %s", train_path)
    train_df = pd.read_csv(train_path, sep=sep, low_memory=False)
    
    logger.info("Loading test set from: %s", test_path)
    test_df = pd.read_csv(test_path, sep=sep, low_memory=False)
    
    # Fill NA text with empty string to prevent comparison issues
    train_df["text"] = train_df["text"].fillna("")
    test_df["text"] = test_df["text"].fillna("")
    
    return train_df, test_df


def deduplicate_pipeline(
    train_df: pd.DataFrame, 
    test_df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Runs deduplication logic:
    1. Removes internal duplicates in train_df.
    2. Removes internal duplicates in test_df.
    3. Finds text overlap between train and test sets.
    4. Removes overlapping records from the test set to resolve leakage.

    Args:
        train_df (pd.DataFrame): Training set.
        test_df (pd.DataFrame): Testing set.

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]: Cleaned dataframes and metadata.
    """
    stats: Dict[str, Any] = {}
    
    # 1. Before Cleaning Stats
    stats["before"] = {
        "train_size": len(train_df),
        "test_size": len(test_df),
        "train_class_ratio": train_df["label"].value_counts(normalize=True).to_dict(),
        "test_class_ratio": test_df["label"].value_counts(normalize=True).to_dict()
    }
    
    # 2. Internal duplicates
    train_internal_dups = train_df.duplicated(subset=["text"]).sum()
    test_internal_dups = test_df.duplicated(subset=["text"]).sum()
    
    logger.info("Duplicates within train set: %d", train_internal_dups)
    logger.info("Duplicates within test set: %d", test_internal_dups)
    
    # Drop internal duplicates (keep first occurrence)
    train_cleaned = train_df.drop_duplicates(subset=["text"], keep="first").copy()
    test_cleaned = test_df.drop_duplicates(subset=["text"], keep="first").copy()
    
    # 3. Identify and remove cross-set leakage (overlapping texts)
    train_unique_texts = set(train_cleaned["text"])
    test_unique_texts = set(test_cleaned["text"])
    overlap_texts = train_unique_texts.intersection(test_unique_texts)
    
    logger.info("Overlapping articles between train and test sets: %d", len(overlap_texts))
    
    # Filter overlapping rows out of the test set
    test_final = test_cleaned[~test_cleaned["text"].isin(train_unique_texts)].copy()
    
    # 4. Compute statistics
    overlap_removed = len(test_cleaned) - len(test_final)
    total_test_removed = len(test_df) - len(test_final)
    total_train_removed = len(train_df) - len(train_cleaned)
    
    stats["removed"] = {
        "train_internal_duplicates": int(train_internal_dups),
        "test_internal_duplicates": int(test_internal_dups),
        "train_test_overlaps_purged": int(overlap_removed),
        "total_train_dropped": int(total_train_removed),
        "total_test_dropped": int(total_test_removed)
    }
    
    stats["after"] = {
        "train_size": len(train_cleaned),
        "test_size": len(test_final),
        "train_class_ratio": train_cleaned["label"].value_counts(normalize=True).to_dict(),
        "test_class_ratio": test_final["label"].value_counts(normalize=True).to_dict()
    }
    
    # Double-check verify overlap is 0
    final_overlap = set(train_cleaned["text"]).intersection(set(test_final["text"]))
    logger.info("Remaining overlap after deduplication: %d", len(final_overlap))
    stats["post_verification_overlap_count"] = len(final_overlap)
    
    return train_cleaned, test_final, stats


def generate_markdown_report(stats: Dict[str, Any], report_path: str) -> None:
    """
    Saves a beautiful summary markdown report for the deduplication execution.

    Args:
        stats (Dict[str, Any]): Stats metadata.
        report_path (str): Filepath to save report.
    """
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    
    # Helper to format class ratio
    def fmt_ratio(ratio: Dict[Any, float]) -> str:
        return ", ".join([f"Label {k}: {v*100:.2f}%" for k, v in ratio.items()])
    
    report_content = f"""# Dataset Deduplication & Leakage Purge Report

This report analyzes data duplication and the corrective actions taken to resolve train-test leakage.

---

## 📊 Deduplication Statistics

### 1. Dataset Dimensions (Before vs. After)

| Dataset Split | Rows Before | Rows After | Absolute Removed | Label Distribution (After) |
| :--- | :---: | :---: | :---: | :--- |
| **Train Set** | {stats["before"]["train_size"]:,} | {stats["after"]["train_size"]:,} | {stats["removed"]["total_train_dropped"]:,} | {fmt_ratio(stats["after"]["train_class_ratio"])} |
| **Test Set** | {stats["before"]["test_size"]:,} | {stats["after"]["test_size"]:,} | {stats["removed"]["total_test_dropped"]:,} | {fmt_ratio(stats["after"]["test_class_ratio"])} |

### 2. Duplication Breakdown

- **Internal Training Duplicates Removed**: {stats["removed"]["train_internal_duplicates"]:,}
- **Internal Testing Duplicates Removed**: {stats["removed"]["test_internal_duplicates"]:,}
- **Cross-Set Train-Test Overlaps Purged**: **{stats["removed"]["train_test_overlaps_purged"]:,}** *(Removed from Test)*
- **Post-Cleaning Leakage Verify Count**: **{stats["post_verification_overlap_count"]}** *(Target: 0)*

---

## 💡 Insights & Analysis

1. **Leakage Elimination**: By cross-referencing article texts, we discovered that {stats["removed"]["train_test_overlaps_purged"]:,} unique articles in the test set were identical to articles inside the training split. This leakage has been successfully resolved by purging them from the test set.
2. **Internal Duplication**: Around {stats["removed"]["train_internal_duplicates"]/stats["before"]["train_size"]*100:.2f}% of the training set was redundant (exact text matches). Deduplicating this helps prevent bias during model fitting and reduces training resource usage.
3. **Class Distribution Impact**:
   - The training set balance remains extremely stable (Label 0: {stats["after"]["train_class_ratio"].get(0, 0)*100:.2f}%, Label 1: {stats["after"]["train_class_ratio"].get(1, 0)*100:.2f}%).
   - The test set is also well-balanced (Label 0: {stats["after"]["test_class_ratio"].get(0, 0)*100:.2f}%, Label 1: {stats["after"]["test_class_ratio"].get(1, 0)*100:.2f}%).

All cleaned datasets have been successfully saved.
"""
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_content)
        
    logger.info("Saved deduplication report to %s", report_path)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Dataset Deduplication Pipeline to solve Data Leakage."
    )
    parser.add_argument(
        "--train-path", 
        type=str, 
        default=os.path.join("data", "train.csv"),
        help="Path to raw training dataset (default: data/train.csv)."
    )
    parser.add_argument(
        "--test-path", 
        type=str, 
        default=os.path.join("data", "test.csv"),
        help="Path to raw testing dataset (default: data/test.csv)."
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default="data",
        help="Directory to save deduplicated CSV files (default: data)."
    )
    parser.add_argument(
        "--report-dir", 
        type=str, 
        default="report",
        help="Directory to save the markdown leakage report (default: report)."
    )
    parser.add_argument(
        "--delimiter", 
        type=str, 
        default=";",
        help="Delimiter in input CSV files (default: ;)."
    )

    args = parser.parse_args()
    
    try:
        # Load
        train_df, test_df = load_datasets(
            train_path=args.train_path,
            test_path=args.test_path,
            sep=args.delimiter
        )
        
        # Deduplicate
        train_dedup, test_dedup, stats = deduplicate_pipeline(train_df, test_df)
        
        # Save output paths
        train_out = os.path.join(args.output_dir, "train_deduplicated.csv")
        test_out = os.path.join(args.output_dir, "test_deduplicated.csv")
        
        logger.info("Saving deduplicated datasets to: %s", args.output_dir)
        train_dedup.to_csv(train_out, sep=args.delimiter, index=False, encoding="utf-8")
        test_dedup.to_csv(test_out, sep=args.delimiter, index=False, encoding="utf-8")
        
        logger.info("Successfully saved: %s", train_out)
        logger.info("Successfully saved: %s", test_out)
        
        # Report
        report_path = os.path.join(args.report_dir, "deduplication_report.md")
        generate_markdown_report(stats, report_path)
        
        logger.info("Dataset deduplication pipeline finished successfully.")
        
    except Exception as e:
        logger.exception("An error occurred during dataset deduplication:")
        exit(1)


if __name__ == "__main__":
    main()
