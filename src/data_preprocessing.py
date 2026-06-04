"""
Data Preprocessing Pipeline for Fake News Detection.

This module provides a production-ready data preprocessing pipeline optimized for
RoBERTa models. It handles loading data, validation checks, class distribution
analysis, text length statistics calculation, and clean saving of processed datasets.
"""

import argparse
import logging
import os
import re
from typing import Tuple, Dict, Any
import html
import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data_preprocessing.log", mode="w", encoding="utf-8")
    ]
)
logger = logging.getLogger(__name__)


def clean_text_for_roberta(text: str) -> str:
    """
    Cleans raw text to make it suitable for RoBERTa tokenization.
    
    Unlike older models (e.g., TF-IDF, Word2Vec) that require aggressive cleaning 
    like punctuation stripping, stop word removal, and lowercasing, RoBERTa (BERT-based) 
    retains rich semantic information from case, punctuation, and sentence structure.
    Therefore, this preprocessing focuses purely on noise removal:
    - HTML entity decoding (e.g., &amp; -> &)
    - Removing HTML tags (if any)
    - Normalizing whitespaces (converting tabs/multiple spaces/newlines to single spaces)
    - Handling basic encoding artifacts.

    Args:
        text (str): The raw input news text.

    Returns:
        str: Cleaned text preserving punctuation, casing, and structure.
    """
    if not isinstance(text, str):
        return ""
    
    # 1. Decode HTML entities
    text = html.unescape(text)
    
    # 2. Remove HTML tags (e.g., <br />, <p>)
    text = re.sub(r"<[^>]+>", " ", text)
    
    # 3. Normalize multiple whitespace characters, tabs, newlines into a single space
    text = re.sub(r"\s+", " ", text)
    
    # 4. Strip leading/trailing whitespaces
    return text.strip()


def validate_and_analyze_dataset(
    df: pd.DataFrame, 
    dataset_name: str
) -> Dict[str, Any]:
    """
    Validates the dataset for missing values, checks label distribution,
    and computes descriptive text statistics (character and word lengths).

    Args:
        df (pd.DataFrame): Dataframe containing 'text' and 'label' columns.
        dataset_name (str): Label used for logging purposes (e.g., "Train", "Test").

    Returns:
        Dict[str, Any]: A dictionary containing computed statistics.
        
    Raises:
        ValueError: If 'text' or 'label' columns are missing.
    """
    logger.info("Analyzing dataset: %s", dataset_name)
    
    # Verify required columns
    required_cols = {"text", "label"}
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        error_msg = f"Dataset {dataset_name} is missing required columns: {missing}"
        logger.error(error_msg)
        raise ValueError(error_msg)
        
    # Check for missing values
    missing_text_count = df["text"].isnull().sum()
    missing_label_count = df["label"].isnull().sum()
    logger.info(
        "[%s] Missing values - 'text': %d, 'label': %d", 
        dataset_name, missing_text_count, missing_label_count
    )
    
    # Handle missing values if they exist (log a warning and drop them)
    initial_shape = df.shape
    if missing_text_count > 0 or missing_label_count > 0:
        logger.warning("[%s] Dropping rows with null values...", dataset_name)
        df.dropna(subset=["text", "label"], inplace=True)
        logger.info(
            "[%s] Shape updated: %s -> %s", 
            dataset_name, initial_shape, df.shape
        )
        
    # Class distribution analysis
    class_counts = df["label"].value_counts(dropna=False)
    class_percentages = df["label"].value_counts(normalize=True) * 100
    
    logger.info("[%s] Shape: %s", dataset_name, df.shape)
    logger.info("[%s] Class Distribution:", dataset_name)
    for cls, count in class_counts.items():
        pct = class_percentages.get(cls, 0.0)
        logger.info("  Label %s: %d (%.2f%%)", str(cls), count, pct)
        
    # Compute text length statistics (words and characters)
    # Convert text column to string type to avoid errors
    df["text"] = df["text"].astype(str)
    
    char_lens = df["text"].apply(len)
    word_lens = df["text"].apply(lambda x: len(x.split()))
    
    stats = {
        "shape": df.shape,
        "class_counts": class_counts.to_dict(),
        "char_len_stats": {
            "min": int(char_lens.min()),
            "max": int(char_lens.max()),
            "mean": float(char_lens.mean()),
            "median": float(char_lens.median()),
            "std": float(char_lens.std())
        },
        "word_len_stats": {
            "min": int(word_lens.min()),
            "max": int(word_lens.max()),
            "mean": float(word_lens.mean()),
            "median": float(word_lens.median()),
            "std": float(word_lens.std())
        }
    }
    
    logger.info("[%s] Character Length Stats:", dataset_name)
    logger.info(
        "  Min: %d | Max: %d | Mean: %.2f | Median: %.2f | Std: %.2f",
        stats["char_len_stats"]["min"],
        stats["char_len_stats"]["max"],
        stats["char_len_stats"]["mean"],
        stats["char_len_stats"]["median"],
        stats["char_len_stats"]["std"]
    )
    
    logger.info("[%s] Word Count Stats:", dataset_name)
    logger.info(
        "  Min: %d | Max: %d | Mean: %.2f | Median: %.2f | Std: %.2f",
        stats["word_len_stats"]["min"],
        stats["word_len_stats"]["max"],
        stats["word_len_stats"]["mean"],
        stats["word_len_stats"]["median"],
        stats["word_len_stats"]["std"]
    )
    
    return stats


def load_dataset(file_path: str, sep: str = ";") -> pd.DataFrame:
    """
    Loads a dataset from the specified CSV file path.

    Args:
        file_path (str): The path to the CSV file.
        sep (str, optional): Separator used in the CSV. Defaults to ";".

    Returns:
        pd.DataFrame: Loaded DataFrame.
        
    Raises:
        FileNotFoundError: If the file does not exist at file_path.
    """
    if not os.path.exists(file_path):
        error_msg = f"File not found: {file_path}"
        logger.error(error_msg)
        raise FileNotFoundError(error_msg)
        
    logger.info("Loading dataset from: %s", file_path)
    # Using low_memory=False to prevent warning for large files
    return pd.read_csv(file_path, sep=sep, low_memory=False)


def preprocess_pipeline(
    train_path: str,
    test_path: str,
    output_dir: str,
    sep: str = ";"
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Executes the entire preprocessing pipeline:
    1. Loads train and test datasets.
    2. Validates and analyzes the raw datasets.
    3. Cleans the text fields optimizing for RoBERTa.
    4. Re-validates and logs processed datasets.
    5. Saves the processed datasets as CSV files.

    Args:
        train_path (str): Path to the raw train.csv.
        test_path (str): Path to the raw test.csv.
        output_dir (str): Directory where processed files will be saved.
        sep (str, optional): Semicolon separator. Defaults to ";".

    Returns:
        Tuple[pd.DataFrame, pd.DataFrame]: Cleaned train and test DataFrames.
    """
    logger.info("Starting data preprocessing pipeline...")
    
    # 1. Load data
    train_df = load_dataset(train_path, sep=sep)
    test_df = load_dataset(test_path, sep=sep)
    
    # 2. Validate and analyze raw data
    validate_and_analyze_dataset(train_df, "Raw Train")
    validate_and_analyze_dataset(test_df, "Raw Test")
    
    # 3. Apply cleaning (RoBERTa compatible)
    logger.info("Applying RoBERTa-compatible text cleaning...")
    train_df["text"] = train_df["text"].apply(clean_text_for_roberta)
    test_df["text"] = test_df["text"].apply(clean_text_for_roberta)
    
    # 4. Re-validate after cleaning
    logger.info("Validation after cleaning:")
    validate_and_analyze_dataset(train_df, "Cleaned Train")
    validate_and_analyze_dataset(test_df, "Cleaned Test")
    
    # 5. Save the output
    os.makedirs(output_dir, exist_ok=True)
    
    processed_train_path = os.path.join(output_dir, "train_processed.csv")
    processed_test_path = os.path.join(output_dir, "test_processed.csv")
    
    logger.info("Saving processed datasets to output directory: %s", output_dir)
    # Save using the same semicolon delimiter to preserve consistency, indexing disabled
    train_df.to_csv(processed_train_path, sep=sep, index=False, encoding="utf-8")
    test_df.to_csv(processed_test_path, sep=sep, index=False, encoding="utf-8")
    
    logger.info("Successfully saved train set to %s", processed_train_path)
    logger.info("Successfully saved test set to %s", processed_test_path)
    
    logger.info("Data preprocessing pipeline completed successfully.")
    return train_df, test_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run production preprocessing for Fake News Detection (RoBERTa compatible)."
    )
    parser.add_argument(
        "--train-path", 
        type=str, 
        default=os.path.join("data", "train.csv"),
        help="Path to raw training dataset CSV file."
    )
    parser.add_argument(
        "--test-path", 
        type=str, 
        default=os.path.join("data", "test.csv"),
        help="Path to raw testing dataset CSV file."
    )
    parser.add_argument(
        "--output-dir", 
        type=str, 
        default=os.path.join("data", "processed"),
        help="Directory to save preprocessed datasets."
    )
    parser.add_argument(
        "--delimiter", 
        type=str, 
        default=";",
        help="CSV delimiter/separator (default is semicolon ';')."
    )

    args = parser.parse_args()
    
    try:
        preprocess_pipeline(
            train_path=args.train_path,
            test_path=args.test_path,
            output_dir=args.output_dir,
            sep=args.delimiter
        )
    except Exception as e:
        logger.exception("An error occurred during execution:")
        exit(1)
