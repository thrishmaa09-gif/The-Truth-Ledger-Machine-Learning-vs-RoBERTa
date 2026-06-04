"""
Model Evaluation and Metrics Generation Pipeline.

This module evaluates a trained classifier on the test set. It supports
evaluating both traditional machine learning pipelines (TF-IDF + Sklearn) and
deep learning transformer models (RoBERTa). It computes classification metrics
(Accuracy, Precision, Recall, F1 Score, ROC-AUC), generates visual plots
(Confusion Matrix, ROC Curve), and saves reports to the report directory.
"""

import argparse
import json
import logging
import os
import sys
from typing import Tuple, Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, roc_curve, confusion_matrix, classification_report
)

try:
    import joblib
    HAS_JOBLIB = True
except ImportError:
    import pickle
    HAS_JOBLIB = False

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def load_dataset(file_path: str, sep: str = ";") -> pd.DataFrame:
    """
    Loads dataset file.

    Args:
        file_path (str): CSV filepath.
        sep (str): Delimiter. Defaults to ";".

    Returns:
        pd.DataFrame: Loaded DataFrame.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Test dataset not found at {file_path}")
    logger.info("Loading dataset from: %s", file_path)
    df = pd.read_csv(file_path, sep=sep, low_memory=False)
    df["text"] = df["text"].fillna("")
    return df


def load_pickle(path: str) -> Any:
    """
    Deserializes object using joblib or pickle.

    Args:
        path (str): Filepath.

    Returns:
        Any: Deserialized object.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Artifact not found at {path}")
    
    if HAS_JOBLIB:
        return joblib.load(path)
    else:
        with open(path, "rb") as f:
            return pickle.load(f)


def save_evaluation_artifacts(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    metrics: Dict[str, float],
    output_dir: str
) -> None:
    """
    Saves visual plots (Confusion Matrix, ROC Curve) and evaluation report files.

    Args:
        y_true (pd.Series): Test labels.
        y_pred (np.ndarray): Predicted classes.
        y_probs (np.ndarray): Predicted probabilities for class 1.
        metrics (Dict[str, float]): Computed metric scores.
        output_dir (str): Location where files will be written.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Save Confusion Matrix plot
    logger.info("Generating and saving confusion matrix plot...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.set_theme(style="white")
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Fake (0)", "Real (1)"],
        yticklabels=["Fake (0)", "Real (1)"],
        annot_kws={"size": 14, "weight": "bold"}
    )
    plt.title("Confusion Matrix", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Labels", fontsize=11)
    plt.ylabel("True Labels", fontsize=11)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    logger.info("Saved Confusion Matrix: %s", cm_path)

    # 2. Save ROC Curve plot
    logger.info("Generating and saving ROC curve plot...")
    fpr, tpr, _ = roc_curve(y_true, y_probs)
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="whitegrid")
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (area = {metrics['roc_auc']:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate", fontsize=11)
    plt.ylabel("True Positive Rate", fontsize=11)
    plt.title("Receiver Operating Characteristic (ROC) Curve", fontsize=13, fontweight="bold", pad=12)
    plt.legend(loc="lower right", fontsize=11)
    plt.tight_layout()
    roc_path = os.path.join(output_dir, "roc_curve.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    logger.info("Saved ROC Curve: %s", roc_path)

    # 3. Save Text Classification Report
    logger.info("Generating and saving classification report text file...")
    class_report = classification_report(y_true, y_pred, target_names=["Fake (0)", "Real (1)"], digits=4)
    report_path = os.path.join(output_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== CLASSIFICATION REPORT ===\n")
        f.write(class_report)
        f.write("\n=== DETAILED METRICS ===\n")
        for k, v in metrics.items():
            f.write(f"{k.upper()}: {v:.6f}\n")
    logger.info("Saved Classification Report: %s", report_path)

    # 4. Save Metrics JSON
    metrics_json_path = os.path.join(output_dir, "evaluation_metrics.json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    logger.info("Saved metrics JSON: %s", metrics_json_path)


def evaluate_tfidf_pipeline(
    model_path: str,
    vectorizer_path: str,
    test_df: pd.DataFrame,
    output_dir: str
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates standard TF-IDF model pipeline.

    Args:
        model_path (str): Path to pkl model file.
        vectorizer_path (str): Path to pkl vectorizer file.
        test_df (pd.DataFrame): Evaluation dataset.
        output_dir (str): Report destination.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Predicted classes and probabilities.
    """
    logger.info("Evaluating using TF-IDF traditional ML pipeline...")
    
    # Load assets
    model = load_pickle(model_path)
    vectorizer = load_pickle(vectorizer_path)
    
    # Vectorize
    X_test = vectorizer.transform(test_df["text"])
    y_test = test_df["label"]
    
    # Predict classes
    logger.info("Running class predictions...")
    y_pred = model.predict(X_test)
    
    # Predict probabilities (supporting ROC-AUC calculation)
    logger.info("Running probability predictions...")
    if hasattr(model, "predict_proba"):
        y_probs = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_probs = model.decision_function(X_test)
        # Normalize decision function to [0, 1] range via sigmoid
        y_probs = 1 / (1 + np.exp(-y_probs))
    else:
        logger.warning("Model does not support probabilities. Falling back to class predictions.")
        y_probs = y_pred.astype(float)
        
    return y_pred, y_probs


def evaluate_roberta_pipeline(
    model_dir: str,
    test_df: pd.DataFrame,
    output_dir: str,
    batch_size: int = 16
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Evaluates deep learning transformer model (RoBERTa).
    Natively supports PyTorch/HuggingFace if they are installed.

    Args:
        model_dir (str): Path to saved RoBERTa tokenizer/model.
        test_df (pd.DataFrame): Evaluation dataset.
        output_dir (str): Report destination.
        batch_size (int): Batch size during forward pass. Defaults to 16.

    Returns:
        Tuple[np.ndarray, np.ndarray]: Predicted classes and probabilities.
    """
    logger.info("Evaluating using deep learning RoBERTa pipeline...")
    try:
        import torch
        from torch.utils.data import DataLoader, TensorDataset
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
    except ImportError as e:
        logger.error(
            "Missing PyTorch or HuggingFace transformers libraries. "
            "Please run: pip install torch transformers"
        )
        raise ImportError("Failed to import torch or transformers libraries.") from e
        
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Running predictions on device: %s", str(device))
    
    logger.info("Loading RoBERTa model and tokenizer from: %s", model_dir)
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    model.eval()
    
    texts = test_df["text"].tolist()
    
    logger.info("Tokenizing test texts in batches...")
    encoded_inputs = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )
    
    dataset = TensorDataset(
        encoded_inputs["input_ids"],
        encoded_inputs["attention_mask"]
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    all_probs = []
    
    logger.info("Running forward passes on test data...")
    with torch.no_grad():
        for batch in dataloader:
            input_ids, attention_mask = [t.to(device) for t in batch]
            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            # Apply softmax to logits to get probabilities
            probs = torch.softmax(outputs.logits, dim=1)
            all_probs.append(probs.cpu().numpy())
            
    all_probs = np.vstack(all_probs)
    # Binary probabilities: probability of label 1 (real news)
    y_probs = all_probs[:, 1]
    y_pred = np.argmax(all_probs, axis=1)
    
    return y_pred, y_probs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Comprehensive Model Evaluation for Fake News Detection (TF-IDF & RoBERTa)."
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="tfidf",
        choices=["tfidf", "roberta"],
        help="Type of pipeline to evaluate (default: tfidf)."
    )
    parser.add_argument(
        "--test-path",
        type=str,
        default=os.path.join("data", "test_deduplicated.csv"),
        help="Path to evaluation test CSV dataset."
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=os.path.join("models", "model.pkl"),
        help="Path to trained model pkl (used if model-type is tfidf)."
    )
    parser.add_argument(
        "--vectorizer-path",
        type=str,
        default=os.path.join("models", "vectorizer.pkl"),
        help="Path to trained vectorizer pkl (used if model-type is tfidf)."
    )
    parser.add_argument(
        "--roberta-dir",
        type=str,
        default=os.path.join("models", "roberta_model"),
        help="Directory of trained RoBERTa model/tokenizer (used if model-type is roberta)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="report",
        help="Directory to save evaluation reports and plots."
    )
    parser.add_argument(
        "--delimiter",
        type=str,
        default=";",
        help="Delimiter in the CSV dataset (default: ;)."
    )

    args = parser.parse_args()
    
    try:
        # Load test data
        test_df = load_dataset(args.test_path, sep=args.delimiter)
        y_true = test_df["label"]
        
        # Predict based on pipeline type
        if args.model_type == "tfidf":
            y_pred, y_probs = evaluate_tfidf_pipeline(
                model_path=args.model_path,
                vectorizer_path=args.vectorizer_path,
                test_df=test_df,
                output_dir=args.output_dir
            )
        else:
            y_pred, y_probs = evaluate_roberta_pipeline(
                model_dir=args.roberta_dir,
                test_df=test_df,
                output_dir=args.output_dir
            )
            
        # Compute metrics
        logger.info("Computing metrics...")
        accuracy = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="binary")
        recall = recall_score(y_true, y_pred, average="binary")
        f1 = f1_score(y_true, y_pred, average="binary")
        roc_auc = roc_auc_score(y_true, y_probs)
        
        metrics = {
            "accuracy": float(accuracy),
            "precision": float(precision),
            "recall": float(recall),
            "f1_score": float(f1),
            "roc_auc": float(roc_auc)
        }
        
        logger.info("Evaluation Complete. Metrics:")
        logger.info(
            "  Acc: %.6f | Prec: %.6f | Rec: %.6f | F1: %.6f | ROC-AUC: %.6f",
            accuracy, precision, recall, f1, roc_auc
        )
        
        # Generate & save reports/plots
        save_evaluation_artifacts(
            y_true=y_true,
            y_pred=y_pred,
            y_probs=y_probs,
            metrics=metrics,
            output_dir=args.output_dir
        )
        
        logger.info("Successfully generated evaluation reports in: %s", args.output_dir)
        
    except Exception as e:
        logger.exception("An error occurred during evaluation:")
        sys.exit(1)


if __name__ == "__main__":
    main()
