"""
RoBERTa Model Training and Fine-Tuning Pipeline.

This module loads the deduplicated dataset, tokenizes it using RoBERTa's BPE tokenizer,
and trains a sequence classifier. To optimize for CPU-only training on machines
such as the Intel Core Ultra 5 125U (16GB RAM), it includes performance enhancements
including encoder layer freezing and thread configuration tuning.
"""

import argparse
import json
import logging
import os
import sys
import time
from typing import Dict, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)

import torch
# Set CPU thread limits immediately for safety
torch.set_num_threads(2)
torch.set_num_interop_threads(1)

try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False

from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    Trainer, TrainingArguments, EarlyStoppingCallback
)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def compute_metrics(eval_pred) -> Dict[str, float]:
    """
    Computes classification metrics for HuggingFace Trainer evaluation.

    Args:
        eval_pred: Tuple containing logits and label IDs.

    Returns:
        Dict[str, float]: Calculated metrics.
    """
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=1)
    
    # Calculate softmax probabilities manually from logits
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True)) # numeric stability
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    real_probs = probs[:, 1]
    
    accuracy = accuracy_score(labels, preds)
    precision = precision_score(labels, preds, average="binary")
    recall = recall_score(labels, preds, average="binary")
    f1 = f1_score(labels, preds, average="binary")
    roc_auc = roc_auc_score(labels, real_probs)
    
    return {
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc)
    }


def generate_evaluation_assets(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_probs: np.ndarray,
    metrics: Dict[str, float],
    output_dir: str
) -> None:
    """
    Generates and saves RoBERTa evaluation assets (plots and text reports).

    Args:
        y_true (np.ndarray): Actual labels.
        y_pred (np.ndarray): Predicted classes.
        y_probs (np.ndarray): Predicted probabilities of class 1.
        metrics (Dict[str, float]): Computed metric scores.
        output_dir (str): Location to save assets.
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Save Confusion Matrix plot
    logger.info("Generating RoBERTa confusion matrix plot...")
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(7, 5))
    sns.set_theme(style="white")
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Greens",
        xticklabels=["Fake (0)", "Real (1)"],
        yticklabels=["Fake (0)", "Real (1)"],
        annot_kws={"size": 14, "weight": "bold"}
    )
    plt.title("Confusion Matrix - RoBERTa", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Predicted Labels", fontsize=11)
    plt.ylabel("True Labels", fontsize=11)
    plt.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix_roberta.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    logger.info("Saved Confusion Matrix: %s", cm_path)

    # 2. Save Text Classification Report
    logger.info("Generating and saving classification report text file...")
    class_report = classification_report(y_true, y_pred, target_names=["Fake (0)", "Real (1)"], digits=4)
    report_path = os.path.join(output_dir, "classification_report_roberta.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== ROBERTA CLASSIFICATION REPORT ===\n")
        f.write(class_report)
        f.write("\n=== DETAILED METRICS ===\n")
        for k, v in metrics.items():
            f.write(f"{k.upper()}: {v:.6f}\n")
    logger.info("Saved Classification Report text: %s", report_path)

    # 3. Save Metrics JSON
    metrics_json_path = os.path.join(output_dir, "roberta_metrics.json")
    with open(metrics_json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    logger.info("Saved metrics JSON: %s", metrics_json_path)


def run_training_pipeline(
    train_path: str,
    test_path: str,
    model_output_dir: str,
    report_dir: str,
    max_len: int = 256,
    batch_size: int = 8,
    epochs: int = 3,
    lr: float = 2e-5,
    freeze_encoder: bool = True,
    num_threads: int = 2,
    dry_run: bool = False,
    max_dry_samples: int = 100
) -> None:
    """
    Executes the training and fine-tuning pipeline.

    Args:
        train_path (str): Training dataset CSV path.
        test_path (str): Testing dataset CSV path.
        model_output_dir (str): Folder to save trained model weights.
        report_dir (str): Folder to save report files.
        max_len (int): Max token sequence length. Defaults to 256.
        batch_size (int): Batch size. Defaults to 8.
        epochs (int): Number of fine-tuning epochs. Defaults to 3.
        lr (float): Learning rate. Defaults to 2e-5.
        freeze_encoder (bool): Freeze base RoBERTa parameters for fast CPU training.
        num_threads (int): Physical core threads to assign to PyTorch.
        dry_run (bool): Run small test set execution to verify code validity.
        max_dry_samples (int): Max sample size for dry runs. Defaults to 100.
    """
    logger.info("Starting RoBERTa Fine-Tuning Pipeline...")
    
    # Disable CUDA to enforce CPU
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    
    # Set PyTorch CPU thread count dynamically if specified
    logger.info("Setting PyTorch CPU threads count: %d", num_threads)
    torch.set_num_threads(num_threads)
    
    # Pre-training memory check using psutil
    eval_strategy = "epoch"
    save_strategy = "epoch"
    load_best_model_at_end = True
    metric_for_best_model = "f1"
    
    if HAS_PSUTIL:
        mem_percent = psutil.virtual_memory().percent
        logger.info("System memory usage pre-training check: %.2f%%", mem_percent)
        if mem_percent > 85.0:
            logger.warning(
                "High memory usage detected (%.2f%% > 85%%). "
                "Reducing initial batch size and disabling evaluation for safety.",
                mem_percent
            )
            batch_size = max(1, batch_size // 2)
            eval_strategy = "no"
            save_strategy = "no"
            load_best_model_at_end = False
            metric_for_best_model = None
    else:
        logger.info("psutil memory monitoring disabled. Continuing with default parameters.")
    
    # 2. Load Datasets
    logger.info("Loading datasets...")
    train_df = pd.read_csv(train_path, sep=";", low_memory=False).fillna("")
    test_df = pd.read_csv(test_path, sep=";", low_memory=False).fillna("")
    
    # Dry run data slicing
    if dry_run:
        logger.info("!!! DRY-RUN MODE ACTIVE: Slicing datasets to %d samples !!!", max_dry_samples)
        train_df = train_df.sample(min(max_dry_samples, len(train_df)), random_state=42)
        test_df = test_df.sample(min(max_dry_samples, len(test_df)), random_state=42)
        epochs = 1 # Force 1 epoch during dry runs
        
    logger.info("Dataset shape - Train: %s, Test: %s", str(train_df.shape), str(test_df.shape))
    
    # 3. Load Model and Tokenizer
    model_name = "roberta-base"
    logger.info("Downloading tokenizer and pre-trained model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
    
    # 4. CPU-Only Speed Optimization: Freeze Encoder Parameters
    if freeze_encoder:
        logger.info("Optimizing CPU training: Freezing the RoBERTa base encoder layers.")
        for param in model.roberta.parameters():
            param.requires_grad = False
        
        # Verify trainable parameters
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in model.parameters())
        logger.info(
            "Trainable Parameters: %d / %d (%.4f%% of total parameters)",
            trainable_params, total_params, (trainable_params / total_params) * 100
        )
        
    # 5. Tokenization and Data Structuring
    def tokenize_func(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_len,
            padding="max_length"
        )
        
    # Convert DataFrames to HuggingFace Datasets
    train_dataset = Dataset.from_pandas(train_df)
    test_dataset = Dataset.from_pandas(test_df)
    
    logger.info("Running tokenization...")
    train_dataset = train_dataset.map(tokenize_func, batched=True)
    test_dataset = test_dataset.map(tokenize_func, batched=True)
    
    # Set PyTorch format
    train_dataset = train_dataset.remove_columns(["text"])
    test_dataset = test_dataset.remove_columns(["text"])
    if "__index_level_0__" in train_dataset.column_names:
        train_dataset = train_dataset.remove_columns(["__index_level_0__"])
    if "__index_level_0__" in test_dataset.column_names:
        test_dataset = test_dataset.remove_columns(["__index_level_0__"])
        
    train_dataset.set_format("torch")
    test_dataset.set_format("torch")
    
    # Release raw dataset memory to avoid high RAM consumption
    import gc
    logger.info("Releasing raw dataset variables from memory...")
    del train_df
    del test_df
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    
    # 6. Configure Trainer
    logger.info("Configuring training arguments...")
    training_args = TrainingArguments(
        output_dir="./roberta_checkpoints",
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        eval_strategy=eval_strategy,
        save_strategy=save_strategy,
        logging_strategy="steps",
        logging_steps=5 if dry_run else 100,
        load_best_model_at_end=load_best_model_at_end,
        metric_for_best_model=metric_for_best_model,
        greater_is_better=True if load_best_model_at_end else None,
        gradient_accumulation_steps=2,
        use_cpu=True,
        report_to="none"
    )
    
    # Set Early Stopping patience
    callbacks = [EarlyStoppingCallback(early_stopping_patience=1)]
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=test_dataset,
        compute_metrics=compute_metrics,
        callbacks=callbacks
    )
    
    # 7. Model Training
    logger.info("Executing training...")
    start_time = time.time()
    trainer.train()
    training_time = time.time() - start_time
    logger.info("Training completed in %.2f seconds.", training_time)
    
    # 8. Run final evaluation on test set
    logger.info("Running evaluation on test set...")
    predictions_output = trainer.predict(test_dataset)
    
    y_true = predictions_output.label_ids
    logits = predictions_output.predictions
    y_pred = np.argmax(logits, axis=1)
    
    # Softmax probabilities for ROC-AUC
    exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
    probs = exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    y_probs = probs[:, 1]
    
    eval_metrics = compute_metrics((logits, y_true))
    eval_metrics["training_time_seconds"] = training_time
    
    logger.info("Final Test Performance:")
    for k, v in eval_metrics.items():
        logger.info("  %s: %.6f", k.upper(), v)
        
    # 9. Save Best Model only
    logger.info("Saving best model and tokenizer configurations to: %s", model_output_dir)
    os.makedirs(model_output_dir, exist_ok=True)
    trainer.save_model(model_output_dir)
    tokenizer.save_pretrained(model_output_dir)
    logger.info("Model saved successfully.")
    
    # 10. Generate reporting visual assets
    logger.info("Generating and saving reports...")
    generate_evaluation_assets(y_true, y_pred, y_probs, eval_metrics, report_dir)
    
    logger.info("RoBERTa pipeline run completed successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Fine-tune RoBERTa-base classifier for Fake News Detection (CPU optimized)."
    )
    parser.add_argument(
        "--train-path", 
        type=str, 
        default=os.path.join("data", "train_deduplicated.csv"),
        help="Path to training CSV file."
    )
    parser.add_argument(
        "--test-path", 
        type=str, 
        default=os.path.join("data", "test_deduplicated.csv"),
        help="Path to testing CSV file."
    )
    parser.add_argument(
        "--model-dir", 
        type=str, 
        default=os.path.join("models", "roberta_model"),
        help="Directory to save final model weights and tokenizer configs."
    )
    parser.add_argument(
        "--report-dir", 
        type=str, 
        default="report",
        help="Directory to save evaluation reports and plots."
    )
    parser.add_argument(
        "--max-len", 
        type=int, 
        default=256,
        help="Maximum sequence length (default: 256)."
    )
    parser.add_argument(
        "--batch-size", 
        type=int, 
        default=8,
        help="Batch size (default: 8)."
    )
    parser.add_argument(
        "--epochs", 
        type=int, 
        default=3,
        help="Fine-tuning epochs (default: 3)."
    )
    parser.add_argument(
        "--lr", 
        type=float, 
        default=2e-5,
        help="Learning rate (default: 2e-5)."
    )
    parser.add_argument(
        "--freeze-encoder", 
        action="store_true", 
        default=True,
        help="Freeze base encoder weights to speed up CPU training (enabled by default)."
    )
    parser.add_argument(
        "--no-freeze-encoder", 
        action="store_false", 
        dest="freeze_encoder",
        help="Train the entire network (unfreezes base weights)."
    )
    parser.add_argument(
        "--num-threads", 
        type=int, 
        default=4,
        help="Number of threads for CPU multi-threading."
    )
    parser.add_argument(
        "--dry-run", 
        action="store_true",
        help="Verify code pipeline by training on a small subset (100 samples, 1 epoch)."
    )
    parser.add_argument(
        "--max-dry-samples", 
        type=int, 
        default=100,
        help="Maximum dataset size during a dry run (default: 100)."
    )

    args = parser.parse_args()
    
    try:
        run_training_pipeline(
            train_path=args.train_path,
            test_path=args.test_path,
            model_output_dir=args.model_dir,
            report_dir=args.report_dir,
            max_len=args.max_len,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            freeze_encoder=args.freeze_encoder,
            num_threads=args.num_threads,
            dry_run=args.dry_run,
            max_dry_samples=args.max_dry_samples
        )
    except Exception as e:
        logger.exception("An error occurred during RoBERTa fine-tuning:")
        sys.exit(1)
