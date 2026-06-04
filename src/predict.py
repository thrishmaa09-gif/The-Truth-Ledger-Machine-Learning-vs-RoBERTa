"""
Inference Pipeline for Fake News Detection.

This module provides a production-ready predictor interface. It supports
traditional ML pipelines (TF-IDF + Sklearn) and deep learning transformers (RoBERTa).
The user-facing FakeNewsPredictor class abstracts the underlying model, making it
seamless to swap backends with minimal changes.
"""

from abc import ABC, abstractmethod
import argparse
import json
import logging
import os
import re
import sys
from typing import List, Dict, Any, Union
import html
import numpy as np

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


def clean_inference_text(text: str) -> str:
    """
    Cleans raw input text to make it suitable for prediction, matching
    the preprocessing pipeline defined in data_preprocessing.py.

    Args:
        text (str): The raw input news text.

    Returns:
        str: Cleaned text.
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


class BasePredictor(ABC):
    """
    Abstract Base Class for inference engines. Swappable backends (TF-IDF, RoBERTa)
    must implement the predict_probabilities method.
    """
    
    @abstractmethod
    def predict_probabilities(self, texts: List[str]) -> np.ndarray:
        """
        Calculates probabilities for a list of cleaned texts.

        Args:
            texts (List[str]): List of preprocessed texts.

        Returns:
            np.ndarray: Array of shape (N, 2) containing [fake_prob, real_prob] for each sample.
        """
        pass


class TfidfPredictor(BasePredictor):
    """
    TF-IDF and Scikit-Learn model inference backend.
    """

    def __init__(self, model_path: str, vectorizer_path: str):
        """
        Initializes the TF-IDF inference engine by loading pickles.

        Args:
            model_path (str): Path to saved classifier pkl.
            vectorizer_path (str): Path to saved vectorizer pkl.
        """
        logger.info("Initializing TfidfPredictor backend...")
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Classifier file not found at {model_path}")
        if not os.path.exists(vectorizer_path):
            raise FileNotFoundError(f"Vectorizer file not found at {vectorizer_path}")
            
        # Load serialization files
        if HAS_JOBLIB:
            self.model = joblib.load(model_path)
            self.vectorizer = joblib.load(vectorizer_path)
        else:
            with open(model_path, "rb") as f:
                self.model = pickle.load(f)
            with open(vectorizer_path, "rb") as f:
                self.vectorizer = pickle.load(f)
                
        logger.info("TfidfPredictor successfully loaded model and vectorizer.")

    def predict_probabilities(self, texts: List[str]) -> np.ndarray:
        """
        Predicts binary probabilities using TF-IDF + Sklearn.
        """
        X_vec = self.vectorizer.transform(texts)
        
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba(X_vec)
        elif hasattr(self.model, "decision_function"):
            decisions = self.model.decision_function(X_vec)
            # Apply sigmoid to convert to probabilities
            real_probs = 1 / (1 + np.exp(-decisions))
            fake_probs = 1 - real_probs
            probs = np.column_stack([fake_probs, real_probs])
        else:
            # Fallback if no probabilities are available
            preds = self.model.predict(X_vec)
            real_probs = preds.astype(float)
            fake_probs = 1.0 - real_probs
            probs = np.column_stack([fake_probs, real_probs])
            
        return probs


class RobertaPredictor(BasePredictor):
    """
    Deep learning RoBERTa inference backend.
    Swappable with minimal configuration.
    """

    def __init__(self, model_dir: str):
        """
        Initializes the PyTorch/HuggingFace RoBERTa model.

        Args:
            model_dir (str): Folder path containing RoBERTa weights and configurations.
        """
        logger.info("Initializing RobertaPredictor backend...")
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
        except ImportError as e:
            logger.error("HuggingFace 'transformers' and 'torch' packages are missing.")
            raise ImportError(
                "PyTorch and HuggingFace transformers must be installed "
                "to execute the RoBERTa predictor backend."
            ) from e
            
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        logger.info("Loading RoBERTa model to device: %s", str(self.device))
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.to(self.device)
        self.model.eval()
        
        # Storing torch references
        self._torch = torch
        logger.info("RobertaPredictor successfully initialized.")

    def predict_probabilities(self, texts: List[str]) -> np.ndarray:
        """
        Predicts binary probabilities using the deep learning RoBERTa network.
        """
        # Tokenize
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=512,
            return_tensors="pt"
        )
        
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)
        
        # Inference
        with self._torch.no_grad():
            outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
            logits = outputs.logits
            # Softmax to get probabilities
            probs_pt = self._torch.softmax(logits, dim=1)
            
        return probs_pt.cpu().numpy()


class FakeNewsPredictor:
    """
    Main predictor interface. It receives raw news text strings, runs cleaning,
    delegates calculation to the active backend, and returns JSON-friendly structures.
    """

    def __init__(
        self, 
        model_type: str = "random_forest",
        model_path: str = "models/model.pkl",
        vectorizer_path: str = "models/vectorizer.pkl",
        roberta_dir: str = "models/roberta_model"
    ):
        """
        Initializes the predictor with the requested inference backend.

        Args:
            model_type (str): 'random_forest', 'tfidf', or 'roberta'. Defaults to 'random_forest'.
            model_path (str): Filepath to Sklearn model.
            vectorizer_path (str): Filepath to Sklearn vectorizer.
            roberta_dir (str): Folder path for RoBERTa model/tokenizer.
        """
        self.default_model_type = model_type.lower()
        self.model_path = model_path
        self.vectorizer_path = vectorizer_path
        self.roberta_dir = roberta_dir
        
        self._backends = {}
        
        # Pre-load the default backend
        backend, _ = self._get_backend(self.default_model_type)
        
        # Maintain backward compatibility for direct attribute access (self.backend and self.model_type)
        self.backend = backend
        self.model_type = self.default_model_type

    def _get_backend(self, model_type: str) -> tuple:
        """
        Gets or loads the requested inference backend dynamically.

        Args:
            model_type (str): 'tfidf', 'random_forest', or 'roberta'.

        Returns:
            tuple[BasePredictor, str]: The backend instance and the display model name.
        """
        norm_type = model_type.lower()
        if norm_type == "tfidf":
            norm_type = "random_forest"
            
        if norm_type == "random_forest":
            if "random_forest" not in self._backends:
                self._backends["random_forest"] = TfidfPredictor(self.model_path, self.vectorizer_path)
            return self._backends["random_forest"], "Random Forest"
        elif norm_type == "roberta":
            if "roberta" not in self._backends:
                self._backends["roberta"] = RobertaPredictor(self.roberta_dir)
            return self._backends["roberta"], "RoBERTa"
        else:
            raise ValueError(f"Unsupported model type requested: {model_type}")

    def _format_result(self, fake_prob: float, real_prob: float, model_name: str) -> Dict[str, Any]:
        """
        Formats probabilities into a JSON-friendly output dictionary.
        """
        # Determine prediction label
        pred_label_id = 1 if real_prob >= 0.5 else 0
        pred_label_text = "Real" if pred_label_id == 1 else "Fake"
        confidence = real_prob if pred_label_id == 1 else fake_prob
        
        return {
            "prediction": pred_label_text,
            "confidence": float(confidence),
            "probabilities": {
                "fake": float(fake_prob),
                "real": float(real_prob)
            },
            "model_name": model_name,
            
            # Backward compatibility keys:
            "prediction_label": pred_label_text,
            "prediction_class": pred_label_id,
            "confidence_score": float(confidence),
            "fake_probability": float(fake_prob),
            "real_probability": float(real_prob)
        }

    def predict(self, text: str, model_type: str = None) -> Dict[str, Any]:
        """
        Predicts if a single raw news text is Real or Fake.

        Args:
            text (str): Raw article text.
            model_type (str, optional): Overrides the default model_type for this prediction.

        Returns:
            Dict[str, Any]: Prediction details.
        """
        cleaned = clean_inference_text(text)
        
        # Determine which model type to use
        target_model = model_type if model_type is not None else self.default_model_type
        backend, display_name = self._get_backend(target_model)
        
        if not cleaned:
            # Fallback for empty text
            return self._format_result(0.5, 0.5, display_name)
            
        probs = backend.predict_probabilities([cleaned])
        fake_prob, real_prob = probs[0][0], probs[0][1]
        
        return self._format_result(fake_prob, real_prob, display_name)

    def predict_proba(self, text: str, model_type: str = None) -> Dict[str, float]:
        """
        Returns probabilities of classification for compatibility.
        """
        res = self.predict(text, model_type=model_type)
        return {
            "fake": res["probabilities"]["fake"],
            "real": res["probabilities"]["real"]
        }

    def batch_predict(self, texts: List[str], model_type: str = None) -> List[Dict[str, Any]]:
        """
        Runs batch predictions on a list of raw texts.

        Args:
            texts (List[str]): List of raw texts.
            model_type (str, optional): Overrides the default model_type for these predictions.

        Returns:
            List[Dict[str, Any]]: List of predictions.
        """
        cleaned_texts = [clean_inference_text(t) for t in texts]
        
        target_model = model_type if model_type is not None else self.default_model_type
        backend, display_name = self._get_backend(target_model)
        
        # Handle cases where all inputs are empty/whitespace
        if not any(cleaned_texts):
            return [self._format_result(0.5, 0.5, display_name) for _ in texts]
            
        # Get raw probabilities
        probs = backend.predict_probabilities(cleaned_texts)
        
        results = []
        for i, text in enumerate(texts):
            if not cleaned_texts[i]:
                results.append(self._format_result(0.5, 0.5, display_name))
            else:
                results.append(self._format_result(probs[i][0], probs[i][1], display_name))
                
        return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Predict whether an article is Fake or Real using the trained model."
    )
    parser.add_argument(
        "--text", 
        type=str, 
        required=True,
        help="The raw text of the article to analyze."
    )
    parser.add_argument(
        "--model-type", 
        type=str, 
        default="random_forest",
        choices=["tfidf", "random_forest", "roberta"],
        help="Type of classification backend to use (default: random_forest)."
    )
    parser.add_argument(
        "--model-path", 
        type=str, 
        default=os.path.join("models", "model.pkl"),
        help="Path to trained model pkl (used if model-type is random_forest/tfidf)."
    )
    parser.add_argument(
        "--vectorizer-path", 
        type=str, 
        default=os.path.join("models", "vectorizer.pkl"),
        help="Path to trained vectorizer pkl (used if model-type is random_forest/tfidf)."
    )
    parser.add_argument(
        "--roberta-dir", 
        type=str, 
        default=os.path.join("models", "roberta_model"),
        help="Directory of trained RoBERTa model/tokenizer (used if model-type is roberta)."
    )

    args = parser.parse_args()
    
    try:
        predictor = FakeNewsPredictor(
            model_type=args.model_type,
            model_path=args.model_path,
            vectorizer_path=args.vectorizer_path,
            roberta_dir=args.roberta_dir
        )
        
        result = predictor.predict(args.text)
        
        # Output clean JSON to stdout for console parsing
        print(json.dumps(result, indent=4))
        
    except Exception as e:
        logger.exception("An error occurred during prediction:")
        sys.exit(1)


if __name__ == "__main__":
    main()
