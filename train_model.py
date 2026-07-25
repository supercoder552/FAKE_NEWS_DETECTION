"""
Model training script for Fake News Detection.
Trains Linear Regression on TF-IDF features and saves artifacts.
"""

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split

from config import (
    FAKE_CSV,
    LABEL_FAKE,
    LABEL_REAL,
    METRICS_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TEST_SIZE,
    TFIDF_MAX_FEATURES,
    TFIDF_MIN_DF,
    TFIDF_NGRAM_RANGE,
    TFIDF_PATH,
    THRESHOLD,
    TRUE_CSV,
)
from preprocessing import TextPreprocessor


class FakeNewsTrainer:
    """Handles dataset loading, preprocessing, training, and evaluation."""

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.vectorizer: TfidfVectorizer = None
        self.model: LinearRegression = None
        self.metrics: dict = {}
        self.X_train = self.X_test = None
        self.y_train = self.y_test = None
        self.y_pred = self.y_pred_proba = None

    def load_data(self) -> pd.DataFrame:
        """Load and merge Fake.csv and True.csv datasets."""
        if not FAKE_CSV.exists() or not TRUE_CSV.exists():
            raise FileNotFoundError(
                f"Dataset files not found. Expected:\n  {FAKE_CSV}\n  {TRUE_CSV}\n"
                "Run: python utils/helper.py --download-data"
            )

        fake_df = pd.read_csv(FAKE_CSV)
        true_df = pd.read_csv(TRUE_CSV)

        fake_df["label"] = LABEL_FAKE
        true_df["label"] = LABEL_REAL

        df = pd.concat([fake_df, true_df], ignore_index=True)

        # Combine title and text if available
        if "title" in df.columns and "text" in df.columns:
            df["content"] = (
                df["title"].fillna("").astype(str)
                + " "
                + df["text"].fillna("").astype(str)
            )
        elif "text" in df.columns:
            df["content"] = df["text"].fillna("").astype(str)
        else:
            text_cols = [c for c in df.columns if c != "label"]
            df["content"] = df[text_cols[0]].fillna("").astype(str)

        df = df[["content", "label"]].dropna()
        df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
        return df

    def preprocess_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply text preprocessing to dataset."""
        print("Preprocessing text data...")
        df = df.copy()
        df["processed"] = self.preprocessor.preprocess_batch(df["content"].tolist())
        df = df[df["processed"].str.len() > 0]
        return df

    def vectorize(self, df: pd.DataFrame):
        """Fit TF-IDF vectorizer and transform texts."""
        print("Vectorizing with TF-IDF...")
        self.vectorizer = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            ngram_range=TFIDF_NGRAM_RANGE,
            min_df=TFIDF_MIN_DF,
        )
        X = self.vectorizer.fit_transform(df["processed"])
        y = df["label"].values
        return X, y

    def train(self, X, y):
        """Train Linear Regression model."""
        print("Splitting data (80/20)...")
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )

        print("Training Linear Regression model...")
        self.model = LinearRegression()
        self.model.fit(self.X_train, self.y_train)

        self.y_pred_proba = self.model.predict(self.X_test)
        self.y_pred = (self.y_pred_proba >= THRESHOLD).astype(int)

    def evaluate(self) -> dict:
        """Compute and store evaluation metrics."""
        print("Evaluating model...")
        cm = confusion_matrix(self.y_test, self.y_pred)
        fpr, tpr, thresholds = roc_curve(self.y_test, self.y_pred_proba)

        self.metrics = {
            "accuracy": float(accuracy_score(self.y_test, self.y_pred)),
            "precision": float(precision_score(self.y_test, self.y_pred, zero_division=0)),
            "recall": float(recall_score(self.y_test, self.y_pred, zero_division=0)),
            "f1_score": float(f1_score(self.y_test, self.y_pred, zero_division=0)),
            "roc_auc": float(roc_auc_score(self.y_test, self.y_pred_proba)),
            "confusion_matrix": cm.tolist(),
            "classification_report": classification_report(
                self.y_test, self.y_pred, target_names=["Fake", "Real"], output_dict=True
            ),
            "roc_curve": {"fpr": fpr.tolist(), "tpr": tpr.tolist()},
            "prediction_distribution": {
                "fake": int((self.y_pred == 0).sum()),
                "real": int((self.y_pred == 1).sum()),
            },
            "residuals": (self.y_test - self.y_pred_proba).tolist()[:500],
            "y_test": self.y_test.tolist()[:500],
            "y_pred_proba": self.y_pred_proba.tolist()[:500],
            "dataset_size": int(len(self.y_train) + len(self.y_test)),
            "train_size": int(len(self.y_train)),
            "test_size": int(len(self.y_test)),
        }

        print(f"\n{'='*50}")
        print(f"Accuracy:  {self.metrics['accuracy']:.4f}")
        print(f"Precision: {self.metrics['precision']:.4f}")
        print(f"Recall:    {self.metrics['recall']:.4f}")
        print(f"F1 Score:  {self.metrics['f1_score']:.4f}")
        print(f"ROC AUC:   {self.metrics['roc_auc']:.4f}")
        print(f"{'='*50}\n")

        return self.metrics

    def save(self):
        """Save model, vectorizer, and metrics to disk."""
        MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, MODEL_PATH)
        joblib.dump(self.vectorizer, TFIDF_PATH)

        with open(METRICS_PATH, "w", encoding="utf-8") as f:
            json.dump(self.metrics, f, indent=2)

        print(f"Model saved to: {MODEL_PATH}")
        print(f"Vectorizer saved to: {TFIDF_PATH}")
        print(f"Metrics saved to: {METRICS_PATH}")

    def run(self):
        """Execute full training pipeline."""
        df = self.load_data()
        print(f"Loaded {len(df)} samples")
        df = self.preprocess_data(df)
        print(f"After preprocessing: {len(df)} samples")
        X, y = self.vectorize(df)
        self.train(X, y)
        self.evaluate()
        self.save()
        return self.metrics


def main():
    """Entry point for CLI training."""
    trainer = FakeNewsTrainer()
    try:
        metrics = trainer.run()
        print("Training completed successfully!")
        return metrics
    except Exception as e:
        print(f"Training failed: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
