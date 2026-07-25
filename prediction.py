"""
Prediction module for Fake News Detection.
Loads trained model and provides inference with rich analytics.
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np

from config import METRICS_PATH, MODEL_PATH, TFIDF_PATH, THRESHOLD
from preprocessing import TextPreprocessor


@dataclass
class PredictionResult:
    """Structured prediction output with analytics."""

    label: str
    label_code: int
    confidence: float
    probability: float
    risk_score: float
    credibility_score: float
    bias_score: float
    clickbait_score: float
    spam_score: float
    sentiment: str
    sentiment_score: float
    complexity_score: float
    readability_score: float
    reading_time_min: float
    word_count: int
    sentence_count: int
    language: str
    keywords: List[str]
    important_keywords: List[str]
    explanation: str
    highlighted_keywords: List[str]
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class FakeNewsPredictor:
    """Loads model artifacts and performs predictions with NLP analytics."""

    CLICKBAIT_WORDS = {
        "shocking", "breaking", "exclusive", "secret", "miracle", "unbelievable",
        "you won't believe", "mind-blowing", "urgent", "alert", "bombshell",
        "revealed", "exposed", " scandal", "outrage", "viral",
    }

    SPAM_INDICATORS = {
        "click here", "buy now", "free money", "limited time", "act now",
        "subscribe", "winner", "congratulations", "claim now",
    }

    POSITIVE_WORDS = {
        "good", "great", "excellent", "positive", "success", "growth",
        "improve", "benefit", "hope", "progress", "achievement",
    }

    NEGATIVE_WORDS = {
        "bad", "terrible", "fail", "crisis", "danger", "threat", "attack",
        "corrupt", "scandal", "disaster", "fraud", "lie", "fake",
    }

    def __init__(self):
        self.preprocessor = TextPreprocessor()
        self.model = None
        self.vectorizer = None
        self.metrics: dict = {}
        self._load_artifacts()

    def _load_artifacts(self):
        """Load model, vectorizer, and cached metrics."""
        if MODEL_PATH.exists():
            self.model = joblib.load(MODEL_PATH)
        if TFIDF_PATH.exists():
            self.vectorizer = joblib.load(TFIDF_PATH)
        if METRICS_PATH.exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                self.metrics = json.load(f)

    @property
    def is_ready(self) -> bool:
        """Check if model artifacts are loaded."""
        return self.model is not None and self.vectorizer is not None

    def _count_words(self, text: str) -> int:
        return len(text.split())

    def _count_sentences(self, text: str) -> int:
        sentences = re.split(r"[.!?]+", text)
        return max(1, len([s for s in sentences if s.strip()]))

    def _reading_time(self, word_count: int, wpm: int = 200) -> float:
        return round(word_count / wpm, 2)

    def _detect_language(self, text: str) -> str:
        """Simple language detection heuristic."""
        english_markers = len(re.findall(r"\b(the|and|is|are|was|were|have|has)\b", text.lower()))
        return "English" if english_markers > 2 else "Unknown"

    def _extract_keywords(self, text: str, top_n: int = 10) -> List[str]:
        """Extract top keywords by frequency."""
        words = re.findall(r"\b[a-zA-Z]{4,}\b", text.lower())
        stop = {"that", "this", "with", "from", "they", "have", "been", "were", "will", "would"}
        words = [w for w in words if w not in stop]
        freq: Dict[str, int] = {}
        for w in words:
            freq[w] = freq.get(w, 0) + 1
        sorted_words = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return [w for w, _ in sorted_words[:top_n]]

    def _sentiment_analysis(self, text: str) -> Tuple[str, float]:
        """Rule-based sentiment scoring."""
        words = set(re.findall(r"\b[a-z]+\b", text.lower()))
        pos = len(words & self.POSITIVE_WORDS)
        neg = len(words & self.NEGATIVE_WORDS)
        total = pos + neg
        if total == 0:
            return "Neutral", 0.5
        score = pos / total
        if score > 0.6:
            return "Positive", score
        elif score < 0.4:
            return "Negative", 1 - score
        return "Neutral", 0.5

    def _complexity_score(self, text: str) -> float:
        """Flesch-Kincaid inspired complexity (simplified)."""
        words = self._count_words(text)
        sentences = self._count_sentences(text)
        if sentences == 0:
            return 0.5
        avg_words = words / sentences
        score = min(1.0, avg_words / 30)
        return round(score, 3)

    def _readability_score(self, text: str) -> float:
        """Inverse complexity as readability."""
        return round(1 - self._complexity_score(text), 3)

    def _clickbait_score(self, text: str) -> float:
        text_lower = text.lower()
        matches = sum(1 for w in self.CLICKBAIT_WORDS if w in text_lower)
        caps_ratio = sum(1 for c in text if c.isupper()) / max(len(text), 1)
        exclamation = text.count("!")
        score = min(1.0, (matches * 0.15) + (caps_ratio * 2) + (exclamation * 0.05))
        return round(score, 3)

    def _spam_score(self, text: str) -> float:
        text_lower = text.lower()
        matches = sum(1 for s in self.SPAM_INDICATORS if s in text_lower)
        url_count = len(re.findall(r"http[s]?://", text_lower))
        score = min(1.0, (matches * 0.2) + (url_count * 0.15))
        return round(score, 3)

    def _bias_score(self, text: str) -> float:
        """Detect emotionally charged / biased language."""
        bias_words = {
            "always", "never", "everyone", "nobody", "worst", "best",
            "destroy", "hate", "love", "amazing", "horrible", "perfect",
        }
        words = set(re.findall(r"\b[a-z]+\b", text.lower()))
        matches = len(words & bias_words)
        return round(min(1.0, matches * 0.1), 3)

    def _credibility_score(self, prob: float, clickbait: float, spam: float, bias: float) -> float:
        """Composite credibility based on model output and heuristics."""
        base = prob if prob >= THRESHOLD else (1 - prob)
        penalty = (clickbait * 0.3) + (spam * 0.3) + (bias * 0.2)
        return round(max(0.0, min(1.0, base - penalty)), 3)

    def _risk_score(self, prob: float, label_code: int) -> float:
        """News risk indicator — higher means more likely fake."""
        if label_code == 0:
            return round(1 - prob if prob < THRESHOLD else prob, 3)
        return round(1 - prob, 3)

    def _generate_explanation(
        self, label: str, confidence: float, keywords: List[str],
        clickbait: float, spam: float, sentiment: str
    ) -> str:
        """Generate human-readable prediction explanation."""
        parts = [
            f"The model classified this article as **{label}** with {confidence:.1%} confidence."
        ]
        if keywords:
            parts.append(f"Key terms detected: {', '.join(keywords[:5])}.")
        if clickbait > 0.3:
            parts.append("Clickbait language patterns were detected.")
        if spam > 0.3:
            parts.append("Spam-like promotional content was found.")
        parts.append(f"Overall sentiment appears {sentiment.lower()}.")
        if label == "FAKE NEWS":
            parts.append(
                "The text exhibits linguistic patterns commonly associated with misinformation."
            )
        else:
            parts.append(
                "The text aligns with patterns typically seen in credible journalism."
            )
        return " ".join(parts)

    def _get_important_features(self, processed_text: str, top_n: int = 8) -> List[str]:
        """Get important TF-IDF features for the input."""
        if not self.vectorizer:
            return []
        try:
            X = self.vectorizer.transform([processed_text])
            feature_names = self.vectorizer.get_feature_names_out()
            scores = X.toarray()[0]
            top_indices = scores.argsort()[-top_n:][::-1]
            return [feature_names[i] for i in top_indices if scores[i] > 0]
        except Exception:
            return []

    def predict(self, text: str) -> PredictionResult:
        """
        Predict whether text is fake or real news.

        Args:
            text: Raw news article text.

        Returns:
            PredictionResult with full analytics.

        Raises:
            RuntimeError: If model is not loaded.
        """
        if not self.is_ready:
            raise RuntimeError(
                "Model not loaded. Run train_model.py first or train from the app."
            )

        processed = self.preprocessor.preprocess(text)
        X = self.vectorizer.transform([processed])
        probability = float(self.model.predict(X)[0])
        probability = max(0.0, min(1.0, probability))

        label_code = 1 if probability >= THRESHOLD else 0
        label = "REAL NEWS" if label_code == 1 else "FAKE NEWS"
        confidence = probability if label_code == 1 else (1 - probability)

        word_count = self._count_words(text)
        sentence_count = self._count_sentences(text)
        keywords = self._extract_keywords(text)
        important = self._get_important_features(processed)
        sentiment, sentiment_score = self._sentiment_analysis(text)
        clickbait = self._clickbait_score(text)
        spam = self._spam_score(text)
        bias = self._bias_score(text)

        return PredictionResult(
            label=label,
            label_code=label_code,
            confidence=round(confidence, 4),
            probability=round(probability, 4),
            risk_score=self._risk_score(probability, label_code),
            credibility_score=self._credibility_score(probability, clickbait, spam, bias),
            bias_score=bias,
            clickbait_score=clickbait,
            spam_score=spam,
            sentiment=sentiment,
            sentiment_score=sentiment_score,
            complexity_score=self._complexity_score(text),
            readability_score=self._readability_score(text),
            reading_time_min=self._reading_time(word_count),
            word_count=word_count,
            sentence_count=sentence_count,
            language=self._detect_language(text),
            keywords=keywords,
            important_keywords=important,
            explanation=self._generate_explanation(
                label, confidence, keywords, clickbait, spam, sentiment
            ),
            highlighted_keywords=important[:6] or keywords[:6],
        )

    def predict_batch(self, texts: List[str]) -> List[PredictionResult]:
        """Predict on multiple texts."""
        return [self.predict(t) for t in texts]
