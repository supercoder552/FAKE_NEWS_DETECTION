"""
Text preprocessing pipeline for Fake News Detection.
Implements cleaning, tokenization, stopword removal, and lemmatization.
"""

import re
import string
from typing import List, Optional

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize


def _ensure_nltk_resources() -> None:
    """Download required NLTK resources if not present."""
    resources = [
        ("tokenizers/punkt", "punkt"),
        ("tokenizers/punkt_tab", "punkt_tab"),
        ("corpora/stopwords", "stopwords"),
        ("corpora/wordnet", "wordnet"),
        ("taggers/averaged_perceptron_tagger", "averaged_perceptron_tagger"),
        ("taggers/averaged_perceptron_tagger_eng", "averaged_perceptron_tagger_eng"),
    ]
    for path, name in resources:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(name, quiet=True)


class TextPreprocessor:
    """
    OOP text preprocessing pipeline.
    Applies lowercase, HTML/URL removal, punctuation/digit stripping,
    whitespace cleaning, tokenization, stopword removal, and lemmatization.
    """

    def __init__(self, language: str = "english"):
        _ensure_nltk_resources()
        self.language = language
        self.stop_words = set(stopwords.words(language))
        self.lemmatizer = WordNetLemmatizer()
        self._html_pattern = re.compile(r"<[^>]+>")
        self._url_pattern = re.compile(
            r"http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+"
        )

    def to_lowercase(self, text: str) -> str:
        """Convert text to lowercase."""
        return text.lower()

    def remove_html(self, text: str) -> str:
        """Remove HTML tags from text."""
        return self._html_pattern.sub(" ", text)

    def remove_urls(self, text: str) -> str:
        """Remove URLs from text."""
        return self._url_pattern.sub(" ", text)

    def remove_punctuation(self, text: str) -> str:
        """Remove punctuation characters."""
        return text.translate(str.maketrans("", "", string.punctuation))

    def remove_digits(self, text: str) -> str:
        """Remove numeric digits."""
        return re.sub(r"\d+", " ", text)

    def clean_whitespace(self, text: str) -> str:
        """Normalize whitespace to single spaces."""
        return re.sub(r"\s+", " ", text).strip()

    def tokenize(self, text: str) -> List[str]:
        """Tokenize text into words."""
        return word_tokenize(text)

    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Remove stopwords from token list."""
        return [t for t in tokens if t not in self.stop_words and len(t) > 1]

    def lemmatize(self, tokens: List[str]) -> List[str]:
        """Lemmatize tokens to base form."""
        return [self.lemmatizer.lemmatize(t) for t in tokens]

    def preprocess(self, text: str) -> str:
        """
        Run full preprocessing pipeline on raw text.

        Args:
            text: Raw input text.

        Returns:
            Cleaned, lemmatized string ready for TF-IDF vectorization.
        """
        if not text or not isinstance(text, str):
            return ""

        text = self.to_lowercase(text)
        text = self.remove_html(text)
        text = self.remove_urls(text)
        text = self.remove_punctuation(text)
        text = self.remove_digits(text)
        text = self.clean_whitespace(text)

        tokens = self.tokenize(text)
        tokens = self.remove_stopwords(tokens)
        tokens = self.lemmatize(tokens)

        return " ".join(tokens)

    def preprocess_batch(self, texts: List[str]) -> List[str]:
        """Preprocess a list of texts."""
        return [self.preprocess(t) for t in texts]


# Module-level convenience function
_default_preprocessor: Optional[TextPreprocessor] = None


def preprocess_text(text: str) -> str:
    """Preprocess a single text using the default preprocessor instance."""
    global _default_preprocessor
    if _default_preprocessor is None:
        _default_preprocessor = TextPreprocessor()
    return _default_preprocessor.preprocess(text)


if __name__ == "__main__":
    sample = (
        "BREAKING: Visit http://fake-news.com for SHOCKING details!!! "
        "<p>Scientists discover miracle cure in 2024.</p>"
    )
    processor = TextPreprocessor()
    print("Original:", sample)
    print("Processed:", processor.preprocess(sample))
