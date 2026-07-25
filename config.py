"""
Configuration module for Fake News Detection System.
Centralizes paths, hyperparameters, and application settings.
"""

from pathlib import Path

# ── Base Paths ──────────────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"
ASSETS_DIR = BASE_DIR / "assets"
UTILS_DIR = BASE_DIR / "utils"

FAKE_CSV = DATA_DIR / "Fake.csv"
TRUE_CSV = DATA_DIR / "True.csv"
MODEL_PATH = BASE_DIR / "model" / "linear_regression.pkl"
TFIDF_PATH = BASE_DIR / "model" / "tfidf.pkl"
HISTORY_PATH = BASE_DIR / "data" / "prediction_history.csv"
METRICS_PATH = BASE_DIR / "model" / "metrics.json"

STYLE_CSS = ASSETS_DIR / "style.css"
ANIMATIONS_CSS = ASSETS_DIR / "animations.css"

# ── Dataset Labels ──────────────────────────────────────────────────────────
LABEL_FAKE = 0
LABEL_REAL = 1

# ── Model Hyperparameters ───────────────────────────────────────────────────
TEST_SIZE = 0.2
RANDOM_STATE = 42
THRESHOLD = 0.5

TFIDF_MAX_FEATURES = 10000
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MIN_DF = 2

# ── UI Theme Defaults ───────────────────────────────────────────────────────
THEMES = {
    "dark": {
        "bg": "#050816",
        "card": "rgba(255,255,255,0.08)",
        "primary": "#00E5FF",
        "secondary": "#7C3AED",
        "accent": "#FF4D8D",
        "text": "#FFFFFF",
        "border": "rgba(255,255,255,0.15)",
    },
    "light": {
        "bg": "#F0F4F8",
        "card": "rgba(255,255,255,0.85)",
        "primary": "#0284C7",
        "secondary": "#7C3AED",
        "accent": "#E11D48",
        "text": "#0F172A",
        "border": "rgba(15,23,42,0.12)",
    },
    "aurora": {
        "bg": "#0A0F1E",
        "card": "rgba(255,255,255,0.06)",
        "primary": "#00FFA3",
        "secondary": "#7B2FBE",
        "accent": "#FF6B9D",
        "text": "#E8F5FF",
        "border": "rgba(0,255,163,0.2)",
    },
    "cyberpunk": {
        "bg": "#0D0221",
        "card": "rgba(255,0,128,0.08)",
        "primary": "#FF0080",
        "secondary": "#7928CA",
        "accent": "#FFD700",
        "text": "#F0F0FF",
        "border": "rgba(255,0,128,0.25)",
    },
    "minimal": {
        "bg": "#111111",
        "card": "rgba(255,255,255,0.05)",
        "primary": "#FFFFFF",
        "secondary": "#888888",
        "accent": "#555555",
        "text": "#FAFAFA",
        "border": "rgba(255,255,255,0.1)",
    },
}

DEFAULT_THEME = "dark"
DEFAULT_FONT = "Poppins"

FONTS = ["Poppins", "Inter", "Space Grotesk", "Manrope"]

# ── App Metadata ────────────────────────────────────────────────────────────
APP_TITLE = "Fake News Detection using Linear Regression & NLP"
APP_VERSION = "1.0.0"
DEVELOPER = {
    "name": "AI Developer",
    "role": "Full-Stack Python Developer & AI Engineer",
    "github": "https://github.com",
    "linkedin": "https://linkedin.com",
    "skills": [
        "Python", "Machine Learning", "NLP", "Streamlit",
        "Scikit-learn", "Data Visualization", "Deep Learning",
    ],
}
