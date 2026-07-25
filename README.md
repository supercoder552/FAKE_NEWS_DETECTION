# 🛡️ Fake News Detection using Linear Regression & NLP

> A premium AI-powered misinformation detection system with a futuristic SaaS interface — built with Python, Streamlit, Scikit-learn, and NLP.

![Python](https://img.shields.io/badge/Python-3.9+-blue?logo=python)
![Streamlit](https://img.shields.io/badge/Streamlit-1.28+-red?logo=streamlit)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.3+-orange)
![License](https://img.shields.io/badge/License-MIT-green)

---

## 📋 Project Overview

**Fake News Detection using Linear Regression & NLP** is a full-stack machine learning application that classifies news articles as **Real** or **Fake** using a Linear Regression model trained on TF-IDF vectorized text features. The system features a premium, portfolio-worthy UI designed to impress recruiters and faculty — far beyond a typical Streamlit dashboard.

### Key Highlights

- 🤖 **Linear Regression** classifier with binary threshold (≥ 0.5 → Real, < 0.5 → Fake)
- 📝 **Complete NLP pipeline** — tokenization, lemmatization, stopword removal
- 🎨 **Premium AI SaaS UI** — glassmorphism, aurora animations, neon glow effects
- 📊 **Rich analytics** — ROC curves, confusion matrix, radar charts, gauges
- 🔍 **Advanced detectors** — clickbait, spam, bias, credibility scoring
- 📜 **Prediction history** with CSV/PDF export

---

## ✨ Features

| Feature | Description |
|---------|-------------|
| 🏠 Hero Landing Page | Animated headline, stats cards, workflow timeline |
| 📂 Dataset Explorer | Search, filters, word cloud, correlation heatmap |
| 🧠 Model Training | Animated training progress, full evaluation metrics |
| 🔍 Fake News Detector | AI editor, confidence meters, keyword highlighting |
| 📊 AI Analytics | Interactive Plotly dashboards |
| 📜 Prediction History | Search, delete, export CSV/PDF |
| ⚙️ Settings | 5 themes, font selection, animation toggle |
| 💬 AI Assistant | Floating chat widget |

---

## 🚀 Installation

### Prerequisites

- Python 3.9 or higher
- pip package manager

### Steps

```bash
# 1. Clone or navigate to the project
cd fake_news_detector

# 2. Create virtual environment (recommended)
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS/Linux

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download or create sample dataset
python utils/helper.py --download-data

# 5. Train the model
python train_model.py

# 6. Launch the application
streamlit run app.py
```

The app opens at `http://localhost:8501`

---

## 📁 Folder Structure

```
fake_news_detector/
│
├── app.py                  # Main Streamlit application
├── train_model.py          # Model training script
├── preprocessing.py        # NLP text preprocessing
├── prediction.py           # Inference & analytics engine
├── config.py               # Configuration & constants
├── requirements.txt        # Python dependencies
├── README.md               # Project documentation
│
├── model/
│   ├── linear_regression.pkl   # Trained model
│   ├── tfidf.pkl               # TF-IDF vectorizer
│   └── metrics.json            # Evaluation metrics
│
├── data/
│   ├── Fake.csv                # Fake news dataset
│   ├── True.csv                # Real news dataset
│   └── prediction_history.csv  # Stored predictions
│
├── assets/
│   ├── style.css               # Premium UI styles
│   ├── animations.css          # Animation definitions
│   ├── background.svg          # SVG background
│   └── logo.svg                # App logo
│
└── utils/
    ├── helper.py               # Data loading & utilities
    ├── charts.py               # Plotly chart generators
    ├── report.py               # PDF/CSV report export
    ├── preprocessing_utils.py  # Extended text analysis
    └── theme.py                # Theme management
```

---

## 📊 Dataset

The system uses two CSV files:

| File | Label | Description |
|------|-------|-------------|
| `Fake.csv` | 0 (Fake) | Misinformation articles |
| `True.csv` | 1 (Real) | Credible news articles |

Datasets are merged, shuffled, and split 80/20 for training and testing.

Place your datasets in the `data/` folder, or run:

```bash
python utils/helper.py --download-data
```

---

## 🧠 Model

### Algorithm
**Linear Regression** (Scikit-learn)

### Feature Extraction
**TF-IDF Vectorizer** with:
- `max_features=10000`
- `ngram_range=(1, 2)`
- `min_df=2`

### Binary Classification
Since Linear Regression outputs continuous values:
```
prediction >= 0.5 → REAL NEWS (1)
prediction < 0.5  → FAKE NEWS (0)
```

### Preprocessing Pipeline
1. Lowercase conversion
2. HTML tag removal
3. URL removal
4. Punctuation removal
5. Digit removal
6. Whitespace cleaning
7. Tokenization
8. Stopword removal
9. Lemmatization

---

## 📈 Evaluation Metrics

The model is evaluated using:

- **Accuracy**
- **Precision**
- **Recall**
- **F1 Score**
- **ROC AUC**
- **Confusion Matrix**
- **Classification Report**
- **ROC Curve**
- **Prediction Distribution**
- **Residual Analysis**

---

## 🎨 UI Design

The interface combines multiple modern design trends:

- **Glassmorphism** — frosted glass card effects
- **Neumorphism** — soft shadow depth
- **Aurora Background** — animated gradient blobs
- **Particle Effects** — floating background particles
- **Neon Glow** — prediction result highlighting
- **Premium Typography** — Poppins, Inter, Space Grotesk, Manrope

### Color Palette

| Role | Color |
|------|-------|
| Background | `#050816` |
| Primary | `#00E5FF` |
| Secondary | `#7C3AED` |
| Accent | `#FF4D8D` |
| Text | `#FFFFFF` |

### Available Themes
Dark · Light · Aurora · Cyberpunk · Minimal

---

## 🔮 Future Scope

- [ ] BERT / Transformer-based classification
- [ ] Real-time news API integration (NewsAPI, GDELT)
- [ ] Multi-language support (Hindi, Spanish, etc.)
- [ ] Browser extension for instant URL checking
- [ ] REST API deployment with FastAPI
- [ ] Explainable AI with SHAP/LIME
- [ ] Docker containerization
- [ ] Cloud deployment (AWS/GCP/Azure)

---

## 👨‍💻 Developer

Built as a portfolio project demonstrating:
- Machine Learning & NLP expertise
- Full-stack Python development
- Premium UI/UX design with Streamlit
- Modular OOP architecture
- Production-quality code standards

---

## 📄 License

MIT License — free to use for educational and portfolio purposes.

---

<p align="center">
  <b>Built with ❤️ using Python, Streamlit & Scikit-learn</b>
</p>
