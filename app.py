"""
Fake News Detection System — Premium AI SaaS Interface
Built with Streamlit, Scikit-learn, and NLP.
"""

import sys
import time
from pathlib import Path

import streamlit as st

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import APP_TITLE, APP_VERSION, DEVELOPER, MODEL_PATH, TFIDF_PATH
from utils.theme import ThemeManager

# ── Page Config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Session State Defaults ───────────────────────────────────────────────────
_DEFAULTS = {
    "page": "Home",
    "theme": "dark",
    "font": "Poppins",
    "animations": True,
    "prediction_result": None,
    "training_done": False,
    "toast_msg": None,
    "chat_open": True,
}
for k, v in _DEFAULTS.items():
    if k not in st.session_state:
        st.session_state[k] = v


def inject_css():
    """Inject theme CSS and background effects."""
    tm = ThemeManager(st.session_state.theme, st.session_state.font)
    css = tm.get_css(st.session_state.animations)
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)
    st.markdown(ThemeManager.inject_aurora_html(), unsafe_allow_html=True)
    st.markdown(ThemeManager.inject_particles_html(), unsafe_allow_html=True)


def section_header(title: str, subtitle: str = ""):
    """Render a styled section header."""
    sub = f"<p>{subtitle}</p>" if subtitle else ""
    st.markdown(
        f'<div class="section-header animate-fade-in"><h2>{title}</h2>{sub}</div>',
        unsafe_allow_html=True,
    )


def glass_card(content: str, css_class: str = "glass-card"):
    """Wrap content in a glass card."""
    st.markdown(f'<div class="{css_class}">{content}</div>', unsafe_allow_html=True)


def meter_bar(label: str, value: float, css_class: str = ""):
    """Render an animated meter bar."""
    pct = min(100, max(0, value * 100))
    st.markdown(f"""
    <div class="meter-container">
        <div class="meter-label"><span>{label}</span><span>{pct:.1f}%</span></div>
        <div class="meter-bar"><div class="meter-fill {css_class}" style="width:{pct}%"></div></div>
    </div>
    """, unsafe_allow_html=True)


# ── Sidebar Navigation ─────────────────────────────────────────────────────
def render_sidebar():
    """Custom sidebar with navigation."""
    with st.sidebar:
        st.markdown("""
        <div class="sidebar-logo">
            <h2>🛡️ NewsGuard AI</h2>
            <p>Linear Regression & NLP</p>
        </div>
        """, unsafe_allow_html=True)

        pages = [
            ("🏠", "Home"),
            ("📂", "Dataset Explorer"),
            ("🧠", "Model Training"),
            ("🔍", "Fake News Detector"),
            ("📊", "AI Analytics"),
            ("📜", "Prediction History"),
            ("⚙️", "Settings"),
            ("👨‍💻", "About Developer"),
        ]

        st.markdown('<div class="nav-section-title">Navigation</div>', unsafe_allow_html=True)
        for icon, name in pages:
            if st.button(f"{icon}  {name}", key=f"nav_{name}", use_container_width=True):
                st.session_state.page = name

        st.markdown("---")
        st.markdown('<div class="nav-section-title">Status</div>', unsafe_allow_html=True)
        model_ready = MODEL_PATH.exists() and TFIDF_PATH.exists()
        status = "🟢 Model Ready" if model_ready else "🔴 Model Not Trained"
        st.markdown(f"<small>{status}</small>", unsafe_allow_html=True)
        st.markdown(f"<small>v{APP_VERSION}</small>", unsafe_allow_html=True)


# ── Page: Home ───────────────────────────────────────────────────────────────
def page_home():
    tm = ThemeManager()
    st.markdown(tm.hero_section_html(), unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    from utils.helper import load_metrics
    metrics = load_metrics()

    stats = [
        (f"{metrics.get('accuracy', 0)*100:.1f}%", "Model Accuracy"),
        (f"{metrics.get('dataset_size', '—')}", "Dataset Size"),
        ("Linear Regression", "Model Used"),
        ("< 1 sec", "Prediction Speed"),
    ]
    for col, (val, label) in zip([col1, col2, col3, col4], stats):
        with col:
            st.markdown(f"""
            <div class="stat-card animate-fade-in hover-lift">
                <div class="stat-value">{val}</div>
                <div class="stat-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    section_header("How It Works", "End-to-end AI pipeline for misinformation detection")
    st.markdown(tm.workflow_timeline_html(), unsafe_allow_html=True)

    section_header("Special Features", "Advanced capabilities beyond standard detectors")
    features = [
        ("🎯", "AI Credibility Meter", "Composite score based on model output and heuristics"),
        ("⚖️", "Bias Detector", "Identifies emotionally charged language patterns"),
        ("📢", "Clickbait Detector", "Flags sensational headline patterns"),
        ("🚫", "Spam Detector", "Detects promotional and spam-like content"),
        ("😊", "Emotion Analysis", "Sentiment scoring for article tone"),
        ("🔑", "Keyword Importance", "TF-IDF feature importance highlighting"),
        ("📈", "Risk Indicator", "Real-time news risk scoring"),
        ("💬", "AI Assistant", "Interactive guidance widget"),
    ]
    feat_html = "".join(
        f'<div class="feature-item animate-slide-up delay-{i%5+1}">'
        f'<h4>{icon} {title}</h4><p>{desc}</p></div>'
        for i, (icon, title, desc) in enumerate(features)
    )
    st.markdown(f'<div class="feature-grid">{feat_html}</div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1, 1, 1])
    with c2:
        if st.button("🚀 Start Detecting", type="primary", use_container_width=True):
            st.session_state.page = "Fake News Detector"
            st.rerun()


# ── Page: Dataset Explorer ───────────────────────────────────────────────────
def page_dataset():
    section_header("Dataset Explorer", "Explore the Fake & Real news dataset")
    try:
        from utils.helper import get_dataset_stats, get_top_words, load_merged_dataset
        df = load_merged_dataset()
        stats = get_dataset_stats(df)

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.metric("Total Articles", stats["total"])
        with c2:
            st.metric("Fake News", stats["fake_count"])
        with c3:
            st.metric("Real News", stats["real_count"])
        with c4:
            st.metric("Avg Length", stats["avg_text_length"])

        tab1, tab2, tab3, tab4 = st.tabs(["📋 Data Table", "📊 Charts", "☁️ Word Cloud", "🔥 Heatmap"])

        with tab1:
            search = st.text_input("🔍 Search articles", placeholder="Type to filter...")
            label_filter = st.selectbox("Filter by label", ["All", "Fake", "Real"])
            display_df = df[["content", "label_name"]].copy()
            display_df.columns = ["Content", "Label"]
            if search:
                display_df = display_df[display_df["Content"].str.contains(search, case=False, na=False)]
            if label_filter != "All":
                display_df = display_df[display_df["Label"] == label_filter]
            st.dataframe(display_df, use_container_width=True, height=400)

        with tab2:
            from utils.charts import pie_chart, word_frequency_chart
            c1, c2 = st.columns(2)
            with c1:
                fig = pie_chart(["Fake", "Real"], [stats["fake_count"], stats["real_count"]], "Label Distribution")
                st.plotly_chart(fig, use_container_width=True)
            with c2:
                top_words = get_top_words(df, 15)
                fig2 = word_frequency_chart(top_words, "Top Words")
                st.plotly_chart(fig2, use_container_width=True)

            st.markdown("#### Missing Values")
            missing = stats["missing_values"]
            missing_display = {k: v for k, v in missing.items() if v > 0}
            if missing_display:
                st.json(missing_display)
            else:
                st.success("No missing values detected in key columns.")

        with tab3:
            try:
                from wordcloud import WordCloud
                import matplotlib.pyplot as plt
                text = " ".join(df["content"].fillna("").astype(str).tolist())
                wc = WordCloud(
                    width=800, height=400, background_color="#050816",
                    colormap="cool", max_words=100,
                ).generate(text)
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.imshow(wc, interpolation="bilinear")
                ax.axis("off")
                fig.patch.set_facecolor("#050816")
                st.pyplot(fig)
                plt.close()
            except ImportError:
                st.info("Install wordcloud package for word cloud visualization.")

        with tab4:
            from utils.charts import correlation_heatmap
            fig = correlation_heatmap(df)
            st.plotly_chart(fig, use_container_width=True)

    except FileNotFoundError as e:
        st.error(str(e))
        if st.button("📥 Download / Create Sample Dataset"):
            from utils.helper import download_kaggle_dataset
            download_kaggle_dataset()
            st.success("Dataset ready! Refresh the page.")
            st.rerun()


# ── Page: Model Training ─────────────────────────────────────────────────────
def page_training():
    section_header("Model Training", "Train Linear Regression on TF-IDF features")

    from utils.helper import load_metrics
    metrics = load_metrics()

    if metrics:
        c1, c2, c3, c4, c5 = st.columns(5)
        with c1: st.metric("Accuracy", f"{metrics.get('accuracy', 0):.2%}")
        with c2: st.metric("Precision", f"{metrics.get('precision', 0):.2%}")
        with c3: st.metric("Recall", f"{metrics.get('recall', 0):.2%}")
        with c4: st.metric("F1 Score", f"{metrics.get('f1_score', 0):.2%}")
        with c5: st.metric("ROC AUC", f"{metrics.get('roc_auc', 0):.2%}")

    st.markdown("<br>", unsafe_allow_html=True)

    if st.button("🧠 Train Model", type="primary", use_container_width=True):
        progress = st.progress(0, text="Initializing...")
        status = st.empty()

        steps = [
            (10, "Loading dataset..."),
            (25, "Preprocessing text..."),
            (45, "TF-IDF vectorization..."),
            (65, "Training Linear Regression..."),
            (85, "Evaluating model..."),
            (95, "Saving artifacts..."),
        ]
        for pct, msg in steps:
            progress.progress(pct, text=msg)
            status.markdown(f'<div class="training-progress"><div class="training-spinner"></div><p>{msg}</p></div>', unsafe_allow_html=True)
            time.sleep(0.5)

        try:
            from train_model import FakeNewsTrainer
            trainer = FakeNewsTrainer()
            trainer.run()
            progress.progress(100, text="Training complete!")
            st.session_state.training_done = True
            st.success("✅ Model trained and saved successfully!")
            st.balloons()
            time.sleep(1)
            st.rerun()
        except Exception as e:
            st.error(f"Training failed: {e}")
            if "not found" in str(e).lower():
                if st.button("Create sample dataset first"):
                    from utils.helper import download_kaggle_dataset
                    download_kaggle_dataset()
                    st.rerun()

    if metrics:
        st.markdown("---")
        section_header("Evaluation Charts")
        from utils.charts import (
            confusion_matrix_heatmap, metrics_bar_chart,
            prediction_distribution_chart, residual_plot, roc_curve_chart,
        )
        import numpy as np

        c1, c2 = st.columns(2)
        with c1:
            cm = np.array(metrics.get("confusion_matrix", [[0, 0], [0, 0]]))
            st.plotly_chart(confusion_matrix_heatmap(cm), use_container_width=True)
        with c2:
            roc = metrics.get("roc_curve", {})
            st.plotly_chart(
                roc_curve_chart(roc.get("fpr", []), roc.get("tpr", []), metrics.get("roc_auc")),
                use_container_width=True,
            )

        c3, c4 = st.columns(2)
        with c3:
            dist = metrics.get("prediction_distribution", {})
            st.plotly_chart(
                prediction_distribution_chart(dist.get("fake", 0), dist.get("real", 0)),
                use_container_width=True,
            )
        with c4:
            st.plotly_chart(metrics_bar_chart(metrics), use_container_width=True)

        if metrics.get("y_test") and metrics.get("y_pred_proba"):
            st.plotly_chart(
                residual_plot(metrics["y_test"], metrics["y_pred_proba"]),
                use_container_width=True,
            )

        if metrics.get("classification_report"):
            st.markdown("#### Classification Report")
            st.json(metrics["classification_report"])

        if MODEL_PATH.exists():
            with open(MODEL_PATH, "rb") as f:
                st.download_button("📥 Download Model (.pkl)", f, "linear_regression.pkl")


# ── Page: Fake News Detector ─────────────────────────────────────────────────
def page_detector():
    section_header("Fake News Detector", "Paste or type news content for AI analysis")

    sample_text = st.text_area(
        "AI Editor — Enter news article text",
        height=220,
        placeholder="Paste your news article here for analysis...",
        key="detector_input",
    )

    if sample_text:
        words = len(sample_text.split())
        sentences = max(1, sample_text.count(".") + sample_text.count("!") + sample_text.count("?"))
        reading_time = round(words / 200, 1)
        st.markdown(f"""
        <div class="metric-pills-row">
            <span class="metric-pill">📝 {words} words</span>
            <span class="metric-pill">📄 {sentences} sentences</span>
            <span class="metric-pill">⏱️ {reading_time} min read</span>
        </div>
        """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        compare_text = st.text_input("Similarity check (optional second text)", placeholder="Compare with another article...")
    with col2:
        predict_btn = st.button("🔍 Analyze & Predict", type="primary", use_container_width=True)

    if predict_btn and sample_text.strip():
        if not MODEL_PATH.exists():
            st.error("Model not trained yet. Go to Model Training page first.")
            return

        with st.spinner("Analyzing..."):
            from prediction import FakeNewsPredictor
            predictor = FakeNewsPredictor()
            try:
                result = predictor.predict(sample_text)
                st.session_state.prediction_result = result

                from utils.helper import save_prediction_history
                save_prediction_history({
                    "text": sample_text[:200],
                    "label": result.label,
                    "confidence": result.confidence,
                    "probability": result.probability,
                    "risk_score": result.risk_score,
                    "timestamp": result.timestamp,
                })
            except Exception as e:
                st.error(f"Prediction failed: {e}")
                return

        result = st.session_state.prediction_result
        is_real = result.label_code == 1
        tm = ThemeManager()

        st.markdown(tm.prediction_card_html(result.label, result.confidence, is_real), unsafe_allow_html=True)

        c1, c2, c3 = st.columns(3)
        with c1:
            meter_bar("Confidence", result.confidence)
        with c2:
            meter_bar("Risk Score", result.risk_score, "risk")
        with c3:
            meter_bar("Credibility", result.credibility_score)

        st.markdown("---")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            from utils.charts import gauge_chart
            st.plotly_chart(gauge_chart(result.confidence, "Confidence"), use_container_width=True)
        with c2:
            st.plotly_chart(gauge_chart(result.credibility_score, "Credibility"), use_container_width=True)
        with c3:
            st.plotly_chart(gauge_chart(result.clickbait_score, "Clickbait"), use_container_width=True)
        with c4:
            st.plotly_chart(gauge_chart(result.spam_score, "Spam"), use_container_width=True)

        st.markdown("#### Analysis Details")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown(f"""
            <div class="glass-card">
                <h4>📊 Text Metrics</h4>
                <p>Sentiment: <b>{result.sentiment}</b> ({result.sentiment_score:.2f})</p>
                <p>Complexity: <b>{result.complexity_score:.2f}</b></p>
                <p>Readability: <b>{result.readability_score:.2f}</b></p>
                <p>Language: <b>{result.language}</b></p>
                <p>Bias Score: <b>{result.bias_score:.2f}</b></p>
            </div>
            """, unsafe_allow_html=True)
        with c2:
            keywords_html = "".join(
                f'<span class="keyword-tag highlight">{kw}</span>'
                for kw in result.highlighted_keywords
            )
            st.markdown(f"""
            <div class="glass-card">
                <h4>🔑 Key Terms</h4>
                {keywords_html or '<p>No keywords detected</p>'}
            </div>
            """, unsafe_allow_html=True)

        st.markdown(f'<div class="explanation-box">{result.explanation}</div>', unsafe_allow_html=True)

        if compare_text.strip():
            from utils.preprocessing_utils import TextAnalyzer
            analyzer = TextAnalyzer()
            sim = analyzer.similarity_score(sample_text, compare_text)
            st.info(f"📎 Similarity with comparison text: **{sim:.1%}**")

    elif predict_btn:
        st.warning("Please enter some text to analyze.")


# ── Page: AI Analytics ───────────────────────────────────────────────────────
def page_analytics():
    section_header("AI Analytics", "Interactive dashboard with model & prediction insights")
    from utils.helper import load_metrics, load_prediction_history
    from utils.charts import (
        gauge_chart, metrics_bar_chart, pie_chart,
        prediction_timeline, radar_chart, roc_curve_chart,
    )

    metrics = load_metrics()
    history = load_prediction_history()

    if not metrics:
        st.warning("No model metrics available. Train the model first.")
        return

    c1, c2, c3, c4 = st.columns(4)
    with c1: st.plotly_chart(gauge_chart(metrics.get("accuracy", 0), "Accuracy"), use_container_width=True)
    with c2: st.plotly_chart(gauge_chart(metrics.get("precision", 0), "Precision"), use_container_width=True)
    with c3: st.plotly_chart(gauge_chart(metrics.get("recall", 0), "Recall"), use_container_width=True)
    with c4: st.plotly_chart(gauge_chart(metrics.get("f1_score", 0), "F1 Score"), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(metrics_bar_chart(metrics), use_container_width=True)
    with c2:
        roc = metrics.get("roc_curve", {})
        st.plotly_chart(
            roc_curve_chart(roc.get("fpr", []), roc.get("tpr", []), metrics.get("roc_auc")),
            use_container_width=True,
        )

    c1, c2 = st.columns(2)
    with c1:
        dist = metrics.get("prediction_distribution", {})
        st.plotly_chart(
            pie_chart(["Fake", "Real"], [dist.get("fake", 0), dist.get("real", 0)], "Test Predictions"),
            use_container_width=True,
        )
    with c2:
        st.plotly_chart(
            radar_chart(
                ["Accuracy", "Precision", "Recall", "F1", "ROC AUC"],
                [metrics.get(k, 0) for k in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]],
                "Model Radar",
            ),
            use_container_width=True,
        )

    if not history.empty:
        st.markdown("#### Prediction Trends")
        st.plotly_chart(prediction_timeline(history), use_container_width=True)


# ── Page: Prediction History ───────────────────────────────────────────────────
def page_history():
    section_header("Prediction History", "View, search, and export past predictions")
    from utils.helper import delete_history_row, load_prediction_history
    from utils.report import generate_csv_report, generate_pdf_report

    df = load_prediction_history()

    if df.empty:
        st.info("No predictions yet. Use the Fake News Detector to get started.")
        return

    search = st.text_input("🔍 Search history", placeholder="Filter by label or text...")
    if search:
        mask = df.astype(str).apply(lambda row: row.str.contains(search, case=False).any(), axis=1)
        df = df[mask]

    st.dataframe(df, use_container_width=True, height=350)

    c1, c2, c3 = st.columns(3)
    with c1:
        csv_data = generate_csv_report(df)
        if csv_data:
            st.download_button("📥 Export CSV", csv_data, "prediction_history.csv", "text/csv", use_container_width=True)
    with c2:
        pdf_data = generate_pdf_report(df)
        if pdf_data:
            st.download_button("📄 Export PDF", pdf_data, "prediction_report.pdf", "application/pdf", use_container_width=True)
    with c3:
        if st.button("🗑️ Clear All History", use_container_width=True):
            import os
            from config import HISTORY_PATH
            if HISTORY_PATH.exists():
                os.remove(HISTORY_PATH)
            st.success("History cleared.")
            st.rerun()

    st.markdown("#### Delete Individual Entry")
    if len(df) > 0:
        idx = st.number_input("Row index to delete", min_value=0, max_value=len(df) - 1, value=0)
        if st.button("Delete Selected Row"):
            if delete_history_row(idx):
                st.success("Row deleted.")
                st.rerun()


# ── Page: Settings ───────────────────────────────────────────────────────────
def page_settings():
    section_header("Settings", "Customize your experience")

    c1, c2 = st.columns(2)
    with c1:
        theme = st.selectbox("🎨 Theme", ThemeManager().get_theme_list(),
                             index=ThemeManager().get_theme_list().index(st.session_state.theme))
        st.session_state.theme = theme

        font = st.selectbox("🔤 Font", ThemeManager().get_font_list(),
                            index=ThemeManager().get_font_list().index(st.session_state.font))
        st.session_state.font = font

    with c2:
        animations = st.toggle("✨ Animations", value=st.session_state.animations)
        st.session_state.animations = animations

        chat = st.toggle("💬 AI Chat Widget", value=st.session_state.chat_open)
        st.session_state.chat_open = chat

    st.markdown("---")
    st.markdown("#### Theme Preview")
    tm = ThemeManager(st.session_state.theme, st.session_state.font)
    c = tm.colors
    st.markdown(f"""
    <div class="glass-card">
        <div style="display:flex;gap:1rem;flex-wrap:wrap;">
            <div style="width:60px;height:60px;border-radius:12px;background:{c['bg']};border:1px solid {c['border']};" title="Background"></div>
            <div style="width:60px;height:60px;border-radius:12px;background:{c['primary']};" title="Primary"></div>
            <div style="width:60px;height:60px;border-radius:12px;background:{c['secondary']};" title="Secondary"></div>
            <div style="width:60px;height:60px;border-radius:12px;background:{c['accent']};" title="Accent"></div>
        </div>
        <p style="margin-top:1rem;color:rgba(255,255,255,0.5);">Current theme: <b>{theme}</b> · Font: <b>{font}</b></p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Apply Settings", type="primary"):
        st.success("Settings applied!")
        st.rerun()


# ── Page: About Developer ──────────────────────────────────────────────────────
def page_about():
    section_header("About Developer", "Project architecture and future scope")
    dev = DEVELOPER

    st.markdown(f"""
    <div class="dev-card animate-scale-in">
        <div class="dev-avatar">👨‍💻</div>
        <h3>{dev['name']}</h3>
        <p style="color:rgba(255,255,255,0.5);margin:0.5rem 0;">{dev['role']}</p>
        <div style="margin:1rem 0;">
            {"".join(f'<span class="skill-tag">{s}</span>' for s in dev['skills'])}
        </div>
        <a href="{dev['github']}" class="social-btn" target="_blank">🔗 GitHub</a>
        <a href="{dev['linkedin']}" class="social-btn" target="_blank">🔗 LinkedIn</a>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="glass-card">
            <h4>🏗️ Project Architecture</h4>
            <p>Modular OOP design with separated concerns:</p>
            <ul>
                <li><b>preprocessing.py</b> — NLP text cleaning pipeline</li>
                <li><b>train_model.py</b> — Linear Regression training</li>
                <li><b>prediction.py</b> — Inference & analytics engine</li>
                <li><b>utils/</b> — Charts, reports, themes, helpers</li>
                <li><b>app.py</b> — Premium Streamlit interface</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="glass-card">
            <h4>🔧 Technologies</h4>
            <p>Python · Streamlit · Scikit-learn · NLTK · Pandas · NumPy ·
            Plotly · Seaborn · Matplotlib · Joblib · TF-IDF · Linear Regression</p>
            <h4 style="margin-top:1rem;">🚀 Future Scope</h4>
            <ul>
                <li>BERT / Transformer-based models</li>
                <li>Real-time news API integration</li>
                <li>Multi-language support</li>
                <li>Browser extension</li>
                <li>REST API deployment with FastAPI</li>
                <li>Explainable AI with SHAP/LIME</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)


# ── Main Router ───────────────────────────────────────────────────────────────
PAGE_MAP = {
    "Home": page_home,
    "Dataset Explorer": page_dataset,
    "Model Training": page_training,
    "Fake News Detector": page_detector,
    "AI Analytics": page_analytics,
    "Prediction History": page_history,
    "Settings": page_settings,
    "About Developer": page_about,
}


def main():
    inject_css()
    render_sidebar()

    page_fn = PAGE_MAP.get(st.session_state.page, page_home)
    page_fn()

    if st.session_state.chat_open:
        st.markdown(ThemeManager.chat_widget_html(), unsafe_allow_html=True)


if __name__ == "__main__":
    main()
