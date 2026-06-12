"""
app.py

Premium Streamlit dashboard for QueryTwin AI.

Tabs
----
1. 🔍 Predict       — Single-pair duplicate detection
2. 📦 Batch         — CSV upload → bulk predictions
3. 📊 Performance   — Model metrics & evaluation charts
4. 🏗️ Architecture  — How the system works
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    APP_ICON,
    APP_SUBTITLE,
    APP_TITLE,
    CALIBRATION_CURVE_PATH,
    CLASSIFICATION_REPORT_PATH,
    CONFUSION_MATRIX_PATH,
    FEATURE_IMPORTANCE_PATH,
    METRICS_PATH,
    METRICS_PLOT_PATH,
    PR_CURVE_PATH,
    ROC_CURVE_PATH,
    THRESHOLD_ANALYSIS_PATH,
    VERSION,
)

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title=APP_TITLE,
    page_icon=APP_ICON,
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

    /* ---- Global ---- */
    .stApp {
        background: linear-gradient(170deg, #0a0a1a 0%, #111827 40%, #0f172a 100%);
        font-family: 'Inter', sans-serif;
    }

    /* ---- Sidebar ---- */
    section[data-testid="stSidebar"] {
        background: rgba(10, 10, 26, 0.97) !important;
        border-right: 1px solid rgba(0, 210, 255, 0.08);
    }

    /* ---- Headings ---- */
    h1, h2, h3 {
        font-family: 'Inter', sans-serif !important;
        font-weight: 700 !important;
    }

    /* ---- Primary button ---- */
    .stButton > button {
        background: linear-gradient(135deg, #00d2ff 0%, #3a7bd5 100%) !important;
        color: white !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 0.6rem 2.5rem !important;
        font-weight: 600 !important;
        font-size: 1rem !important;
        transition: all 0.3s ease !important;
        box-shadow: 0 4px 15px rgba(0, 210, 255, 0.2) !important;
    }
    .stButton > button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 25px rgba(0, 210, 255, 0.35) !important;
    }

    /* ---- Text inputs ---- */
    .stTextArea textarea, .stTextInput input {
        background: rgba(255,255,255,0.04) !important;
        border: 1px solid rgba(255,255,255,0.1) !important;
        border-radius: 10px !important;
        color: #e2e8f0 !important;
        font-size: 0.95rem !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: #00d2ff !important;
        box-shadow: 0 0 0 2px rgba(0,210,255,0.15) !important;
    }

    /* ---- Tabs ---- */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background: rgba(255,255,255,0.02);
        border-radius: 12px;
        padding: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px;
        font-weight: 500;
        padding: 10px 20px;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(0,210,255,0.15), rgba(58,123,213,0.15)) !important;
    }

    /* ---- Metric cards ---- */
    div[data-testid="stMetric"] {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 12px;
        padding: 16px 20px;
    }

    /* ---- File uploader ---- */
    section[data-testid="stFileUploader"] {
        background: rgba(255,255,255,0.02);
        border: 1px dashed rgba(0,210,255,0.25);
        border-radius: 12px;
        padding: 20px;
    }

    /* ---- Custom classes ---- */
    .hero-title {
        font-size: 2.6rem;
        font-weight: 800;
        background: linear-gradient(135deg, #00d2ff, #7b2ff7);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .hero-sub {
        color: #94a3b8;
        font-size: 1.15rem;
        margin-top: 4px;
    }
    .badge-dup {
        display: inline-block;
        background: linear-gradient(135deg, #e94560, #c23616);
        color: white;
        padding: 6px 22px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
    }
    .badge-not {
        display: inline-block;
        background: linear-gradient(135deg, #00d2ff, #3a7bd5);
        color: white;
        padding: 6px 22px;
        border-radius: 20px;
        font-weight: 700;
        font-size: 1.1rem;
    }
    .glass-card {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.06);
        border-radius: 16px;
        padding: 24px;
        margin: 12px 0;
    }
    .section-header {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        color: #64748b;
        font-weight: 600;
        margin-bottom: 12px;
    }
    .stat-value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #00d2ff;
    }
    .divider {
        height: 1px;
        background: linear-gradient(90deg, transparent, rgba(0,210,255,0.2), transparent);
        margin: 20px 0;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# CACHED LOADERS
# ============================================================

@st.cache_resource(show_spinner="Loading model …")
def load_predictor():
    from src.inference import DuplicateQuestionPredictor
    return DuplicateQuestionPredictor()


@st.cache_data
def load_metrics() -> dict:
    if METRICS_PATH.exists():
        with open(METRICS_PATH) as f:
            return json.load(f)
    return {}


# ============================================================
# PLOTLY HELPERS
# ============================================================

def confidence_gauge(value: float, label: str) -> go.Figure:
    """Radial gauge showing duplicate probability."""
    is_dup = label == "Duplicate"
    bar_color = "#e94560" if is_dup else "#00d2ff"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value,
        number={"suffix": "%", "font": {"size": 42, "color": "#e2e8f0"}},
        title={"text": "Duplicate Probability", "font": {"size": 16, "color": "#94a3b8"}},
        gauge={
            "axis": {"range": [0, 100], "tickcolor": "#555"},
            "bar": {"color": bar_color, "thickness": 0.3},
            "bgcolor": "rgba(255,255,255,0.03)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, 30], "color": "rgba(0,210,255,0.05)"},
                {"range": [30, 70], "color": "rgba(123,47,247,0.07)"},
                {"range": [70, 100], "color": "rgba(233,69,96,0.08)"},
            ],
            "threshold": {
                "line": {"color": "#f9c74f", "width": 3},
                "thickness": 0.8,
                "value": 50,
            },
        },
    ))
    fig.update_layout(
        height=280,
        margin=dict(l=30, r=30, t=60, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": "#e2e8f0"},
    )
    return fig


def feature_bar_chart(
    feature_vals: dict, title: str = "Feature Values"
) -> go.Figure:
    """Horizontal bar chart of handcrafted feature values."""
    names = list(feature_vals.keys())
    vals = list(feature_vals.values())

    colors = [
        "#00d2ff" if v > 0 else "#e94560"
        for v in vals
    ]

    fig = go.Figure(go.Bar(
        y=names,
        x=vals,
        orientation="h",
        marker_color=colors,
        text=[f"{v:.3f}" for v in vals],
        textposition="outside",
        textfont={"size": 10},
    ))
    fig.update_layout(
        title={"text": title, "font": {"size": 14, "color": "#e2e8f0"}},
        height=max(350, len(names) * 26),
        margin=dict(l=10, r=20, t=40, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"gridcolor": "rgba(255,255,255,0.05)", "color": "#888"},
        yaxis={"color": "#ccc", "autorange": "reversed"},
        font={"color": "#e2e8f0"},
    )
    return fig


def shap_waterfall(shap_dict: dict) -> go.Figure:
    """Waterfall-style chart for SHAP contributions."""
    # sort by absolute value
    sorted_items = sorted(
        shap_dict.items(), key=lambda x: abs(x[1]), reverse=True
    )[:15]
    names = [x[0] for x in sorted_items][::-1]
    vals = [x[1] for x in sorted_items][::-1]
    colors = ["#e94560" if v > 0 else "#00d2ff" for v in vals]

    fig = go.Figure(go.Bar(
        y=names, x=vals, orientation="h",
        marker_color=colors,
        text=[f"{v:+.4f}" for v in vals],
        textposition="outside",
        textfont={"size": 10},
    ))
    fig.update_layout(
        title={"text": "SHAP Feature Contributions (Top 15)", "font": {"size": 14, "color": "#e2e8f0"}},
        height=max(380, len(names) * 28),
        margin=dict(l=10, r=30, t=45, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"gridcolor": "rgba(255,255,255,0.05)", "title": "SHAP value (impact on prediction)", "color": "#888"},
        yaxis={"color": "#ccc"},
        font={"color": "#e2e8f0"},
    )
    return fig


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown('<p class="hero-title" style="font-size:1.8rem">🧬 QueryTwin AI</p>', unsafe_allow_html=True)
    st.markdown(f'<p style="color:#64748b;font-size:0.8rem">v{VERSION}</p>', unsafe_allow_html=True)
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    metrics = load_metrics()
    if metrics:
        st.markdown('<p class="section-header">Model Metrics</p>', unsafe_allow_html=True)
        for name, val in metrics.items():
            display_name = name.replace("_", " ").title()
            st.metric(display_name, f"{val:.4f}")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown('<p class="section-header">Tech Stack</p>', unsafe_allow_html=True)
    st.markdown("""
    - 🚀 XGBoost Classifier
    - 📝 TF-IDF (1,2)-grams
    - 🔢 22 NLP Features
    - 🧠 Optuna HPO
    - 🔍 SHAP Explainability
    - 🎨 Streamlit + Plotly
    """)


# ============================================================
# HERO HEADER
# ============================================================

st.markdown(
    f'<h1 class="hero-title">{APP_ICON} {APP_TITLE}</h1>'
    f'<p class="hero-sub">{APP_SUBTITLE}</p>',
    unsafe_allow_html=True,
)
st.markdown('<div class="divider"></div>', unsafe_allow_html=True)


# ============================================================
# TABS
# ============================================================

tab_predict, tab_batch, tab_perf, tab_arch = st.tabs([
    "🔍 Predict",
    "📦 Batch Analysis",
    "📊 Model Performance",
    "🏗️ Architecture",
])


# ============================================================
# TAB 1 — PREDICT
# ============================================================

with tab_predict:
    st.markdown("### Compare Two Questions")
    st.markdown("Enter any two questions to determine whether they are semantically duplicate.")

    col_q1, col_q2 = st.columns(2, gap="large")

    with col_q1:
        q1 = st.text_area(
            "Question 1",
            placeholder="e.g. How can I learn machine learning?",
            height=120,
            key="q1_input",
        )
    with col_q2:
        q2 = st.text_area(
            "Question 2",
            placeholder="e.g. What is the best way to learn ML?",
            height=120,
            key="q2_input",
        )

    _, btn_col, _ = st.columns([1, 1, 1])
    with btn_col:
        analyse = st.button("⚡ Analyse Similarity", use_container_width=True, type="primary")

    if analyse:
        if not q1.strip() or not q2.strip():
            st.warning("Please enter both questions.")
        else:
            predictor = load_predictor()

            with st.spinner("Analysing …"):
                result = predictor.predict(q1, q2)
                feat_vals = predictor.get_feature_values(q1, q2)

            # ---- Result banner ----
            badge_class = "badge-dup" if result["prediction"] == 1 else "badge-not"
            st.markdown(f"""
            <div class="glass-card" style="text-align:center">
                <span class="{badge_class}">{result["label"]}</span>
                <p style="margin-top:10px;color:#94a3b8;font-size:0.9rem">
                    Confidence: <strong style="color:#e2e8f0">{result["confidence"]}%</strong>
                </p>
            </div>
            """, unsafe_allow_html=True)

            # ---- Gauge + Features ----
            col_gauge, col_feat = st.columns([1, 1], gap="large")

            with col_gauge:
                fig_gauge = confidence_gauge(result["confidence"], result["label"])
                st.plotly_chart(fig_gauge, use_container_width=True)

            with col_feat:
                st.plotly_chart(
                    feature_bar_chart(feat_vals, "Handcrafted Feature Values"),
                    use_container_width=True,
                )

            # ---- SHAP Explanation ----
            with st.expander("🔬 SHAP Explanation — What drove this prediction?"):
                with st.spinner("Computing SHAP values …"):
                    shap_vals = predictor.explain(q1, q2)
                if shap_vals:
                    st.plotly_chart(
                        shap_waterfall(shap_vals),
                        use_container_width=True,
                    )
                    st.caption(
                        "**Red** bars push toward Duplicate · "
                        "**Blue** bars push toward Not Duplicate"
                    )
                else:
                    st.info("Install `shap` to enable SHAP explanations.")

            # ---- SBERT (optional) ----
            try:
                from src.feature_engineering import SBERTFeatureExtractor
                sbert = SBERTFeatureExtractor()
                if sbert.is_available:
                    with st.expander("🧠 Transformer Semantic Similarity (Sentence-BERT)"):
                        sim = sbert.compute_similarity(q1, q2)
                        if sim:
                            c1, c2, c3 = st.columns(3)
                            c1.metric("Cosine Similarity", f"{sim['cosine_similarity']:.4f}")
                            c2.metric("Euclidean Distance", f"{sim['euclidean_distance']:.4f}")
                            c3.metric("Manhattan Distance", f"{sim['manhattan_distance']:.4f}")
            except Exception:
                pass


# ============================================================
# TAB 2 — BATCH ANALYSIS
# ============================================================

with tab_batch:
    st.markdown("### Batch Duplicate Detection")
    st.markdown("Upload a CSV with `question1` and `question2` columns to run bulk predictions.")

    uploaded = st.file_uploader(
        "Upload CSV",
        type=["csv"],
        help="Must contain 'question1' and 'question2' columns",
    )

    if uploaded is not None:
        df_in = pd.read_csv(uploaded)

        if "question1" not in df_in.columns or "question2" not in df_in.columns:
            st.error("CSV must contain `question1` and `question2` columns.")
        else:
            st.info(f"Loaded **{len(df_in):,}** question pairs")

            if st.button("🚀 Run Batch Predictions", type="primary"):
                predictor = load_predictor()

                with st.spinner(f"Processing {len(df_in):,} pairs …"):
                    pairs = list(zip(
                        df_in["question1"].astype(str),
                        df_in["question2"].astype(str),
                    ))
                    results = predictor.predict_batch(pairs)

                df_out = df_in.copy()
                df_out["prediction"] = [r["prediction"] for r in results]
                df_out["label"] = [r["label"] for r in results]
                df_out["confidence"] = [r["confidence"] for r in results]

                # Stats
                n_dup = (df_out["prediction"] == 1).sum()
                n_not = (df_out["prediction"] == 0).sum()
                c1, c2, c3 = st.columns(3)
                c1.metric("Total Pairs", f"{len(df_out):,}")
                c2.metric("Duplicates", f"{n_dup:,}")
                c3.metric("Not Duplicates", f"{n_not:,}")

                st.dataframe(df_out, use_container_width=True, height=400)

                csv_data = df_out.to_csv(index=False).encode("utf-8")
                st.download_button(
                    "📥 Download Results CSV",
                    data=csv_data,
                    file_name="querytwin_results.csv",
                    mime="text/csv",
                )


# ============================================================
# TAB 3 — MODEL PERFORMANCE
# ============================================================

with tab_perf:
    st.markdown("### Model Performance Dashboard")

    metrics = load_metrics()
    if metrics:
        cols = st.columns(5)
        colors = ["#00d2ff", "#3a7bd5", "#7b2ff7", "#e94560", "#f9c74f"]
        for col, (name, val), clr in zip(cols, metrics.items(), colors):
            display = name.replace("_", " ").title()
            col.markdown(f"""
            <div class="glass-card" style="text-align:center">
                <p class="section-header" style="margin:0">{display}</p>
                <p class="stat-value" style="color:{clr}">{val:.4f}</p>
            </div>
            """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # ---- Charts grid ----
    chart_pairs = [
        ("Confusion Matrix", CONFUSION_MATRIX_PATH),
        ("ROC Curve", ROC_CURVE_PATH),
        ("Precision-Recall Curve", PR_CURVE_PATH),
        ("Calibration Curve", CALIBRATION_CURVE_PATH),
        ("Threshold Analysis", THRESHOLD_ANALYSIS_PATH),
        ("Feature Importance", FEATURE_IMPORTANCE_PATH),
        ("Metrics Overview", METRICS_PLOT_PATH),
    ]

    for i in range(0, len(chart_pairs), 2):
        cols = st.columns(2, gap="large")
        for j, col in enumerate(cols):
            idx = i + j
            if idx < len(chart_pairs):
                title, path = chart_pairs[idx]
                with col:
                    if Path(path).exists():
                        st.markdown(f"#### {title}")
                        st.image(str(path), use_container_width=True)
                    else:
                        st.markdown(f"#### {title}")
                        st.caption("Run training to generate this chart.")

    # ---- Classification Report ----
    if CLASSIFICATION_REPORT_PATH.exists():
        st.markdown("#### Classification Report")
        st.code(CLASSIFICATION_REPORT_PATH.read_text(), language="text")


# ============================================================
# TAB 4 — ARCHITECTURE
# ============================================================

with tab_arch:
    st.markdown("### System Architecture")

    st.markdown("""
    <div class="glass-card">
    <p style="color:#94a3b8;line-height:1.8">
    QueryTwin AI is an end-to-end NLP system for detecting duplicate questions.
    It combines <strong style="color:#00d2ff">traditional NLP feature engineering</strong>
    with <strong style="color:#7b2ff7">gradient-boosted trees (XGBoost)</strong> and
    <strong style="color:#e94560">SHAP explainability</strong> to produce interpretable,
    high-accuracy predictions.
    </p>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("#### Pipeline Overview")
    st.markdown("""
    ```
    Raw Questions ─────────────────────────────────────────────────────┐
        │                                                              │
        ▼                                                              │
    ┌──────────────────┐                                               │
    │  Preprocessing    │  lowercase · HTML strip · contraction expand  │
    │  (preprocessing)  │  symbol replace · number normalise            │
    └────────┬─────────┘                                               │
             │                                                         │
             ├──────────────────────┬───────────────────────┐          │
             ▼                      ▼                       ▼          │
    ┌────────────────┐  ┌──────────────────┐  ┌──────────────────┐     │
    │ 22 Handcrafted │  │  3 Frequency     │  │ TF-IDF (1,2)gram │     │
    │ NLP Features   │  │  Features        │  │ 2 × 5000 dims    │     │
    └────────┬───────┘  └────────┬─────────┘  └────────┬─────────┘     │
             │                   │                      │              │
             └───────────────────┴──────────────────────┘              │
                                 │                                     │
                                 ▼                                     │
                     ┌───────────────────────┐                         │
                     │   XGBoost Classifier   │                        │
                     │   (Optuna-tuned HPO)   │                        │
                     └───────────┬───────────┘                         │
                                 │                                     │
                    ┌────────────┼──────────────┐                      │
                    ▼            ▼              ▼                      │
              Prediction    Confidence    SHAP Explanation             │
              (0/1)         (0–100%)      (per-feature)               │
    ```
    """)

    st.markdown("#### Feature Categories")

    fc1, fc2 = st.columns(2, gap="large")
    with fc1:
        st.markdown("""
        **Basic Features (7)**
        - Character lengths (Q1, Q2)
        - Word counts (Q1, Q2)
        - Common word count
        - Total unique words
        - Common word ratio

        **Token Features (8)**
        - Non-stopword overlap (min/max)
        - Stopword overlap (min/max)
        - Token overlap (min/max)
        - First/last word equality
        """)
    with fc2:
        st.markdown("""
        **Length Features (3)**
        - Absolute token difference
        - Average token count
        - Longest common substring ratio

        **Fuzzy Features (4)**
        - QRatio
        - Partial ratio
        - Token sort ratio
        - Token set ratio
        """)

    st.markdown("#### Technology Stack")
    tech_cols = st.columns(4)
    tech_items = [
        ("🤖 ML", "XGBoost\nOptuna\nSHAP"),
        ("📝 NLP", "TF-IDF\nNLTK\nFuzzyWuzzy"),
        ("📊 Viz", "Plotly\nMatplotlib\nSeaborn"),
        ("🚀 App", "Streamlit\nPandas\nNumPy"),
    ]
    for col, (header, body) in zip(tech_cols, tech_items):
        col.markdown(f"""
        <div class="glass-card" style="text-align:center">
            <p style="font-size:1.3rem;margin-bottom:6px">{header}</p>
            <p style="color:#94a3b8;font-size:0.85rem;white-space:pre-line">{body}</p>
        </div>
        """, unsafe_allow_html=True)
