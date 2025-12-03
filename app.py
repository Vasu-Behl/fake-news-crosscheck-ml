import streamlit as st
from src.predict_single import predict_fake_or_real           # cross-checking model
from src.predict_baseline import predict_kaggle_baseline      # 99% Kaggle baseline
from src.realtime_news import search_realtime_news

# ----------------- Page Config -----------------
st.set_page_config(
    page_title="Fake News Intelligence",
    page_icon="🛰️",
    layout="wide",
)

# ----------------- Custom CSS (Futuristic + Animated) -----------------
st.markdown(
    """
    <style>
    /* Global background + scroll */
    .stApp {
        background: radial-gradient(circle at top, #1d2538 0, #020617 45%, #020617 100%);
        color: #e5e7eb;
        font-family: "Segoe UI", system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
    }

    html, body {
        scroll-behavior: smooth;
    }

    /* Animated gradient bar at the very top */
    .top-gradient-bar {
        height: 4px;
        width: 100%;
        background: linear-gradient(90deg, #0ea5e9, #a855f7, #f97316, #22c55e, #0ea5e9);
        background-size: 400% 100%;
        animation: moveGradient 10s linear infinite;
        border-radius: 999px;
        opacity: 0.8;
        margin-bottom: 0.8rem;
    }

    @keyframes moveGradient {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }

    .app-title {
        font-size: 3.1rem;
        font-weight: 900;
        text-align: center;
        background: linear-gradient(120deg, #38bdf8, #a855f7, #f97316);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.2rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }

    .app-subtitle {
        text-align: center;
        font-size: 0.98rem;
        color: #9ca3af;
        margin-bottom: 2.0rem;
    }

    .glass-shell {
        background: radial-gradient(circle at top left, rgba(56,189,248,0.08), transparent 55%),
                    radial-gradient(circle at bottom right, rgba(168,85,247,0.12), transparent 55%),
                    rgba(15,23,42,0.96);
        border-radius: 1.75rem;
        padding: 1.8rem 2.0rem 1.5rem 2.0rem;
        border: 1px solid rgba(148,163,184,0.35);
        box-shadow:
            0 0 0 1px rgba(15,23,42,0.9),
            0 22px 45px rgba(15,23,42,0.90);
        backdrop-filter: blur(16px);
    }

    .section-title {
        font-size: 0.95rem;
        letter-spacing: 0.16em;
        text-transform: uppercase;
        color: #9ca3af;
        margin-bottom: 0.35rem;
    }

    .headline-label {
        font-size: 0.92rem;
        font-weight: 500;
        color: #e5e7eb;
        margin-bottom: 0.35rem;
    }

    /* Radio buttons -> pill buttons */
    div[role="radiogroup"] > label {
        border-radius: 999px !important;
        padding: 0.25rem 0.85rem !important;
        margin-right: 0.3rem;
        border: 1px solid rgba(148,163,184,0.5);
        background: radial-gradient(circle at top, rgba(15,23,42,0.95), rgba(15,23,42,0.85));
        transition: transform 120ms ease-out, box-shadow 120ms ease-out, border-color 120ms ease-out, background 120ms ease-out;
    }

    div[role="radiogroup"] > label:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 18px rgba(15,23,42,0.9);
        border-color: rgba(56,189,248,0.7);
    }

    div[role="radiogroup"] > label[data-baseweb="radio"] > div:first-child {
        display: none; /* hide default radio circle */
    }

    /* Highlight selected radio */
    div[role="radiogroup"] > label[aria-checked="true"] {
        border-color: rgba(56,189,248,0.9);
        background: radial-gradient(circle at top, rgba(56,189,248,0.16), rgba(15,23,42,0.92));
        box-shadow: 0 0 0 1px rgba(15,23,42,1), 0 12px 26px rgba(15,23,42,0.95);
    }

    /* Analyze button */
    .stButton>button {
        width: 100%;
        border-radius: 999px;
        border: 1px solid rgba(56,189,248,0.75);
        background: radial-gradient(circle at top left, #0ea5e9, #4338ca);
        color: white;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        font-size: 0.82rem;
        padding: 0.6rem 0;
        box-shadow: 0 16px 35px rgba(15,23,42,0.95);
        transition: transform 120ms ease-out, box-shadow 120ms ease-out, filter 120ms ease-out;
    }

    .stButton>button:hover {
        transform: translateY(-1px);
        box-shadow: 0 20px 45px rgba(15,23,42,1);
        filter: brightness(1.04);
    }

    /* Prediction pill */
    .pill { 
        display: inline-flex; 
        align-items: center; 
        gap: 0.4rem;
        font-size: 0.82rem; 
        text-transform: uppercase; 
        letter-spacing: 0.14em;
        padding: 0.28rem 0.95rem; 
        border-radius: 999px;
        border: 1px solid rgba(148,163,184,0.5);
        background: rgba(15,23,42,0.9); 
    }
    .pill-real {
        border-color: rgba(34,197,94,0.85);
        background: radial-gradient(circle at left, rgba(22,163,74,0.32), rgba(6,95,70,0.92));
        color: #bbf7d0;
    }
    .pill-fake {
        border-color: rgba(248,113,113,0.85);
        background: radial-gradient(circle at left, rgba(239,68,68,0.32), rgba(127,29,29,0.96));
        color: #fecaca;
    }
    .pill-dot {
        width: 11px; height: 11px; border-radius: 999px; background: #22c55e;
        box-shadow: 0 0 8px rgba(34,197,94,0.9);
    }
    .pill-dot-fake {
        background: #ef4444;
        box-shadow: 0 0 11px rgba(239,68,68,0.95);
    }

    .confidence-label {
        display: flex; justify-content: space-between;
        font-size: 0.78rem; color: #9ca3af;
        margin-bottom: 0.25rem; margin-top: 0.5rem;
    }

    /* Progress bar tweaks */
    .stProgress > div > div > div {
        border-radius: 999px;
        background: linear-gradient(90deg, #22c55e, #0ea5e9);
        box-shadow: 0 0 12px rgba(14,165,233,0.7);
    }

    /* Realtime news cards */
    .news-card {
        border-radius: 1rem;
        padding: 0.9rem 1.0rem;
        margin-bottom: 0.65rem;
        border: 1px solid rgba(51,65,85,0.9);
        background: radial-gradient(circle at top left, rgba(30,64,175,0.35), rgba(15,23,42,0.98));
        box-shadow: 0 10px 20px rgba(15,23,42,0.95);
        transition: transform 120ms ease-out, box-shadow 120ms ease-out, border-color 120ms ease-out;
    }

    .news-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 16px 30px rgba(15,23,42,1);
        border-color: rgba(56,189,248,0.8);
    }

    .news-title {
        font-size: 0.95rem;
        font-weight: 600;
        color: #e5e7eb;
        margin-bottom: 0.1rem;
    }

    .news-meta {
        font-size: 0.8rem;
        color: #9ca3af;
        margin-bottom: 0.15rem;
    }

    .news-link {
        font-size: 0.78rem;
    }

    .subtitle-chip {
        display: inline-flex;
        align-items: center;
        gap: 0.25rem;
        font-size: 0.78rem;
        color: #9ca3af;
        padding: 0.2rem 0.6rem;
        border-radius: 999px;
        border: 1px solid rgba(148,163,184,0.3);
        background: rgba(15,23,42,0.9);
    }

    .footer {
        text-align: center;
        font-size: 0.76rem;
        color: #6b7280;
        margin-top: 1.8rem;
        padding-bottom: 0.6rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ----------------- Sidebar -----------------
with st.sidebar:
    st.markdown("#### 🧠 What this app does")
    st.markdown(
        """
        **Pipeline**

        - **Model 1 – Baseline 99%**  
          TF-IDF + Logistic Regression  
          • Trained on Kaggle Fake/True + GDELT headlines  
          • Very high accuracy for typical news wording  

        - **Model 2 – Cross-checking model**  
          FastText + Random Forest  
          • Uses entities & clusters  
          • Designed for semantic cross-checking  

        **Realtime layer**

        - Uses **NewsAPI** to fetch latest articles  
        - Computes **FastText similarity** between your headline and each article
        """
    )
    st.caption("Use it like a *fake-news radar* for headlines.")

# ----------------- Top Heading -----------------
st.markdown('<div class="top-gradient-bar"></div>', unsafe_allow_html=True)
st.markdown('<div class="app-title">Fake News Intelligence</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="app-subtitle">Enter a headline to detect Fake / Real & compare it with live news streams.</div>',
    unsafe_allow_html=True,
)

# ----------------- Main Glass Shell -----------------
with st.container():
    st.markdown('<div class="glass-shell">', unsafe_allow_html=True)

    # Layout: left = input + prediction, right = maybe future explanation
    col_left, col_right = st.columns([1.3, 1])

    with col_left:
        st.markdown('<div class="section-title">MODEL & INPUT</div>', unsafe_allow_html=True)

        # Model selector
        model_choice = st.radio(
            "Choose Model",
            [
                "Baseline 99% (TF-IDF + Logistic Regression)",
                "Cross-checking Model (FastText + RF)",
            ],
            horizontal=True,
        )

        st.markdown('<div class="headline-label">News Headline</div>', unsafe_allow_html=True)
        headline = st.text_area(
            "",
            height=90,
            placeholder="e.g. NASA confirms discovery of alien life...",
        )

        analyze = st.button("🔍 Analyze Headline")

    prediction_result = None
    similarity_block = None

    # ----------------- Prediction Logic -----------------
    if analyze and not headline.strip():
        st.warning("Please enter a headline.")
    elif analyze and headline.strip():
        text = headline.strip()

        with st.spinner("Analyzing with ML model... 🧠"):
            if model_choice.startswith("Baseline 99%"):
                result = predict_kaggle_baseline(text)
            else:
                result = predict_fake_or_real(text)

        pred = result["prediction"]
        conf = result["confidence"]
        prediction_result = (pred, conf, model_choice)

    with col_right:
        st.markdown('<div class="section-title">PREDICTION</div>', unsafe_allow_html=True)

        if prediction_result is None:
            st.caption("Run an analysis to see the model output here.")
        else:
            pred, conf, model_choice = prediction_result

            # Prediction pill
            if pred == "FAKE":
                pill_html = """
                <div class="pill pill-fake">
                    <div class="pill-dot-fake"></div>
                    <span>Prediction: FAKE</span>
                </div>
                """
            elif pred == "REAL":
                pill_html = """
                <div class="pill pill-real">
                    <div class="pill-dot"></div>
                    <span>Prediction: REAL</span>
                </div>
                """
            else:
                pill_html = """
                <div class="pill">
                    <div class="pill-dot"></div>
                    <span>Prediction: UNCERTAIN</span>
                </div>
                """

            st.markdown(pill_html, unsafe_allow_html=True)
            st.caption(f"Model used: **{model_choice}**")
            st.caption(f"Model confidence: **{conf * 100:.1f}%**")

            st.markdown(
                """
                <div class="confidence-label">
                    <span>Low confidence</span><span>High confidence</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.progress(conf)

    st.markdown("</div>", unsafe_allow_html=True)

# ------------------- REALTIME NEWS CHECK -------------------
st.markdown("## 🌍 Realtime Cross-check (NewsAPI)")
st.markdown(
    '<span class="subtitle-chip">We pull fresh articles and compare them semantically.</span>',
    unsafe_allow_html=True,
)
st.write("")

if not headline.strip():
    st.caption("Enter a headline above to check realtime news.")
else:
    with st.spinner("Fetching and comparing with latest news articles... 📡"):
        try:
            matches, score = search_realtime_news(headline.strip(), page_size=5)
        except Exception as e:
            matches, score = [], None
            st.error(f"Realtime check failed: {e}")

    if matches:
        st.caption(f"Top article similarity: **{score:.2f}**")

        for m in matches:
            title = m.get("title", "No title")
            source = m.get("source", "Unknown source")
            sim = m.get("similarity", 0.0)
            url = m.get("url", None)

            card = f"""
            <div class="news-card">
                <div class="news-title">{title}</div>
                <div class="news-meta">Source: <span style="color:#e5e7eb;">{source}</span></div>
                <div class="news-meta">Semantic similarity: <code>{sim:.2f}</code></div>
            """
            if url:
                card += f'<div class="news-link"><a href="{url}" target="_blank">🔗 Open article</a></div>'
            else:
                card += '<div class="news-link"><em>No URL available for this article.</em></div>'

            card += "</div>"

            st.markdown(card, unsafe_allow_html=True)
    else:
        st.caption("No similar articles found in realtime sources.")

# Footer
st.markdown('<div class="footer">Built with ML models + NewsAPI realtime search • Streamlit UI</div>', unsafe_allow_html=True)
