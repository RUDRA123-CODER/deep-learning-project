import streamlit as st
import pickle
import numpy as np
import os

# TensorFlow / Keras imports
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

MAX_LEN        = 150
MODEL_PATH     = "spam_model.h5"
TOKENIZER_PATH = "tokenizer.pkl"

st.set_page_config(
    page_title  = "Spam Classifier",
    page_icon   = "🛡️",
    layout      = "centered",
    initial_sidebar_state = "collapsed",
)

st.markdown("""
<style>
    /* ── Global ── */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    .stApp { background: #0f1117; }

    /* ── Card containers ── */
    .card {
        background: #1a1d27;
        border-radius: 16px;
        padding: 2rem;
        margin: 1rem 0;
        border: 1px solid #2a2d3a;
    }

    /* ── Result banners ── */
    .spam-banner {
        background: linear-gradient(135deg, #ff4b4b22, #ff4b4b11);
        border: 2px solid #ff4b4b;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        color: #ff4b4b;
        font-size: 1.8rem;
        font-weight: 700;
        text-align: center;
        letter-spacing: 2px;
    }
    .ham-banner {
        background: linear-gradient(135deg, #00c96722, #00c96711);
        border: 2px solid #00c967;
        border-radius: 12px;
        padding: 1.5rem 2rem;
        color: #00c967;
        font-size: 1.8rem;
        font-weight: 700;
        text-align: center;
        letter-spacing: 2px;
    }

    /* ── Confidence bar wrapper ── */
    .conf-label {
        font-size: 0.85rem;
        color: #888;
        margin-bottom: 4px;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
    }

    /* ── Sample buttons ── */
    div[data-testid="stButton"] > button {
        border-radius: 8px;
        border: 1px solid #2a2d3a;
        background: #1a1d27;
        color: #ccc;
        font-size: 0.8rem;
        padding: 0.4rem 0.8rem;
    }
    div[data-testid="stButton"] > button:hover {
        border-color: #5b5fc7;
        color: #fff;
        background: #22253a;
    }

    /* ── Text area ── */
    textarea {
        background: #12151f !important;
        color: #e0e0e0 !important;
        border: 1px solid #2a2d3a !important;
        border-radius: 10px !important;
        font-size: 1rem !important;
    }

    /* ── Header ── */
    .hero-title {
        font-size: 2.4rem;
        font-weight: 700;
        color: #ffffff;
        letter-spacing: -0.5px;
        line-height: 1.2;
    }
    .hero-sub {
        color: #888;
        font-size: 1rem;
        margin-top: 0.5rem;
    }
    .tag {
        display: inline-block;
        background: #5b5fc722;
        color: #9b9ef7;
        border: 1px solid #5b5fc744;
        border-radius: 20px;
        padding: 2px 10px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 6px;
        vertical-align: middle;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_artifacts():
    """
    Loads the Keras model and fitted Tokenizer once and caches them
    so Streamlit does not reload on every rerun.
    """
    if not os.path.exists(MODEL_PATH):
        return None, None
    model     = load_model(MODEL_PATH)
    with open(TOKENIZER_PATH, "rb") as f:
        tokenizer = pickle.load(f)
    return model, tokenizer


def predict(text: str, model, tokenizer) -> tuple[str, float]:
    """
    Preprocesses `text` and returns (label, confidence).

    Parameters
    ----------
    text      : raw input string from the user
    model     : loaded Keras model
    tokenizer : fitted Tokenizer used during training

    Returns
    -------
    label      : "SPAM" or "HAM"
    confidence : float probability in [0, 1] for the predicted class
    """

    cleaned = text.lower().strip()


    sequence = tokenizer.texts_to_sequences([cleaned])


    padded = pad_sequences(sequence, maxlen=MAX_LEN,
                           padding="post", truncating="post")


    prob_spam = float(model.predict(padded, verbose=0)[0][0])

    if prob_spam >= 0.5:
        return "SPAM", prob_spam          # confidence = P(spam)
    else:
        return "HAM", 1.0 - prob_spam     # confidence = P(ham)


SAMPLES = {
    "📧 Spam – Prize scam": (
        "WINNER!! As a valued network customer you have been selected to "
        "receive a £900 prize reward! To claim call 09061701461."
    ),
    "📧 Spam – Urgent fake alert": (
        "URGENT: Your mobile number has won £2000. Validate at www.claim-prize.com"
    ),
    "💬 Ham – Casual chat": (
        "Hey! Are you free this evening? Let's grab dinner."
    ),
    "💬 Ham – Work message": (
        "The quarterly report is ready. Please review it before Thursday's meeting."
    ),
}


st.markdown("""
<div style="padding: 1.5rem 0 1rem 0;">
    <div class="hero-title">
        🛡️ Spam Classifier
    </div>
    <div class="hero-sub">
        <span class="tag">BiLSTM</span>
        <span class="tag">TensorFlow</span>
        Deep Learning model trained on the UCI SMS Spam Collection
    </div>
</div>
""", unsafe_allow_html=True)

st.divider()

model, tokenizer = load_artifacts()

if model is None:
    st.error(
        "⚠️  Model not found.\n\n"
        "Run **`python train.py`** first to train the model, "
        "then reload this page."
    )
    st.stop()

st.markdown("**Try a sample message:**")
cols = st.columns(len(SAMPLES))
selected_sample = ""
for col, (label, text) in zip(cols, SAMPLES.items()):
    if col.button(label, use_container_width=True):
        selected_sample = text


default_text = selected_sample  # auto-fills when sample button clicked
user_input = st.text_area(
    "✉️  Enter your message below:",
    value   = default_text,
    height  = 130,
    placeholder = "Type or paste an email/SMS message here…",
)

predict_btn = st.button("🔍  Classify Message", use_container_width=True,
                        type="primary")


if predict_btn:
    if not user_input.strip():
        st.warning("Please enter a message before classifying.")
    else:
        with st.spinner("Analysing message…"):
            label, confidence = predict(user_input, model, tokenizer)

        st.markdown("---")
        st.markdown("### 📊 Result")

        # ── Verdict banner ───────────────────────
        if label == "SPAM":
            st.markdown(
                f'<div class="spam-banner">🚫 SPAM DETECTED</div>',
                unsafe_allow_html=True,
            )
            bar_color = "#ff4b4b"
        else:
            st.markdown(
                f'<div class="ham-banner">✅ LEGITIMATE (HAM)</div>',
                unsafe_allow_html=True,
            )
            bar_color = "#00c967"

        # ── Confidence score ─────────────────────
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(
            '<div class="conf-label">Confidence Score</div>',
            unsafe_allow_html=True,
        )
        st.progress(confidence)
        st.markdown(
            f"<div style='text-align:right; color:{bar_color}; "
            f"font-weight:700; font-size:1.1rem;'>"
            f"{confidence*100:.1f}%</div>",
            unsafe_allow_html=True,
        )

        # ── Detail card ──────────────────────────
        with st.expander("📋 View prediction details"):
            c1, c2, c3 = st.columns(3)
            c1.metric("Verdict",    label)
            c2.metric("Confidence", f"{confidence*100:.1f}%")
            c3.metric("Model",      "BiLSTM")

            st.caption("**Your message (as processed):**")
            st.code(user_input[:300] + ("…" if len(user_input) > 300 else ""),
                    language=None)

        st.markdown("---")

with st.sidebar:
    st.markdown("## ℹ️ About this App")
    st.markdown("""
    **Model Architecture**
    - Embedding Layer (64-dim)
    - SpatialDropout1D
    - Bidirectional LSTM (64 units)
    - Dense layers + Dropout
    - Sigmoid output

    **Dataset**
    UCI SMS Spam Collection  
    ~5,574 messages (spam + ham)

    **Tech Stack**
    - TensorFlow / Keras
    - Streamlit
    - scikit-learn

    ---
    Built for college project viva.  
    """)

    if st.button("🔄 Reload Model"):
        st.cache_resource.clear()
        st.rerun()
