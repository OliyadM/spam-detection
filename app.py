# app.py
# Streamlit web app for spam detection. Accepts user input, cleans it the same way
# as preprocess.py, runs the trained Naive Bayes model, and displays the result with
# per-word color highlighting based on spam log probabilities.

import streamlit as st
import pickle
import re
import numpy as np
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

nltk.download('stopwords', quiet=True)

# ── helpers ──────────────────────────────────────────────────────────────────

@st.cache_resource
def load_artifacts():
    with open('model.pkl', 'rb') as f:
        model = pickle.load(f)
    with open('tfidf.pkl', 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def clean_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    stemmer = PorterStemmer()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

def word_highlight_html(original_message, model, vectorizer):
    """Return HTML with each word highlighted by its spam association score."""
    feature_names = list(vectorizer.get_feature_names_out())
    spam_idx = list(model.classes_).index('spam')
    ham_idx  = list(model.classes_).index('ham')
    log_probs_spam = model.feature_log_prob_[spam_idx]
    log_probs_ham  = model.feature_log_prob_[ham_idx]

    stemmer   = PorterStemmer()
    stop_words = set(stopwords.words('english'))

    words = original_message.split()
    html_parts = []

    for word in words:
        stemmed = stemmer.stem(re.sub(r'[^a-z]', '', word.lower()))
        if stemmed in feature_names and stemmed not in stop_words:
            idx = feature_names.index(stemmed)
            score = log_probs_spam[idx] - log_probs_ham[idx]
            # Normalize to [0,1] range for colour intensity
            intensity = min(1.0, max(0.0, (score + 10) / 20))
            if intensity > 0.55:
                r, g, b = 255, int(220 * (1 - intensity)), int(220 * (1 - intensity))
            else:
                r, g, b = int(220 * intensity), 200, int(220 * intensity)
            bg = f"rgb({r},{g},{b})"
            html_parts.append(
                f'<span style="background-color:{bg};padding:2px 4px;'
                f'border-radius:3px;margin:1px;display:inline-block;">{word}</span>'
            )
        else:
            html_parts.append(
                f'<span style="padding:2px 4px;margin:1px;display:inline-block;">{word}</span>'
            )

    return ' '.join(html_parts)

# ── UI ───────────────────────────────────────────────────────────────────────

st.set_page_config(page_title="Spam Detector", page_icon="📩", layout="centered")
st.title("📩 SMS Spam Detector")
st.write("Type or paste a message below and click **Analyze** to check if it's spam.")

message = st.text_area("Message", height=150, placeholder="Enter your message here...")

if st.button("Analyze", type="primary"):
    if not message.strip():
        st.warning("Please enter a message first.")
    else:
        model, vectorizer = load_artifacts()
        cleaned = clean_text(message)
        vec     = vectorizer.transform([cleaned])
        pred    = model.predict(vec)[0]
        proba   = model.predict_proba(vec)[0]
        spam_idx = list(model.classes_).index('spam')
        confidence = proba[spam_idx] if pred == 'spam' else 1 - proba[spam_idx]

        # Result banner
        if pred == 'spam':
            st.markdown(
                f"<div style='background:#ff4b4b;color:white;padding:16px;border-radius:8px;"
                f"font-size:1.4rem;font-weight:bold;text-align:center;'>"
                f"🚨 SPAM &nbsp;|&nbsp; Confidence: {confidence*100:.1f}%</div>",
                unsafe_allow_html=True
            )
        else:
            st.markdown(
                f"<div style='background:#21c354;color:white;padding:16px;border-radius:8px;"
                f"font-size:1.4rem;font-weight:bold;text-align:center;'>"
                f"✅ HAM &nbsp;|&nbsp; Confidence: {confidence*100:.1f}%</div>",
                unsafe_allow_html=True
            )

        # Word highlighting
        st.markdown("#### Word Analysis")
        st.markdown(
            "<small>🔴 Red = high spam association &nbsp;&nbsp; 🟢 Green = low spam association</small>",
            unsafe_allow_html=True
        )
        html = word_highlight_html(message, model, vectorizer)
        st.markdown(
            f"<div style='line-height:2.2;font-size:1.05rem;padding:10px;"
            f"border:1px solid #ddd;border-radius:6px;'>{html}</div>",
            unsafe_allow_html=True
        )

        # Visualizations
        st.markdown("---")
        st.subheader("Model Visualizations")

        col1, col2 = st.columns(2)
        with col1:
            st.image('wordcloud.png', caption='Spam Word Cloud', use_container_width=True)
        with col2:
            st.image('top_words.png', caption='Top 20 Spam Words', use_container_width=True)

        st.image('confusion_matrix.png', caption='Confusion Matrix', use_container_width=True)
