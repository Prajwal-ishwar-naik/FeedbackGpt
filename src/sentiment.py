import re

import pandas as pd
import streamlit as st
from langdetect import DetectorFactory, LangDetectException, detect
from transformers import pipeline

from src.config import HF_TOKEN


DetectorFactory.seed = 42

MODEL_NAME = "cardiffnlp/twitter-xlm-roberta-base-sentiment"
LABEL_MAP = {
    "LABEL_0": "Negative",
    "LABEL_1": "Neutral",
    "LABEL_2": "Positive",
    "negative": "Negative",
    "neutral": "Neutral",
    "positive": "Positive",
}

ISSUE_KEYWORDS = {
    "Audio": ["audio", "sound", "voice", "mic", "noise", "volume", "clarity"],
    "Pace": ["fast", "slow", "speed", "pace", "jaldi", "tez", "begane"],
    "Explanation": ["explain", "understand", "confusing", "clear", "detail", "example"],
    "Editing": ["editing", "edit", "cut", "thumbnail", "quality"],
    "Language": ["english", "hindi", "kannada", "language", "subtitle", "caption"],
}


def clean_comment(text):
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def detect_language(text):
    try:
        return detect(text)
    except LangDetectException:
        return "unknown"


def detect_issue(text):
    lowered = text.lower()
    for issue, keywords in ISSUE_KEYWORDS.items():
        if any(keyword in lowered for keyword in keywords):
            return issue
    return "General"


@st.cache_resource(show_spinner=False)
def load_sentiment_pipeline():
    kwargs = {"model": MODEL_NAME, "token": HF_TOKEN or None}
    return pipeline("sentiment-analysis", **kwargs)


def analyze_comments(comments):
    rows = []
    model = load_sentiment_pipeline()

    cleaned_comments = []
    for comment in comments:
        text = clean_comment(comment["text"])
        if text:
            cleaned_comments.append({**comment, "text": text})

    predictions = model(
        [comment["text"][:512] for comment in cleaned_comments],
        batch_size=16,
        truncation=True,
    )

    for comment, prediction in zip(cleaned_comments, predictions):
        label = LABEL_MAP.get(prediction["label"], prediction["label"].title())
        rows.append(
            {
                **comment,
                "language": detect_language(comment["text"]),
                "sentiment": label,
                "sentiment_score": round(float(prediction["score"]), 4),
                "issue": detect_issue(comment["text"]),
            }
        )

    return pd.DataFrame(rows)