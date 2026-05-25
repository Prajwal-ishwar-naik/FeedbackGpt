import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "8")

import pandas as pd
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer


STOP_WORDS = {
    "video",
    "bro",
    "sir",
    "please",
    "thanks",
    "thank",
    "good",
    "nice",
    "very",
    "really",
    "like",
    "make",
    "this",
    "that",
    "with",
    "from",
    "your",
    "you",
}


def build_comment_topics(df, max_topics=5):
    if df.empty or "text" not in df:
        return pd.DataFrame(columns=["topic", "keywords", "comment_count", "sentiment_mix"])

    comments = df["text"].dropna().astype(str).tolist()
    if len(comments) < 4:
        return _fallback_topics(df)

    topic_count = min(max_topics, max(2, len(comments) // 8))
    vectorizer = TfidfVectorizer(
        stop_words=list(STOP_WORDS),
        max_features=300,
        ngram_range=(1, 2),
        min_df=1,
    )
    matrix = vectorizer.fit_transform(comments)

    if matrix.shape[1] < 2:
        return _fallback_topics(df)

    model = KMeans(n_clusters=topic_count, random_state=42, n_init="auto")
    labels = model.fit_predict(matrix)
    terms = vectorizer.get_feature_names_out()

    rows = []
    topic_df = df.copy()
    topic_df["topic_id"] = labels

    for topic_id in sorted(topic_df["topic_id"].unique()):
        center = model.cluster_centers_[topic_id]
        top_indices = center.argsort()[-5:][::-1]
        keywords = [terms[index] for index in top_indices if terms[index]]
        cluster = topic_df[topic_df["topic_id"] == topic_id]
        sentiment_mix = cluster["sentiment"].value_counts().to_dict()

        rows.append(
            {
                "topic": f"Theme {topic_id + 1}",
                "keywords": ", ".join(keywords),
                "comment_count": int(len(cluster)),
                "sentiment_mix": sentiment_mix,
            }
        )

    return pd.DataFrame(rows).sort_values("comment_count", ascending=False)


def _fallback_topics(df):
    if "issue" not in df:
        return pd.DataFrame(columns=["topic", "keywords", "comment_count", "sentiment_mix"])

    rows = []
    for issue, group in df.groupby("issue"):
        rows.append(
            {
                "topic": issue,
                "keywords": issue.lower(),
                "comment_count": int(len(group)),
                "sentiment_mix": group["sentiment"].value_counts().to_dict(),
            }
        )
    return pd.DataFrame(rows).sort_values("comment_count", ascending=False)
