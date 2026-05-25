import plotly.express as px


def build_sentiment_chart(df):
    counts = df["sentiment"].value_counts().reset_index()
    counts.columns = ["Sentiment", "Count"]
    return px.pie(
        counts,
        values="Count",
        names="Sentiment",
        title="Sentiment Breakdown",
        color="Sentiment",
        color_discrete_map={
            "Positive": "#16a34a",
            "Neutral": "#64748b",
            "Negative": "#dc2626",
        },
    )


def build_language_chart(df):
    counts = df["language"].value_counts().reset_index()
    counts.columns = ["Language", "Count"]
    return px.bar(
        counts,
        x="Language",
        y="Count",
        title="Language Distribution",
        color="Language",
    )


def build_top_issue_chart(df):
    issue_df = df[df["issue"] != "General"]
    if issue_df.empty:
        return None

    counts = issue_df["issue"].value_counts().reset_index()
    counts.columns = ["Issue", "Count"]
    return px.bar(
        counts,
        x="Issue",
        y="Count",
        title="Common Feedback Themes",
        color="Issue",
    )


def build_topic_chart(topics_df):
    if topics_df is None or topics_df.empty:
        return None

    return px.bar(
        topics_df,
        x="keywords",
        y="comment_count",
        title="AI-Grouped Comment Topics",
        color="topic",
        labels={"keywords": "Topic keywords", "comment_count": "Comments"},
    )


def build_expectation_radar(expectations_df):
    if expectations_df is None or expectations_df.empty:
        return None

    return px.bar(
        expectations_df.sort_values("count", ascending=True),
        x="count",
        y="expectation",
        orientation="h",
        title="Audience Demand Radar",
        color="expectation",
        labels={"count": "Comment signals", "expectation": "Audience expectation"},
    )


def build_category_score_chart(category_info):
    scores = category_info.get("scores", {})
    if not scores:
        return None

    rows = [
        {"Category": category, "Score": score}
        for category, score in scores.items()
        if score > 0
    ]
    if not rows:
        rows = [{"Category": category_info["category"], "Score": 1}]

    return px.bar(
        rows,
        x="Category",
        y="Score",
        title="Content Category Signals",
        color="Category",
    )
