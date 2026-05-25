POSITIVE_HINTS = {
    "Explanation": "The audience is responding well to the explanation style.",
    "Editing": "Viewers are noticing the editing and presentation quality.",
    "Language": "People appreciate language accessibility when it is clear.",
    "General": "The overall audience response has positive signals.",
}

IMPROVEMENT_SUGGESTIONS = {
    "Audio": "Improve microphone quality, reduce background noise, and balance volume levels.",
    "Pace": "Slow down important sections and add short pauses after key points.",
    "Explanation": "Add more examples, step-by-step breakdowns, and quick recaps.",
    "Editing": "Tighten editing, improve visual clarity, and make the thumbnail/title more focused.",
    "Language": "Add English subtitles or bilingual captions for mixed-language audiences.",
    "General": "Review repeated negative comments and address the most common viewer confusion.",
}


def _top_values(series, limit=3):
    return [value for value in series.value_counts().head(limit).index.tolist() if value]


def build_creator_insights(video, analyzed_df, transcript=None, topics=None):
    sentiment_counts = analyzed_df["sentiment"].value_counts()
    positive_count = int(sentiment_counts.get("Positive", 0))
    negative_count = int(sentiment_counts.get("Negative", 0))
    neutral_count = int(sentiment_counts.get("Neutral", 0))

    positive_issues = _top_values(
        analyzed_df[analyzed_df["sentiment"] == "Positive"]["issue"]
    )
    negative_issues = _top_values(
        analyzed_df[analyzed_df["sentiment"] == "Negative"]["issue"]
    )

    liked = [POSITIVE_HINTS.get(issue, POSITIVE_HINTS["General"]) for issue in positive_issues]
    if not liked:
        liked = ["There are not enough clearly positive comments yet to identify strong likes."]

    improvements = [
        IMPROVEMENT_SUGGESTIONS.get(issue, IMPROVEMENT_SUGGESTIONS["General"])
        for issue in negative_issues
    ]
    if not improvements:
        improvements = ["Keep the current direction, but monitor new comments for repeated issues."]

    suggestions = [
        f'The video "{video["title"]}" has {positive_count} positive, {negative_count} negative, and {neutral_count} neutral comments in the analyzed sample.',
        "Use the negative and mixed feedback as your next-video improvement checklist.",
        "Keep repeating the strongest appreciated parts so the audience recognizes your style.",
    ]
    suggestions.extend(improvements[:3])

    if transcript and transcript.get("available"):
        suggestions.append(
            f'Transcript detected in "{transcript["language"]}" from {transcript["source"]} captions. Use it to compare what you explained with what viewers complained about.'
        )
    else:
        suggestions.append(
            "Add captions or subtitles so FeedbackGPT can connect audience reactions to the actual video content more accurately."
        )

    if topics is not None and not topics.empty:
        top_topic = topics.iloc[0]
        suggestions.append(
            f'The largest audience theme is "{top_topic["keywords"]}". Treat this as the main public feedback signal.'
        )

    return {
        "liked": list(dict.fromkeys(liked)),
        "improvements": list(dict.fromkeys(improvements)),
        "suggestions": list(dict.fromkeys(suggestions)),
    }


def build_content_alignment_notes(transcript, topics):
    notes = []

    if not transcript or not transcript.get("available"):
        return [
            "Transcript was not available, so content-to-feedback alignment is limited to comments only."
        ]

    notes.append(
        f'The app extracted a {transcript["source"]} transcript in language code "{transcript["language"]}".'
    )

    if topics is not None and not topics.empty:
        for _, topic in topics.head(3).iterrows():
            notes.append(
                f'Check whether the video clearly addresses "{topic["keywords"]}", because this theme appears in {topic["comment_count"]} comments.'
            )

    notes.append(
        "For the next version, use these themes as timestamps: find where the topic appears in the transcript and improve that section."
    )
    return notes
