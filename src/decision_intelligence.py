import pandas as pd


def build_engagement_metrics(video, analyzed_df):
    views = video.get("view_count", 0) or 0
    likes = video.get("like_count", 0) or 0
    comments = video.get("comment_count", 0) or 0
    analyzed_count = len(analyzed_df)
    sentiment_counts = analyzed_df["sentiment"].value_counts()
    positive = int(sentiment_counts.get("Positive", 0))
    negative = int(sentiment_counts.get("Negative", 0))

    return {
        "like_rate": _rate(likes, views),
        "comment_rate": _rate(comments, views),
        "positive_share": _rate(positive, analyzed_count),
        "negative_share": _rate(negative, analyzed_count),
        "analyzed_comments": analyzed_count,
    }


def build_decision_center(video, analyzed_df, expectations, action_board, readiness, transcript):
    metrics = build_engagement_metrics(video, analyzed_df)
    decisions = []

    if readiness["score"] >= 80:
        decisions.append(
            {
                "decision": "Scale this format",
                "confidence": "High",
                "reason": "Audience response is healthy and the readiness score is strong.",
                "next_step": "Create a follow-up using the same format, but visibly improve the top audience request.",
            }
        )
    elif readiness["score"] >= 60:
        decisions.append(
            {
                "decision": "Post a follow-up after fixes",
                "confidence": "Medium",
                "reason": "The format has traction, but repeated viewer requests should be addressed first.",
                "next_step": "Fix the top two action-board items before publishing the continuation.",
            }
        )
    else:
        decisions.append(
            {
                "decision": "Do not scale yet",
                "confidence": "Medium",
                "reason": "Too many unresolved issues or weak audience signals were detected.",
                "next_step": "Improve production quality and ask viewers a direct question before making a series.",
            }
        )

    if metrics["comment_rate"] >= 1:
        decisions.append(
            {
                "decision": "Use comments as content source",
                "confidence": "High",
                "reason": "Comment activity is strong compared with views.",
                "next_step": "Turn the top comment requests into a pinned poll or next-video shortlist.",
            }
        )

    if expectations is not None and not expectations.empty:
        top_expectation = expectations.iloc[0]["expectation"]
        decisions.append(
            {
                "decision": f"Prioritize {top_expectation}",
                "confidence": "High",
                "reason": "This is the most repeated viewer expectation in the analyzed sample.",
                "next_step": expectations.iloc[0]["suggestion"],
            }
        )

    if transcript and not transcript.get("available"):
        decisions.append(
            {
                "decision": "Add captions before global push",
                "confidence": "High",
                "reason": "Transcript was unavailable, which limits accessibility and multilingual understanding.",
                "next_step": "Upload English captions or enable corrected subtitles.",
            }
        )

    if action_board is not None and not action_board.empty:
        top_action = action_board.iloc[0]
        decisions.append(
            {
                "decision": "Fix highest priority issue",
                "confidence": top_action["priority"],
                "reason": top_action["why_it_matters"],
                "next_step": top_action["creator_action"],
            }
        )

    return pd.DataFrame(decisions)


def build_audience_personas(analyzed_df, expectations):
    personas = []
    language_counts = analyzed_df["language"].value_counts()
    sentiment_counts = analyzed_df["sentiment"].value_counts()

    if not language_counts.empty:
        personas.append(
            {
                "persona": "Core language audience",
                "signal": f'Most active language: {language_counts.index[0]}',
                "what_they_need": "Captions, clear speech, and culturally understandable phrasing.",
                "how_to_serve": "Use captions and occasional bilingual context when comments show mixed languages.",
            }
        )

    if sentiment_counts.get("Positive", 0) > sentiment_counts.get("Negative", 0):
        personas.append(
            {
                "persona": "Supportive fans",
                "signal": "Positive comments are stronger than negative comments.",
                "what_they_need": "More of the same content style with small visible improvements.",
                "how_to_serve": "Thank them, pin a positive comment, and ask what they want next.",
            }
        )

    if expectations is not None and not expectations.empty:
        for _, row in expectations.head(3).iterrows():
            personas.append(
                {
                    "persona": f'{row["expectation"]} seekers',
                    "signal": f'{row["count"]} comments matched this expectation.',
                    "what_they_need": row["suggestion"],
                    "how_to_serve": "Address this need directly in the next upload and mention it in the intro.",
                }
            )

    return pd.DataFrame(personas)


def build_brand_safety_risks(analyzed_df, transcript):
    risks = []
    negative_count = int(analyzed_df["sentiment"].value_counts().get("Negative", 0))
    total = len(analyzed_df) or 1
    negative_share = negative_count / total

    if negative_share >= 0.35:
        risks.append(
            {
                "risk": "High negative reaction",
                "level": "High",
                "impact": "Brands may see repeated complaints as quality or trust issues.",
                "mitigation": "Fix the top complaint before pitching this format to sponsors.",
            }
        )

    issue_counts = analyzed_df["issue"].value_counts()
    for issue in ["Audio", "Editing", "Language", "Pace"]:
        if issue_counts.get(issue, 0) >= 3:
            risks.append(
                {
                    "risk": f"{issue} complaints",
                    "level": "Medium",
                    "impact": "Repeated production complaints can reduce retention and sponsor confidence.",
                    "mitigation": f"Resolve {issue.lower()} issues and mention the improvement in the next video.",
                }
            )

    if transcript and not transcript.get("available"):
        risks.append(
            {
                "risk": "No captions",
                "level": "Medium",
                "impact": "Global and multilingual audiences may skip or misunderstand the video.",
                "mitigation": "Add English captions and clear subtitles.",
            }
        )

    if not risks:
        risks.append(
            {
                "risk": "No major brand-safety risk detected",
                "level": "Low",
                "impact": "The analyzed sample does not show a strong production or audience trust issue.",
                "mitigation": "Keep monitoring new comments after the video gains more reach.",
            }
        )

    return pd.DataFrame(risks)


def build_response_templates(expectations, category_info):
    templates = []
    category = category_info["category"]

    templates.append(
        {
            "use_case": "Pinned comment",
            "template": "Thanks for the feedback. I am reading the comments and the next video will improve the top requested points. What should I do next?",
        }
    )

    if expectations is not None and not expectations.empty:
        for _, row in expectations.head(4).iterrows():
            templates.append(
                {
                    "use_case": f'Reply to "{row["expectation"]}" comments',
                    "template": f'Thanks for pointing this out. I will work on this: {row["suggestion"]}',
                }
            )

    if category == "Challenge / Entertainment":
        templates.append(
            {
                "use_case": "Challenge request",
                "template": "Drop the next dare/challenge idea below. I will pick the most liked one for the next video.",
            }
        )

    return pd.DataFrame(templates)


def build_title_thumbnail_suggestions(video, category_info, expectations):
    title = video.get("title", "This video")
    category = category_info["category"]
    top_expectation = None
    if expectations is not None and not expectations.empty:
        top_expectation = expectations.iloc[0]["expectation"]

    suggestions = [
        {
            "type": "Title angle",
            "suggestion": f"Part 2: {title}",
            "why": "Works when viewers are asking for more content or continuation.",
        },
        {
            "type": "Thumbnail text",
            "suggestion": "WENT TOO FAR?",
            "why": "Short emotional text works well for challenge and entertainment content.",
        },
        {
            "type": "Hook",
            "suggestion": "Show the strongest reaction or conflict in the first 5 seconds.",
            "why": "Improves retention before viewers decide to skip.",
        },
    ]

    if top_expectation:
        suggestions.append(
            {
                "type": "Audience promise",
                "suggestion": f"Make the next upload visibly solve: {top_expectation}",
                "why": "Viewers should immediately see that their feedback changed the next video.",
            }
        )

    if category == "Education":
        suggestions.append(
            {
                "type": "Title angle",
                "suggestion": "I explained it with examples this time",
                "why": "Signals that repeated learner confusion was addressed.",
            }
        )

    return pd.DataFrame(suggestions)


def build_content_calendar(next_content_ideas, action_board):
    rows = []
    for index, idea in enumerate(next_content_ideas[:4], start=1):
        rows.append(
            {
                "slot": f"Upload {index}",
                "content_idea": idea,
                "pre_publish_check": _calendar_check(action_board, index),
                "success_metric": "More positive comments and fewer repeated complaints.",
            }
        )
    return pd.DataFrame(rows)


def _calendar_check(action_board, index):
    if action_board is None or action_board.empty:
        return "Ask viewers what they want next."
    action = action_board.iloc[min(index - 1, len(action_board) - 1)]
    return action["creator_action"]


def _rate(numerator, denominator):
    if not denominator:
        return 0
    return round((numerator / denominator) * 100, 2)
