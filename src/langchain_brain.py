import json

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.tools import tool


STRATEGY_PROMPT = PromptTemplate.from_template(
    """
You are FeedbackGPT's strategy brain.

Create an English creator intelligence report from this structured analysis.

Video:
{video_summary}

Audience Signals:
{audience_signals}

Transcript Signals:
{transcript_signals}

External Strategy Context:
{external_context}

Audience Expectations:
{audience_expectations}

Write the report with these sections:
1. Executive decision
2. Audience demand
3. Fix before next upload
4. Next content strategy
5. Risk watchlist
6. Community response plan
"""
)


@tool
def summarize_sentiment_tool(sentiment_counts_json):
    """Summarize sentiment counts into an English audience mood signal."""
    counts = json.loads(sentiment_counts_json)
    total = sum(counts.values()) or 1
    positive = counts.get("Positive", 0)
    negative = counts.get("Negative", 0)
    neutral = counts.get("Neutral", 0)
    positive_pct = round((positive / total) * 100)
    negative_pct = round((negative / total) * 100)

    if positive_pct >= 60:
        mood = "mostly positive"
    elif negative_pct >= 35:
        mood = "needs attention"
    else:
        mood = "mixed but usable"

    return (
        f"The audience mood is {mood}: {positive_pct}% positive, "
        f"{negative_pct}% negative, and {neutral} neutral comments."
    )


@tool
def extract_topic_strategy_tool(topics_json):
    """Convert topic clusters into creator strategy notes."""
    topics = json.loads(topics_json)
    if not topics:
        return "No strong topic clusters were found."

    notes = []
    for topic in topics[:5]:
        notes.append(
            f'{topic["comment_count"]} comments mention "{topic["keywords"]}". '
            "Use this theme for planning or improving the next upload."
        )
    return "\n".join(notes)


@tool
def transcript_context_tool(transcript_json):
    """Summarize transcript availability and content context."""
    transcript = json.loads(transcript_json)
    if not transcript or not transcript.get("available"):
        return "Transcript is unavailable, so the report should recommend adding captions."

    return (
        f'Transcript available in "{transcript["language"]}" '
        f'from {transcript["source"]} captions. Summary: {transcript["summary"]}'
    )


@tool
def creator_growth_context_tool(video_json):
    """Return general creator growth context based on video metadata."""
    video = json.loads(video_json)
    views = video.get("view_count", 0)
    likes = video.get("like_count", 0)
    comments = video.get("comment_count", 0)
    engagement_note = "Engagement looks early-stage, so prioritize learning from comments."

    if views:
        like_rate = likes / views
        comment_rate = comments / views
        if like_rate >= 0.04:
            engagement_note = "Like rate is strong, so preserve what viewers already value."
        elif comment_rate >= 0.01:
            engagement_note = "Comment activity is strong, so audience feedback is especially useful."

    return (
        f"Creator growth context: {engagement_note} "
        "Use feedback themes to improve title, hook, pacing, examples, audio, and captions."
    )


@tool
def audience_expectation_tool(expectations_json):
    """Convert detected audience expectations into next-action strategy."""
    expectations = json.loads(expectations_json)
    if not expectations:
        return "No strong expectation pattern was detected. Ask viewers a specific question in the next video."

    notes = []
    for expectation in expectations[:5]:
        notes.append(
            f'{expectation["count"]} comments signal "{expectation["expectation"]}". '
            f'Action: {expectation["suggestion"]}'
        )
    return "\n".join(notes)


@tool
def category_playbook_tool(category_json):
    """Turn detected content category into category-specific creator advice."""
    category = json.loads(category_json)
    playbook = category.get("playbook", [])
    category_name = category.get("category", "General")
    confidence = category.get("confidence", 0)
    advice = "\n".join(f"- {item}" for item in playbook)
    return f"Detected category: {category_name} ({confidence}% confidence).\n{advice}"


def build_langchain_strategy_report(
    video,
    analyzed_df,
    transcript=None,
    topics=None,
    expectations=None,
    category_info=None,
):
    sentiment_counts = analyzed_df["sentiment"].value_counts().to_dict()
    topic_records = [] if topics is None or topics.empty else topics.to_dict("records")
    transcript_payload = transcript or {"available": False}
    expectation_records = (
        [] if expectations is None or expectations.empty else expectations.to_dict("records")
    )
    category_payload = category_info or {"category": "General", "confidence": 0, "playbook": []}

    video_summary = json.dumps(
        {
            "title": video["title"],
            "channel": video["channel_title"],
            "views": video["view_count"],
            "likes": video["like_count"],
            "comments": video["comment_count"],
            "published": video["published_at"][:10],
        }
    )

    audience_signals = "\n".join(
        [
            summarize_sentiment_tool.invoke(json.dumps(sentiment_counts)),
            extract_topic_strategy_tool.invoke(json.dumps(topic_records)),
        ]
    )
    transcript_signals = transcript_context_tool.invoke(json.dumps(transcript_payload))
    external_context = creator_growth_context_tool.invoke(json.dumps(video))
    audience_expectations = "\n".join(
        [
            audience_expectation_tool.invoke(json.dumps(expectation_records)),
            category_playbook_tool.invoke(json.dumps(category_payload)),
        ]
    )

    def render_report(inputs):
        prompt_value = STRATEGY_PROMPT.invoke(inputs)
        return _rule_based_report(prompt_value.to_string())

    chain = STRATEGY_PROMPT | RunnableLambda(lambda prompt_value: _rule_based_report(prompt_value.to_string())) | StrOutputParser()

    return chain.invoke(
        {
            "video_summary": video_summary,
            "audience_signals": audience_signals,
            "transcript_signals": transcript_signals,
            "external_context": external_context,
            "audience_expectations": audience_expectations,
        }
    )


def _rule_based_report(prompt_text):
    sections = _extract_prompt_sections(prompt_text)
    audience = sections.get("Audience Signals", "").strip()
    transcript = sections.get("Transcript Signals", "").strip()
    external = sections.get("External Strategy Context", "").strip()
    expectations = sections.get("Audience Expectations", "").strip()

    return "\n\n".join(
        [
            "1. Executive decision\n"
            + (audience.splitlines()[0] if audience else "Audience mood is still unclear.")
            + "\nUse the top audience expectation and readiness score before deciding to scale this format.",
            "2. Audience demand\n" + "\n".join(audience.splitlines()[1:6] or ["No repeated theme is strong enough yet."]),
            "3. Fix before next upload\n"
            + "\n".join(
                [
                    "Improve the top repeated complaint first.",
                    "Turn the strongest audience theme into a clearer section in the next video.",
                    transcript,
                ]
            ),
            "4. Next content strategy\n"
            + "\n".join(
                [
                    "Create a follow-up that answers the most repeated viewer confusion.",
                    "Make a short version focused on the strongest theme.",
                    "Add examples, captions, and a clearer hook based on the comment clusters.",
                ]
            ),
            "5. Risk watchlist\n"
            + "\n".join(
                [
                    "Do not treat toxic or vague comments as the main signal.",
                    "Fix repeated production issues such as audio, pacing, or missing examples.",
                    external,
                ]
            ),
            "6. Community response plan\n"
            + (expectations if expectations else "No clear audience expectation signal was detected yet.")
            + "\nPin a comment that asks viewers to vote on the next upload direction.",
        ]
    )


def _extract_prompt_sections(prompt_text):
    section_names = [
        "Video",
        "Audience Signals",
        "Transcript Signals",
        "External Strategy Context",
        "Audience Expectations",
    ]
    sections = {}

    for index, name in enumerate(section_names):
        start_marker = f"{name}:"
        start = prompt_text.find(start_marker)
        if start == -1:
            continue
        start += len(start_marker)
        end = prompt_text.find("Write the report with these sections:", start)
        if end == -1:
            end = len(prompt_text)
        for next_name in section_names[index + 1 :]:
            next_start = prompt_text.find(f"{next_name}:", start)
            if next_start != -1:
                end = min(end, next_start)
        sections[name] = prompt_text[start:end].strip()

    return sections
