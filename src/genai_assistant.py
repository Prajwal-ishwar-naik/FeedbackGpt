import os

from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from transformers import pipeline

from src.config import HF_TOKEN


LOCAL_GENAI_MODEL = os.getenv("LOCAL_GENAI_MODEL", "google/flan-t5-small")


COPILOT_PROMPT = PromptTemplate.from_template(
    """
You are FeedbackGPT, an AI decision assistant for influencers and content creators.

Use only the provided analysis context. Answer in clear English.
Be practical, specific, and decision-focused.

Analysis context:
{context}

Creator question:
{question}

Answer with:
- Direct decision
- Why
- Action steps
- What to avoid
"""
)


BRIEF_PROMPT = PromptTemplate.from_template(
    """
You are FeedbackGPT, an enterprise creator intelligence assistant.

Create a concise executive brief from this creator analysis.

Context:
{context}

Output:
1. What happened
2. What viewers want
3. Biggest mistake
4. Best next move
5. Content opportunity
"""
)


def build_creator_context(data):
    video = data["video"]
    readiness = data["readiness"]
    category = data["category_info"]
    expectations = data["expectations"]
    decisions = data["decision_center"]
    actions = data["action_board"]
    personas = data["audience_personas"]
    risks = data["brand_risks"]
    metrics = data["engagement_metrics"]
    transcript = data["transcript"]

    expectation_text = _records_to_text(
        expectations,
        ["expectation", "count", "suggestion"],
        "No strong audience expectation detected.",
    )
    decision_text = _records_to_text(
        decisions,
        ["decision", "confidence", "next_step"],
        "No decision rows generated.",
    )
    action_text = _records_to_text(
        actions,
        ["priority", "audience_signal", "creator_action", "publish_move"],
        "No action rows generated.",
    )
    persona_text = _records_to_text(
        personas,
        ["persona", "signal", "what_they_need"],
        "No audience personas generated.",
    )
    risk_text = _records_to_text(
        risks,
        ["risk", "level", "mitigation"],
        "No major risks detected.",
    )

    transcript_note = "Transcript available."
    if not transcript or not transcript.get("available"):
        transcript_note = "Transcript unavailable or captions disabled."

    return "\n".join(
        [
            f'Video: {video["title"]}',
            f'Channel: {video["channel_title"]}',
            f'Category: {category["category"]} ({category["confidence"]}% confidence)',
            f'Readiness: {readiness["score"]}/100 - {readiness["label"]}',
            f'Comments analyzed: {metrics["analyzed_comments"]}',
            f'Like rate: {metrics["like_rate"]}%',
            f'Comment rate: {metrics["comment_rate"]}%',
            f'Positive share: {metrics["positive_share"]}%',
            f'Negative share: {metrics["negative_share"]}%',
            f"Transcript: {transcript_note}",
            "Audience expectations:",
            expectation_text,
            "Decisions:",
            decision_text,
            "Action board:",
            action_text,
            "Audience personas:",
            persona_text,
            "Risks:",
            risk_text,
        ]
    )


def generate_creator_brief(data):
    context = build_creator_context(data)
    chain = BRIEF_PROMPT | RunnableLambda(_generate_or_fallback)
    return chain.invoke({"context": context})


def answer_creator_question(data, question):
    context = build_creator_context(data)
    chain = COPILOT_PROMPT | RunnableLambda(_generate_or_fallback)
    return chain.invoke({"context": context, "question": question})


def _generate_or_fallback(prompt_value):
    prompt = prompt_value.to_string()
    try:
        generator = _load_generator()
        response = generator(
            prompt,
            max_new_tokens=220,
            do_sample=False,
            truncation=True,
        )[0]["generated_text"]
        return _clean_response(response, prompt)
    except Exception:
        return _fallback_response(prompt)


def _load_generator():
    return pipeline(
        "text2text-generation",
        model=LOCAL_GENAI_MODEL,
        token=HF_TOKEN or None,
    )


def _clean_response(response, prompt):
    cleaned = response.replace(prompt, "").strip()
    return cleaned or _fallback_response(prompt)


def _fallback_response(prompt):
    if "Creator question:" in prompt:
        question = prompt.split("Creator question:", 1)[-1].split("Answer with:", 1)[0].strip()
        return "\n".join(
            [
                "Direct decision: Use the Decision Center and top audience need as the main source of truth.",
                f"Why: The question was about '{question}', and the analyzed data already ranks viewer demand, risks, and next actions.",
                "Action steps: fix the highest-priority issue, publish a follow-up around the top audience expectation, and monitor negative comments after upload.",
                "What to avoid: do not scale the format before solving repeated quality complaints.",
            ]
        )

    return "\n".join(
        [
            "1. What happened: The video generated measurable audience feedback and repeated viewer expectations.",
            "2. What viewers want: Use the Audience Demand section to identify the strongest request.",
            "3. Biggest mistake: Fix the highest-priority item in Suggestions before scaling.",
            "4. Best next move: Create a follow-up that visibly addresses the top audience need.",
            "5. Content opportunity: Turn comment requests into a short content series or pinned poll.",
        ]
    )


def _records_to_text(df, columns, fallback):
    if df is None or df.empty:
        return fallback

    rows = []
    for _, row in df.head(6).iterrows():
        parts = [f"{column}: {row[column]}" for column in columns if column in row]
        rows.append("; ".join(parts))
    return "\n".join(rows)
