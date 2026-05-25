import re

import pandas as pd


CATEGORY_KEYWORDS = {
    "Challenge / Entertainment": [
        "truth or dare",
        "dare",
        "challenge",
        "prank",
        "went wrong",
        "funny",
        "reaction",
        "roast",
        "comedy",
        "public",
        "social experiment",
    ],
    "Gaming": [
        "game",
        "gaming",
        "gameplay",
        "minecraft",
        "pubg",
        "bgmi",
        "free fire",
        "valorant",
        "fortnite",
        "gta",
        "live stream",
        "rank",
        "match",
    ],
    "Education": [
        "tutorial",
        "learn",
        "course",
        "explain",
        "class",
        "lecture",
        "study",
        "python",
        "java",
        "coding",
        "math",
        "exam",
        "notes",
        "project",
    ],
    "Daily Vlog": [
        "vlog",
        "day in my life",
        "daily",
        "routine",
        "travel",
        "family",
        "home",
        "morning",
        "trip",
        "food",
    ],
    "Tech Review": [
        "review",
        "unboxing",
        "iphone",
        "android",
        "laptop",
        "camera",
        "specs",
        "battery",
        "performance",
        "comparison",
    ],
    "Entertainment": [
        "comedy",
        "funny",
        "reaction",
        "roast",
        "music",
        "dance",
        "movie",
    ],
    "Fitness": [
        "workout",
        "fitness",
        "gym",
        "diet",
        "weight loss",
        "exercise",
        "protein",
        "training",
    ],
    "Business": [
        "startup",
        "business",
        "money",
        "finance",
        "marketing",
        "sales",
        "investment",
        "career",
        "freelancing",
    ],
}

EXPECTATION_PATTERNS = {
    "More Examples": [
        "example",
        "examples",
        "demo",
        "practical",
        "real world",
        "case study",
    ],
    "Clearer Explanation": [
        "explain",
        "confusing",
        "understand",
        "clear",
        "detail",
        "step by step",
        "slowly",
    ],
    "Better Audio": ["audio", "sound", "voice", "mic", "volume", "noise", "clarity"],
    "Subtitles / Language": [
        "subtitle",
        "caption",
        "english",
        "hindi",
        "kannada",
        "language",
        "translate",
    ],
    "More Content": [
        "next video",
        "part 2",
        "more videos",
        "series",
        "continue",
        "upload",
        "again",
    ],
    "Shorter / Faster Format": ["short", "shorts", "quick", "summary", "brief"],
    "Better Editing / Visuals": [
        "editing",
        "edit",
        "visual",
        "quality",
        "thumbnail",
        "screen",
        "camera",
    ],
}

CATEGORY_PLAYBOOKS = {
    "Challenge / Entertainment": [
        "Open with the most surprising moment, then quickly show how the challenge started.",
        "Keep pacing tight and remove repeated reactions that do not change the story.",
        "Ask viewers to suggest the next challenge, dare, guest, or location.",
    ],
    "Gaming": [
        "Show the most exciting gameplay moment in the first 15 seconds.",
        "Add short captions for key moves, mistakes, rank changes, or funny moments.",
        "Ask viewers which challenge, map, weapon, or game mode they want next.",
    ],
    "Education": [
        "Add a short roadmap at the start so learners know what they will understand by the end.",
        "Use more examples, mini exercises, and recap sections after difficult points.",
        "Add downloadable notes, code, or timestamps for repeated learner questions.",
    ],
    "Daily Vlog": [
        "Build a stronger story arc: setup, interesting moment, personal reaction, ending.",
        "Keep repeated daily moments shorter and highlight unique scenes or emotions.",
        "Ask viewers what part of your routine, travel, or life they want to see next.",
    ],
    "Tech Review": [
        "Add direct comparisons, pros/cons, price context, and who should buy or avoid it.",
        "Show real usage tests instead of only specs.",
        "Put battery, camera, performance, and value sections in clear timestamps.",
    ],
    "Entertainment": [
        "Put the funniest or highest-energy moment near the beginning.",
        "Cut slow sections tighter and add stronger pacing around reactions.",
        "Turn the most repeated audience request into the next challenge or reaction topic.",
    ],
    "Fitness": [
        "Show correct form, common mistakes, and beginner-friendly alternatives.",
        "Add sets, reps, rest time, and diet context clearly on screen.",
        "Separate beginner and advanced advice so viewers know what applies to them.",
    ],
    "Business": [
        "Add practical examples, numbers, templates, and real decision frameworks.",
        "Separate beginner advice from advanced strategy.",
        "Use audience questions to create a follow-up around execution, not only theory.",
    ],
    "General": [
        "Turn repeated audience comments into a visible improvement checklist.",
        "Add clearer structure, captions, and stronger first 30 seconds.",
        "Ask a direct question at the end to collect better next-video ideas.",
    ],
}


def detect_content_category(video, comments_df, transcript=None):
    title = video.get("title", "").lower()
    description = video.get("description", "").lower()
    transcript_text = (transcript.get("summary", "") if transcript else "").lower()
    comments_text = (
        " ".join(comments_df["text"].dropna().astype(str).head(50).tolist()).lower()
        if not comments_df.empty
        else ""
    )
    scores = {}

    for category, keywords in CATEGORY_KEYWORDS.items():
        score = 0
        for keyword in keywords:
            pattern = rf"\b{re.escape(keyword)}\b"
            score += len(re.findall(pattern, title)) * 5
            score += len(re.findall(pattern, description)) * 2
            score += len(re.findall(pattern, transcript_text))
            score += len(re.findall(pattern, comments_text)) * 0.5
        scores[category] = score

    best_category, best_score = max(scores.items(), key=lambda item: item[1])
    total = sum(scores.values())
    confidence = round((best_score / total) * 100) if total else 0

    if best_score == 0:
        best_category = "General"
        confidence = 0

    return {
        "category": best_category,
        "confidence": confidence,
        "scores": scores,
        "playbook": CATEGORY_PLAYBOOKS.get(best_category, CATEGORY_PLAYBOOKS["General"]),
    }


def extract_audience_expectations(comments_df):
    rows = []
    if comments_df.empty:
        return pd.DataFrame(columns=["expectation", "count", "sample_comments", "suggestion"])

    for expectation, keywords in EXPECTATION_PATTERNS.items():
        matches = []
        for text in comments_df["text"].dropna().astype(str):
            lowered = text.lower()
            if any(keyword in lowered for keyword in keywords):
                matches.append(text)

        if matches:
            rows.append(
                {
                    "expectation": expectation,
                    "count": len(matches),
                    "sample_comments": " | ".join(matches[:3]),
                    "suggestion": _expectation_to_suggestion(expectation),
                }
            )

    if not rows:
        return _fallback_expectations(comments_df)

    return pd.DataFrame(rows).sort_values("count", ascending=False)


def _fallback_expectations(comments_df):
    issue_counts = comments_df["issue"].value_counts().head(5)
    rows = []
    for issue, count in issue_counts.items():
        if issue == "General":
            continue
        rows.append(
            {
                "expectation": f"Improve {issue}",
                "count": int(count),
                "sample_comments": "",
                "suggestion": _expectation_to_suggestion(issue),
            }
        )
    return pd.DataFrame(rows)


def _expectation_to_suggestion(expectation):
    suggestions = {
        "More Examples": "Add more practical examples and show one complete real-world walkthrough.",
        "Clearer Explanation": "Slow down complex parts and explain them step by step with a quick recap.",
        "Better Audio": "Improve mic quality, reduce background noise, and normalize volume.",
        "Subtitles / Language": "Add English subtitles and mention the language clearly in the title or description.",
        "More Content": "Create a follow-up video or series based on this repeated request.",
        "Shorter / Faster Format": "Create a short summary version and keep the main video tightly structured.",
        "Better Editing / Visuals": "Improve visual clarity with cleaner cuts, zooms, labels, and thumbnail/title alignment.",
        "Audio": "Improve mic quality, reduce background noise, and normalize volume.",
        "Pace": "Slow down important sections and add pauses after key points.",
        "Explanation": "Add examples, recap sections, and simpler wording for difficult ideas.",
        "Editing": "Tighten cuts, improve screen clarity, and make visuals easier to follow.",
        "Language": "Add captions or bilingual explanation for mixed-language audiences.",
    }
    return suggestions.get(expectation, "Turn this repeated viewer signal into a clear improvement for the next upload.")


def build_expectation_highlights(expectations_df, category_info):
    highlights = []
    category = category_info["category"]

    if expectations_df is not None and not expectations_df.empty:
        top = expectations_df.iloc[0]
        highlights.append(
            f'Highest audience expectation: "{top["expectation"]}" from {top["count"]} matching comments.'
        )
        highlights.append(top["suggestion"])
    else:
        highlights.append("No strong expectation pattern was detected yet; ask a direct question in the next video to collect clearer feedback.")

    highlights.append(f"Detected content category: {category}. Apply category-specific improvements instead of generic advice.")
    highlights.extend(category_info["playbook"][:3])
    return highlights


def build_influencer_action_board(expectations_df, category_info, analyzed_df, transcript=None):
    sentiment_counts = analyzed_df["sentiment"].value_counts()
    negative_count = int(sentiment_counts.get("Negative", 0))
    positive_count = int(sentiment_counts.get("Positive", 0))

    actions = []
    if expectations_df is not None and not expectations_df.empty:
        for _, row in expectations_df.head(5).iterrows():
            priority = _priority_label(row["count"], negative_count)
            actions.append(
                {
                    "priority": priority,
                    "audience_signal": row["expectation"],
                    "why_it_matters": f'{row["count"]} viewers signaled this need in the analyzed comments.',
                    "creator_action": row["suggestion"],
                    "publish_move": _publish_move(row["expectation"], category_info["category"]),
                }
            )

    if not actions:
        actions.append(
            {
                "priority": "Medium",
                "audience_signal": "Ask for clearer feedback",
                "why_it_matters": "The comments do not contain a strong repeated request yet.",
                "creator_action": "End the next video with one specific question for viewers.",
                "publish_move": "Pin a comment asking what viewers want next.",
            }
        )

    if transcript and not transcript.get("available"):
        actions.append(
            {
                "priority": "High",
                "audience_signal": "Missing captions",
                "why_it_matters": "Multilingual viewers and global audiences understand better with captions.",
                "creator_action": "Add English captions or upload a corrected subtitle file.",
                "publish_move": "Mention captions in the description for international viewers.",
            }
        )

    if positive_count > negative_count:
        actions.append(
            {
                "priority": "Growth",
                "audience_signal": "Positive response is stronger than complaints",
                "why_it_matters": "The audience already likes part of the content; growth comes from repeating that pattern.",
                "creator_action": "Reuse the strongest format but fix the top expectation gap.",
                "publish_move": "Make a follow-up using the same style with one visible improvement.",
            }
        )

    return pd.DataFrame(actions)


def build_next_content_ideas(category_info, expectations_df):
    category = category_info["category"]
    ideas = []

    expectation_names = (
        expectations_df["expectation"].tolist()
        if expectations_df is not None and not expectations_df.empty
        else []
    )

    if category == "Gaming":
        ideas = [
            "A challenge video based on the most requested game mode or mission.",
            "A short highlights video with captions explaining key moves.",
            "A mistakes-and-improvement gameplay breakdown.",
        ]
    elif category == "Education":
        ideas = [
            "A part 2 tutorial solving the most repeated confusion from comments.",
            "A beginner-friendly version with examples and a downloadable checklist.",
            "A short recap video that explains the hardest concept in under 3 minutes.",
        ]
    elif category == "Daily Vlog":
        ideas = [
            "A focused vlog around the moment viewers reacted to most.",
            "A behind-the-scenes routine video with tighter storytelling.",
            "A Q&A vlog answering the most repeated audience questions.",
        ]
    elif category == "Tech Review":
        ideas = [
            "A comparison video against the product viewers mention most.",
            "A real-world usage test focused on battery, camera, or performance.",
            "A should-you-buy-it video with pros, cons, and price context.",
        ]
    else:
        ideas = [
            "A follow-up video answering the most repeated viewer request.",
            "A shorter version with clearer structure and captions.",
            "A community-driven video based on a pinned comment poll.",
        ]

    if "More Examples" in expectation_names:
        ideas.insert(0, "A practical examples video using real viewer questions from the comment section.")
    if "More Content" in expectation_names:
        ideas.insert(0, "A clearly titled part 2 that continues the exact topic viewers requested.")
    if "Subtitles / Language" in expectation_names:
        ideas.append("A bilingual or captioned version for international and Indian multilingual viewers.")

    return list(dict.fromkeys(ideas))[:5]


def build_publish_readiness_score(analyzed_df, expectations_df, transcript=None):
    score = 70
    sentiment_counts = analyzed_df["sentiment"].value_counts()
    total = len(analyzed_df) or 1
    negative_ratio = sentiment_counts.get("Negative", 0) / total

    if negative_ratio > 0.35:
        score -= 15
    if expectations_df is not None and not expectations_df.empty:
        score -= min(15, len(expectations_df) * 3)
    if transcript and transcript.get("available"):
        score += 10
    elif transcript is not None:
        score -= 10

    score = max(0, min(100, score))
    if score >= 80:
        label = "Ready to scale"
    elif score >= 60:
        label = "Good, but fix top requests"
    else:
        label = "Needs improvement before scaling"

    return {"score": score, "label": label}


def _priority_label(count, negative_count):
    if count >= 5 or negative_count >= 10:
        return "High"
    if count >= 2:
        return "Medium"
    return "Watch"


def _publish_move(expectation, category):
    moves = {
        "More Examples": "Add a pinned comment linking to examples, notes, or resources.",
        "Clearer Explanation": "Add chapters and timestamps for the confusing sections.",
        "Better Audio": "Fix audio before the next upload; bad sound hurts retention quickly.",
        "Subtitles / Language": "Upload English captions and mention them in the title or description.",
        "More Content": "Title the follow-up clearly as part 2 or continuation.",
        "Shorter / Faster Format": "Create a short highlight or summary version.",
        "Better Editing / Visuals": "Improve thumbnail, screen clarity, and on-screen labels.",
    }
    if expectation in moves:
        return moves[expectation]
    if category == "Gaming":
        return "Ask viewers to vote for the next challenge, map, weapon, or game mode."
    if category == "Education":
        return "Pin practice tasks or resources under the video."
    return "Pin a comment asking viewers which improvement they want first."
