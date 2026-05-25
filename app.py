import streamlit as st

from src.config import YOUTUBE_API_KEY, validate_settings
from src.content_intelligence import (
    build_expectation_highlights,
    build_influencer_action_board,
    build_next_content_ideas,
    build_publish_readiness_score,
    detect_content_category,
    extract_audience_expectations,
)
from src.decision_intelligence import (
    build_audience_personas,
    build_brand_safety_risks,
    build_content_calendar,
    build_decision_center,
    build_engagement_metrics,
    build_response_templates,
    build_title_thumbnail_suggestions,
)
from src.genai_assistant import answer_creator_question, generate_creator_brief
from src.langchain_brain import build_langchain_strategy_report
from src.llm_insights import build_content_alignment_notes, build_creator_insights
from src.sentiment import analyze_comments
from src.topic_modeling import build_comment_topics
from src.transcript import TranscriptError, fetch_transcript
from src.visualizations import (
    build_category_score_chart,
    build_expectation_radar,
    build_language_chart,
    build_sentiment_chart,
)
from src.youtube_client import YouTubeClient, YouTubeClientError, extract_video_id


st.set_page_config(
    page_title="FeedbackGPT",
    page_icon="FG",
    layout="wide",
)


def inject_styles():
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.4rem;
            padding-bottom: 2.5rem;
        }
        section[data-testid="stSidebar"] {
            background: #f8fafc;
            border-right: 1px solid #e5e7eb;
        }
        section[data-testid="stSidebar"] h1 {
            font-size: 1.55rem;
            margin-bottom: 0;
        }
        div[data-testid="stButton"] > button {
            border-radius: 8px;
            font-weight: 700;
        }
        div[data-testid="stTextInput"] input {
            border-radius: 8px;
        }
        .fg-page-kicker {
            color: #64748b;
            font-size: 0.86rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.25rem;
        }
        .fg-page-title {
            font-size: 1.75rem;
            font-weight: 750;
            margin-bottom: 0.15rem;
        }
        .fg-page-copy {
            color: #475569;
            margin-bottom: 1rem;
        }
        .fg-card {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1rem;
            background: #ffffff;
            min-height: 132px;
        }
        .fg-card-title {
            color: #64748b;
            font-size: 0.8rem;
            font-weight: 700;
            text-transform: uppercase;
            margin-bottom: 0.35rem;
        }
        .fg-card-value {
            color: #0f172a;
            font-size: 1.25rem;
            font-weight: 750;
            margin-bottom: 0.35rem;
        }
        .fg-card-note {
            color: #475569;
            font-size: 0.9rem;
        }
        .fg-shell-note {
            color: #64748b;
            font-size: 0.9rem;
            line-height: 1.35;
        }
        .fg-sidebar-panel {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 0.85rem;
            background: #ffffff;
            margin: 0.75rem 0;
        }
        .fg-sidebar-label {
            color: #64748b;
            font-size: 0.72rem;
            font-weight: 800;
            letter-spacing: 0.04em;
            text-transform: uppercase;
            margin-bottom: 0.2rem;
        }
        .fg-sidebar-title {
            color: #0f172a;
            font-size: 0.95rem;
            font-weight: 750;
            line-height: 1.25;
        }
        .fg-sidebar-meta {
            color: #64748b;
            font-size: 0.82rem;
            margin-top: 0.35rem;
        }
        .fg-empty-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 1rem;
            margin-top: 1.25rem;
        }
        .fg-empty-card {
            border: 1px solid #e5e7eb;
            border-radius: 8px;
            padding: 1rem;
            background: #fff;
        }
        .fg-empty-card strong {
            display: block;
            margin-bottom: 0.35rem;
        }
        .fg-priority-high {
            border-left: 4px solid #dc2626;
        }
        .fg-priority-medium {
            border-left: 4px solid #f59e0b;
        }
        .fg-priority-watch {
            border-left: 4px solid #64748b;
        }
        .fg-priority-growth {
            border-left: 4px solid #16a34a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(kicker, title, description):
    st.markdown(
        f"""
        <div class="fg-page-kicker">{kicker}</div>
        <div class="fg-page-title">{title}</div>
        <div class="fg-page-copy">{description}</div>
        """,
        unsafe_allow_html=True,
    )


def render_card(title, value, note):
    st.markdown(
        f"""
        <div class="fg-card">
            <div class="fg-card-title">{title}</div>
            <div class="fg-card-value">{value}</div>
            <div class="fg-card-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def priority_class(priority):
    priority = priority.lower()
    if "high" in priority:
        return "fg-priority-high"
    if "medium" in priority:
        return "fg-priority-medium"
    if "growth" in priority:
        return "fg-priority-growth"
    return "fg-priority-watch"


def render_empty_state():
    render_page_header(
        "FeedbackGPT",
        "AI Decision Assistant For Creators",
        "Paste a YouTube URL in the sidebar to analyze comments, audience demand, transcripts, and creator strategy.",
    )
    st.markdown(
        """
        <div class="fg-empty-grid">
            <div class="fg-empty-card">
                <strong>Audience Intelligence</strong>
                <span class="fg-shell-note">Positive, negative, and neutral comments with language and issue filters.</span>
            </div>
            <div class="fg-empty-card">
                <strong>Decision Center</strong>
                <span class="fg-shell-note">Scale, fix, or hold recommendations based on engagement and feedback quality.</span>
            </div>
            <div class="fg-empty-card">
                <strong>Creator Planning</strong>
                <span class="fg-shell-note">Next upload ideas, title angles, reply templates, and strategy reports.</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_video_summary(video):
    st.subheader(video["title"])
    st.caption(f'Channel: {video["channel_title"]}')

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Views", f'{video["view_count"]:,}')
    col2.metric("Likes", f'{video["like_count"]:,}')
    col3.metric("Comments", f'{video["comment_count"]:,}')
    col4.metric("Published", video["published_at"][:10])


def analyze_video(url):
    video_id = extract_video_id(url)
    if not video_id:
        st.error("Please enter a valid YouTube video URL.")
        return None

    if not YOUTUBE_API_KEY:
        st.error("YOUTUBE_API_KEY is missing. Add it to your .env file.")
        return None

    client = YouTubeClient(YOUTUBE_API_KEY)

    try:
        with st.spinner("Fetching video and comments..."):
            video = client.get_video_details(video_id)
            comments = client.get_video_comments(video_id, max_results=None, include_replies=True)
    except YouTubeClientError as error:
        st.error(str(error))
        return None

    if not comments:
        st.warning("No comments found for this video, or comments may be disabled.")
        return None

    with st.spinner("Understanding audience feedback..."):
        analyzed_df = analyze_comments(comments)

    try:
        with st.spinner("Reading captions when available..."):
            transcript = fetch_transcript(video_id)
    except TranscriptError as error:
        transcript = {
            "available": False,
            "language": None,
            "source": None,
            "segments": [],
            "text": "",
            "summary": str(error),
        }

    topics = build_comment_topics(analyzed_df)
    category_info = detect_content_category(video, analyzed_df, transcript=transcript)
    expectations = extract_audience_expectations(analyzed_df)
    expectation_highlights = build_expectation_highlights(expectations, category_info)
    action_board = build_influencer_action_board(
        expectations,
        category_info,
        analyzed_df,
        transcript=transcript,
    )
    next_content_ideas = build_next_content_ideas(category_info, expectations)
    readiness = build_publish_readiness_score(analyzed_df, expectations, transcript=transcript)
    engagement_metrics = build_engagement_metrics(video, analyzed_df)
    decision_center = build_decision_center(
        video,
        analyzed_df,
        expectations,
        action_board,
        readiness,
        transcript,
    )
    audience_personas = build_audience_personas(analyzed_df, expectations)
    brand_risks = build_brand_safety_risks(analyzed_df, transcript)
    response_templates = build_response_templates(expectations, category_info)
    title_thumbnail_suggestions = build_title_thumbnail_suggestions(
        video,
        category_info,
        expectations,
    )
    content_calendar = build_content_calendar(next_content_ideas, action_board)
    insights = build_creator_insights(video, analyzed_df, transcript=transcript, topics=topics)
    alignment_notes = build_content_alignment_notes(transcript, topics)

    with st.spinner("Preparing creator strategy..."):
        strategy_report = build_langchain_strategy_report(
            video,
            analyzed_df,
            transcript=transcript,
            topics=topics,
            expectations=expectations,
            category_info=category_info,
        )

    return {
        "video_id": video_id,
        "video": video,
        "analyzed_df": analyzed_df,
        "transcript": transcript,
        "topics": topics,
        "category_info": category_info,
        "expectations": expectations,
        "expectation_highlights": expectation_highlights,
        "action_board": action_board,
        "next_content_ideas": next_content_ideas,
        "readiness": readiness,
        "engagement_metrics": engagement_metrics,
        "decision_center": decision_center,
        "audience_personas": audience_personas,
        "brand_risks": brand_risks,
        "response_templates": response_templates,
        "title_thumbnail_suggestions": title_thumbnail_suggestions,
        "content_calendar": content_calendar,
        "insights": insights,
        "alignment_notes": alignment_notes,
        "strategy_report": strategy_report,
    }


def render_overview(data):
    video = data["video"]
    category_info = data["category_info"]
    expectations = data["expectations"]
    action_board = data["action_board"]
    readiness = data["readiness"]
    next_content_ideas = data["next_content_ideas"]
    engagement_metrics = data["engagement_metrics"]

    render_page_header(
        "Executive Overview",
        "Creator Command Center",
        "A quick read of the audience, content category, readiness, and highest-priority fixes.",
    )
    render_video_summary(video)

    top_need = "Collect clearer feedback"
    if expectations is not None and not expectations.empty:
        top_need = expectations.iloc[0]["expectation"]

    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        render_card("Category", category_info["category"], f'{category_info["confidence"]}% confidence')
    with col2:
        render_card("Top Audience Need", top_need, "Most repeated signal from analyzed comments")
    with col3:
        render_card("Publish Readiness", f'{readiness["score"]}/100', readiness["label"])
    with col4:
        render_card("Positive Share", f'{engagement_metrics["positive_share"]}%', "Sentiment in analyzed comments")
    with col5:
        render_card("Comments Analyzed", f'{engagement_metrics["analyzed_comments"]:,}', "Fetched from available YouTube pages")

    st.subheader("Decision Summary")
    st.dataframe(
        data["decision_center"][["decision", "confidence", "reason", "next_step"]].head(4),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Priority Fixes")
    for item in action_board.head(3).to_dict("records"):
        with st.container(border=True):
            st.markdown(f'**{item["priority"]}: {item["audience_signal"]}**')
            st.write(item["creator_action"])
            st.caption(item["publish_move"])

    idea_col, chart_col = st.columns([1, 1])
    with idea_col:
        st.subheader("Next Upload Moves")
        for idea in next_content_ideas[:4]:
            st.write(f"- {idea}")
    with chart_col:
        chart = build_expectation_radar(expectations)
        if chart:
            st.plotly_chart(chart, use_container_width=True)


def render_expectations(data):
    expectations = data["expectations"]
    expectation_highlights = data["expectation_highlights"]
    next_content_ideas = data["next_content_ideas"]

    render_page_header(
        "Audience Demand",
        "What Viewers Want",
        "Signals extracted from comments so creators do not need to manually read everything.",
    )
    for item in expectation_highlights[:4]:
        st.write(f"- {item}")

    chart = build_expectation_radar(expectations)
    if chart:
        st.plotly_chart(chart, use_container_width=True)

    if expectations is not None and not expectations.empty:
        st.dataframe(
            expectations[["expectation", "count", "suggestion", "sample_comments"]],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Content Ideas From Demand")
    for idea in next_content_ideas:
        st.write(f"- {idea}")


def render_mistakes_and_fixes(data):
    render_page_header(
        "Recommendations",
        "Mistakes & Fixes",
        "Prioritized creator actions based on repeated audience signals.",
    )
    for item in data["action_board"].head(5).to_dict("records"):
        with st.container(border=True):
            st.markdown(f'**{item["priority"]}: {item["audience_signal"]}**')
            st.write(item["why_it_matters"])
            st.write(item["creator_action"])
            st.caption(item["publish_move"])

    st.subheader("Action Table")
    st.dataframe(
        data["action_board"][
            [
                "priority",
                "audience_signal",
                "why_it_matters",
                "creator_action",
                "publish_move",
            ]
        ],
        use_container_width=True,
        hide_index=True,
    )


def render_decision_center(data):
    render_page_header(
        "Decision Center",
        "What The Influencer Should Do",
        "Clear decisions based on audience demand, sentiment, engagement, captions, and risk signals.",
    )

    st.dataframe(
        data["decision_center"][["decision", "confidence", "reason", "next_step"]],
        use_container_width=True,
        hide_index=True,
    )

    col1, col2, col3, col4 = st.columns(4)
    metrics = data["engagement_metrics"]
    col1.metric("Like rate", f'{metrics["like_rate"]}%')
    col2.metric("Comment rate", f'{metrics["comment_rate"]}%')
    col3.metric("Positive share", f'{metrics["positive_share"]}%')
    col4.metric("Negative share", f'{metrics["negative_share"]}%')

    st.subheader("Brand & Quality Risk")
    st.dataframe(
        data["brand_risks"][["risk", "level", "impact", "mitigation"]],
        use_container_width=True,
        hide_index=True,
    )


def render_audience_segments(data):
    render_page_header(
        "Audience Segments",
        "Who Is Commenting And What They Need",
        "Personas built from language, sentiment, and repeated expectation patterns.",
    )
    st.dataframe(
        data["audience_personas"][["persona", "signal", "what_they_need", "how_to_serve"]],
        use_container_width=True,
        hide_index=True,
    )


def render_content_planner(data):
    render_page_header(
        "Content Planner",
        "Next Upload Plan",
        "Ideas, title angles, thumbnail hooks, and pre-publish checks based on audience feedback.",
    )
    st.subheader("Title, Thumbnail, Hook")
    st.dataframe(
        data["title_thumbnail_suggestions"][["type", "suggestion", "why"]],
        use_container_width=True,
        hide_index=True,
    )

    st.subheader("Content Calendar")
    st.dataframe(
        data["content_calendar"][["slot", "content_idea", "pre_publish_check", "success_metric"]],
        use_container_width=True,
        hide_index=True,
    )


def render_response_templates(data):
    render_page_header(
        "Community Management",
        "Reply Templates",
        "Ready-to-use comments for pinning, replying, and collecting better audience feedback.",
    )
    st.dataframe(
        data["response_templates"][["use_case", "template"]],
        use_container_width=True,
        hide_index=True,
    )


def render_comments(data):
    analyzed_df = data["analyzed_df"]
    render_page_header(
        "Comment Intelligence",
        "Filtered Comment Inbox",
        "Review all comments categorized by positive, negative, and neutral sentiment.",
    )

    f1, f2 = st.columns(2)
    language = f1.selectbox(
        "Language",
        ["All"] + sorted(analyzed_df["language"].dropna().unique().tolist()),
    )
    issue = f2.selectbox(
        "Issue",
        ["All"] + sorted(analyzed_df["issue"].dropna().unique().tolist()),
    )
    search = st.text_input("Search comments", placeholder="audio, examples, part 2...")

    filtered = analyzed_df.copy()
    if language != "All":
        filtered = filtered[filtered["language"] == language]
    if issue != "All":
        filtered = filtered[filtered["issue"] == issue]
    if search:
        filtered = filtered[filtered["text"].str.contains(search, case=False, na=False)]

    columns = ["text", "language", "sentiment", "issue", "comment_type", "like_count", "author"]

    positive_df = filtered[filtered["sentiment"] == "Positive"]
    negative_df = filtered[filtered["sentiment"] == "Negative"]
    neutral_df = filtered[filtered["sentiment"] == "Neutral"]

    st.caption(f"Showing {len(filtered)} of {len(analyzed_df)} sentiment-analyzed comments.")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Negative", len(negative_df))
    c2.metric("Neutral", len(neutral_df))
    c3.metric("Positive", len(positive_df))
    c4.metric("All", len(filtered))

    render_sentiment_group("Negative Comments", negative_df, columns, expanded=True)
    render_sentiment_group("Neutral Comments", neutral_df, columns, expanded=True)
    render_sentiment_group("Positive Comments", positive_df, columns, expanded=True)
    render_sentiment_group("All Filtered Comments", filtered, columns, expanded=False)


def render_sentiment_group(title, df, columns, expanded):
    with st.expander(f"{title} ({len(df)})", expanded=expanded):
        render_comment_table(df, columns)


def render_comment_table(df, columns):
    if df.empty:
        st.info("No comments match this filter.")
        return
    st.dataframe(df[columns], use_container_width=True, hide_index=True)


def render_analytics(data):
    analyzed_df = data["analyzed_df"]
    expectations = data["expectations"]
    category_info = data["category_info"]

    render_page_header(
        "Visualizations",
        "Audience Analytics",
        "Charts for sentiment, language, audience demand, and category signals.",
    )
    col1, col2 = st.columns(2)
    col1.plotly_chart(build_sentiment_chart(analyzed_df), use_container_width=True)
    col2.plotly_chart(build_language_chart(analyzed_df), use_container_width=True)

    col3, col4 = st.columns(2)
    expectation_chart = build_expectation_radar(expectations)
    if expectation_chart:
        col3.plotly_chart(expectation_chart, use_container_width=True)
    category_chart = build_category_score_chart(category_info)
    if category_chart:
        col4.plotly_chart(category_chart, use_container_width=True)


def render_transcript(data):
    transcript = data["transcript"]
    alignment_notes = data["alignment_notes"]

    render_page_header(
        "Transcript Explorer",
        "Video Transcript",
        "Search captions and compare video content with audience expectations.",
    )
    if transcript and transcript["available"]:
        col1, col2, col3 = st.columns(3)
        col1.metric("Language", transcript["language"])
        col2.metric("Source", transcript["source"])
        col3.metric("Segments", len(transcript["segments"]))
        st.write(transcript["summary"])
        transcript_search = st.text_input("Search transcript", placeholder="intro, audio, challenge...")
        segments = transcript["segments"]
        if transcript_search:
            segments = [
                segment
                for segment in segments
                if transcript_search.lower() in segment["text"].lower()
            ]
        st.caption(f"Showing {min(len(segments), 80)} of {len(transcript['segments'])} segments.")
        st.dataframe(
            [
                {"timestamp": segment["timestamp"], "text": segment["text"]}
                for segment in segments[:80]
            ],
            use_container_width=True,
            hide_index=True,
        )
    elif transcript:
        st.warning(transcript["summary"])

    st.subheader("Content Alignment")
    for item in alignment_notes:
        st.write(f"- {item}")


def render_report(data):
    render_page_header(
        "Strategy",
        "Creator Strategy Report",
        "A structured English plan generated from comments, captions, category, and audience demand.",
    )
    st.markdown(data["strategy_report"])

    with st.expander("Extra suggestions"):
        for item in data["insights"]["suggestions"]:
            st.write(f"- {item}")


def render_ai_assistant(data):
    render_page_header(
        "Generative AI",
        "AI Decision Assistant",
        "Ask business and content questions about this analyzed video. Answers use the current feedback, transcript, sentiment, and decision data.",
    )

    if st.button("Generate executive AI brief", type="primary"):
        with st.spinner("Generating AI brief..."):
            st.session_state["ai_brief"] = generate_creator_brief(data)

    if "ai_brief" in st.session_state:
        st.subheader("Executive AI Brief")
        st.markdown(st.session_state["ai_brief"])

    st.subheader("Ask FeedbackGPT")
    st.caption("Try: Should I make part 2? What mistake should I fix first? How should I reply to comments?")

    if "ai_messages" not in st.session_state:
        st.session_state["ai_messages"] = []

    for message in st.session_state["ai_messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    question = st.chat_input("Ask a creator decision question")
    if question:
        st.session_state["ai_messages"].append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking through the creator data..."):
                answer = answer_creator_question(data, question)
            st.markdown(answer)
        st.session_state["ai_messages"].append({"role": "assistant", "content": answer})


def render_export(data):
    render_page_header(
        "Export Center",
        "Download Analysis",
        "Export analyzed comments for deeper review or reporting.",
    )
    csv = data["analyzed_df"].to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download analyzed comments CSV",
        data=csv,
        file_name=f'feedbackgpt_{data["video_id"]}.csv',
        mime="text/csv",
    )


def render_dashboard(data, section):
    pages = {
        "Executive Overview": render_overview,
        "Decision Center": render_decision_center,
        "Audience Demand": render_expectations,
        "Suggestions": render_mistakes_and_fixes,
        "Audience Segments": render_audience_segments,
        "Content Planner": render_content_planner,
        "Reply Templates": render_response_templates,
        "Comments": render_comments,
        "Visualizations": render_analytics,
        "Transcript Explorer": render_transcript,
        "AI Assistant": render_ai_assistant,
        "Strategy Report": render_report,
        "Export": render_export,
    }
    pages[section](data)


def render_sidebar_analysis_summary(data):
    video = data["video"]
    readiness = data["readiness"]
    st.markdown(
        f"""
        <div class="fg-sidebar-panel">
            <div class="fg-sidebar-label">Active Analysis</div>
            <div class="fg-sidebar-title">{video["title"]}</div>
            <div class="fg-sidebar-meta">{data["category_info"]["category"]} · {readiness["score"]}/100 readiness</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def main():
    inject_styles()
    missing = validate_settings()
    sections = [
        "Executive Overview",
        "Decision Center",
        "Audience Demand",
        "Suggestions",
        "Audience Segments",
        "Content Planner",
        "Reply Templates",
        "Comments",
        "Visualizations",
        "Transcript Explorer",
        "AI Assistant",
        "Strategy Report",
        "Export",
    ]

    with st.sidebar:
        st.title("FeedbackGPT")
        st.markdown(
            '<div class="fg-shell-note">AI decision workspace for influencer feedback.</div>',
            unsafe_allow_html=True,
        )
        url = st.text_input(
            "YouTube URL",
            value=st.session_state.get("last_url", ""),
            placeholder="Paste video link",
        )
        analyze = st.button("Analyze", type="primary", use_container_width=True, disabled=not url)

        if "analysis" in st.session_state:
            st.divider()
            render_sidebar_analysis_summary(st.session_state["analysis"])
            section = st.selectbox(
                "Workspace",
                sections,
                index=sections.index(st.session_state.get("section", "Executive Overview")),
                key="section",
            )
        else:
            section = "Executive Overview"

    if missing:
        st.warning("Add your YouTube API key in `.env` before analyzing a video.")
        return

    if analyze:
        result = analyze_video(url)
        if result:
            st.session_state["analysis"] = result
            st.session_state["last_url"] = url
            st.session_state["section"] = "Executive Overview"
            st.session_state.pop("ai_brief", None)
            st.session_state.pop("ai_messages", None)
            st.rerun()

    if "analysis" not in st.session_state:
        render_empty_state()
        return

    render_dashboard(st.session_state["analysis"], section)


if __name__ == "__main__":
    main()
