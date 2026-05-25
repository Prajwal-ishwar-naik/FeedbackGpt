# FeedbackGPT

FeedbackGPT is an AI creator decision platform that analyzes YouTube comments, captions, audience expectations, content category signals, and engagement metrics to help influencers decide what to fix, what to post next, how to respond, and whether a format is ready to scale.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
cp .env.example .env
```

Add your keys to `.env`:

```env
YOUTUBE_API_KEY=your_youtube_api_key_here
HF_TOKEN=your_huggingface_access_token_here
```

## Run

```bash
streamlit run app.py
```

## MVP Flow

```text
YouTube URL
-> extract video ID
-> fetch video details and comments
-> clean comments
-> detect language
-> analyze multilingual sentiment
-> fetch transcript/captions when available
-> cluster comment topics
-> detect content category
-> extract audience expectations
-> create charts
-> build influencer action board
-> build decision center and audience personas
-> generate title, thumbnail, reply, and content calendar recommendations
-> separate comments into positive, negative, neutral, and all inbox tabs
-> answer creator questions through a GenAI decision assistant
-> generate English creator strategy
```

## Advanced Features

- Content category detection for challenge/entertainment, gaming, education, vlogs, tech reviews, entertainment, fitness, and business
- Audience expectation mining for examples, subtitles, audio, pacing, follow-up videos, editing, and clarity
- Decision Center for scale/fix/hold recommendations
- AI Decision Assistant using LangChain prompt orchestration and local Hugging Face generation fallback
- Audience Segments for creator personas and viewer needs
- Brand and quality risk detection
- Influencer action board with priority, audience signal, creator action, and publish move
- Next content ideas based on the detected category and viewer expectations
- Title, thumbnail, hook, reply-template, and content-calendar recommendations
- Publish readiness score
- Enterprise-style sidebar dashboard with Executive Overview, Decision Center, Audience Demand, Suggestions, Audience Segments, Content Planner, Reply Templates, Comments, Visualizations, Transcript Explorer, AI Assistant, Strategy Report, and Export sections
- Transcript search/filtering and structured comment inbox for faster review
- Transcript intelligence from YouTube captions
- Content vs audience alignment notes
- Creator strategy report powered by LangChain tool orchestration behind the scenes
- English creator action plan from multilingual comments

## AI Stack

- LangChain prompts, tools, and runnable chains
- Hugging Face Transformers for multilingual sentiment
- Local Hugging Face text-to-text generation for the AI Decision Assistant
- YouTube Data API and transcript extraction
- Plotly analytics and Streamlit enterprise dashboard UI
