from youtube_transcript_api import (
    NoTranscriptFound,
    TranscriptsDisabled,
    YouTubeTranscriptApi,
)


class TranscriptError(Exception):
    pass


def _format_seconds(seconds):
    minutes = int(seconds // 60)
    remaining_seconds = int(seconds % 60)
    return f"{minutes:02d}:{remaining_seconds:02d}"


def fetch_transcript(video_id, preferred_languages=None):
    preferred_languages = preferred_languages or ["en", "hi", "kn", "ja"]

    try:
        transcript_list = YouTubeTranscriptApi().list(video_id)
    except TranscriptsDisabled:
        return {
            "available": False,
            "language": None,
            "source": None,
            "segments": [],
            "text": "",
            "summary": "Captions are disabled for this video.",
        }
    except Exception as error:
        raise TranscriptError(f"Could not fetch transcript: {error}") from error

    transcript = None
    source = "manual"

    try:
        transcript = transcript_list.find_transcript(preferred_languages)
    except NoTranscriptFound:
        try:
            transcript = transcript_list.find_generated_transcript(preferred_languages)
            source = "auto-generated"
        except NoTranscriptFound:
            available = list(transcript_list)
            if not available:
                return {
                    "available": False,
                    "language": None,
                    "source": None,
                    "segments": [],
                    "text": "",
                    "summary": "No transcript is available for this video.",
                }
            transcript = available[0]
            source = "manual" if not transcript.is_generated else "auto-generated"

    segments = transcript.fetch()
    cleaned_segments = [
        {
            "start": float(segment.start),
            "duration": float(segment.duration),
            "timestamp": _format_seconds(float(segment.start)),
            "text": segment.text.replace("\n", " ").strip(),
        }
        for segment in segments
        if segment.text.strip()
    ]
    text = " ".join(segment["text"] for segment in cleaned_segments)

    return {
        "available": bool(cleaned_segments),
        "language": transcript.language_code,
        "source": source,
        "segments": cleaned_segments,
        "text": text,
        "summary": summarize_transcript(text),
    }


def summarize_transcript(text, max_sentences=5):
    if not text:
        return "No transcript text could be extracted."

    sentences = []
    for chunk in text.replace("?", ".").replace("!", ".").split("."):
        cleaned = chunk.strip()
        if len(cleaned.split()) >= 5:
            sentences.append(cleaned)

    if not sentences:
        return text[:600]

    selected = sentences[:max_sentences]
    return ". ".join(selected) + "."
