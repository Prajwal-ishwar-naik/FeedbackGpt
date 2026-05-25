import re
from urllib.parse import parse_qs, urlparse

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError


class YouTubeClientError(Exception):
    pass


def extract_video_id(url):
    parsed = urlparse(url.strip())

    if parsed.hostname in {"youtu.be", "www.youtu.be"}:
        return parsed.path.strip("/") or None

    if parsed.hostname in {"youtube.com", "www.youtube.com", "m.youtube.com"}:
        if parsed.path == "/watch":
            return parse_qs(parsed.query).get("v", [None])[0]
        if parsed.path.startswith("/shorts/"):
            return parsed.path.split("/shorts/")[-1].split("/")[0]
        if parsed.path.startswith("/embed/"):
            return parsed.path.split("/embed/")[-1].split("/")[0]

    match = re.search(r"(?:v=|youtu\.be/|shorts/)([A-Za-z0-9_-]{6,})", url)
    return match.group(1) if match else None


class YouTubeClient:
    def __init__(self, api_key):
        self.service = build("youtube", "v3", developerKey=api_key)

    def get_video_details(self, video_id):
        try:
            response = (
                self.service.videos()
                .list(part="snippet,statistics", id=video_id)
                .execute()
            )
        except HttpError as error:
            raise YouTubeClientError(f"YouTube API error: {error}") from error

        items = response.get("items", [])
        if not items:
            raise YouTubeClientError("Video not found. Check the URL and try again.")

        item = items[0]
        snippet = item["snippet"]
        stats = item.get("statistics", {})

        return {
            "video_id": video_id,
            "title": snippet.get("title", "Untitled video"),
            "description": snippet.get("description", ""),
            "channel_title": snippet.get("channelTitle", "Unknown channel"),
            "published_at": snippet.get("publishedAt", ""),
            "view_count": int(stats.get("viewCount", 0)),
            "like_count": int(stats.get("likeCount", 0)),
            "comment_count": int(stats.get("commentCount", 0)),
        }

    def get_video_comments(self, video_id, max_results=None, include_replies=True):
        comments = []
        next_page_token = None

        try:
            while max_results is None or len(comments) < max_results:
                page_size = 100
                if max_results is not None:
                    page_size = min(100, max_results - len(comments))

                response = (
                    self.service.commentThreads()
                    .list(
                        part="snippet",
                        videoId=video_id,
                        maxResults=page_size,
                        order="relevance",
                        textFormat="plainText",
                        pageToken=next_page_token,
                    )
                    .execute()
                )

                for item in response.get("items", []):
                    thread = item["snippet"]
                    top_level = thread["topLevelComment"]
                    self._append_comment(
                        comments,
                        top_level["snippet"],
                        comment_type="Top-level",
                        parent_id=None,
                    )

                    if include_replies and int(thread.get("totalReplyCount", 0)) > 0:
                        self._append_replies(
                            comments,
                            parent_id=top_level["id"],
                            max_results=max_results,
                        )

                    if max_results is not None and len(comments) >= max_results:
                        break

                next_page_token = response.get("nextPageToken")
                if not next_page_token:
                    break
        except HttpError as error:
            content = str(error)
            if "commentsDisabled" in content:
                return []
            raise YouTubeClientError(f"Could not fetch comments: {error}") from error

        return comments

    def _append_replies(self, comments, parent_id, max_results=None):
        next_page_token = None

        while max_results is None or len(comments) < max_results:
            page_size = 100
            if max_results is not None:
                page_size = min(100, max_results - len(comments))

            response = (
                self.service.comments()
                .list(
                    part="snippet",
                    parentId=parent_id,
                    maxResults=page_size,
                    textFormat="plainText",
                    pageToken=next_page_token,
                )
                .execute()
            )

            for item in response.get("items", []):
                self._append_comment(
                    comments,
                    item["snippet"],
                    comment_type="Reply",
                    parent_id=parent_id,
                )
                if max_results is not None and len(comments) >= max_results:
                    break

            next_page_token = response.get("nextPageToken")
            if not next_page_token:
                break

    def _append_comment(self, comments, comment, comment_type, parent_id):
        text = comment.get("textDisplay", "").strip()
        if not text:
            return

        comments.append(
            {
                "text": text,
                "author": comment.get("authorDisplayName", "Unknown"),
                "like_count": int(comment.get("likeCount", 0)),
                "published_at": comment.get("publishedAt", ""),
                "comment_type": comment_type,
                "parent_id": parent_id,
            }
        )
