import csv
import os
import re
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from dotenv import load_dotenv
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

# ==========================================
# 1. LOAD API KEY
# ==========================================

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)
API_KEY = os.getenv("YOUTUBE_API_KEY") or os.getenv("GOOGLE_API_KEY")

if not API_KEY:
    raise RuntimeError("YOUTUBE_API_KEY not found in .env")

youtube = build("youtube", "v3", developerKey=API_KEY)
print("API key loaded successfully")

# ==========================================
# 2. SETTINGS
# ==========================================

CHANNELS = [
    {"name": "Khasi Kitchen", "handle": "@KhasiKitchen"},
    {"name": "Manisha & Berg Khasi Vlog", "handle": "@AnishaAndBergKhasiVlog"},
    {"name": "Ki Jlawdohtir", "handle": "@hosia_kharnaior"},
    {"name": "Urmi Kharmalki Official Channel", "handle": "@urmilakharmalki8265"},
    {"name": "T7 News Channel", "handle": "@T7NewsChannel"},
    {"name": "Daniel Nongrim", "handle": "@DANIELNONGRUMFILMS"},
    {"name": "Wanbhaa at Him", "handle": "@Wanbhaa"},
    {"name": "Meghatech Channel", "handle": "@MEGHATVS"},
    {"name": "Storyteller Lyndon", "handle": "@storytellerlyndonpro"},
    {"name": "Batesi TV News Channel", "handle": "@BatesiTv"},
]

# Change to "channel_handles" to use the original channel crawler below.
COLLECTION_MODE = "video_urls"

# Add future video URLs here. Repeated URLs are automatically skipped.
VIDEO_URLS = [
    "https://youtu.be/EoKwvJFb4cY",
    "https://youtu.be/6qnrl1tpJWM",
    "https://youtu.be/U1FkPtSQ9Fs",
    "https://youtu.be/GisQlY2O5Q0",
    "https://youtu.be/WuBG3jfpTIE",
    "https://youtu.be/UPasJ8B7a7s",
    "https://youtu.be/byqngZHynDk",
    "https://youtu.be/UXRqgJcWDxQ",
]

# None = take every upload. Set a number (e.g. 300) to limit.
MAX_VIDEOS_PER_CHANNEL = 50
INCLUDE_REPLIES = True

FIELDNAMES = [
    "channel_name", "channel_id", "video_id", "video_title",
    "comment_id", "parent_comment_id", "is_reply",
    "comment_text", "published_at", "like_count",
]


class QuotaExceeded(Exception):
    pass


def is_quota_error(e):
    return isinstance(e, HttpError) and e.resp.status == 403 and "quotaExceeded" in str(e)


# ==========================================
# 3. HELPERS
# ==========================================

def get_text(snippet):
    # textOriginal is not always returned for API-key requests
    return snippet.get("textOriginal") or snippet.get("textDisplay", "")


def fetch_videos(uploads_playlist):
    videos = []
    token = None
    while True:
        response = youtube.playlistItems().list(
            part="snippet,contentDetails",
            playlistId=uploads_playlist,
            maxResults=50,
            pageToken=token,
        ).execute()

        for item in response.get("items", []):
            videos.append({
                "video_id": item["contentDetails"]["videoId"],
                "video_title": item["snippet"]["title"],
            })
            if MAX_VIDEOS_PER_CHANNEL and len(videos) >= MAX_VIDEOS_PER_CHANNEL:
                return videos

        token = response.get("nextPageToken")
        if not token:
            return videos


def fetch_replies(parent_id, base):
    rows = []
    token = None
    while True:
        response = youtube.comments().list(
            part="snippet",
            parentId=parent_id,
            maxResults=100,
            pageToken=token,
            textFormat="plainText",
        ).execute()
        for reply in response.get("items", []):
            s = reply["snippet"]
            rows.append({
                **base,
                "comment_id": reply["id"],
                "parent_comment_id": parent_id,
                "is_reply": "Yes",
                "comment_text": get_text(s),
                "published_at": s["publishedAt"],
                "like_count": s["likeCount"],
            })
        token = response.get("nextPageToken")
        if not token:
            return rows


def fetch_video_comments(video, channel_name, channel_id):
    rows = []
    base = {
        "channel_name": channel_name,
        "channel_id": channel_id,
        "video_id": video["video_id"],
        "video_title": video["video_title"],
    }
    token = None
    while True:
        response = youtube.commentThreads().list(
            part="snippet",
            videoId=video["video_id"],
            maxResults=100,
            pageToken=token,
            textFormat="plainText",
        ).execute()

        for item in response.get("items", []):
            top = item["snippet"]["topLevelComment"]
            s = top["snippet"]
            rows.append({
                **base,
                "comment_id": top["id"],
                "parent_comment_id": "",
                "is_reply": "No",
                "comment_text": get_text(s),
                "published_at": s["publishedAt"],
                "like_count": s["likeCount"],
            })
            if INCLUDE_REPLIES and item["snippet"].get("totalReplyCount", 0) > 0:
                rows.extend(fetch_replies(top["id"], base))

        token = response.get("nextPageToken")
        if not token:
            return rows


def save(all_comments):
    out = BASE_DIR / "raw_comments.csv"
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(all_comments)
    print(f"\nTotal comments collected: {len(all_comments)}")
    print(f"Saved raw comments to: {out}")


def get_video_id(url):
    if "://" not in url:
        url = "https://" + url

    parsed = urlparse(url.strip())
    host = parsed.netloc.casefold().removeprefix("www.")
    video_id = ""

    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif host == "youtube.com" or host.endswith(".youtube.com"):
        video_id = parse_qs(parsed.query).get("v", [""])[0]
        if not video_id:
            parts = [part for part in parsed.path.split("/") if part]
            if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
                video_id = parts[1]

    if not re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        raise ValueError(f"Not a supported YouTube video URL: {url}")
    return video_id


def save_additional(all_comments):
    out = BASE_DIR / "additional_comments_raw.csv"
    existing_ids = set()

    if out.exists():
        with out.open("r", newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != FIELDNAMES:
                raise ValueError(
                    f"{out.name} has unexpected columns; it was not changed."
                )
            existing_ids = {
                (row.get("comment_id") or "").strip()
                for row in reader
                if (row.get("comment_id") or "").strip()
            }
        new_comments = []
        for row in all_comments:
            comment_id = row["comment_id"]
            if comment_id not in existing_ids:
                new_comments.append(row)
                existing_ids.add(comment_id)
        if new_comments:
            with out.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
                writer.writerows(new_comments)
    else:
        new_comments = all_comments
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(new_comments)

    print(f"\nNew comments collected: {len(all_comments)}")
    print(f"New unique comment IDs saved: {len(new_comments)}")
    print(f"Saved raw comments to: {out}")


def collect_video_urls():
    video_ids = []
    seen_video_ids = set()
    for url in VIDEO_URLS:
        video_id = get_video_id(url)
        if video_id not in seen_video_ids:
            video_ids.append(video_id)
            seen_video_ids.add(video_id)

    all_comments = []
    try:
        for n, video_id in enumerate(video_ids, start=1):
            print(f"\nProcessing video {n}/{len(video_ids)}: {video_id}")
            try:
                response = youtube.videos().list(
                    part="snippet", id=video_id
                ).execute()
                if not response.get("items"):
                    print(f"Video not found or unavailable: {video_id}")
                    continue
                snippet = response["items"][0]["snippet"]
                video = {
                    "video_id": video_id,
                    "video_title": snippet["title"],
                }
                channel_name = snippet["channelTitle"]
                channel_id = snippet["channelId"]
                all_comments.extend(
                    fetch_video_comments(video, channel_name, channel_id)
                )
                print(f"Collected comments for video {video_id}")
            except Exception as e:
                if is_quota_error(e):
                    raise QuotaExceeded
                if (
                    isinstance(e, HttpError)
                    and e.resp.status == 403
                    and "commentsDisabled" in str(e)
                ):
                    print(f"Comments are disabled for video {video_id}.")
                    continue
                print(f"Could not collect video {video_id}: {e}")
    except QuotaExceeded:
        print("\nDaily API quota used up. Saving comments collected so far.")
        print("Run again tomorrow to continue collecting.")
    finally:
        save_additional(all_comments)


def collect_channel_handles():
    all_comments = []

    try:
        for n, ch in enumerate(CHANNELS, start=1):
            print(
                f"\nProcessing channel {n}/{len(CHANNELS)}: "
                f"{ch['name']} ({ch['handle']})"
            )

            try:
                res = youtube.channels().list(
                    part="id,snippet,contentDetails", forHandle=ch["handle"]
                ).execute()
            except Exception as e:
                if is_quota_error(e):
                    raise QuotaExceeded
                print("Could not load channel:", e)
                continue

            if not res.get("items"):
                print("Channel not found:", ch["handle"])
                continue

            channel = res["items"][0]
            channel_id = channel["id"]
            channel_name = channel["snippet"]["title"]
            uploads = channel["contentDetails"]["relatedPlaylists"]["uploads"]

            try:
                videos = fetch_videos(uploads)
            except Exception as e:
                if is_quota_error(e):
                    raise QuotaExceeded
                print("Could not fetch videos:", e)
                continue

            print(f"Collected {len(videos)} videos for {channel_name}")
            channel_start = len(all_comments)

            for video in videos:
                try:
                    all_comments.extend(
                        fetch_video_comments(video, channel_name, channel_id)
                    )
                except Exception as e:
                    if is_quota_error(e):
                        raise QuotaExceeded
                    if (
                        isinstance(e, HttpError)
                        and e.resp.status == 403
                        and "commentsDisabled" in str(e)
                    ):
                        continue
                    print(
                        f"Could not collect comments for "
                        f"{video['video_title']}: {e}"
                    )

            print(
                f"{channel_name}: {len(all_comments) - channel_start} comments"
            )

    except QuotaExceeded:
        print("\nDaily API quota used up. Saving what was collected so far.")
        print("Run again tomorrow, or raise/lower MAX_VIDEOS_PER_CHANNEL.")
    finally:
        save(all_comments)


if __name__ == "__main__":
    if COLLECTION_MODE == "video_urls":
        collect_video_urls()
    elif COLLECTION_MODE == "channel_handles":
        collect_channel_handles()
    else:
        raise ValueError(
            "COLLECTION_MODE must be 'video_urls' or 'channel_handles'."
        )