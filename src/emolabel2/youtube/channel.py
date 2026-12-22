from __future__ import annotations

from datetime import datetime, timezone
import json
import re
import sqlite3
import unicodedata
from urllib.parse import urlencode, urlparse, unquote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


CHANNEL_ID = re.compile(r"^UC[A-Za-z0-9_-]{22}$")
def valid_handle(value: str) -> bool:
    return (value.startswith('@') and 3 <= len(value[1:]) <= 30
            and all(c in '._-' or unicodedata.category(c)[0] in 'LNM' for c in value[1:]))
ISO_DURATION = re.compile(r"^P(?:(\d+)D)?T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+(?:\.\d+)?)S)?$")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_channel_reference(value: str) -> tuple[str, str]:
    raw = value
    while raw and (raw[0].isspace() or raw[0] in '\u200b\ufeff'):
        raw = raw[1:]
    while raw and (raw[-1].isspace() or raw[-1] in '\u200b\ufeff'):
        raw = raw[:-1]
    raw = unicodedata.normalize('NFC', raw)
    if CHANNEL_ID.fullmatch(raw):
        return "id", raw
    if valid_handle(raw):
        return "handle", raw.lower()
    parsed = urlparse(raw if "://" in raw else f"https://{raw}")
    host = (parsed.hostname or "").lower().removeprefix("www.")
    if host not in {"youtube.com", "m.youtube.com"} or parsed.scheme not in {'https','http'} or parsed.username or parsed.password:
        raise ValueError('올바른 YouTube 채널 주소를 입력하세요')
    parts = [unicodedata.normalize('NFC',unquote(part)) for part in parsed.path.split("/") if part]
    if len(parts)>1 and parts[-1].lower() in {'shorts','videos','featured','streams','live'}:
        parts.pop()
    if len(parts) == 2 and parts[0] == "channel" and CHANNEL_ID.fullmatch(parts[1]):
        return "id", parts[1]
    if len(parts) == 1 and valid_handle(parts[0]):
        return "handle", parts[0].lower()
    raise ValueError('올바른 YouTube 채널 주소를 입력하세요')


def parse_iso_duration(value: str) -> float:
    match = ISO_DURATION.fullmatch(value)
    if not match:
        raise ValueError(f"unsupported ISO-8601 duration: {value}")
    days, hours, minutes, seconds = match.groups()
    return (int(days or 0) * 86400 + int(hours or 0) * 3600
            + int(minutes or 0) * 60 + float(seconds or 0))


def api_get(resource: str, parameters: dict, api_key: str, *, opener=urlopen) -> dict:
    if not api_key:
        raise ValueError("YOUTUBE_API_KEY is required")
    query = dict(parameters)
    query["key"] = api_key
    request = Request(
        f"https://www.googleapis.com/youtube/v3/{resource}?{urlencode(query)}",
        headers={"User-Agent": "EmoLabel2/1.0 channel-discovery"},
    )
    try:
        with opener(request, timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        raise RuntimeError(f"YouTube Data API HTTP error {exc.code}") from None
    except URLError as exc:
        raise RuntimeError(f"YouTube Data API network error: {exc.reason}") from None


def discover_channel_videos(
    connection: sqlite3.Connection,
    channel_reference: str,
    api_key: str,
    *,
    max_videos: int = 100,
    short_max_seconds: float = 180.0,
    requester=api_get,
) -> dict:
    if max_videos <= 0 or short_max_seconds <= 0:
        raise ValueError("collection limits must be positive")
    kind, identifier = normalize_channel_reference(channel_reference)
    channel_params = {"part": "snippet,contentDetails", "id" if kind == "id" else "forHandle": identifier}
    channel_payload = requester("channels", channel_params, api_key)
    channel_items = channel_payload.get("items", [])
    if not channel_items:
        raise LookupError('채널을 찾을 수 없습니다')
    if len(channel_items) != 1:
        raise LookupError('채널 조회 결과를 하나로 확인할 수 없습니다')
    channel = channel_items[0]
    channel_id = channel["id"]
    uploads_id = channel["contentDetails"]["relatedPlaylists"]["uploads"]
    now = _now()
    with connection:
        connection.execute(
            """INSERT INTO youtube_channels(
               youtube_channel_id, input_reference, handle, title, uploads_playlist_id, created_at
               ) VALUES (?, ?, ?, ?, ?, ?)
               ON CONFLICT(youtube_channel_id) DO UPDATE SET input_reference=excluded.input_reference,
               handle=excluded.handle, title=excluded.title, uploads_playlist_id=excluded.uploads_playlist_id""",
            (channel_id, channel_reference, channel["snippet"].get("customUrl"),
             channel["snippet"].get("title"), uploads_id, now),
        )
    summaries = []
    page_token = None
    seen_tokens=set()
    pages=0
    while len(summaries) < max_videos:
        params = {"part": "snippet,contentDetails", "playlistId": uploads_id,
                  "maxResults": min(50, max_videos - len(summaries))}
        if page_token:
            params["pageToken"] = page_token
        payload = requester("playlistItems", params, api_key)
        pages+=1
        if pages>max(10,(max_videos+49)//50+5):
            raise RuntimeError('YouTube 채널 페이지 탐색 상한에 도달했습니다')
        for item in payload.get("items", []):
            video_id = item.get("contentDetails", {}).get("videoId")
            if video_id:
                summaries.append({"youtube_video_id": video_id,
                                  "title": item.get("snippet", {}).get("title"),
                                  "description": (item.get("snippet", {}).get("description") or "")[:600],
                                  "published_at": item.get("contentDetails", {}).get("videoPublishedAt")})
                if len(summaries) >= max_videos:
                    break
        page_token = payload.get("nextPageToken")
        if not page_token:
            break
        if page_token in seen_tokens:
            raise RuntimeError('YouTube 채널 페이지 토큰이 반복되어 조회를 중단했습니다')
        seen_tokens.add(page_token)
    details = {}
    failures = []
    for offset in range(0, len(summaries), 50):
        chunk = summaries[offset:offset + 50]
        ids = [item["youtube_video_id"] for item in chunk]
        try:
            payload = requester("videos", {"part": "contentDetails,snippet", "id": ",".join(ids)}, api_key)
            returned = {item["id"]: item for item in payload.get("items", [])}
            details.update(returned)
            failures.extend({"youtube_video_id": video_id, "error_type": "MetadataUnavailable",
                             "error_message": "video metadata was not returned"}
                            for video_id in ids if video_id not in returned)
        except Exception as exc:
            failures.extend({"youtube_video_id": video_id, "error_type": type(exc).__name__,
                             "error_message": str(exc)} for video_id in ids)
    new_candidates = []
    all_items = []
    for summary in summaries:
        video_id = summary["youtube_video_id"]
        detail = details.get(video_id)
        if detail is None:
            continue
        try:
            duration_s = parse_iso_duration(detail["contentDetails"]["duration"])
        except Exception as exc:
            failures.append({"youtube_video_id": video_id, "error_type": type(exc).__name__,
                             "error_message": str(exc)})
            continue
        candidate = duration_s <= short_max_seconds
        existed = connection.execute(
            "SELECT 1 FROM youtube_channel_items WHERE youtube_channel_id=? AND youtube_video_id=?",
            (channel_id, video_id),
        ).fetchone() is not None
        reason = f"duration_lte_{short_max_seconds:g}s" if candidate else f"duration_gt_{short_max_seconds:g}s"
        with connection:
            connection.execute(
                """INSERT OR IGNORE INTO youtube_channel_items(
                   youtube_channel_id, youtube_video_id, title, published_at, duration_s,
                   is_short_candidate, selection_reason, discovered_at
                   ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (channel_id, video_id, summary["title"], summary["published_at"],
                 duration_s, int(candidate), reason, now),
            )
        record = {**summary, "duration_s": duration_s, "is_short_candidate": candidate,
                  "selection_reason": reason, "is_new": not existed}
        all_items.append(record)
        if candidate and not existed:
            new_candidates.append(record)
    with connection:
        connection.execute(
            "UPDATE youtube_channels SET last_collected_at=? WHERE youtube_channel_id=?",
            (now, channel_id),
        )
    return {"schema": "emolabel2.youtube-channel.v1", "youtube_channel_id": channel_id,
            "examined_count": len(summaries), "search_limit": max_videos, "has_more": bool(page_token),
            "channel_title": channel["snippet"].get("title"), "items": all_items,
            "short_candidates": [item for item in all_items if item["is_short_candidate"]],
            "new_short_candidates": new_candidates, "failures": failures,
            "short_rule": {"duration_lte_s": short_max_seconds,
                           "note": "duration-only candidate; Data API does not confirm Shorts classification"}}
