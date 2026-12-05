"""YouTube playlist enumeration, metadata extraction, and caption parsing."""

from __future__ import annotations

import asyncio
import hashlib
import html
import json
import random
import re
import shutil
import sys
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from youtube_transcript_api import YouTubeTranscriptApi

from vresearch.config import Settings
from vresearch.models import (
    TranscriptResult,
    TranscriptSegment,
    VideoChapter,
    VideoMetadata,
)


_YT_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_VTT_TIME_RE = re.compile(
    r"(?:(?P<h>\d{1,2}):)?(?P<m>\d{2}):(?P<s>\d{2})\.(?P<ms>\d{3})\s*-->\s*"
    r"(?:(?P<eh>\d{1,2}):)?(?P<em>\d{2}):(?P<es>\d{2})\.(?P<ems>\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>")
_MULTI_SPACE_RE = re.compile(r"\s+")


def extract_video_id(url_or_id: str) -> str | None:
    """Extract an 11-character YouTube video ID from common URL formats."""
    candidate = url_or_id.strip()
    if _YT_ID_RE.match(candidate):
        return candidate

    parsed = urlparse(candidate)
    host = parsed.netloc.lower()
    if host in {"youtu.be", "www.youtu.be"}:
        seg = parsed.path.strip("/").split("/")[0]
        return seg if _YT_ID_RE.match(seg) else None

    if "youtube.com" in host or "youtube-nocookie.com" in host:
        qs = parse_qs(parsed.query)
        if "v" in qs and _YT_ID_RE.match(qs["v"][0]):
            return qs["v"][0]
        parts = [p for p in parsed.path.split("/") if p]
        for idx, part in enumerate(parts):
            if part in {"shorts", "live", "embed", "v"} and idx + 1 < len(parts):
                vid = parts[idx + 1]
                if _YT_ID_RE.match(vid):
                    return vid
    return None


def is_playlist_url(url: str) -> bool:
    """Return True if URL points to a playlist or channel feed rather than a standalone video."""
    parsed = urlparse(url.strip())
    qs = parse_qs(parsed.query)
    if "/playlist" in parsed.path and "list" in qs:
        return True
    if "list" in qs and "v" not in qs:
        return True
    if any(seg in parsed.path for seg in ("/@", "/channel/", "/c/", "/user/")):
        return True
    return False


def resolve_ytdlp_cmd() -> list[str]:
    """Return the command prefix to invoke yt-dlp reliably."""
    exe = shutil.which("yt-dlp")
    if exe:
        return [exe]
    return [sys.executable, "-m", "yt_dlp"]


async def run_subprocess(cmd: list[str]) -> tuple[int, str, str]:
    """Execute a subprocess asynchronously and return (returncode, stdout, stderr)."""
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    out_b, err_b = await proc.communicate()
    return (
        proc.returncode or 0,
        out_b.decode("utf-8", errors="replace"),
        err_b.decode("utf-8", errors="replace"),
    )


def expand_input_sources(sources: list[str]) -> list[str]:
    """Expand file paths into individual URLs while preserving direct URLs."""
    expanded: list[str] = []
    for item in sources:
        item = item.strip()
        if not item:
            continue
        p = Path(item)
        if p.exists() and p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                clean = line.strip()
                if not clean or clean.startswith("#"):
                    continue
                # Extract markdown links if a markdown file list is passed
                md_match = re.search(r"\((https?://[^)\s]+)\)", clean)
                expanded.append(md_match.group(1) if md_match else clean)
        else:
            expanded.append(item)
    return expanded


async def enumerate_videos(
    sources: list[str],
    settings: Settings,
) -> list[dict[str, Any]]:
    """Expand playlists, channels, and individual URLs into deduplicated video stubs."""
    expanded = expand_input_sources(sources)
    discovered: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    base_cmd = resolve_ytdlp_cmd()

    for src in expanded:
        if is_playlist_url(src):
            cmd = [*base_cmd, "--flat-playlist", "--dump-single-json", "--no-warnings"]
            if settings.ytdlp_cookies_from_browser:
                cmd.extend(["--cookies-from-browser", settings.ytdlp_cookies_from_browser])
            cmd.append(src)
            rc, stdout, stderr = await run_subprocess(cmd)
            if rc != 0:
                raise RuntimeError(f"yt-dlp playlist enumeration failed for {src}: {stderr.strip()}")
            payload = json.loads(stdout)
            playlist_id = payload.get("id")
            playlist_title = payload.get("title") or ""
            for entry in payload.get("entries") or []:
                if not entry:
                    continue
                vid = entry.get("id") or extract_video_id(entry.get("url", ""))
                if not vid or vid in seen_ids:
                    continue
                seen_ids.add(vid)
                discovered.append(
                    {
                        "video_id": vid,
                        "url": f"https://www.youtube.com/watch?v={vid}",
                        "title": entry.get("title") or "",
                        "channel": entry.get("channel") or entry.get("uploader") or "",
                        "duration_sec": int(entry.get("duration") or 0),
                        "playlist_id": playlist_id,
                        "playlist_title": playlist_title,
                    }
                )
        else:
            vid = extract_video_id(src)
            if not vid or vid in seen_ids:
                continue
            seen_ids.add(vid)
            discovered.append(
                {
                    "video_id": vid,
                    "url": f"https://www.youtube.com/watch?v={vid}",
                    "title": "",
                    "channel": "",
                    "duration_sec": 0,
                    "playlist_id": None,
                    "playlist_title": None,
                }
            )
    return discovered


def parse_json3_subtitles(raw_json: str) -> list[TranscriptSegment]:
    """Parse YouTube json3 timed-text payload into clean TranscriptSegments."""
    data = json.loads(raw_json)
    segments: list[TranscriptSegment] = []
    prev_text = ""

    for event in data.get("events") or []:
        segs = event.get("segs")
        if not segs:
            continue
        text = "".join(s.get("utf8", "") for s in segs)
        text = html.unescape(text)
        text = _MULTI_SPACE_RE.sub(" ", text).strip()
        if not text or text == "[Music]" or text == prev_text:
            continue
        start_ms = float(event.get("tStartMs", 0))
        dur_ms = float(event.get("dDurationMs", 0))
        segments.append(
            TranscriptSegment(
                start_sec=round(start_ms / 1000.0, 2),
                duration_sec=round(dur_ms / 1000.0, 2),
                text=text,
            )
        )
        prev_text = text

    return deduplicate_rolling_segments(segments)


def _vtt_to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
    hours = int(h) if h else 0
    return hours * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0


def parse_vtt_subtitles(raw_vtt: str) -> list[TranscriptSegment]:
    """Parse WebVTT subtitles (including YouTube rolling auto-captions) into clean segments."""
    segments: list[TranscriptSegment] = []
    lines = raw_vtt.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        match = _VTT_TIME_RE.match(line)
        if not match:
            i += 1
            continue
        start_sec = _vtt_to_seconds(match.group("h"), match.group("m"), match.group("s"), match.group("ms"))
        end_sec = _vtt_to_seconds(match.group("eh"), match.group("em"), match.group("es"), match.group("ems"))
        i += 1
        cue_lines: list[str] = []
        while i < len(lines) and lines[i].strip():
            cleaned = _TAG_RE.sub("", lines[i])
            cleaned = html.unescape(cleaned).strip()
            if cleaned:
                cue_lines.append(cleaned)
            i += 1
        text = _MULTI_SPACE_RE.sub(" ", " ".join(cue_lines)).strip()
        if text:
            segments.append(
                TranscriptSegment(
                    start_sec=round(start_sec, 2),
                    duration_sec=round(max(0.0, end_sec - start_sec), 2),
                    text=text,
                )
            )
    return deduplicate_rolling_segments(segments)


def deduplicate_rolling_segments(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Remove duplicate or subset lines common in YouTube rolling auto-generated captions."""
    cleaned: list[TranscriptSegment] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if cleaned:
            prev = cleaned[-1]
            if text == prev.text:
                continue
            # YouTube auto-captions often emit a partial line then repeat it with more words
            if text.startswith(prev.text) and abs(seg.start_sec - prev.start_sec) <= 4.0:
                cleaned[-1] = TranscriptSegment(
                    start_sec=prev.start_sec,
                    duration_sec=max(prev.duration_sec, seg.duration_sec),
                    text=text,
                )
                continue
            if prev.text.endswith(text) and abs(seg.start_sec - prev.start_sec) <= 2.5:
                continue
        cleaned.append(seg)
    return cleaned


def compute_transcript_hash(segments: list[TranscriptSegment]) -> str:
    """Compute stable SHA-256 hash over normalized transcript content."""
    h = hashlib.sha256()
    for seg in segments:
        h.update(f"{seg.start_sec:.2f}:{seg.text}\n".encode("utf-8"))
    return h.hexdigest()


def _format_upload_date(raw_date: str | None) -> str:
    if not raw_date:
        return ""
    raw = str(raw_date).strip()
    if len(raw) == 8 and raw.isdigit():
        return f"{raw[:4]}-{raw[4:6]}-{raw[6:8]}"
    return raw


def _metadata_from_info_json(
    info: dict[str, Any],
    playlist_id: str | None = None,
    playlist_title: str | None = None,
) -> VideoMetadata:
    chapters = [
        VideoChapter(
            title=str(ch.get("title") or "").strip(),
            start_time=float(ch.get("start_time") or 0.0),
            end_time=float(ch.get("end_time") or 0.0),
        )
        for ch in (info.get("chapters") or [])
        if ch
    ]
    video_id = str(info.get("id") or "")
    return VideoMetadata(
        video_id=video_id,
        url=str(info.get("webpage_url") or f"https://www.youtube.com/watch?v={video_id}"),
        title=str(info.get("title") or video_id),
        channel=str(info.get("channel") or info.get("uploader") or "Unknown Channel"),
        channel_url=str(info.get("channel_url") or info.get("uploader_url") or ""),
        duration_sec=int(info.get("duration") or 0),
        upload_date=_format_upload_date(info.get("upload_date")),
        description=str(info.get("description") or ""),
        chapters=chapters,
        tags=[str(t) for t in (info.get("tags") or [])],
        language=str(info.get("language") or "en"),
        playlist_id=playlist_id,
        playlist_title=playlist_title,
    )


def _fetch_via_youtube_transcript_api(video_id: str) -> TranscriptResult | None:
    """Fallback transcript retrieval using youtube-transcript-api >= 1.2 instance API."""
    ytt_api = YouTubeTranscriptApi()
    try:
        transcript_list = ytt_api.list(video_id)
    except Exception:
        return None

    chosen = None
    is_auto = False
    for finder, auto_flag in [
        (lambda tl: tl.find_manually_created_transcript(["en", "en-US", "en-GB"]), False),
        (lambda tl: tl.find_generated_transcript(["en", "en-US", "en-GB"]), True),
    ]:
        try:
            chosen = finder(transcript_list)
            is_auto = auto_flag
            break
        except Exception:
            continue

    if chosen is None:
        # Take first available native-language transcript if no English exists
        available = list(transcript_list)
        if not available:
            return None
        chosen = available[0]
        is_auto = bool(getattr(chosen, "is_generated", False))

    raw_items = chosen.fetch().to_raw_data()
    segments = [
        TranscriptSegment(
            start_sec=round(float(item.get("start", 0.0)), 2),
            duration_sec=round(float(item.get("duration", 0.0)), 2),
            text=_MULTI_SPACE_RE.sub(" ", html.unescape(str(item.get("text", "")))).strip(),
        )
        for item in raw_items
        if str(item.get("text", "")).strip()
    ]
    segments = deduplicate_rolling_segments(segments)
    if not segments:
        return None

    return TranscriptResult(
        video_id=video_id,
        language=str(getattr(chosen, "language_code", "en") or "en"),
        source="youtube-transcript-api",
        is_auto_generated=is_auto,
        segments=segments,
        content_hash=compute_transcript_hash(segments),
    )


def _pick_subtitle_file(video_cache_dir: Path, video_id: str, info: dict[str, Any]) -> tuple[Path, str, bool] | None:
    """Choose best downloaded subtitle file (prefer manual English, json3 over vtt)."""
    manual_langs = set((info.get("subtitles") or {}).keys())
    candidates = sorted(video_cache_dir.glob(f"{video_id}.*.json3")) + sorted(
        video_cache_dir.glob(f"{video_id}.*.vtt")
    )
    if not candidates:
        return None

    def score(path: Path) -> tuple[int, int, int]:
        parts = path.name.split(".")
        lang = parts[-2] if len(parts) >= 3 else "en"
        ext = parts[-1]
        is_manual = 1 if lang in manual_langs else 0
        is_en = 1 if lang.lower().startswith("en") else 0
        is_json3 = 1 if ext == "json3" else 0
        return (is_manual, is_en, is_json3)

    best = max(candidates, key=score)
    parts = best.name.split(".")
    lang = parts[-2] if len(parts) >= 3 else "en"
    is_auto = lang not in manual_langs
    return best, lang, is_auto


async def fetch_metadata_and_transcript(
    video_id: str,
    url: str,
    settings: Settings,
    playlist_id: str | None = None,
    playlist_title: str | None = None,
    force_refresh: bool = False,
) -> tuple[VideoMetadata, TranscriptResult | None]:
    """Fetch video metadata and available captions, caching artifacts locally."""
    video_cache_dir = settings.cache_dir / video_id
    video_cache_dir.mkdir(parents=True, exist_ok=True)
    meta_cache = video_cache_dir / "metadata.json"
    transcript_cache = video_cache_dir / "transcript.json"

    if not force_refresh and meta_cache.exists() and transcript_cache.exists():
        meta = VideoMetadata.model_validate_json(meta_cache.read_text(encoding="utf-8"))
        tr = TranscriptResult.model_validate_json(transcript_cache.read_text(encoding="utf-8"))
        return meta, tr

    if settings.subtitle_sleep_seconds > 0:
        jitter = random.uniform(0.0, 1.0)
        await asyncio.sleep(settings.subtitle_sleep_seconds + jitter)

    base_cmd = resolve_ytdlp_cmd()
    out_tmpl = str(video_cache_dir / "%(id)s.%(ext)s")
    cmd = [
        *base_cmd,
        "--skip-download",
        "--write-subs",
        "--write-auto-subs",
        "--sub-langs",
        "en.*,en,orig",
        "--sub-format",
        "json3/vtt",
        "--write-info-json",
        "--no-warnings",
        "--output",
        out_tmpl,
    ]
    if settings.ytdlp_cookies_from_browser:
        cmd.extend(["--cookies-from-browser", settings.ytdlp_cookies_from_browser])
    cmd.append(url)

    rc, _, stderr = await run_subprocess(cmd)
    info_file = video_cache_dir / f"{video_id}.info.json"
    if info_file.exists():
        info = json.loads(info_file.read_text(encoding="utf-8"))
        metadata = _metadata_from_info_json(info, playlist_id=playlist_id, playlist_title=playlist_title)
    elif rc != 0:
        raise RuntimeError(f"yt-dlp metadata fetch failed for {video_id}: {stderr.strip()}")
    else:
        info = {}
        metadata = VideoMetadata(
            video_id=video_id,
            url=url,
            title=video_id,
            playlist_id=playlist_id,
            playlist_title=playlist_title,
        )

    meta_cache.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")

    transcript: TranscriptResult | None = None
    picked = _pick_subtitle_file(video_cache_dir, video_id, info)
    if picked is not None:
        sub_path, lang, is_auto = picked
        raw_sub = sub_path.read_text(encoding="utf-8", errors="replace")
        segments = (
            parse_json3_subtitles(raw_sub)
            if sub_path.suffix == ".json3"
            else parse_vtt_subtitles(raw_sub)
        )
        if segments:
            transcript = TranscriptResult(
                video_id=video_id,
                language=lang,
                source="yt-dlp-auto" if is_auto else "yt-dlp-manual",
                is_auto_generated=is_auto,
                segments=segments,
                content_hash=compute_transcript_hash(segments),
            )

    if transcript is None:
        transcript = await asyncio.to_thread(_fetch_via_youtube_transcript_api, video_id)

    if transcript is not None:
        transcript_cache.write_text(transcript.model_dump_json(indent=2), encoding="utf-8")

    return metadata, transcript
