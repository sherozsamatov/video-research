"""Two-tier speech-to-text fallback when YouTube captions are unavailable."""

from __future__ import annotations

import asyncio
import shutil
from pathlib import Path

from openai import AsyncOpenAI

from vresearch.config import Settings
from vresearch.db import StateDB
from vresearch.ingest import compute_transcript_hash, resolve_ytdlp_cmd, run_subprocess
from vresearch.models import TranscriptResult, TranscriptSegment


_GROQ_MAX_BYTES = 90 * 1024 * 1024  # Safe margin under Groq's 100 MB cap


async def download_audio_mp3(video_id: str, url: str, settings: Settings) -> Path:
    """Download compact 64 kbps MP3 audio via yt-dlp + ffmpeg."""
    settings.audio_dir.mkdir(parents=True, exist_ok=True)
    target = settings.audio_dir / f"{video_id}.mp3"
    if target.exists() and target.stat().st_size > 0:
        return target

    base_cmd = resolve_ytdlp_cmd()
    out_tmpl = str(settings.audio_dir / f"{video_id}.%(ext)s")
    cmd = [
        *base_cmd,
        "-x",
        "--audio-format",
        "mp3",
        "--audio-quality",
        "64K",
        "--no-warnings",
        "--output",
        out_tmpl,
    ]
    if settings.ytdlp_cookies_from_browser:
        cmd.extend(["--cookies-from-browser", settings.ytdlp_cookies_from_browser])
    cmd.append(url)

    rc, _, stderr = await run_subprocess(cmd)
    if rc != 0 or not target.exists():
        raise RuntimeError(f"Audio download failed for {video_id}: {stderr.strip()}")
    return target


async def _split_audio_if_large(audio_path: Path, segment_seconds: int = 7200) -> list[tuple[Path, float]]:
    """Split oversized audio files (>90 MB) into chunks with start offsets in seconds."""
    if audio_path.stat().st_size <= _GROQ_MAX_BYTES:
        return [(audio_path, 0.0)]

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("ffmpeg is required to split audio files exceeding 90 MB for Groq Whisper.")

    chunk_dir = audio_path.parent / f"{audio_path.stem}_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(chunk_dir / "part_%03d.mp3")
    cmd = [
        ffmpeg,
        "-y",
        "-i",
        str(audio_path),
        "-f",
        "segment",
        "-segment_time",
        str(segment_seconds),
        "-c",
        "copy",
        pattern,
    ]
    rc, _, stderr = await run_subprocess(cmd)
    if rc != 0:
        raise RuntimeError(f"ffmpeg audio split failed: {stderr.strip()}")

    parts = sorted(chunk_dir.glob("part_*.mp3"))
    return [(part, idx * float(segment_seconds)) for idx, part in enumerate(parts)]


async def transcribe_with_groq(
    audio_path: Path,
    video_id: str,
    settings: Settings,
) -> TranscriptResult:
    """Transcribe audio using Groq's whisper-large-v3-turbo endpoint."""
    client = AsyncOpenAI(
        api_key=settings.groq_api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    chunks = await _split_audio_if_large(audio_path)
    segments: list[TranscriptSegment] = []
    detected_lang = "en"

    for part_path, offset_sec in chunks:
        with part_path.open("rb") as fh:
            resp = await client.audio.transcriptions.create(
                model="whisper-large-v3-turbo",
                file=fh,
                response_format="verbose_json",
            )
        lang = getattr(resp, "language", None)
        if lang:
            detected_lang = str(lang)
        raw_segs = getattr(resp, "segments", None) or []
        if raw_segs:
            for seg in raw_segs:
                start = float(seg.get("start", 0.0) if isinstance(seg, dict) else getattr(seg, "start", 0.0))
                end = float(seg.get("end", start) if isinstance(seg, dict) else getattr(seg, "end", start))
                text = str(seg.get("text", "") if isinstance(seg, dict) else getattr(seg, "text", "")).strip()
                if text:
                    segments.append(
                        TranscriptSegment(
                            start_sec=round(offset_sec + start, 2),
                            duration_sec=round(max(0.0, end - start), 2),
                            text=text,
                        )
                    )
        elif getattr(resp, "text", "").strip():
            segments.append(
                TranscriptSegment(
                    start_sec=round(offset_sec, 2),
                    duration_sec=0.0,
                    text=str(resp.text).strip(),
                )
            )

    return TranscriptResult(
        video_id=video_id,
        language=detected_lang,
        source="groq-whisper",
        is_auto_generated=True,
        segments=segments,
        content_hash=compute_transcript_hash(segments),
    )


def _transcribe_local_sync(
    audio_path: Path,
    video_id: str,
    model_name: str,
    device: str,
    compute_type: str,
) -> TranscriptResult:
    """Run local faster-whisper sequentially with Silero VAD (safe on 4 GB VRAM)."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "Local faster-whisper fallback requested, but 'faster-whisper' is not installed. "
            "Install it via `uv pip install -e '.[local-whisper]'` or set GROQ_API_KEY."
        ) from exc

    resolved_device = "cuda" if device == "auto" else device
    try:
        model = WhisperModel(model_name, device=resolved_device, compute_type=compute_type)
        seg_iter, info = model.transcribe(str(audio_path), vad_filter=True)
        seg_list = list(seg_iter)
    except Exception:
        if resolved_device != "cpu":
            # Graceful fallback if CUDA 12 / cuDNN 9 DLLs are missing on Windows PATH
            model = WhisperModel(model_name, device="cpu", compute_type="int8")
            seg_iter, info = model.transcribe(str(audio_path), vad_filter=True)
            seg_list = list(seg_iter)
        else:
            raise

    segments = [
        TranscriptSegment(
            start_sec=round(float(s.start), 2),
            duration_sec=round(max(0.0, float(s.end) - float(s.start)), 2),
            text=s.text.strip(),
        )
        for s in seg_list
        if s.text.strip()
    ]
    return TranscriptResult(
        video_id=video_id,
        language=str(getattr(info, "language", "en") or "en"),
        source="faster-whisper",
        is_auto_generated=True,
        segments=segments,
        content_hash=compute_transcript_hash(segments),
    )


async def transcribe_missing_captions(
    video_id: str,
    url: str,
    duration_sec: int,
    settings: Settings,
    db: StateDB,
) -> TranscriptResult:
    """Download audio and transcribe via Groq free tier first, then local faster-whisper."""
    audio_path = await download_audio_mp3(video_id, url, settings)
    transcript_cache = settings.cache_dir / video_id / "transcript.json"

    used_today = await db.get_groq_audio_seconds_today()
    estimated_sec = max(duration_sec, 60)
    use_groq = bool(settings.groq_api_key) and (
        used_today + estimated_sec <= settings.groq_whisper_daily_seconds_limit
    )

    result: TranscriptResult | None = None
    if use_groq:
        try:
            result = await transcribe_with_groq(audio_path, video_id, settings)
            await db.add_groq_audio_seconds_today(estimated_sec)
        except Exception:
            result = None

    if result is None:
        result = await asyncio.to_thread(
            _transcribe_local_sync,
            audio_path,
            video_id,
            settings.local_whisper_model,
            settings.local_whisper_device,
            settings.local_whisper_compute_type,
        )

    transcript_cache.parent.mkdir(parents=True, exist_ok=True)
    transcript_cache.write_text(result.model_dump_json(indent=2), encoding="utf-8")
    return result
