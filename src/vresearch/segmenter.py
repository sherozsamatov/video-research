"""Token estimation, paragraph grouping, and overlap-aware transcript segmentation."""

from __future__ import annotations

import tiktoken

from vresearch.config import Settings
from vresearch.models import (
    TranscriptChunk,
    TranscriptResult,
    TranscriptSegment,
    VideoMetadata,
    format_timestamp,
)


_ENCODER = None


def estimate_tokens(text: str) -> int:
    """Estimate token count using tiktoken cl100k_base with safe fallback."""
    global _ENCODER
    if not text:
        return 0
    if _ENCODER is None:
        try:
            _ENCODER = tiktoken.get_encoding("cl100k_base")
        except Exception:
            _ENCODER = False
    if _ENCODER:
        return len(_ENCODER.encode(text))
    return max(1, len(text) // 4)


def coalesce_segments(
    segments: list[TranscriptSegment],
    max_window_sec: float = 20.0,
    max_chars: int = 420,
) -> list[TranscriptSegment]:
    """Merge tiny caption fragments into readable ~15-20s timestamped blocks."""
    if not segments:
        return []
    blocks: list[TranscriptSegment] = []
    cur_start = segments[0].start_sec
    cur_end = segments[0].start_sec + segments[0].duration_sec
    cur_texts: list[str] = []

    for seg in segments:
        candidate = " ".join([*cur_texts, seg.text]).strip()
        elapsed = seg.start_sec - cur_start
        if cur_texts and (elapsed >= max_window_sec or len(candidate) >= max_chars):
            blocks.append(
                TranscriptSegment(
                    start_sec=cur_start,
                    duration_sec=round(max(0.0, cur_end - cur_start), 2),
                    text=" ".join(cur_texts).strip(),
                )
            )
            cur_start = seg.start_sec
            cur_texts = [seg.text]
        else:
            cur_texts.append(seg.text)
        cur_end = max(cur_end, seg.start_sec + seg.duration_sec)

    if cur_texts:
        blocks.append(
            TranscriptSegment(
                start_sec=cur_start,
                duration_sec=round(max(0.0, cur_end - cur_start), 2),
                text=" ".join(cur_texts).strip(),
            )
        )
    return blocks


def format_timestamped_lines(segments: list[TranscriptSegment]) -> str:
    """Format coalesced segments as `[HH:MM:SS] text` lines."""
    blocks = coalesce_segments(segments)
    return "\n".join(f"[{format_timestamp(seg.start_sec)}] {seg.text}" for seg in blocks)


def _chapters_covering(
    metadata: VideoMetadata,
    start_sec: int,
    end_sec: int,
) -> list[str]:
    return [
        ch.title
        for ch in metadata.chapters
        if ch.end_time >= start_sec and ch.start_time <= end_sec and ch.title
    ]


def segment_transcript(
    metadata: VideoMetadata,
    transcript: TranscriptResult,
    settings: Settings,
) -> list[TranscriptChunk]:
    """Split long transcripts with overlap while keeping normal videos in a single pass."""
    blocks = coalesce_segments(transcript.segments)
    if not blocks:
        return []

    full_formatted = "\n".join(f"[{format_timestamp(b.start_sec)}] {b.text}" for b in blocks)
    full_tokens = estimate_tokens(full_formatted)
    last_sec = int(blocks[-1].start_sec + blocks[-1].duration_sec)
    duration = max(metadata.duration_sec, last_sec)

    if full_tokens <= settings.single_pass_token_limit:
        return [
            TranscriptChunk(
                chunk_index=0,
                total_chunks=1,
                start_sec=0,
                end_sec=duration,
                chapter_titles=[c.title for c in metadata.chapters if c.title],
                formatted_text=full_formatted,
                estimated_tokens=full_tokens,
            )
        ]

    # Build chunks up to chunk_target_tokens, advancing with overlap_seconds
    raw_windows: list[tuple[int, int, str, int]] = []
    idx = 0
    n = len(blocks)

    while idx < n:
        win_lines: list[str] = []
        win_tokens = 0
        start_idx = idx
        while idx < n:
            line = f"[{format_timestamp(blocks[idx].start_sec)}] {blocks[idx].text}"
            line_tok = estimate_tokens(line) + 1
            if win_lines and (win_tokens + line_tok > settings.chunk_target_tokens):
                break
            win_lines.append(line)
            win_tokens += line_tok
            idx += 1

        chunk_start = int(blocks[start_idx].start_sec)
        chunk_end = int(blocks[idx - 1].start_sec + blocks[idx - 1].duration_sec)
        raw_windows.append((chunk_start, chunk_end, "\n".join(win_lines), win_tokens))

        if idx >= n:
            break

        # Step back by overlap window to preserve continuity across boundaries
        overlap_floor = max(blocks[start_idx].start_sec + 1.0, blocks[idx - 1].start_sec - settings.chunk_overlap_seconds)
        rewind = idx
        while rewind > start_idx + 1 and blocks[rewind - 1].start_sec >= overlap_floor:
            rewind -= 1
        idx = rewind

    total = len(raw_windows)
    return [
        TranscriptChunk(
            chunk_index=i,
            total_chunks=total,
            start_sec=s,
            end_sec=e,
            chapter_titles=_chapters_covering(metadata, s, e),
            formatted_text=text,
            estimated_tokens=tok,
        )
        for i, (s, e, text, tok) in enumerate(raw_windows)
    ]
