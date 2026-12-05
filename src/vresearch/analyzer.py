"""Pass 1 per-video structured analysis, chunked map-reduce, and citation verification."""

from __future__ import annotations

import json
import re
from typing import Protocol

from vresearch.config import Settings
from vresearch.models import (
    LLMChunkExtraction,
    LLMVideoAnalysis,
    TranscriptChunk,
    TranscriptResult,
    VideoMetadata,
    VideoReport,
    format_timestamp,
)
from vresearch.segmenter import segment_transcript


class StructuredGenerator(Protocol):
    async def generate_structured(
        self,
        model_spec: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type,
    ) -> tuple: ...


PASS1_SYSTEM_PROMPT = """You are an expert business research analyst and technical auditor.
Analyze the provided YouTube video metadata and timestamped transcript thoroughly and accurately.

STRICT GROUNDING & EPISTEMIC RULES:
1. Rely strictly on the actual transcript and metadata provided. NEVER fabricate steps, metrics, URLs, or timestamps.
2. Output all analysis in clear, precise English even if the transcript is in another language.
3. Preserve completeness: capture concrete workflows, step-by-step instructions, pricing/cost mentions, tools, websites, resources, case studies, and nuances without flattening details into vague fluff.
4. Every timestamp_sec MUST be an exact whole-second integer matching the `[HH:MM:SS]` markers present in the transcript.
5. Under `claims_and_evidence`, strictly classify each major claim into one of:
   - `fact`: verifiable mechanism, technical fact, documented platform rule, or demonstrated action
   - `creator_experience`: personal anecdote or revenue/result claimed by the speaker
   - `creator_opinion`: subjective advice, recommendation, or prediction
   - `ai_risk_note`: critical audit remark highlighting gaps or caveats
6. Under `limitations_and_risks`, explicitly identify potentially outdated information (e.g., old platform fees/policies/AI capabilities), unsupported revenue claims, survivorship bias, hidden costs/ad spend omissions, or questionable advice.
7. Normalize `topics` (3-6 clean title-cased topics like "AI Automation", "E-Commerce", "Digital Products") and `business_models`."""


CHUNK_SYSTEM_PROMPT = """You are analyzing ONE segment of a long YouTube video transcript.
Extract all concrete concepts, steps, tools, case studies, timestamped claims, and potential risks from this segment without inventing facts or dropping specific details.
Update `running_context_update` concisely so subsequent segments retain continuity.
All `timestamp_sec` values MUST match the `[HH:MM:SS]` anchors inside this segment."""


MERGE_CHUNKS_SYSTEM_PROMPT = """You are consolidating structured extractions from consecutive segments of a single long YouTube video into one unified, deduplicated, comprehensive VideoReport.
Preserve all specific details, step-by-step instructions, tools, case studies, exact timestamps, epistemic labels, and risk critiques without losing minority nuances from later segments."""


def _build_metadata_header(metadata: VideoMetadata, transcript: TranscriptResult) -> str:
    chapters_str = (
        "\n".join(f"- [{format_timestamp(c.start_time)}] {c.title}" for c in metadata.chapters)
        if metadata.chapters
        else "None provided"
    )
    desc_excerpt = metadata.description[:2500]
    return (
        f"Title: {metadata.title}\n"
        f"Channel: {metadata.channel}\n"
        f"Video ID: {metadata.video_id}\n"
        f"URL: {metadata.url}\n"
        f"Duration: {format_timestamp(metadata.duration_sec)} ({metadata.duration_sec} seconds)\n"
        f"Upload Date: {metadata.upload_date or 'Unknown'}\n"
        f"Transcript Source: {transcript.source} (Language: {transcript.language}, Auto: {transcript.is_auto_generated})\n"
        f"Chapters:\n{chapters_str}\n\n"
        f"Description Excerpt:\n{desc_excerpt}\n"
    )


def _normalize_search_text(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def verify_video_report(
    analysis: LLMVideoAnalysis,
    metadata: VideoMetadata,
    transcript: TranscriptResult,
    model_used: str,
) -> VideoReport:
    """Deterministically verify timestamp bounds and tool grounding against source text."""
    warnings: list[str] = []
    max_sec = metadata.duration_sec
    if max_sec <= 0 and transcript.segments:
        last = transcript.segments[-1]
        max_sec = int(last.start_sec + last.duration_sec)

    def clamp_ts(ts: int | None, context: str) -> int | None:
        if ts is None:
            return None
        if ts < 0:
            warnings.append(f"Negative timestamp {ts}s clamped to 0s in {context}.")
            return 0
        if max_sec > 0 and ts > max_sec + 5:
            warnings.append(
                f"Out-of-bounds timestamp {ts}s (> video duration {max_sec}s) clamped in {context}."
            )
            return max_sec
        return ts

    for sec in analysis.topic_breakdown:
        sec.timestamp_sec = clamp_ts(sec.timestamp_sec, f"topic '{sec.topic}'") or 0
    for pb in analysis.playbooks:
        pb.timestamp_sec = clamp_ts(pb.timestamp_sec, f"playbook '{pb.title}'") or 0
    for cs in analysis.case_studies:
        cs.timestamp_sec = clamp_ts(cs.timestamp_sec, f"case study '{cs.title}'") or 0
    for hl in analysis.important_timestamps:
        hl.timestamp_sec = clamp_ts(hl.timestamp_sec, f"highlight '{hl.label}'") or 0
    for cl in analysis.claims_and_evidence:
        cl.timestamp_sec = clamp_ts(cl.timestamp_sec, "claim") or 0
    for risk in analysis.limitations_and_risks:
        if risk.timestamp_sec is not None:
            risk.timestamp_sec = clamp_ts(risk.timestamp_sec, f"risk '{risk.issue}'")

    corpus_raw = " ".join(
        [
            metadata.title,
            metadata.description,
            " ".join(seg.text for seg in transcript.segments),
        ]
    )
    corpus_norm = _normalize_search_text(corpus_raw)

    for tool in analysis.tools_and_resources:
        tool.timestamp_sec = clamp_ts(tool.timestamp_sec, f"tool '{tool.name}'") or 0
        tool_norm = _normalize_search_text(tool.name)
        tokens = [tok for tok in tool_norm.split() if len(tok) >= 3]
        found = bool(tool_norm and tool_norm in corpus_norm) or (
            bool(tokens) and all(tok in corpus_norm for tok in tokens)
        )
        tool.verified_in_source = found
        if not found:
            warnings.append(
                f"Tool '{tool.name}' did not match verbatim text in transcript/description (possible ASR spelling or inference)."
            )

    analysis.important_timestamps.sort(key=lambda item: item.timestamp_sec)

    return VideoReport(
        **analysis.model_dump(),
        video_id=metadata.video_id,
        url=metadata.url,
        title=metadata.title,
        channel=metadata.channel,
        channel_url=metadata.channel_url,
        duration_sec=max_sec,
        upload_date=metadata.upload_date,
        playlist_name=metadata.playlist_title or "",
        language_original=transcript.language,
        transcript_source=transcript.source,
        is_auto_captions=transcript.is_auto_generated,
        model_used=model_used,
        verification_warnings=warnings,
    )


async def analyze_video(
    metadata: VideoMetadata,
    transcript: TranscriptResult,
    llm: StructuredGenerator,
    settings: Settings,
) -> VideoReport:
    """Analyze a single video (single pass or rolling-context chunked map-reduce)."""
    chunks: list[TranscriptChunk] = segment_transcript(metadata, transcript, settings)
    if not chunks:
        raise ValueError(f"Video {metadata.video_id} has an empty transcript.")

    header = _build_metadata_header(metadata, transcript)

    if len(chunks) == 1:
        user_prompt = (
            f"{header}\n"
            f"=== TIMESTAMPED TRANSCRIPT ===\n"
            f"{chunks[0].formatted_text}"
        )
        analysis, model_used = await llm.generate_structured(
            settings.pass1_model,
            PASS1_SYSTEM_PROMPT,
            user_prompt,
            LLMVideoAnalysis,
        )
    else:
        rolling_context = "Start of video."
        chunk_results: list[dict] = []
        last_model = settings.pass1_model

        for ch in chunks:
            ch_label = f"Segment {ch.chunk_index + 1}/{ch.total_chunks} ({format_timestamp(ch.start_sec)} - {format_timestamp(ch.end_sec)})"
            ch_prompt = (
                f"{header}\n"
                f"Segment: {ch_label}\n"
                f"Chapters in segment: {', '.join(ch.chapter_titles) or 'N/A'}\n"
                f"Prior Context Carry-Over: {rolling_context}\n\n"
                f"=== SEGMENT TRANSCRIPT ===\n"
                f"{ch.formatted_text}"
            )
            extracted, last_model = await llm.generate_structured(
                settings.pass1_model,
                CHUNK_SYSTEM_PROMPT,
                ch_prompt,
                LLMChunkExtraction,
            )
            rolling_context = extracted.running_context_update or rolling_context
            chunk_results.append(extracted.model_dump())

        merge_prompt = (
            f"{header}\n"
            "Merge the following sequential segment extractions (note: adjacent segments overlap by ~5 minutes to preserve context; deduplicate overlapping points while keeping exact timestamps and unique details):\n\n"
            f"{json.dumps(chunk_results, ensure_ascii=False)}"
        )
        analysis, model_used = await llm.generate_structured(
            settings.pass1_model,
            MERGE_CHUNKS_SYSTEM_PROMPT,
            merge_prompt,
            LLMVideoAnalysis,
        )
        model_used = model_used or last_model

    report = verify_video_report(analysis, metadata, transcript, model_used)
    report_cache = settings.cache_dir / metadata.video_id / "report.json"
    report_cache.parent.mkdir(parents=True, exist_ok=True)
    report_cache.write_text(report.model_dump_json(indent=2), encoding="utf-8")
    return report
