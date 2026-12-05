"""Pass 2 cross-video synthesis with hierarchical clustering and citation verification."""

from __future__ import annotations

import json

from vresearch.analyzer import StructuredGenerator
from vresearch.config import Settings
from vresearch.models import (
    ConsolidatedReport,
    LLMConsolidatedAnalysis,
    VideoCitation,
    VideoReport,
    format_timestamp,
)
from vresearch.segmenter import estimate_tokens


SYNTHESIS_SYSTEM_PROMPT = """You are an elite business intelligence analyst synthesizing research across multiple YouTube videos into an actionable knowledge base for launching an online business.

STRICT SYNTHESIS REQUIREMENTS:
1. Base every finding strictly on the supplied structured VideoReport digests. NEVER invent citations or combine contradictory claims silently.
2. Separate consensus from minority gold:
   - `recurring_themes`: common frameworks & strategies across multiple creators (accurate `frequency_count`).
   - `agreements_and_contradictions`: explicitly contrast opposing views (`position_a` vs `position_b`) with `synthesis_assessment`.
   - `complementary_strategies`: show how methods/tools from different creators reinforce one another.
   - `hidden_gem_minority_insights`: surface high-signal, non-obvious tactics appearing in ONLY 1 or 2 videos so valuable edge strategies are never drowned out by consensus!
3. Canonicalize tools in `master_tool_directory` (e.g., merge "GHL" and "Go High Level" into canonical_name "GoHighLevel" with `aliases`).
4. Produce deduplicated `consolidated_playbooks` combining the strongest steps and explicit caveats.
5. Flag `outdated_or_questionable_patterns` observed across creators.
6. Every `VideoCitation` MUST use the exact `video_id`, `video_title`, `channel`, and valid `timestamp_sec` from the source digests."""


CLUSTER_MERGE_SYSTEM_PROMPT = """You are performing the final master synthesis over multiple intermediate cluster reports covering a large collection of YouTube videos.
Merge recurring themes (summing evidence accurately), preserve contradictions across clusters, retain the strongest rare 1-2 video `hidden_gem_minority_insights`, canonicalize tools across all clusters, and preserve exact `VideoCitation` references."""


def _compact_video_digest(report: VideoReport) -> dict:
    """Create a token-efficient structured digest for cross-video synthesis."""
    return {
        "video_id": report.video_id,
        "title": report.title,
        "channel": report.channel,
        "duration_sec": report.duration_sec,
        "duration": format_timestamp(report.duration_sec),
        "upload_date": report.upload_date,
        "topics": report.topics,
        "business_models": report.business_models,
        "executive_summary": report.executive_summary,
        "main_ideas": report.main_ideas,
        "playbooks": [p.model_dump() for p in report.playbooks],
        "tools_and_resources": [t.model_dump() for t in report.tools_and_resources],
        "case_studies": [c.model_dump() for c in report.case_studies],
        "claims_and_evidence": [cl.model_dump() for cl in report.claims_and_evidence],
        "limitations_and_risks": [r.model_dump() for r in report.limitations_and_risks],
        "actionable_takeaways": report.actionable_takeaways,
    }


def _verify_synthesis_citations(
    analysis: LLMConsolidatedAnalysis,
    reports: list[VideoReport],
) -> LLMConsolidatedAnalysis:
    """Filter hallucinated video IDs and clamp timestamps to valid video durations."""
    by_id = {r.video_id: r for r in reports}

    def clean_citations(cits: list[VideoCitation]) -> list[VideoCitation]:
        valid: list[VideoCitation] = []
        for c in cits:
            src = by_id.get(c.video_id)
            if not src:
                continue
            ts = max(0, c.timestamp_sec)
            if src.duration_sec > 0:
                ts = min(ts, src.duration_sec)
            valid.append(
                VideoCitation(
                    video_id=src.video_id,
                    video_title=src.title,
                    channel=src.channel,
                    timestamp_sec=ts,
                    note=c.note,
                )
            )
        return valid

    for theme in analysis.recurring_themes:
        theme.citations = clean_citations(theme.citations)
    for contra in analysis.agreements_and_contradictions:
        contra.position_a_citations = clean_citations(contra.position_a_citations)
        contra.position_b_citations = clean_citations(contra.position_b_citations)
    for comp in analysis.complementary_strategies:
        comp.citations = clean_citations(comp.citations)
    for gem in analysis.hidden_gem_minority_insights:
        gem.citations = clean_citations(gem.citations)
    for tool in analysis.master_tool_directory:
        tool.citations = clean_citations(tool.citations)
    for pb in analysis.consolidated_playbooks:
        pb.citations = clean_citations(pb.citations)
    for cluster in analysis.topic_clusters:
        cluster.video_ids = [vid for vid in cluster.video_ids if vid in by_id]

    return analysis


def _partition_digests_by_tokens(digests: list[dict], max_tokens: int) -> list[list[dict]]:
    """Group video digests into batches staying safely below max_tokens."""
    batches: list[list[dict]] = []
    cur_batch: list[dict] = []
    cur_tokens = 0

    for digest in digests:
        d_tok = estimate_tokens(json.dumps(digest, ensure_ascii=False))
        if cur_batch and (cur_tokens + d_tok > max_tokens):
            batches.append(cur_batch)
            cur_batch = [digest]
            cur_tokens = d_tok
        else:
            cur_batch.append(digest)
            cur_tokens += d_tok
    if cur_batch:
        batches.append(cur_batch)
    return batches


async def synthesize_batch(
    batch_name: str,
    reports: list[VideoReport],
    llm: StructuredGenerator,
    settings: Settings,
) -> ConsolidatedReport:
    """Synthesize multiple VideoReports into a ConsolidatedReport (1-pass or hierarchical)."""
    if not reports:
        raise ValueError(f"No analyzed VideoReports found for batch '{batch_name}'.")

    digests = [_compact_video_digest(r) for r in reports]
    payload_str = json.dumps(digests, ensure_ascii=False)
    total_tokens = estimate_tokens(payload_str)

    if total_tokens <= settings.synthesis_single_pass_token_limit:
        user_prompt = (
            f"Batch Name: {batch_name}\n"
            f"Total Videos: {len(reports)}\n\n"
            f"=== STRUCTURED VIDEO DIGESTS ===\n{payload_str}"
        )
        raw_analysis, model_used = await llm.generate_structured(
            settings.synthesis_model,
            SYNTHESIS_SYSTEM_PROMPT,
            user_prompt,
            LLMConsolidatedAnalysis,
        )
    else:
        # Hierarchical two-stage synthesis for large (100-500+) video collections
        cluster_limit = max(30_000, int(settings.synthesis_single_pass_token_limit * 0.7))
        groups = _partition_digests_by_tokens(digests, cluster_limit)
        sub_analyses: list[dict] = []
        last_model = settings.synthesis_model

        for idx, group in enumerate(groups, start=1):
            group_json = json.dumps(group, ensure_ascii=False)
            sub_prompt = (
                f"Batch Name: {batch_name} (Cluster {idx}/{len(groups)})\n"
                f"Videos in Cluster: {len(group)}\n\n"
                f"=== STRUCTURED VIDEO DIGESTS ===\n{group_json}"
            )
            sub_res, last_model = await llm.generate_structured(
                settings.synthesis_model,
                SYNTHESIS_SYSTEM_PROMPT,
                sub_prompt,
                LLMConsolidatedAnalysis,
            )
            sub_analyses.append(sub_res.model_dump())

        master_prompt = (
            f"Batch Name: {batch_name}\n"
            f"Total Videos Across All Clusters: {len(reports)}\n"
            f"Cluster Count: {len(groups)}\n\n"
            f"=== INTERMEDIATE CLUSTER SYNTHESES ===\n{json.dumps(sub_analyses, ensure_ascii=False)}"
        )
        raw_analysis, model_used = await llm.generate_structured(
            settings.synthesis_model,
            CLUSTER_MERGE_SYSTEM_PROMPT,
            master_prompt,
            LLMConsolidatedAnalysis,
        )
        model_used = model_used or last_model

    verified = _verify_synthesis_citations(raw_analysis, reports)
    return ConsolidatedReport(
        **verified.model_dump(),
        batch_name=batch_name,
        video_count=len(reports),
        model_used=model_used,
        included_video_ids=[r.video_id for r in reports],
    )
