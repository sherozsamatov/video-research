"""Pydantic data models for ingestion, analysis, synthesis, and Obsidian output."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, Field


EpistemicCategory = Literal[
    "fact",
    "creator_experience",
    "creator_opinion",
    "ai_risk_note",
]

RiskKind = Literal[
    "outdated_info",
    "unsupported_claim",
    "survivorship_bias",
    "hidden_cost",
    "contradiction",
    "platform_risk",
]


def format_timestamp(seconds: int | float) -> str:
    """Format seconds into HH:MM:SS or MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def build_timestamp_url(video_id: str, seconds: int | float) -> str:
    """Create a direct YouTube timestamp link."""
    t = max(0, int(seconds))
    return f"https://www.youtube.com/watch?v={video_id}&t={t}s"


class VideoChapter(BaseModel):
    title: str
    start_time: float
    end_time: float


class TranscriptSegment(BaseModel):
    start_sec: float
    duration_sec: float = 0.0
    text: str


class VideoMetadata(BaseModel):
    video_id: str
    url: str
    title: str
    channel: str = "Unknown Channel"
    channel_url: str = ""
    duration_sec: int = 0
    upload_date: str = ""
    description: str = ""
    chapters: list[VideoChapter] = Field(default_factory=list)
    tags: list[str] = Field(default_factory=list)
    language: str = "en"
    playlist_id: str | None = None
    playlist_title: str | None = None


class TranscriptResult(BaseModel):
    video_id: str
    language: str = "en"
    source: Literal[
        "yt-dlp-manual",
        "yt-dlp-auto",
        "youtube-transcript-api",
        "groq-whisper",
        "faster-whisper",
    ]
    is_auto_generated: bool = False
    segments: list[TranscriptSegment] = Field(default_factory=list)
    content_hash: str = ""


class TranscriptChunk(BaseModel):
    chunk_index: int
    total_chunks: int
    start_sec: int
    end_sec: int
    chapter_titles: list[str] = Field(default_factory=list)
    formatted_text: str
    estimated_tokens: int


class EpistemicClaim(BaseModel):
    claim: str = Field(description="Concise statement of the factual point, anecdote, opinion, or critical observation.")
    category: EpistemicCategory = Field(
        description="Must distinguish 'fact' (verifiable mechanism/data), 'creator_experience' (personal anecdote/result), 'creator_opinion' (subjective advice/prediction), or 'ai_risk_note' (AI critical caveat)."
    )
    timestamp_sec: int = Field(description="Whole-second timestamp from the transcript where this is discussed.")
    evidence_quote: str = Field(default="", description="Short verbatim phrase from transcript supporting this entry.")
    verification_note: str = Field(default="", description="Populated by deterministic post-LLM verifier if needed.")


class TopicSection(BaseModel):
    topic: str = Field(description="Topic or sub-section title.")
    summary: str = Field(description="Detailed explanation of what the video actually teaches on this topic.")
    key_points: list[str] = Field(default_factory=list, description="Specific details, nuances, metrics, or examples.")
    timestamp_sec: int = Field(description="Start timestamp in seconds for this topic.")


class StepByStepPlaybook(BaseModel):
    title: str = Field(description="Name of the workflow, checklist, or tutorial.")
    goal: str = Field(description="What executing this workflow accomplishes.")
    prerequisites: list[str] = Field(default_factory=list)
    steps: list[str] = Field(default_factory=list, description="Ordered, concrete, actionable steps.")
    timestamp_sec: int = Field(description="Start timestamp in seconds where instructions begin.")


class ToolResource(BaseModel):
    name: str = Field(description="Tool, platform, website, API, or resource name.")
    category: str = Field(description="e.g., E-Commerce, AI Automation, Analytics, Marketing, Payments, Hosting.")
    purpose: str = Field(description="How the video uses or recommends it.")
    pricing_note: str = Field(default="", description="Any cost/free-tier mention from the video, if stated.")
    url_mentioned: str = Field(default="", description="Explicit URL if mentioned in transcript or description.")
    timestamp_sec: int = Field(description="Timestamp in seconds when mentioned.")
    verified_in_source: bool = Field(default=True, description="Set by deterministic verifier against transcript/description.")


class CaseStudy(BaseModel):
    title: str = Field(description="Short title of the example or case study.")
    subject: str = Field(description="Business, product, niche, or creator examined.")
    outcome: str = Field(description="Reported results or takeaways.")
    context_type: Literal["creator_experience", "third_party_case_study", "hypothetical_example"]
    key_numbers: list[str] = Field(default_factory=list, description="Specific figures/metrics cited in video.")
    timestamp_sec: int = Field(description="Timestamp in seconds.")


class TimestampHighlight(BaseModel):
    timestamp_sec: int = Field(description="Timestamp in seconds.")
    label: str = Field(description="Short title of the moment.")
    description: str = Field(description="Why this timestamp is worth revisiting.")


class RiskOrCritique(BaseModel):
    issue: str = Field(description="Concise summary of the limitation, outdated info, contradiction, or questionable advice.")
    severity: Literal["high", "medium", "low"]
    kind: RiskKind
    explanation: str = Field(description="Why this claim warrants caution, verification, or updating.")
    timestamp_sec: int | None = Field(default=None, description="Relevant timestamp in seconds if tied to a specific segment.")


class LLMVideoAnalysis(BaseModel):
    """Structured extraction schema returned by LLM for a video or consolidated chunks."""

    executive_summary: str = Field(description="Comprehensive 2-4 paragraph executive summary faithful to actual video content.")
    main_ideas: list[str] = Field(description="Core takeaways and mental models presented.")
    topic_breakdown: list[TopicSection] = Field(default_factory=list)
    playbooks: list[StepByStepPlaybook] = Field(default_factory=list)
    tools_and_resources: list[ToolResource] = Field(default_factory=list)
    case_studies: list[CaseStudy] = Field(default_factory=list)
    important_timestamps: list[TimestampHighlight] = Field(default_factory=list)
    claims_and_evidence: list[EpistemicClaim] = Field(default_factory=list)
    limitations_and_risks: list[RiskOrCritique] = Field(default_factory=list)
    actionable_takeaways: list[str] = Field(default_factory=list, description="Practical lessons and immediate next actions.")
    topics: list[str] = Field(default_factory=list, description="3 to 6 high-level normalized topic tags (e.g., AI Automation, Digital Products).")
    business_models: list[str] = Field(default_factory=list, description="Applicable online business models discussed (e.g., Micro-SaaS, Content Marketing).")


class LLMChunkExtraction(BaseModel):
    """Intermediate structured extraction schema for one chunk of a long video."""

    chunk_summary: str = Field(description="Detailed summary of this segment preserving key context for downstream merging.")
    running_context_update: str = Field(description="1-2 sentence state carry-over summarizing concepts/entities introduced so far.")
    main_ideas: list[str] = Field(default_factory=list)
    topic_breakdown: list[TopicSection] = Field(default_factory=list)
    playbooks: list[StepByStepPlaybook] = Field(default_factory=list)
    tools_and_resources: list[ToolResource] = Field(default_factory=list)
    case_studies: list[CaseStudy] = Field(default_factory=list)
    important_timestamps: list[TimestampHighlight] = Field(default_factory=list)
    claims_and_evidence: list[EpistemicClaim] = Field(default_factory=list)
    limitations_and_risks: list[RiskOrCritique] = Field(default_factory=list)
    topics: list[str] = Field(default_factory=list)
    business_models: list[str] = Field(default_factory=list)


class VideoReport(LLMVideoAnalysis):
    """Full verified report combining metadata, transcript provenance, and LLM extraction."""

    video_id: str
    url: str
    title: str
    channel: str
    channel_url: str = ""
    duration_sec: int = 0
    upload_date: str = ""
    playlist_name: str = ""
    language_original: str = "en"
    transcript_source: str = ""
    is_auto_captions: bool = False
    model_used: str = ""
    analyzed_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    verification_warnings: list[str] = Field(default_factory=list)


class VideoCitation(BaseModel):
    video_id: str
    video_title: str
    channel: str
    timestamp_sec: int
    note: str = ""


class ConsensusTheme(BaseModel):
    theme: str
    summary: str
    frequency_count: int = Field(description="Number of videos supporting or discussing this theme.")
    key_takeaways: list[str] = Field(default_factory=list)
    citations: list[VideoCitation] = Field(default_factory=list)


class ContradictionItem(BaseModel):
    topic: str
    position_a: str
    position_a_citations: list[VideoCitation] = Field(default_factory=list)
    position_b: str
    position_b_citations: list[VideoCitation] = Field(default_factory=list)
    synthesis_assessment: str = Field(description="AI assessment explaining context differences, trade-offs, or which advice is better supported.")


class ComplementaryStrategy(BaseModel):
    title: str
    description: str
    combined_components: list[str] = Field(default_factory=list)
    citations: list[VideoCitation] = Field(default_factory=list)


class MinorityInsight(BaseModel):
    insight: str
    why_valuable: str
    caveats: str = ""
    citations: list[VideoCitation] = Field(default_factory=list)


class ConsolidatedToolEntry(BaseModel):
    canonical_name: str
    aliases: list[str] = Field(default_factory=list)
    category: str
    summary: str
    mentioned_count: int = 1
    citations: list[VideoCitation] = Field(default_factory=list)


class ConsolidatedPlaybook(BaseModel):
    title: str
    goal: str
    merged_steps: list[str] = Field(default_factory=list)
    caveats: list[str] = Field(default_factory=list)
    citations: list[VideoCitation] = Field(default_factory=list)


class TopicClusterSummary(BaseModel):
    topic_name: str
    overview: str
    video_ids: list[str] = Field(default_factory=list)
    key_takeaways: list[str] = Field(default_factory=list)


class LLMConsolidatedAnalysis(BaseModel):
    """Structured cross-video research synthesis schema returned by LLM."""

    executive_overview: str
    recurring_themes: list[ConsensusTheme] = Field(default_factory=list)
    agreements_and_contradictions: list[ContradictionItem] = Field(default_factory=list)
    complementary_strategies: list[ComplementaryStrategy] = Field(default_factory=list)
    hidden_gem_minority_insights: list[MinorityInsight] = Field(
        default_factory=list,
        description="High-value tactical insights appearing in only 1 or 2 videos that would be lost in majority-only summaries.",
    )
    master_tool_directory: list[ConsolidatedToolEntry] = Field(default_factory=list)
    consolidated_playbooks: list[ConsolidatedPlaybook] = Field(default_factory=list)
    outdated_or_questionable_patterns: list[RiskOrCritique] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    topic_clusters: list[TopicClusterSummary] = Field(default_factory=list)


class ConsolidatedReport(LLMConsolidatedAnalysis):
    """Full persisted consolidated research report."""

    batch_name: str
    video_count: int
    model_used: str = ""
    generated_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    included_video_ids: list[str] = Field(default_factory=list)
