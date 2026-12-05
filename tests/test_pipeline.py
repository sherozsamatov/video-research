"""Offline automated test suite for the vresearch pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TypeVar

import pymupdf
import pytest
import yaml
from pydantic import BaseModel

from vresearch.analyzer import analyze_video
from vresearch.config import Settings
from vresearch.db import StateDB
from vresearch.ingest import (
    expand_input_sources,
    extract_video_id,
    is_playlist_url,
    parse_json3_subtitles,
    parse_vtt_subtitles,
)
from vresearch.models import (
    CaseStudy,
    ComplementaryStrategy,
    ConsensusTheme,
    ConsolidatedPlaybook,
    ConsolidatedToolEntry,
    ContradictionItem,
    EpistemicClaim,
    LLMChunkExtraction,
    LLMConsolidatedAnalysis,
    LLMVideoAnalysis,
    MinorityInsight,
    RiskOrCritique,
    StepByStepPlaybook,
    TimestampHighlight,
    TopicClusterSummary,
    TopicSection,
    ToolResource,
    TranscriptResult,
    TranscriptSegment,
    VideoChapter,
    VideoCitation,
    VideoMetadata,
)
from vresearch.render import export_markdown_files_to_pdf, obsidian_markdown_to_html
from vresearch.segmenter import segment_transcript
from vresearch.synthesizer import synthesize_batch
from vresearch.vault import write_vault_knowledge_base, write_video_note


T = TypeVar("T", bound=BaseModel)


class MockLLM:
    """Deterministic fake LLM returning schema-valid Pydantic responses."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, str]] = []

    async def generate_structured(
        self,
        model_spec: str,
        system_prompt: str,
        user_prompt: str,
        schema_cls: type[T],
    ) -> tuple[T, str]:
        self.calls.append((schema_cls.__name__, user_prompt))

        if schema_cls is LLMChunkExtraction:
            return (
                LLMChunkExtraction(
                    chunk_summary="Segment teaches Shopify product validation using TikTok organic.",
                    running_context_update="Creator covered niche selection and Shopify setup.",
                    main_ideas=["Validate product demand before scaling paid ads"],
                    topic_breakdown=[
                        TopicSection(
                            topic="Validation Sprint",
                            summary="Test 3 creatives organically.",
                            key_points=["Track CTR and ATC rate"],
                            timestamp_sec=45,
                        )
                    ],
                    playbooks=[
                        StepByStepPlaybook(
                            title="3-Day Validation",
                            goal="Confirm product demand",
                            steps=["Pick niche", "Launch Shopify landing page"],
                            timestamp_sec=60,
                        )
                    ],
                    tools_and_resources=[
                        ToolResource(
                            name="Shopify",
                            category="E-Commerce",
                            purpose="Storefront checkout",
                            pricing_note="$1/mo trial",
                            timestamp_sec=75,
                        )
                    ],
                    claims_and_evidence=[
                        EpistemicClaim(
                            claim="Creator made $5k in first month",
                            category="creator_experience",
                            timestamp_sec=90,
                            evidence_quote="we hit five grand",
                        )
                    ],
                    topics=["E-Commerce"],
                    business_models=["Dropshipping"],
                ),
                model_spec,
            )

        if schema_cls is LLMVideoAnalysis:
            return (
                LLMVideoAnalysis(
                    executive_summary="Detailed breakdown of building a lean e-commerce funnel with Shopify and GoHighLevel.",
                    main_ideas=["Focus on margin and email retention over impulse clicks."],
                    topic_breakdown=[
                        TopicSection(
                            topic="Storefront & CRM Stack",
                            summary="Connect Shopify checkout with automated SMS follow-up.",
                            key_points=["Abandoned cart sequences recover 12% of sales"],
                            timestamp_sec=30,
                        )
                    ],
                    playbooks=[
                        StepByStepPlaybook(
                            title="Abandoned Cart Recovery",
                            goal="Recover lost checkout revenue",
                            prerequisites=["Active Shopify store"],
                            steps=["Connect webhook", "Send 1-hour SMS reminder"],
                            timestamp_sec=40,
                        )
                    ],
                    tools_and_resources=[
                        ToolResource(
                            name="Shopify",
                            category="E-Commerce",
                            purpose="Checkout infrastructure",
                            pricing_note="$39/mo",
                            timestamp_sec=35,
                        ),
                        ToolResource(
                            name="GHL",
                            category="CRM",
                            purpose="Follow-up automation",
                            timestamp_sec=50,
                        ),
                        ToolResource(
                            name="UnmentionedPhantomTool",
                            category="Analytics",
                            purpose="Should trigger unverified flag",
                            timestamp_sec=9999,  # Out-of-bounds test
                        ),
                    ],
                    case_studies=[
                        CaseStudy(
                            title="Pet Hydration Bottle",
                            subject="Niche e-commerce store",
                            outcome="Reached profitability after fixing shipping times",
                            context_type="creator_experience",
                            key_numbers=["2.8x ROAS"],
                            timestamp_sec=110,
                        )
                    ],
                    important_timestamps=[
                        TimestampHighlight(
                            timestamp_sec=30,
                            label="Stack Overview",
                            description="Explains why Shopify + GHL works.",
                        )
                    ],
                    claims_and_evidence=[
                        EpistemicClaim(
                            claim="Shopify handles PCI compliance out of the box",
                            category="fact",
                            timestamp_sec=35,
                        ),
                        EpistemicClaim(
                            claim="Organic short-form converts better than Meta in Q4",
                            category="creator_opinion",
                            timestamp_sec=80,
                        ),
                    ],
                    limitations_and_risks=[
                        RiskOrCritique(
                            issue="ROAS cited ignores creative production costs",
                            severity="medium",
                            kind="hidden_cost",
                            explanation="Net profit margin may be significantly lower than gross ROAS.",
                            timestamp_sec=110,
                        )
                    ],
                    actionable_takeaways=["Audit net margin after ad spend and returns before scaling."],
                    topics=["E-Commerce", "CRM Automation"],
                    business_models=["E-Commerce"],
                ),
                model_spec,
            )

        if schema_cls is LLMConsolidatedAnalysis:
            return (
                LLMConsolidatedAnalysis(
                    executive_overview="Synthesized insights across analyzed business videos.",
                    recurring_themes=[
                        ConsensusTheme(
                            theme="Lean Validation Before Paid Ads",
                            summary="Creators agree on validating demand organically first.",
                            frequency_count=2,
                            key_takeaways=["Use fast landing pages before full branding"],
                            citations=[
                                VideoCitation(
                                    video_id="vid00000001",
                                    video_title="Video One",
                                    channel="Channel A",
                                    timestamp_sec=30,
                                ),
                                VideoCitation(
                                    video_id="hallucinated99",
                                    video_title="Fake Video",
                                    channel="Fake",
                                    timestamp_sec=10,
                                ),
                            ],
                        )
                    ],
                    agreements_and_contradictions=[
                        ContradictionItem(
                            topic="Paid Ads vs. Organic First",
                            position_a="Start with Meta Ads on day 1",
                            position_a_citations=[
                                VideoCitation(
                                    video_id="vid00000001",
                                    video_title="Video One",
                                    channel="Channel A",
                                    timestamp_sec=40,
                                )
                            ],
                            position_b="Validate 10 sales via organic TikTok first",
                            position_b_citations=[
                                VideoCitation(
                                    video_id="vid00000002",
                                    video_title="Video Two",
                                    channel="Channel B",
                                    timestamp_sec=50,
                                )
                            ],
                            synthesis_assessment="Organic first lowers cash burn when starting with <$1k capital.",
                        )
                    ],
                    complementary_strategies=[
                        ComplementaryStrategy(
                            title="Shopify Checkout + GoHighLevel Retention",
                            description="Combine storefront checkout with automated SMS follow-ups.",
                            combined_components=["Shopify", "GoHighLevel"],
                            citations=[
                                VideoCitation(
                                    video_id="vid00000001",
                                    video_title="Video One",
                                    channel="Channel A",
                                    timestamp_sec=35,
                                )
                            ],
                        )
                    ],
                    hidden_gem_minority_insights=[
                        MinorityInsight(
                            insight="Offer post-purchase 1-click survey to capture buyer objections",
                            why_valuable="Directly improves ad copy conversion rate at zero software cost.",
                            citations=[
                                VideoCitation(
                                    video_id="vid00000002",
                                    video_title="Video Two",
                                    channel="Channel B",
                                    timestamp_sec=70,
                                )
                            ],
                        )
                    ],
                    master_tool_directory=[
                        ConsolidatedToolEntry(
                            canonical_name="GoHighLevel",
                            aliases=["GHL", "Go High Level"],
                            category="CRM",
                            summary="All-in-one SMS/email automation platform.",
                            mentioned_count=2,
                            citations=[
                                VideoCitation(
                                    video_id="vid00000001",
                                    video_title="Video One",
                                    channel="Channel A",
                                    timestamp_sec=50,
                                )
                            ],
                        ),
                        ConsolidatedToolEntry(
                            canonical_name="Shopify",
                            aliases=[],
                            category="E-Commerce",
                            summary="Primary e-commerce storefront.",
                            mentioned_count=2,
                            citations=[
                                VideoCitation(
                                    video_id="vid00000001",
                                    video_title="Video One",
                                    channel="Channel A",
                                    timestamp_sec=35,
                                )
                            ],
                        ),
                    ],
                    consolidated_playbooks=[
                        ConsolidatedPlaybook(
                            title="Minimum Viable E-Commerce Launch",
                            goal="Validate unit economics in 7 days",
                            merged_steps=["Set up Shopify MVP", "Connect GoHighLevel cart SMS"],
                            caveats=["Include refund rates in break-even ROAS math"],
                            citations=[
                                VideoCitation(
                                    video_id="vid00000001",
                                    video_title="Video One",
                                    channel="Channel A",
                                    timestamp_sec=40,
                                )
                            ],
                        )
                    ],
                    outdated_or_questionable_patterns=[
                        RiskOrCritique(
                            issue="Claims of easy 4x ROAS ignore rising CPMs",
                            severity="high",
                            kind="outdated_info",
                            explanation="Paid acquisition requires stronger creative testing today.",
                        )
                    ],
                    recommended_next_steps=["Build a 1-page offer validation checklist before spending on ads."],
                    topic_clusters=[
                        TopicClusterSummary(
                            topic_name="E-Commerce",
                            overview="Storefront and retention mechanics.",
                            video_ids=["vid00000001", "vid00000002", "hallucinated99"],
                            key_takeaways=["Focus on LTV"],
                        )
                    ],
                ),
                model_spec,
            )

        raise AssertionError(f"Unexpected schema {schema_cls}")


def test_url_and_subtitle_parsers(tmp_path: Path) -> None:
    assert extract_video_id("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PL123") == "dQw4w9WgXcQ"
    assert extract_video_id("https://youtu.be/dQw4w9WgXcQ?t=42") == "dQw4w9WgXcQ"
    assert extract_video_id("https://www.youtube.com/shorts/dQw4w9WgXcQ") == "dQw4w9WgXcQ"
    assert extract_video_id("invalid") is None

    assert is_playlist_url("https://www.youtube.com/playlist?list=PLabc") is True
    assert is_playlist_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ&list=PLabc") is False

    url_list = tmp_path / "urls.txt"
    url_list.write_text(
        "# comment\nhttps://youtu.be/dQw4w9WgXcQ\n- [Video](https://www.youtube.com/watch?v=abcdefghijk)\n",
        encoding="utf-8",
    )
    assert expand_input_sources([str(url_list)]) == [
        "https://youtu.be/dQw4w9WgXcQ",
        "https://www.youtube.com/watch?v=abcdefghijk",
    ]

    json3 = json.dumps(
        {
            "events": [
                {"tStartMs": 1000, "dDurationMs": 2000, "segs": [{"utf8": "Hello "}]},
                {"tStartMs": 1500, "dDurationMs": 2000, "segs": [{"utf8": "Hello world"}]},
                {"tStartMs": 4000, "dDurationMs": 1500, "segs": [{"utf8": "[Music]"}]},
                {"tStartMs": 6000, "dDurationMs": 2000, "segs": [{"utf8": "Shopify setup"}]},
            ]
        }
    )
    segs = parse_json3_subtitles(json3)
    assert len(segs) == 2
    assert segs[0].text == "Hello world"
    assert segs[1].text == "Shopify setup"

    vtt = (
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:03.000\n"
        "<c>Welcome</c> back\n\n"
        "00:00:02.000 --> 00:00:04.000\n"
        "Welcome back everyone\n"
    )
    vtt_segs = parse_vtt_subtitles(vtt)
    assert len(vtt_segs) == 1
    assert vtt_segs[0].text == "Welcome back everyone"


def test_long_video_overlap_segmentation(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        obsidian_vault_path=tmp_path / "vault",
        pdf_output_dir=tmp_path / "pdfs",
        single_pass_token_limit=2000,
        chunk_target_tokens=1000,
        chunk_overlap_seconds=300,
    )
    # Build 40 minutes of segments (one segment every 30s)
    segments = [
        TranscriptSegment(
            start_sec=float(i * 30),
            duration_sec=28.0,
            text=" ".join([f"word{i}"] * 40),
        )
        for i in range(80)
    ]
    meta = VideoMetadata(
        video_id="longvid0001",
        url="https://www.youtube.com/watch?v=longvid0001",
        title="Long Masterclass",
        duration_sec=2400,
        chapters=[
            VideoChapter(title="Intro", start_time=0, end_time=900),
            VideoChapter(title="Deep Dive", start_time=900, end_time=2400),
        ],
    )
    tr = TranscriptResult(video_id="longvid0001", source="yt-dlp-manual", segments=segments)
    chunks = segment_transcript(meta, tr, settings)

    assert len(chunks) >= 2
    # Adjacent chunks must overlap in time
    assert chunks[1].start_sec < chunks[0].end_sec
    assert chunks[0].end_sec - chunks[1].start_sec >= 240


async def test_db_analyze_synthesize_vault_and_pdf(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        obsidian_vault_path=tmp_path / "vault",
        pdf_output_dir=tmp_path / "pdfs",
        entity_hub_min_videos=2,
        single_pass_token_limit=2000,
        chunk_target_tokens=1000,
        chunk_overlap_seconds=120,
        synthesis_single_pass_token_limit=500,  # Triggers hierarchical synthesis across 2 videos
    )
    settings.ensure_directories()

    async with StateDB(settings.db_path) as db:
        await db.upsert_batch("ecom_batch", "urls.txt")
        await db.register_discovered_video("ecom_batch", "vid00000001", "https://youtube.com/watch?v=vid00000001", 1)
        await db.register_discovered_video("ecom_batch", "vid00000002", "https://youtube.com/watch?v=vid00000002", 2)
        await db.add_groq_audio_seconds_today(120)
        assert await db.get_groq_audio_seconds_today() == 120
        counts = await db.get_batch_summary_counts("ecom_batch")
        assert counts["total"] == 2

    mock_llm = MockLLM()

    meta1 = VideoMetadata(
        video_id="vid00000001",
        url="https://www.youtube.com/watch?v=vid00000001",
        title="Video One",
        channel="Channel A",
        duration_sec=150,
        upload_date="2026-10-01",
        playlist_title="ecom_batch",
    )
    tr1 = TranscriptResult(
        video_id="vid00000001",
        source="yt-dlp-manual",
        segments=[
            TranscriptSegment(start_sec=30.0, duration_sec=20.0, text="Shopify checkout works with GHL automation."),
            TranscriptSegment(start_sec=100.0, duration_sec=20.0, text="Our pet hydration bottle hit 2.8x ROAS."),
        ],
    )
    rep1 = await analyze_video(meta1, tr1, mock_llm, settings)
    # Out-of-bounds 9999s tool timestamp should be clamped and unverified tool flagged
    phantom = next(t for t in rep1.tools_and_resources if t.name == "UnmentionedPhantomTool")
    assert phantom.timestamp_sec == 150
    assert phantom.verified_in_source is False
    shopify = next(t for t in rep1.tools_and_resources if t.name == "Shopify")
    assert shopify.verified_in_source is True

    meta2 = VideoMetadata(
        video_id="vid00000002",
        url="https://www.youtube.com/watch?v=vid00000002",
        title="Video Two",
        channel="Channel B",
        duration_sec=180,
        upload_date="2026-10-05",
        playlist_title="ecom_batch",
    )
    tr2 = TranscriptResult(
        video_id="vid00000002",
        source="yt-dlp-auto",
        is_auto_generated=True,
        segments=[
            TranscriptSegment(start_sec=35.0, duration_sec=25.0, text="Use Shopify and GoHighLevel for retention."),
        ],
    )
    rep2 = await analyze_video(meta2, tr2, mock_llm, settings)
    rep2.tools_and_resources = [
        t for t in rep2.tools_and_resources if t.name != "UnmentionedPhantomTool"
    ]
    rep2.tools_and_resources.append(
        ToolResource(
            name="GoHighLevel",
            category="CRM",
            purpose="SMS automation",
            timestamp_sec=40,
            verified_in_source=True,
        )
    )
    rep2.tools_and_resources.append(
        ToolResource(
            name="SingleVideoTool",
            category="Analytics",
            purpose="Only mentioned once",
            timestamp_sec=45,
            verified_in_source=True,
        )
    )
    # Give rep2 one unique 1-video topic to verify anti-stub threshold
    rep2.topics = ["E-Commerce", "OneOffRareTopic"]

    # Write rep1 note first, simulate user editing review_status & personal notes
    note1_path, transcript1_path = write_video_note(rep1, settings, transcript=tr1)
    assert transcript1_path is not None and transcript1_path.exists()
    original_md = note1_path.read_text(encoding="utf-8")
    edited_md = original_md.replace("review_status: unreviewed", "review_status: actioned").replace(
        "<!-- VRESEARCH_USER_NOTES_END -->",
        "Personal takeaway: test Shopify + GHL webhook this weekend.\n<!-- VRESEARCH_USER_NOTES_END -->",
    )
    note1_path.write_text(edited_md, encoding="utf-8")

    # Synthesize across both reports (with tiny token limit forcing hierarchical cluster merge!)
    consolidated = await synthesize_batch("ecom_batch", [rep1, rep2], mock_llm, settings)
    assert "hallucinated99" not in [
        c.video_id for c in consolidated.recurring_themes[0].citations
    ]
    assert "hallucinated99" not in consolidated.topic_clusters[0].video_ids

    # Sync full Obsidian vault
    sync_res = write_vault_knowledge_base([rep1, rep2], consolidated, "ecom_batch", settings)
    assert sync_res.consolidated_path is not None and sync_res.consolidated_path.exists()
    assert (settings.obsidian_vault_path / "00 - Dashboards" / "Video Research Library.base").exists()
    assert (settings.obsidian_vault_path / "00 - Dashboards" / "Tools & Platforms Directory.base").exists()
    assert (settings.obsidian_vault_path / "00 - Dashboards" / "Research Home.md").exists()

    # Check >= 2-video hub threshold & alias canonicalization (GHL + GoHighLevel => GoHighLevel hub)
    assert (settings.obsidian_vault_path / "30 - Tools & Platforms" / "GoHighLevel.md").exists()
    assert (settings.obsidian_vault_path / "30 - Tools & Platforms" / "Shopify.md").exists()
    assert not (settings.obsidian_vault_path / "30 - Tools & Platforms" / "UnmentionedPhantomTool.md").exists()
    assert not (settings.obsidian_vault_path / "30 - Tools & Platforms" / "SingleVideoTool.md").exists()
    assert (settings.obsidian_vault_path / "10 - Synthesis & MOCs" / "Topics" / "E-Commerce MOC.md").exists()
    assert not (settings.obsidian_vault_path / "10 - Synthesis & MOCs" / "Topics" / "OneOffRareTopic MOC.md").exists()

    # Verify user edits and review_status survived re-sync!
    resynced_md = note1_path.read_text(encoding="utf-8")
    assert "Personal takeaway: test Shopify + GHL webhook this weekend." in resynced_md
    fm_block = resynced_md.split("---\n", 2)[1]
    parsed_fm = yaml.safe_load(fm_block)
    assert parsed_fm["review_status"] == "actioned"
    assert "[[GoHighLevel|GoHighLevel]]" in resynced_md

    # Verify HTML preprocessor strips raw Obsidian syntax cleanly
    html_out = obsidian_markdown_to_html(resynced_md, "Test Video")
    assert 'class="callout callout-warning"' in html_out
    assert "[!warning]" not in html_out
    assert "[[" not in html_out

    # Verify hierarchical 2-stage synthesis actually ran (2 cluster calls + 1 master merge)
    synth_calls = [c for c in mock_llm.calls if c[0] == "LLMConsolidatedAnalysis"]
    assert len(synth_calls) == 3

    # Verify PDF export via Playwright Chromium + PyMuPDF inspection
    pdf_video = settings.pdf_output_dir / "video1.pdf"
    pdf_cons = settings.pdf_output_dir / "consolidated.pdf"
    generated = await export_markdown_files_to_pdf(
        [(note1_path, pdf_video), (sync_res.consolidated_path, pdf_cons)]
    )
    assert len(generated) == 2
    for pdf_file in generated:
        assert pdf_file.exists() and pdf_file.stat().st_size > 1000
        doc = pymupdf.open(str(pdf_file))
        assert doc.page_count >= 1
        extracted_text = "\n".join(page.get_text() for page in doc)
        doc.close()
        assert "[!warning]" not in extracted_text
        assert "[[" not in extracted_text


async def test_multichunk_map_reduce_analysis(tmp_path: Path) -> None:
    settings = Settings(
        data_dir=tmp_path / "data",
        obsidian_vault_path=tmp_path / "vault",
        pdf_output_dir=tmp_path / "pdfs",
        single_pass_token_limit=2000,
        chunk_target_tokens=1000,
        chunk_overlap_seconds=300,
    )
    settings.ensure_directories()
    mock_llm = MockLLM()
    segments = [
        TranscriptSegment(
            start_sec=float(i * 30),
            duration_sec=28.0,
            text=" ".join([f"Shopify segment{i}"] * 35),
        )
        for i in range(70)
    ]
    meta = VideoMetadata(
        video_id="chunked0001",
        url="https://www.youtube.com/watch?v=chunked0001",
        title="Long Chunked Video",
        channel="Channel C",
        duration_sec=2100,
    )
    tr = TranscriptResult(video_id="chunked0001", source="yt-dlp-manual", segments=segments)
    report = await analyze_video(meta, tr, mock_llm, settings)
    chunk_calls = [c for c in mock_llm.calls if c[0] == "LLMChunkExtraction"]
    merge_calls = [c for c in mock_llm.calls if c[0] == "LLMVideoAnalysis"]
    assert len(chunk_calls) >= 2
    assert len(merge_calls) == 1
    assert report.video_id == "chunked0001"


async def test_cli_end_to_end_run_and_resume(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from vresearch import cli, pipeline

    monkeypatch.chdir(tmp_path)
    fake_llm = MockLLM()

    async def fake_enumerate(sources: list[str], settings: Settings) -> list[dict]:
        return [
            {
                "video_id": "vid00000001",
                "url": "https://www.youtube.com/watch?v=vid00000001",
                "title": "Video One",
                "channel": "Channel A",
                "duration_sec": 120,
            }
        ]

    fetch_counter = {"count": 0}

    async def fake_fetch(
        video_id: str,
        url: str,
        settings: Settings,
        playlist_id: str | None = None,
        playlist_title: str | None = None,
        force_refresh: bool = False,
    ) -> tuple[VideoMetadata, TranscriptResult]:
        fetch_counter["count"] += 1
        meta = VideoMetadata(
            video_id=video_id,
            url=url,
            title="Video One",
            channel="Channel A",
            duration_sec=120,
            upload_date="2026-11-01",
            playlist_title=playlist_title,
        )
        tr = TranscriptResult(
            video_id=video_id,
            source="yt-dlp-manual",
            segments=[
                TranscriptSegment(
                    start_sec=30.0,
                    duration_sec=15.0,
                    text="Use Shopify and GHL for automated follow-ups.",
                )
            ],
            content_hash="hash_vid1",
        )
        tr_file = settings.cache_dir / video_id / "transcript.json"
        tr_file.parent.mkdir(parents=True, exist_ok=True)
        tr_file.write_text(tr.model_dump_json(), encoding="utf-8")
        return meta, tr

    monkeypatch.setattr(pipeline, "enumerate_videos", fake_enumerate)
    monkeypatch.setattr(pipeline, "fetch_metadata_and_transcript", fake_fetch)
    monkeypatch.setattr(pipeline, "LLMClient", lambda settings: fake_llm)

    parser = cli.build_parser()
    args = parser.parse_args(
        ["run", "https://youtube.com/playlist?list=PLtest", "--name", "cli_batch", "--pdf"]
    )
    await cli._async_dispatch(args)

    assert fetch_counter["count"] == 1
    first_llm_calls = len(fake_llm.calls)
    assert first_llm_calls == 2  # Pass 1 video + Pass 2 synthesis
    assert (tmp_path / "vault" / "00 - Dashboards" / "Video Research Library.base").exists()
    assert (tmp_path / "output" / "pdfs" / "cli_batch - Consolidated Report.pdf").exists()

    # Re-run without --force: cached transcript and Pass 1 analysis must be skipped
    await cli._async_dispatch(
        parser.parse_args(["run", "https://youtube.com/playlist?list=PLtest", "--name", "cli_batch"])
    )
    assert fetch_counter["count"] == 1
    assert len(fake_llm.calls) == first_llm_calls + 1  # Only Pass 2 synthesis runs on command

    # Verify status & web-ready batch listing in SQLite
    async with StateDB(tmp_path / "data" / "state.db") as db:
        batches = await db.list_batches()
        assert len(batches) == 1
        assert batches[0]["name"] == "cli_batch"
        assert batches[0]["analyzed_videos"] == 1

    await cli._async_dispatch(parser.parse_args(["status", "cli_batch"]))

    # Verify pipeline progress callback emits structured events for Web UI streaming
    events: list[pipeline.PipelineEvent] = []
    settings = Settings(
        data_dir=tmp_path / "data",
        obsidian_vault_path=tmp_path / "vault",
        pdf_output_dir=tmp_path / "pdfs",
    )
    async with StateDB(settings.db_path) as db:
        summary = await pipeline.run_full_pipeline(
            ["https://youtube.com/playlist?list=PLtest"],
            "cli_batch",
            settings,
            db,
            on_progress=events.append,
        )
    assert summary.analyzed_count == 1
    assert any(e.stage == "discover" for e in events)
    assert any(e.stage == "synthesize" for e in events)
