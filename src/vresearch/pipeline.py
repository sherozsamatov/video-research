"""UI-agnostic async pipeline orchestration designed for both CLI and Web GUI."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable
from pathlib import Path

from pydantic import BaseModel, Field

from vresearch.analyzer import analyze_video
from vresearch.config import Settings
from vresearch.db import StateDB
from vresearch.ingest import enumerate_videos, fetch_metadata_and_transcript
from vresearch.llm import LLMClient
from vresearch.models import ConsolidatedReport, TranscriptResult, VideoMetadata, VideoReport
from vresearch.render import export_markdown_files_to_pdf
from vresearch.stt import transcribe_missing_captions
from vresearch.synthesizer import synthesize_batch
from vresearch.vault import sanitize_filename, write_vault_knowledge_base, write_video_note


class PipelineEvent(BaseModel):
    """Structured progress event emitted for CLI consoles or Web SSE/WebSockets."""

    stage: str
    message: str
    level: str = "info"
    video_id: str | None = None
    current: int | None = None
    total: int | None = None


class PipelineRunSummary(BaseModel):
    """Serializable execution summary returned by pipeline entrypoints."""

    batch_name: str
    discovered_count: int = 0
    analyzed_count: int = 0
    failed_count: int = 0
    video_note_paths: list[str] = Field(default_factory=list)
    topic_moc_count: int = 0
    tool_hub_count: int = 0
    consolidated_report_path: str | None = None
    exported_pdf_paths: list[str] = Field(default_factory=list)


ProgressCallback = Callable[[PipelineEvent], Awaitable[None] | None]


async def _emit(callback: ProgressCallback | None, event: PipelineEvent) -> None:
    if callback is None:
        return
    res = callback(event)
    if inspect.isawaitable(res):
        await res


async def ingest_batch(
    sources: list[str],
    batch_name: str,
    settings: Settings,
    db: StateDB,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
) -> list[dict]:
    """Enumerate sources and fetch/transcribe captions into SQLite and local cache."""
    await db.upsert_batch(batch_name, ", ".join(sources))
    discovered = await enumerate_videos(sources, settings)
    await _emit(
        on_progress,
        PipelineEvent(
            stage="discover",
            message=f"Discovered {len(discovered)} unique video(s) for batch '{batch_name}'.",
            total=len(discovered),
        ),
    )

    for idx, item in enumerate(discovered, start=1):
        await db.register_discovered_video(
            batch_name=batch_name,
            video_id=item["video_id"],
            url=item["url"],
            position=idx,
            title=item.get("title", ""),
            channel=item.get("channel", ""),
            duration_sec=int(item.get("duration_sec") or 0),
        )

    rows = await db.get_batch_videos(batch_name)
    total = len(rows)
    for idx, row in enumerate(rows, start=1):
        vid = row["video_id"]
        if not force and row["status"] in {"transcribed", "analyzed"} and row["transcript_path"]:
            if Path(row["transcript_path"]).exists():
                continue

        try:
            await _emit(
                on_progress,
                PipelineEvent(
                    stage="ingest",
                    video_id=vid,
                    current=idx,
                    total=total,
                    message=f"Fetching metadata & captions: {vid} ({row['title'] or row['url']})",
                ),
            )
            meta, transcript = await fetch_metadata_and_transcript(
                video_id=vid,
                url=row["url"],
                settings=settings,
                playlist_title=batch_name,
                force_refresh=force,
            )
            if transcript is None:
                await _emit(
                    on_progress,
                    PipelineEvent(
                        stage="stt",
                        level="warning",
                        video_id=vid,
                        current=idx,
                        total=total,
                        message=f"No captions for {vid}; running audio STT fallback...",
                    ),
                )
                transcript = await transcribe_missing_captions(
                    video_id=vid,
                    url=meta.url,
                    duration_sec=meta.duration_sec,
                    settings=settings,
                    db=db,
                )

            tr_path = settings.cache_dir / vid / "transcript.json"
            await db.mark_transcribed(
                video_id=vid,
                metadata_json=meta.model_dump_json(),
                title=meta.title,
                channel=meta.channel,
                duration_sec=meta.duration_sec,
                upload_date=meta.upload_date,
                transcript_hash=transcript.content_hash,
                transcript_source=transcript.source,
                language=transcript.language,
                transcript_path=tr_path,
            )
        except Exception as exc:
            await db.mark_failed(vid, f"Ingest error: {exc}")
            await _emit(
                on_progress,
                PipelineEvent(
                    stage="ingest",
                    level="error",
                    video_id=vid,
                    current=idx,
                    total=total,
                    message=f"Ingestion failed for {vid}: {exc}",
                ),
            )

    return await db.get_batch_videos(batch_name)


async def analyze_batch(
    batch_name: str,
    settings: Settings,
    db: StateDB,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
) -> list[VideoReport]:
    """Run Pass 1 structured analysis on transcribed videos in a batch."""
    rows = await db.get_batch_videos(batch_name)
    llm = LLMClient(settings)
    sem = asyncio.Semaphore(settings.max_concurrent_analyses)
    total = len(rows)

    async def process_one(idx: int, row: dict) -> VideoReport | None:
        vid = row["video_id"]
        if not force and row["status"] == "analyzed" and row["report_path"]:
            rep_file = Path(row["report_path"])
            if rep_file.exists():
                return VideoReport.model_validate_json(rep_file.read_text(encoding="utf-8"))

        if row["status"] == "discovered" or not row["transcript_path"]:
            return None

        tr_path = Path(row["transcript_path"])
        if not tr_path.exists():
            return None

        async with sem:
            try:
                await _emit(
                    on_progress,
                    PipelineEvent(
                        stage="analyze",
                        level="success",
                        video_id=vid,
                        current=idx,
                        total=total,
                        message=f"Analyzing: {vid} — {row['title']}",
                    ),
                )
                meta = VideoMetadata.model_validate_json(row["metadata_json"])
                if not meta.playlist_title:
                    meta.playlist_title = batch_name
                transcript = TranscriptResult.model_validate_json(tr_path.read_text(encoding="utf-8"))
                report = await analyze_video(meta, transcript, llm, settings)
                rep_cache = settings.cache_dir / vid / "report.json"
                write_video_note(report, settings, transcript=transcript)
                await db.mark_analyzed(vid, rep_cache, report.model_used)
                return report
            except Exception as exc:
                await db.mark_failed(vid, f"Analysis error: {exc}")
                await _emit(
                    on_progress,
                    PipelineEvent(
                        stage="analyze",
                        level="error",
                        video_id=vid,
                        current=idx,
                        total=total,
                        message=f"Analysis failed for {vid}: {exc}",
                    ),
                )
                return None

    results = await asyncio.gather(*(process_one(idx, r) for idx, r in enumerate(rows, start=1)))
    return [item for item in results if item is not None]


async def load_all_vault_reports(db: StateDB) -> list[VideoReport]:
    """Load all cached analyzed VideoReport JSON files."""
    rows = await db.get_all_analyzed_reports()
    reports: list[VideoReport] = []
    for row in rows:
        p = Path(row["report_path"])
        if p.exists():
            reports.append(VideoReport.model_validate_json(p.read_text(encoding="utf-8")))
    return reports


async def export_pdfs(
    video_notes: list[Path],
    consolidated_path: Path | None,
    settings: Settings,
    on_progress: ProgressCallback | None = None,
) -> list[Path]:
    """Export Obsidian Markdown notes and optional consolidated report to PDF."""
    pairs: list[tuple[Path, Path]] = []
    vid_pdf_dir = settings.pdf_output_dir / "videos"
    for vp in video_notes:
        pairs.append((vp, vid_pdf_dir / f"{vp.stem}.pdf"))
    if consolidated_path and consolidated_path.exists():
        pairs.append((consolidated_path, settings.pdf_output_dir / f"{consolidated_path.stem}.pdf"))
    if not pairs:
        await _emit(
            on_progress,
            PipelineEvent(stage="pdf", level="warning", message="No Markdown files available for PDF export."),
        )
        return []

    await _emit(
        on_progress,
        PipelineEvent(
            stage="pdf",
            message=f"Exporting {len(pairs)} PDF(s) via Playwright Chromium...",
            total=len(pairs),
        ),
    )
    generated = await export_markdown_files_to_pdf(pairs)
    await _emit(
        on_progress,
        PipelineEvent(
            stage="pdf",
            level="success",
            message=f"Exported {len(generated)} PDF(s) to {settings.pdf_output_dir}.",
        ),
    )
    return generated


async def synthesize_and_sync_vault(
    batch_name: str,
    settings: Settings,
    db: StateDB,
    all_vault: bool = False,
    export_pdf: bool = False,
    on_progress: ProgressCallback | None = None,
) -> PipelineRunSummary:
    """Run Pass 2 synthesis, synchronize the Obsidian vault, and optionally export PDFs."""
    if all_vault:
        batch_reports = await load_all_vault_reports(db)
        target_name = f"{batch_name} (All Vault)" if batch_name else "Master Knowledge Base"
    else:
        rows = await db.get_batch_videos(batch_name)
        batch_reports = [
            VideoReport.model_validate_json(Path(r["report_path"]).read_text(encoding="utf-8"))
            for r in rows
            if r["report_path"] and Path(r["report_path"]).exists()
        ]
        target_name = batch_name

    if not batch_reports:
        await _emit(
            on_progress,
            PipelineEvent(
                stage="synthesize",
                level="warning",
                message=f"No analyzed videos found for '{target_name}'. Skipping synthesis.",
            ),
        )
        return PipelineRunSummary(batch_name=target_name)

    llm = LLMClient(settings)
    await _emit(
        on_progress,
        PipelineEvent(
            stage="synthesize",
            message=f"Synthesizing {len(batch_reports)} video(s) into '{target_name}'...",
        ),
    )
    consolidated: ConsolidatedReport = await synthesize_batch(target_name, batch_reports, llm, settings)

    safe_slug = sanitize_filename(target_name, max_len=60)
    cons_cache = settings.cache_dir / f"synthesis_{safe_slug}.json"
    cons_cache.write_text(consolidated.model_dump_json(indent=2), encoding="utf-8")
    if not all_vault:
        await db.record_synthesis(batch_name, cons_cache, consolidated.video_count, consolidated.model_used)

    all_reports = await load_all_vault_reports(db)
    sync_res = write_vault_knowledge_base(all_reports or batch_reports, consolidated, target_name, settings)
    await _emit(
        on_progress,
        PipelineEvent(
            stage="vault",
            level="success",
            message=(
                f"Vault updated: {len(sync_res.video_note_paths)} video notes, "
                f"{len(sync_res.topic_moc_paths)} Topic MOCs, {len(sync_res.tool_hub_paths)} Tool Hubs."
            ),
        ),
    )

    pdfs: list[Path] = []
    if export_pdf:
        pdfs = await export_pdfs(
            sync_res.video_note_paths,
            sync_res.consolidated_path,
            settings,
            on_progress=on_progress,
        )

    counts = await db.get_batch_summary_counts(batch_name) if not all_vault else {}
    return PipelineRunSummary(
        batch_name=target_name,
        discovered_count=counts.get("total", len(batch_reports)),
        analyzed_count=len(batch_reports),
        failed_count=counts.get("failed", 0),
        video_note_paths=[str(p) for p in sync_res.video_note_paths],
        topic_moc_count=len(sync_res.topic_moc_paths),
        tool_hub_count=len(sync_res.tool_hub_paths),
        consolidated_report_path=str(sync_res.consolidated_path) if sync_res.consolidated_path else None,
        exported_pdf_paths=[str(p) for p in pdfs],
    )


async def run_full_pipeline(
    sources: list[str],
    batch_name: str,
    settings: Settings,
    db: StateDB,
    *,
    skip_synthesis: bool = False,
    export_pdf: bool = False,
    force: bool = False,
    on_progress: ProgressCallback | None = None,
) -> PipelineRunSummary:
    """Execute end-to-end ingestion, Pass 1 analysis, vault sync, and synthesis."""
    await ingest_batch(sources, batch_name, settings, db, force=force, on_progress=on_progress)
    reports = await analyze_batch(batch_name, settings, db, force=force, on_progress=on_progress)

    if not skip_synthesis:
        return await synthesize_and_sync_vault(
            batch_name,
            settings,
            db,
            all_vault=False,
            export_pdf=export_pdf,
            on_progress=on_progress,
        )

    all_reports = await load_all_vault_reports(db)
    sync_res = write_vault_knowledge_base(all_reports or reports, None, batch_name, settings)
    pdfs: list[Path] = []
    if export_pdf:
        pdfs = await export_pdfs(sync_res.video_note_paths, None, settings, on_progress=on_progress)

    counts = await db.get_batch_summary_counts(batch_name)
    return PipelineRunSummary(
        batch_name=batch_name,
        discovered_count=counts.get("total", 0),
        analyzed_count=counts.get("analyzed", len(reports)),
        failed_count=counts.get("failed", 0),
        video_note_paths=[str(p) for p in sync_res.video_note_paths],
        topic_moc_count=len(sync_res.topic_moc_paths),
        tool_hub_count=len(sync_res.tool_hub_paths),
        exported_pdf_paths=[str(p) for p in pdfs],
    )
