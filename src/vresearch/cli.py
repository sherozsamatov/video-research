"""Command-line interface and pipeline orchestration for vresearch."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from rich.console import Console
from rich.table import Table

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


console = Console()


def _apply_overrides(settings: Settings, vault: str | None = None) -> Settings:
    if vault:
        settings.obsidian_vault_path = Path(vault)
    settings.ensure_directories()
    return settings


async def _ingest_batch(
    sources: list[str],
    batch_name: str,
    settings: Settings,
    db: StateDB,
    force: bool = False,
) -> list[dict]:
    await db.upsert_batch(batch_name, ", ".join(sources))
    discovered = await enumerate_videos(sources, settings)
    console.print(f"[cyan]Discovered {len(discovered)} unique video(s) for batch '{batch_name}'.[/cyan]")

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
    for row in rows:
        vid = row["video_id"]
        if not force and row["status"] in {"transcribed", "analyzed"} and row["transcript_path"]:
            if Path(row["transcript_path"]).exists():
                continue

        try:
            console.print(f"  [dim]Fetching metadata & captions:[/dim] {vid} ({row['title'] or row['url']})")
            meta, transcript = await fetch_metadata_and_transcript(
                video_id=vid,
                url=row["url"],
                settings=settings,
                playlist_title=batch_name,
                force_refresh=force,
            )
            if transcript is None:
                console.print(f"  [yellow]No captions for {vid}; running audio STT fallback...[/yellow]")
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
            console.print(f"  [red]Ingestion failed for {vid}:[/red] {exc}")
            await db.mark_failed(vid, f"Ingest error: {exc}")

    return await db.get_batch_videos(batch_name)


async def _analyze_batch(
    batch_name: str,
    settings: Settings,
    db: StateDB,
    force: bool = False,
) -> list[VideoReport]:
    rows = await db.get_batch_videos(batch_name)
    llm = LLMClient(settings)
    sem = asyncio.Semaphore(settings.max_concurrent_analyses)
    analyzed_reports: list[VideoReport] = []

    async def process_one(row: dict) -> VideoReport | None:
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
                console.print(f"  [green]Analyzing:[/green] {vid} — {row['title']}")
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
                console.print(f"  [red]Analysis failed for {vid}:[/red] {exc}")
                await db.mark_failed(vid, f"Analysis error: {exc}")
                return None

    results = await asyncio.gather(*(process_one(r) for r in rows))
    for item in results:
        if item is not None:
            analyzed_reports.append(item)
    return analyzed_reports


async def _load_all_vault_reports(db: StateDB) -> list[VideoReport]:
    rows = await db.get_all_analyzed_reports()
    reports: list[VideoReport] = []
    for row in rows:
        p = Path(row["report_path"])
        if p.exists():
            reports.append(VideoReport.model_validate_json(p.read_text(encoding="utf-8")))
    return reports


async def _run_synthesize(
    batch_name: str,
    settings: Settings,
    db: StateDB,
    all_vault: bool = False,
    export_pdf: bool = False,
) -> None:
    if all_vault:
        batch_reports = await _load_all_vault_reports(db)
        target_name = f"{batch_name} (All Vault)" if batch_name else "Master Knowledge Base"
    else:
        rows = await db.get_batch_videos(batch_name)
        batch_reports = []
        for r in rows:
            if r["report_path"] and Path(r["report_path"]).exists():
                batch_reports.append(
                    VideoReport.model_validate_json(Path(r["report_path"]).read_text(encoding="utf-8"))
                )
        target_name = batch_name

    if not batch_reports:
        console.print(f"[yellow]No analyzed videos found for '{target_name}'. Skipping synthesis.[/yellow]")
        return

    llm = LLMClient(settings)
    console.print(f"[cyan]Synthesizing {len(batch_reports)} video(s) into '{target_name}'...[/cyan]")
    consolidated: ConsolidatedReport = await synthesize_batch(target_name, batch_reports, llm, settings)

    safe_slug = sanitize_filename(target_name, max_len=60)
    cons_cache = settings.cache_dir / f"synthesis_{safe_slug}.json"
    cons_cache.write_text(consolidated.model_dump_json(indent=2), encoding="utf-8")
    if not all_vault:
        await db.record_synthesis(batch_name, cons_cache, consolidated.video_count, consolidated.model_used)

    all_reports = await _load_all_vault_reports(db)
    sync_res = write_vault_knowledge_base(all_reports or batch_reports, consolidated, target_name, settings)
    console.print(
        f"[green]Vault updated:[/green] {len(sync_res.video_note_paths)} video notes, "
        f"{len(sync_res.topic_moc_paths)} Topic MOCs, {len(sync_res.tool_hub_paths)} Tool Hubs."
    )
    if sync_res.consolidated_path:
        console.print(f"[green]Consolidated report:[/green] {sync_res.consolidated_path}")

    if export_pdf:
        await _export_sync_pdfs(sync_res.video_note_paths, sync_res.consolidated_path, settings)


async def _export_sync_pdfs(
    video_notes: list[Path],
    consolidated_path: Path | None,
    settings: Settings,
) -> None:
    pairs: list[tuple[Path, Path]] = []
    vid_pdf_dir = settings.pdf_output_dir / "videos"
    for vp in video_notes:
        pairs.append((vp, vid_pdf_dir / f"{vp.stem}.pdf"))
    if consolidated_path and consolidated_path.exists():
        pairs.append((consolidated_path, settings.pdf_output_dir / f"{consolidated_path.stem}.pdf"))
    if not pairs:
        console.print("[yellow]No Markdown files available for PDF export.[/yellow]")
        return
    console.print(f"[cyan]Exporting {len(pairs)} PDF(s) via Playwright Chromium...[/cyan]")
    generated = await export_markdown_files_to_pdf(pairs)
    console.print(f"[green]Exported {len(generated)} PDF(s) to {settings.pdf_output_dir}.[/green]")


async def _show_status(batch_name: str, settings: Settings, db: StateDB) -> None:
    counts = await db.get_batch_summary_counts(batch_name)
    rows = await db.get_batch_videos(batch_name)
    console.print(
        f"\n[bold]Batch '{batch_name}'[/bold] — Total: {counts['total']} | "
        f"Analyzed: [green]{counts['analyzed']}[/green] | "
        f"Transcribed: [cyan]{counts['transcribed']}[/cyan] | "
        f"Discovered: {counts['discovered']} | "
        f"Failed: [red]{counts['failed']}[/red]"
    )
    table = Table(show_header=True, header_style="bold")
    table.add_column("#", width=4)
    table.add_column("Video ID", width=13)
    table.add_column("Status", width=12)
    table.add_column("Source", width=18)
    table.add_column("Title")
    for r in rows:
        table.add_row(
            str(r["position"]),
            r["video_id"],
            r["status"],
            r["transcript_source"] or "-",
            r["title"] or r["url"],
        )
    console.print(table)


async def _async_dispatch(args: argparse.Namespace) -> None:
    settings = _apply_overrides(Settings(), vault=getattr(args, "vault", None))
    async with StateDB(settings.db_path) as db:
        if args.command == "ingest":
            await _ingest_batch(args.sources, args.name, settings, db, force=args.force)
            await _show_status(args.name, settings, db)

        elif args.command == "analyze":
            reports = await _analyze_batch(args.name, settings, db, force=args.force)
            all_reports = await _load_all_vault_reports(db)
            write_vault_knowledge_base(all_reports or reports, None, args.name, settings)
            await _show_status(args.name, settings, db)

        elif args.command == "synthesize":
            await _run_synthesize(
                args.name,
                settings,
                db,
                all_vault=args.all_vault,
                export_pdf=args.pdf,
            )

        elif args.command == "run":
            await _ingest_batch(args.sources, args.name, settings, db, force=args.force)
            reports = await _analyze_batch(args.name, settings, db, force=args.force)
            if args.no_synthesis:
                all_reports = await _load_all_vault_reports(db)
                sync_res = write_vault_knowledge_base(all_reports or reports, None, args.name, settings)
                if args.pdf:
                    await _export_sync_pdfs(sync_res.video_note_paths, None, settings)
            else:
                await _run_synthesize(
                    args.name,
                    settings,
                    db,
                    all_vault=False,
                    export_pdf=args.pdf,
                )
            await _show_status(args.name, settings, db)

        elif args.command == "export-pdf":
            vault_videos = sorted((settings.obsidian_vault_path / "20 - Videos").glob("*.md"))
            safe_slug = sanitize_filename(args.name, max_len=60)
            cons_candidate = (
                settings.obsidian_vault_path
                / "10 - Synthesis & MOCs"
                / "Playlists"
                / f"{safe_slug} - Consolidated Report.md"
            )
            await _export_sync_pdfs(
                vault_videos,
                cons_candidate if cons_candidate.exists() else None,
                settings,
            )

        elif args.command == "status":
            await _show_status(args.name, settings, db)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vresearch",
        description="Automated YouTube research pipeline and Obsidian knowledge base builder.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Ingest, analyze, synthesize, and optionally export PDFs.")
    p_run.add_argument("sources", nargs="+", help="YouTube playlist URLs, video URLs, or text files of URLs.")
    p_run.add_argument("--name", default="default_batch", help="Batch / playlist name.")
    p_run.add_argument("--vault", default=None, help="Override Obsidian vault path.")
    p_run.add_argument("--pdf", action="store_true", help="Export Markdown notes and reports to PDF.")
    p_run.add_argument("--no-synthesis", action="store_true", help="Skip Pass 2 consolidated report.")
    p_run.add_argument("--force", action="store_true", help="Reprocess already cached/analyzed videos.")

    p_ing = sub.add_parser("ingest", help="Enumerate and fetch transcripts/STT only.")
    p_ing.add_argument("sources", nargs="+", help="YouTube URLs or URL files.")
    p_ing.add_argument("--name", default="default_batch", help="Batch name.")
    p_ing.add_argument("--vault", default=None, help="Override Obsidian vault path.")
    p_ing.add_argument("--force", action="store_true", help="Force re-fetch metadata and captions.")

    p_ana = sub.add_parser("analyze", help="Analyze transcribed videos in a batch.")
    p_ana.add_argument("name", help="Batch name.")
    p_ana.add_argument("--vault", default=None, help="Override Obsidian vault path.")
    p_ana.add_argument("--force", action="store_true", help="Force re-analysis.")

    p_syn = sub.add_parser("synthesize", help="Generate consolidated report, MOCs, and Bases.")
    p_syn.add_argument("name", help="Batch name.")
    p_syn.add_argument("--vault", default=None, help="Override Obsidian vault path.")
    p_syn.add_argument("--all-vault", action="store_true", help="Synthesize across ALL analyzed videos.")
    p_syn.add_argument("--pdf", action="store_true", help="Export PDFs.")

    p_pdf = sub.add_parser("export-pdf", help="Render existing Obsidian Markdown notes to PDF.")
    p_pdf.add_argument("name", help="Batch name for consolidated report lookup.")
    p_pdf.add_argument("--vault", default=None, help="Override Obsidian vault path.")

    p_stat = sub.add_parser("status", help="Show SQLite processing status for a batch.")
    p_stat.add_argument("name", help="Batch name.")
    p_stat.add_argument("--vault", default=None, help="Override Obsidian vault path.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    asyncio.run(_async_dispatch(args))


if __name__ == "__main__":
    main()
