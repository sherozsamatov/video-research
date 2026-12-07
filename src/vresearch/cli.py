"""Thin CLI adapter over the UI-agnostic vresearch.pipeline service layer."""

from __future__ import annotations

import argparse
import asyncio
import webbrowser
from pathlib import Path

import uvicorn
from rich.console import Console
from rich.table import Table

from vresearch.config import Settings
from vresearch.db import StateDB
from vresearch.pipeline import (
    PipelineEvent,
    analyze_batch,
    export_pdfs,
    ingest_batch,
    load_all_vault_reports,
    run_full_pipeline,
    synthesize_and_sync_vault,
)
from vresearch.vault import sanitize_filename, write_vault_knowledge_base


console = Console()


def _apply_overrides(settings: Settings, vault: str | None = None) -> Settings:
    if vault:
        settings.obsidian_vault_path = Path(vault)
    settings.ensure_directories()
    return settings


def _print_event(event: PipelineEvent) -> None:
    color = {
        "info": "cyan",
        "success": "green",
        "warning": "yellow",
        "error": "red",
    }.get(event.level, "white")
    console.print(f"[{color}]{event.message}[/{color}]")


async def _show_status(batch_name: str, db: StateDB) -> None:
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
            await ingest_batch(
                args.sources,
                args.name,
                settings,
                db,
                force=args.force,
                on_progress=_print_event,
            )
            await _show_status(args.name, db)

        elif args.command == "analyze":
            reports = await analyze_batch(
                args.name,
                settings,
                db,
                force=args.force,
                on_progress=_print_event,
            )
            all_reports = await load_all_vault_reports(db)
            write_vault_knowledge_base(all_reports or reports, None, args.name, settings)
            await _show_status(args.name, db)

        elif args.command == "synthesize":
            await synthesize_and_sync_vault(
                args.name,
                settings,
                db,
                all_vault=args.all_vault,
                export_pdf=args.pdf,
                on_progress=_print_event,
            )

        elif args.command == "run":
            summary = await run_full_pipeline(
                args.sources,
                args.name,
                settings,
                db,
                skip_synthesis=args.no_synthesis,
                export_pdf=args.pdf,
                force=args.force,
                on_progress=_print_event,
            )
            if summary.consolidated_report_path:
                console.print(f"[green]Consolidated report:[/green] {summary.consolidated_report_path}")
            await _show_status(args.name, db)

        elif args.command == "export-pdf":
            vault_videos = sorted((settings.obsidian_vault_path / "20 - Videos").glob("*.md"))
            safe_slug = sanitize_filename(args.name, max_len=60)
            cons_candidate = (
                settings.obsidian_vault_path
                / "10 - Synthesis & MOCs"
                / "Playlists"
                / f"{safe_slug} - Consolidated Report.md"
            )
            await export_pdfs(
                vault_videos,
                cons_candidate if cons_candidate.exists() else None,
                settings,
                on_progress=_print_event,
            )

        elif args.command == "status":
            await _show_status(args.name, db)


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

    p_web = sub.add_parser("web", help="Launch the local vresearch Studio Web UI.")
    p_web.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1).")
    p_web.add_argument("--port", type=int, default=8000, help="Bind port (default 8000).")
    p_web.add_argument("--vault", default=None, help="Override Obsidian vault path.")
    p_web.add_argument("--open", action="store_true", help="Open browser automatically.")

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "web":
        from vresearch.web import create_app

        settings = _apply_overrides(Settings(), vault=args.vault)
        app = create_app(settings)
        url = f"http://{args.host}:{args.port}"
        console.print(f"[green]Starting vresearch Studio at {url}[/green]")
        if args.open:
            webbrowser.open(url)
        uvicorn.run(app, host=args.host, port=args.port, log_level="info")
        return
    asyncio.run(_async_dispatch(args))


if __name__ == "__main__":
    main()
