"""FastAPI web backend with SSE live progress streaming and Obsidian vault browser."""

from __future__ import annotations

import asyncio
import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from vresearch import __version__
from vresearch.config import Settings
from vresearch.db import StateDB
from vresearch.pipeline import (
    PipelineEvent,
    PipelineRunSummary,
    analyze_batch,
    ingest_batch,
    load_all_vault_reports,
    run_full_pipeline,
    synthesize_and_sync_vault,
)
from vresearch.render import obsidian_markdown_to_body_html
from vresearch.vault import write_vault_knowledge_base


_WEB_UI_DIR = Path(__file__).parent / "web_ui"
_VALID_REVIEW_STATUSES = {"unreviewed", "reviewing", "actioned", "archived"}


class RunRequest(BaseModel):
    batch_name: str = Field(min_length=1, max_length=120)
    sources: list[str] = Field(default_factory=list)
    mode: Literal["run", "ingest", "analyze", "synthesize"] = "run"
    all_vault: bool = False
    export_pdf: bool = False
    skip_synthesis: bool = False
    force: bool = False


class ReviewUpdateRequest(BaseModel):
    rel_path: str
    review_status: Literal["unreviewed", "reviewing", "actioned", "archived"]


@dataclass
class JobRecord:
    job_id: str
    batch_name: str
    mode: str
    status: Literal["running", "completed", "failed"] = "running"
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    events: list[PipelineEvent] = field(default_factory=list)
    summary: PipelineRunSummary | None = None
    error: str | None = None
    subscribers: list[asyncio.Queue[dict[str, Any] | None]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "batch_name": self.batch_name,
            "mode": self.mode,
            "status": self.status,
            "created_at": self.created_at,
            "event_count": len(self.events),
            "summary": self.summary.model_dump() if self.summary else None,
            "error": self.error,
        }


class JobManager:
    """Tracks background pipeline jobs and fans out SSE progress events."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.jobs: dict[str, JobRecord] = {}
        self.tasks: dict[str, asyncio.Task[None]] = {}

    def start_job(self, req: RunRequest) -> JobRecord:
        job_id = uuid.uuid4().hex[:12]
        job = JobRecord(job_id=job_id, batch_name=req.batch_name.strip(), mode=req.mode)
        self.jobs[job_id] = job
        task = asyncio.create_task(self._execute_job(job, req))
        self.tasks[job_id] = task
        return job

    def _publish(self, job: JobRecord, payload: dict[str, Any] | None) -> None:
        for q in list(job.subscribers):
            q.put_nowait(payload)

    async def _execute_job(self, job: JobRecord, req: RunRequest) -> None:
        async def on_progress(ev: PipelineEvent) -> None:
            job.events.append(ev)
            self._publish(job, {"event": "progress", "data": ev.model_dump()})

        try:
            self.settings.ensure_directories()
            async with StateDB(self.settings.db_path) as db:
                summary: PipelineRunSummary | None = None
                if req.mode == "run":
                    if not req.sources:
                        raise ValueError("At least one playlist or video URL is required for 'run'.")
                    summary = await run_full_pipeline(
                        req.sources,
                        req.batch_name,
                        self.settings,
                        db,
                        skip_synthesis=req.skip_synthesis,
                        export_pdf=req.export_pdf,
                        force=req.force,
                        on_progress=on_progress,
                    )
                elif req.mode == "ingest":
                    if not req.sources:
                        raise ValueError("At least one URL is required for 'ingest'.")
                    rows = await ingest_batch(
                        req.sources,
                        req.batch_name,
                        self.settings,
                        db,
                        force=req.force,
                        on_progress=on_progress,
                    )
                    summary = PipelineRunSummary(
                        batch_name=req.batch_name,
                        discovered_count=len(rows),
                    )
                elif req.mode == "analyze":
                    reports = await analyze_batch(
                        req.batch_name,
                        self.settings,
                        db,
                        force=req.force,
                        on_progress=on_progress,
                    )
                    all_reports = await load_all_vault_reports(db)
                    sync_res = write_vault_knowledge_base(
                        all_reports or reports, None, req.batch_name, self.settings
                    )
                    summary = PipelineRunSummary(
                        batch_name=req.batch_name,
                        analyzed_count=len(reports),
                        video_note_paths=[str(p) for p in sync_res.video_note_paths],
                        topic_moc_count=len(sync_res.topic_moc_paths),
                        tool_hub_count=len(sync_res.tool_hub_paths),
                    )
                elif req.mode == "synthesize":
                    summary = await synthesize_and_sync_vault(
                        req.batch_name,
                        self.settings,
                        db,
                        all_vault=req.all_vault,
                        export_pdf=req.export_pdf,
                        on_progress=on_progress,
                    )

            job.summary = summary
            job.status = "completed"
            self._publish(job, {"event": "done", "data": job.to_dict()})
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            self._publish(job, {"event": "error", "data": {"error": str(exc)}})
        finally:
            self._publish(job, None)


def _resolve_safe_path(base_dir: Path, rel_path: str) -> Path:
    base_resolved = base_dir.resolve()
    target = (base_resolved / rel_path).resolve()
    if not target.is_relative_to(base_resolved):
        raise HTTPException(status_code=403, detail="Path outside allowed root directory.")
    return target


def _parse_frontmatter(md_text: str) -> dict[str, Any]:
    if not md_text.startswith("---\n"):
        return {}
    end_idx = md_text.find("\n---\n", 4)
    if end_idx == -1:
        return {}
    try:
        parsed = yaml.safe_load(md_text[4:end_idx])
        return parsed if isinstance(parsed, dict) else {}
    except yaml.YAMLError:
        return {}


def _update_frontmatter_review_status(md_text: str, new_status: str) -> str:
    if not md_text.startswith("---\n"):
        fm = yaml.safe_dump({"review_status": new_status}, sort_keys=False).strip()
        return f"---\n{fm}\n---\n{md_text}"
    end_idx = md_text.find("\n---\n", 4)
    if end_idx == -1:
        return md_text
    try:
        fm_dict = yaml.safe_load(md_text[4:end_idx])
        if not isinstance(fm_dict, dict):
            fm_dict = {}
    except yaml.YAMLError:
        fm_dict = {}
    fm_dict["review_status"] = new_status
    dumped = yaml.safe_dump(fm_dict, sort_keys=False, allow_unicode=True, default_flow_style=False).strip()
    return f"---\n{dumped}\n---\n{md_text[end_idx + 5:]}"


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or Settings()
    cfg.ensure_directories()
    manager = JobManager(cfg)

    app = FastAPI(title="vresearch Web Studio", version=__version__)
    app.state.settings = cfg
    app.state.job_manager = manager

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = _WEB_UI_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        return {
            "version": __version__,
            "pass1_model": cfg.pass1_model,
            "synthesis_model": cfg.synthesis_model,
            "fallback_model": cfg.fallback_model,
            "vault_path": str(cfg.obsidian_vault_path),
            "pdf_output_dir": str(cfg.pdf_output_dir),
            "providers_configured": {
                "gemini": bool(cfg.gemini_api_key),
                "groq": bool(cfg.groq_api_key),
                "openrouter": bool(cfg.openrouter_api_key),
                "deepseek": bool(cfg.deepseek_api_key),
                "ollama": True,
            },
        }

    @app.get("/api/batches")
    async def list_batches() -> list[dict[str, Any]]:
        async with StateDB(cfg.db_path) as db:
            return await db.list_batches()

    @app.get("/api/batches/{batch_name}")
    async def batch_detail(batch_name: str) -> dict[str, Any]:
        async with StateDB(cfg.db_path) as db:
            counts = await db.get_batch_summary_counts(batch_name)
            videos = await db.get_batch_videos(batch_name)
            return {"batch_name": batch_name, "counts": counts, "videos": videos}

    @app.post("/api/runs")
    async def start_run(req: RunRequest) -> dict[str, Any]:
        job = manager.start_job(req)
        return job.to_dict()

    @app.get("/api/jobs")
    async def list_jobs() -> list[dict[str, Any]]:
        return [j.to_dict() for j in reversed(list(manager.jobs.values()))]

    @app.get("/api/jobs/{job_id}/events")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        job = manager.jobs.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Job not found.")

        queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
        job.subscribers.append(queue)

        async def event_gen():
            try:
                # Replay existing events first
                for ev in list(job.events):
                    yield f"event: progress\ndata: {ev.model_dump_json()}\n\n"
                if job.status == "completed":
                    yield f"event: done\ndata: {json.dumps(job.to_dict())}\n\n"
                    return
                if job.status == "failed":
                    yield f"event: error\ndata: {json.dumps({'error': job.error})}\n\n"
                    return

                while True:
                    msg = await queue.get()
                    if msg is None:
                        break
                    yield f"event: {msg['event']}\ndata: {json.dumps(msg['data'])}\n\n"
            finally:
                if queue in job.subscribers:
                    job.subscribers.remove(queue)

        return StreamingResponse(event_gen(), media_type="text/event-stream")

    @app.get("/api/vault/overview")
    async def vault_overview() -> dict[str, Any]:
        root = cfg.obsidian_vault_path
        root.mkdir(parents=True, exist_ok=True)

        def collect_md(sub: str, with_meta: bool = False) -> list[dict[str, Any]]:
            folder = root / sub
            if not folder.exists():
                return []
            items: list[dict[str, Any]] = []
            for p in sorted(folder.glob("*.md")):
                rel = p.relative_to(root).as_posix()
                entry: dict[str, Any] = {"name": p.stem, "rel_path": rel}
                if with_meta:
                    fm = _parse_frontmatter(p.read_text(encoding="utf-8", errors="replace"))
                    entry.update(
                        {
                            "title": fm.get("title") or p.stem,
                            "channel": fm.get("channel") or "",
                            "playlist": fm.get("playlist") or "",
                            "review_status": fm.get("review_status") or "unreviewed",
                            "risk_flags": fm.get("risk_flags") or 0,
                            "duration_min": fm.get("duration_min") or 0,
                            "url": fm.get("url") or "",
                        }
                    )
                items.append(entry)
            return items

        pdfs: list[dict[str, str]] = []
        if cfg.pdf_output_dir.exists():
            for pdf in sorted(cfg.pdf_output_dir.rglob("*.pdf")):
                pdfs.append(
                    {
                        "name": pdf.stem,
                        "rel_path": pdf.relative_to(cfg.pdf_output_dir).as_posix(),
                    }
                )

        return {
            "playlists": collect_md("10 - Synthesis & MOCs/Playlists"),
            "topics": collect_md("10 - Synthesis & MOCs/Topics"),
            "tools": collect_md("30 - Tools & Platforms"),
            "videos": collect_md("20 - Videos", with_meta=True),
            "pdfs": pdfs,
        }

    @app.get("/api/vault/note")
    async def get_vault_note(path: str = Query(..., description="Relative path inside Obsidian vault")) -> dict[str, Any]:
        target = _resolve_safe_path(cfg.obsidian_vault_path, path)
        if not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Note not found.")
        raw = target.read_text(encoding="utf-8", errors="replace")
        fm = _parse_frontmatter(raw)
        html_preview = obsidian_markdown_to_body_html(raw, interactive_wikilinks=True)
        return {
            "rel_path": target.relative_to(cfg.obsidian_vault_path.resolve()).as_posix(),
            "stem": target.stem,
            "frontmatter": fm,
            "markdown": raw,
            "html": html_preview,
        }

    @app.patch("/api/vault/note/review")
    async def update_note_review(req: ReviewUpdateRequest) -> dict[str, Any]:
        if req.review_status not in _VALID_REVIEW_STATUSES:
            raise HTTPException(status_code=400, detail="Invalid review_status.")
        target = _resolve_safe_path(cfg.obsidian_vault_path, req.rel_path)
        if not target.exists():
            raise HTTPException(status_code=404, detail="Note not found.")
        raw = target.read_text(encoding="utf-8", errors="replace")
        updated = _update_frontmatter_review_status(raw, req.review_status)
        target.write_text(updated, encoding="utf-8")
        return {"rel_path": req.rel_path, "review_status": req.review_status}

    @app.get("/api/pdfs/download")
    async def download_pdf(path: str = Query(..., description="Relative path inside PDF output dir")) -> FileResponse:
        target = _resolve_safe_path(cfg.pdf_output_dir, path)
        if not target.exists() or target.suffix.lower() != ".pdf":
            raise HTTPException(status_code=404, detail="PDF not found.")
        return FileResponse(path=target, media_type="application/pdf", filename=target.name)

    return app
