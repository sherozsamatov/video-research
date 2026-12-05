"""Obsidian vault layout manager, canonical entity/MOC linker, and Bases generator."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Environment, FileSystemLoader, select_autoescape

from vresearch.config import Settings
from vresearch.models import (
    ConsolidatedReport,
    TranscriptResult,
    VideoCitation,
    VideoReport,
    build_timestamp_url,
    format_timestamp,
)
from vresearch.segmenter import format_timestamped_lines


_TEMPLATES_DIR = Path(__file__).parent / "templates"
_USER_NOTES_START = "<!-- VRESEARCH_USER_NOTES_START -->"
_USER_NOTES_END = "<!-- VRESEARCH_USER_NOTES_END -->"
_DEFAULT_USER_NOTES_BLOCK = (
    f"{_USER_NOTES_START}\n"
    "## My Notes & Action Items\n\n"
    "_Write your personal reflections, business ideas, and next steps below. "
    "Re-running `vresearch` preserves this section._\n\n"
    f"{_USER_NOTES_END}"
)
_INVALID_FILENAME_RE = re.compile(r'[<>:"/\\|?*\[\]#^]+')
_SPACE_RE = re.compile(r"\s+")


@dataclass
class VaultSyncResult:
    video_note_paths: list[Path] = field(default_factory=list)
    transcript_paths: list[Path] = field(default_factory=list)
    tool_hub_paths: list[Path] = field(default_factory=list)
    topic_moc_paths: list[Path] = field(default_factory=list)
    consolidated_path: Path | None = None
    dashboard_paths: list[Path] = field(default_factory=list)


def _get_jinja_env() -> Environment:
    return Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(enabled_extensions=("html", "xml")),
        trim_blocks=True,
        lstrip_blocks=True,
    )


def sanitize_filename(text: str, max_len: int = 65) -> str:
    """Create a Windows- and Obsidian-wikilink-safe filename component."""
    cleaned = _INVALID_FILENAME_RE.sub(" ", text)
    cleaned = _SPACE_RE.sub(" ", cleaned).strip(" .")
    if not cleaned:
        return "Untitled"
    if len(cleaned) > max_len:
        cleaned = cleaned[:max_len].rstrip(" .")
    return cleaned or "Untitled"


def video_note_stem(channel: str, title: str, video_id: str) -> str:
    """Deterministic human-readable Obsidian note stem using parentheses for ID safety."""
    ch = sanitize_filename(channel, max_len=28)
    ti = sanitize_filename(title, max_len=65)
    return f"{ch} - {ti} ({video_id})"


def ensure_vault_folders(vault_root: Path) -> dict[str, Path]:
    """Create the standardized Obsidian vault folder hierarchy."""
    dirs = {
        "dashboards": vault_root / "00 - Dashboards",
        "playlists": vault_root / "10 - Synthesis & MOCs" / "Playlists",
        "topics": vault_root / "10 - Synthesis & MOCs" / "Topics",
        "videos": vault_root / "20 - Videos",
        "tools": vault_root / "30 - Tools & Platforms",
        "transcripts": vault_root / "40 - Transcripts",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def extract_preserved_user_state(existing_path: Path) -> tuple[dict[str, Any], str]:
    """Preserve user-owned frontmatter fields and manual notes block across re-runs."""
    if not existing_path.exists():
        return {}, _DEFAULT_USER_NOTES_BLOCK

    raw = existing_path.read_text(encoding="utf-8")
    preserved_fm: dict[str, Any] = {}

    if raw.startswith("---\n"):
        end_idx = raw.find("\n---\n", 4)
        if end_idx != -1:
            fm_text = raw[4:end_idx]
            try:
                loaded = yaml.safe_load(fm_text)
                if isinstance(loaded, dict):
                    for key in ("review_status", "rating", "user_tags"):
                        if key in loaded:
                            preserved_fm[key] = loaded[key]
            except yaml.YAMLError:
                pass

    start_idx = raw.find(_USER_NOTES_START)
    if start_idx != -1:
        end_marker_idx = raw.find(_USER_NOTES_END, start_idx)
        if end_marker_idx != -1:
            user_block = raw[start_idx : end_marker_idx + len(_USER_NOTES_END)]
        else:
            user_block = raw[start_idx:].rstrip() + f"\n{_USER_NOTES_END}"
    else:
        user_block = _DEFAULT_USER_NOTES_BLOCK

    return preserved_fm, user_block


def _dump_frontmatter(data: dict[str, Any]) -> str:
    dumped = yaml.safe_dump(data, sort_keys=False, allow_unicode=True, default_flow_style=False).strip()
    return f"---\n{dumped}\n---\n"


def write_transcript_note(
    report: VideoReport,
    transcript: TranscriptResult,
    transcripts_dir: Path,
) -> Path:
    """Write an isolated timestamped transcript note in 40 - Transcripts/."""
    path = transcripts_dir / f"{report.video_id} - Transcript.md"
    fm = _dump_frontmatter(
        {
            "type": "youtube-transcript",
            "video_id": report.video_id,
            "title": report.title,
            "channel": report.channel,
            "url": report.url,
            "language": transcript.language,
            "source": transcript.source,
        }
    )
    body = format_timestamped_lines(transcript.segments)
    content = (
        f"{fm}"
        f"# Full Transcript: {report.title}\n\n"
        f"- **Video Note:** [[{video_note_stem(report.channel, report.title, report.video_id)}|{report.title}]]\n"
        f"- **Source URL:** {report.url}\n\n"
        f"---\n\n"
        f"{body}\n"
    )
    path.write_text(content, encoding="utf-8")
    return path


def write_video_note(
    report: VideoReport,
    settings: Settings,
    transcript: TranscriptResult | None = None,
    canonical_tool_map: dict[str, str] | None = None,
    active_tool_hubs: set[str] | None = None,
    active_topic_hubs: set[str] | None = None,
) -> tuple[Path, Path | None]:
    """Render and write a single video note (and optional transcript note) into the vault."""
    dirs = ensure_vault_folders(settings.obsidian_vault_path)
    stem = video_note_stem(report.channel, report.title, report.video_id)
    note_path = dirs["videos"] / f"{stem}.md"

    transcript_path: Path | None = None
    transcript_link = ""
    if settings.include_vault_transcripts:
        if transcript is not None:
            transcript_path = write_transcript_note(report, transcript, dirs["transcripts"])
        candidate = dirs["transcripts"] / f"{report.video_id} - Transcript.md"
        if candidate.exists():
            transcript_link = f"[[{report.video_id} - Transcript|Full Transcript]]"

    preserved_fm, user_notes_block = extract_preserved_user_state(note_path)
    tool_map = canonical_tool_map or {}
    tool_hubs = active_tool_hubs or set()
    topic_hubs = active_topic_hubs or set()

    normalized_tools: list[str] = []
    seen_tools: set[str] = set()
    for t in report.tools_and_resources:
        canon = tool_map.get(t.name.strip().lower(), t.name.strip())
        if canon and canon not in seen_tools:
            seen_tools.add(canon)
            normalized_tools.append(canon)

    fm_data: dict[str, Any] = {
        "type": "youtube-video",
        "video_id": report.video_id,
        "url": report.url,
        "title": report.title,
        "channel": report.channel,
        "playlist": report.playlist_name or "Ad-Hoc",
        "duration_min": round(report.duration_sec / 60.0, 1) if report.duration_sec else 0.0,
        "upload_date": report.upload_date or None,
        "language": report.language_original,
        "transcript_source": report.transcript_source,
        "topics": report.topics,
        "business_models": report.business_models,
        "tools": normalized_tools,
        "risk_flags": len(report.limitations_and_risks),
        "review_status": preserved_fm.get("review_status", "unreviewed"),
        "rating": preserved_fm.get("rating", None),
        "user_tags": preserved_fm.get("user_tags", []),
        "analyzed_at": report.analyzed_at[:10],
    }

    def format_tool_cell(raw_name: str) -> str:
        canon = tool_map.get(raw_name.strip().lower(), raw_name.strip())
        safe_hub = sanitize_filename(canon, max_len=60)
        if safe_hub in tool_hubs:
            return f"[[{safe_hub}|{canon}]]"
        return f"**{canon}**"

    topic_links: list[str] = []
    for topic in report.topics:
        moc_stem = f"{sanitize_filename(topic, max_len=55)} MOC"
        if moc_stem in topic_hubs:
            topic_links.append(f"[[{moc_stem}|{topic}]]")

    env = _get_jinja_env()
    tmpl = env.get_template("video_note.md.j2")
    rendered = tmpl.render(
        frontmatter_yaml=_dump_frontmatter(fm_data),
        report=report,
        duration_formatted=format_timestamp(report.duration_sec),
        transcript_link=transcript_link,
        format_ts=format_timestamp,
        ts_url=build_timestamp_url,
        format_tool_cell=format_tool_cell,
        topic_links=topic_links,
        user_notes_block=user_notes_block,
    )
    note_path.write_text(rendered, encoding="utf-8")
    return note_path, transcript_path


def write_vault_knowledge_base(
    all_reports: list[VideoReport],
    consolidated: ConsolidatedReport | None,
    batch_name: str,
    settings: Settings,
) -> VaultSyncResult:
    """Synchronize video notes, canonical tool hubs, topic MOCs, consolidated report, and Bases."""
    dirs = ensure_vault_folders(settings.obsidian_vault_path)
    env = _get_jinja_env()
    result = VaultSyncResult()

    # 1. Build canonical alias map from consolidated master_tool_directory
    alias_to_canon: dict[str, str] = {}
    tool_summaries: dict[str, tuple[str, str, list[str]]] = {}
    if consolidated is not None:
        for entry in consolidated.master_tool_directory:
            canon = entry.canonical_name.strip()
            if not canon:
                continue
            alias_to_canon[canon.lower()] = canon
            for al in entry.aliases:
                if al.strip():
                    alias_to_canon[al.strip().lower()] = canon
            tool_summaries[canon] = (entry.category, entry.summary, entry.aliases)

    # 2. Aggregate mentions across all analyzed videos in vault
    video_stem_by_id: dict[str, str] = {}
    video_by_id: dict[str, VideoReport] = {}
    tool_mentions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    tool_video_ids: dict[str, set[str]] = defaultdict(set)
    topic_videos: dict[str, list[dict[str, str]]] = defaultdict(list)
    topic_tools: dict[str, set[str]] = defaultdict(set)

    for rep in all_reports:
        stem = video_note_stem(rep.channel, rep.title, rep.video_id)
        video_stem_by_id[rep.video_id] = stem
        video_by_id[rep.video_id] = rep

        rep_canon_tools: list[str] = []
        for t in rep.tools_and_resources:
            if not t.verified_in_source:
                continue
            canon = alias_to_canon.get(t.name.strip().lower(), t.name.strip())
            if not canon:
                continue
            rep_canon_tools.append(canon)
            tool_video_ids[canon].add(rep.video_id)
            tool_mentions[canon].append(
                {
                    "video_link": f"[[{stem}|{rep.title}]]",
                    "timestamp_label": format_timestamp(t.timestamp_sec),
                    "timestamp_url": build_timestamp_url(rep.video_id, t.timestamp_sec),
                    "purpose": t.purpose,
                    "pricing_note": t.pricing_note,
                    "category": t.category,
                }
            )

        one_liner = rep.executive_summary.split("\n")[0].strip()
        if len(one_liner) > 220:
            one_liner = one_liner[:217].rstrip() + "..."

        for topic in rep.topics:
            clean_topic = topic.strip()
            if not clean_topic:
                continue
            topic_videos[clean_topic].append(
                {
                    "wiki_link": f"[[{stem}|{rep.title}]]",
                    "channel": rep.channel,
                    "duration": format_timestamp(rep.duration_sec),
                    "summary_one_liner": one_liner,
                }
            )
            for ct in rep_canon_tools:
                topic_tools[clean_topic].add(ct)

    min_videos = settings.entity_hub_min_videos
    active_tool_names = {
        canon for canon, vids in tool_video_ids.items() if len(vids) >= min_videos
    }
    active_tool_hubs = {sanitize_filename(name, max_len=60) for name in active_tool_names}

    active_topics = {
        topic for topic, vids in topic_videos.items() if len(vids) >= min_videos
    }
    active_topic_hubs = {f"{sanitize_filename(t, max_len=55)} MOC" for t in active_topics}

    # 3. Re-sync video notes so canonical hub links stay up to date while preserving user notes
    for rep in all_reports:
        note_path, _ = write_video_note(
            rep,
            settings,
            transcript=None,
            canonical_tool_map=alias_to_canon,
            active_tool_hubs=active_tool_hubs,
            active_topic_hubs=active_topic_hubs,
        )
        result.video_note_paths.append(note_path)

    # 4. Write canonical tool hub notes (>= min_videos)
    tool_tmpl = env.get_template("tool_note.md.j2")
    for canon in sorted(active_tool_names):
        safe_name = sanitize_filename(canon, max_len=60)
        tool_path = dirs["tools"] / f"{safe_name}.md"
        preserved_fm, user_notes_block = extract_preserved_user_state(tool_path)
        mentions = tool_mentions[canon]
        cat, summary, aliases = tool_summaries.get(
            canon,
            (mentions[0]["category"] if mentions else "Tool", "", []),
        )
        fm_data = {
            "type": "tool-hub",
            "tool_name": canon,
            "category": cat,
            "mentioned_count": len(tool_video_ids[canon]),
            "user_tags": preserved_fm.get("user_tags", []),
        }
        rendered = tool_tmpl.render(
            frontmatter_yaml=_dump_frontmatter(fm_data),
            tool_name=canon,
            category=cat,
            summary=summary,
            aliases=aliases,
            mentions=mentions,
            user_notes_block=user_notes_block,
        )
        tool_path.write_text(rendered, encoding="utf-8")
        result.tool_hub_paths.append(tool_path)

    # 5. Write Topic MOCs (>= min_videos)
    moc_tmpl = env.get_template("topic_moc.md.j2")
    for topic in sorted(active_topics):
        moc_stem = f"{sanitize_filename(topic, max_len=55)} MOC"
        moc_path = dirs["topics"] / f"{moc_stem}.md"
        preserved_fm, user_notes_block = extract_preserved_user_state(moc_path)
        related_tool_links = [
            f"[[{sanitize_filename(t, max_len=60)}|{t}]]"
            for t in sorted(topic_tools[topic])
            if sanitize_filename(t, max_len=60) in active_tool_hubs
        ]
        fm_data = {
            "type": "topic-moc",
            "topic": topic,
            "video_count": len(topic_videos[topic]),
            "user_tags": preserved_fm.get("user_tags", []),
        }
        rendered = moc_tmpl.render(
            frontmatter_yaml=_dump_frontmatter(fm_data),
            topic_name=topic,
            videos=topic_videos[topic],
            related_tools=related_tool_links,
            user_notes_block=user_notes_block,
        )
        moc_path.write_text(rendered, encoding="utf-8")
        result.topic_moc_paths.append(moc_path)

    # 6. Write Consolidated Playlist / Batch Report
    if consolidated is not None:
        safe_batch = sanitize_filename(batch_name, max_len=60)
        cons_path = dirs["playlists"] / f"{safe_batch} - Consolidated Report.md"
        preserved_fm, user_notes_block = extract_preserved_user_state(cons_path)

        def format_citation(c: VideoCitation) -> str:
            stem = video_stem_by_id.get(c.video_id)
            ts_lbl = format_timestamp(c.timestamp_sec)
            ts_href = build_timestamp_url(c.video_id, c.timestamp_sec)
            if stem:
                return f"[[{stem}|{c.video_title}]] ([{ts_lbl}]({ts_href}))"
            return f"{c.video_title} ([{ts_lbl}]({ts_href}))"

        def format_tool_link(name: str) -> str:
            safe_hub = sanitize_filename(name, max_len=60)
            if safe_hub in active_tool_hubs:
                return f"[[{safe_hub}|{name}]]"
            return f"**{name}**"

        included_links = [
            f"[[{video_stem_by_id[vid]}|{video_by_id[vid].title}]] (*{video_by_id[vid].channel}*)"
            for vid in consolidated.included_video_ids
            if vid in video_stem_by_id
        ]
        fm_data = {
            "type": "consolidated-report",
            "batch_name": consolidated.batch_name,
            "video_count": consolidated.video_count,
            "generated_at": consolidated.generated_at[:10],
            "model_used": consolidated.model_used,
            "user_tags": preserved_fm.get("user_tags", []),
        }
        cons_tmpl = env.get_template("consolidated_report.md.j2")
        rendered_cons = cons_tmpl.render(
            frontmatter_yaml=_dump_frontmatter(fm_data),
            report=consolidated,
            format_citation=format_citation,
            format_tool_link=format_tool_link,
            included_video_links=included_links,
            user_notes_block=user_notes_block,
        )
        cons_path.write_text(rendered_cons, encoding="utf-8")
        result.consolidated_path = cons_path

    # 7. Write native Obsidian Bases (.base) & Research Home Dashboard
    lib_base_path = dirs["dashboards"] / "Video Research Library.base"
    lib_base_path.write_text(env.get_template("video_library.base.j2").render(), encoding="utf-8")

    tools_base_path = dirs["dashboards"] / "Tools & Platforms Directory.base"
    tools_base_path.write_text(env.get_template("tools_directory.base.j2").render(), encoding="utf-8")

    playlist_reports = sorted(dirs["playlists"].glob("*- Consolidated Report.md"))
    topic_mocs = sorted(dirs["topics"].glob("* MOC.md"))

    home_path = dirs["dashboards"] / "Research Home.md"
    _, home_user_notes = extract_preserved_user_state(home_path)
    home_lines = [
        _dump_frontmatter({"type": "research-home", "total_videos": len(all_reports)}).rstrip(),
        "# YouTube Business Research Knowledge Base",
        "",
        "> [!summary] Vault Overview",
        f"> - **Total Analyzed Videos:** {len(all_reports)}",
        f"> - **Topic MOCs:** {len(topic_mocs)} | **Canonical Tool Hubs:** {len(result.tool_hub_paths)}",
        "",
        "## Interactive Obsidian Bases Dashboards",
        "- [[Video Research Library.base|Open Video Research Library (Table & Review Kanban)]]",
        "- [[Tools & Platforms Directory.base|Open Tools & Platforms Directory]]",
        "",
        "## Consolidated Playlist & Batch Reports",
    ]
    if playlist_reports:
        for pr in playlist_reports:
            home_lines.append(f"- [[{pr.stem}]]")
    else:
        home_lines.append("- _No consolidated reports generated yet._")

    home_lines.extend(["", "## Topic Maps of Content (MOCs)"])
    if topic_mocs:
        for tm in topic_mocs:
            home_lines.append(f"- [[{tm.stem}]]")
    else:
        home_lines.append(f"- _Topic hubs appear automatically once a topic spans >= {min_videos} videos._")

    home_lines.extend(["", "---", home_user_notes, ""])
    home_path.write_text("\n".join(home_lines), encoding="utf-8")

    result.dashboard_paths = [lib_base_path, tools_base_path, home_path]
    return result
