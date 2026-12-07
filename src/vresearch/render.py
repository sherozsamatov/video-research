"""Obsidian-to-Print Markdown preprocessor and Playwright Chromium PDF exporter."""

from __future__ import annotations

import html
import os
import re
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape
from markdown_it import MarkdownIt
from playwright.async_api import Browser, Playwright, async_playwright


_TEMPLATES_DIR = Path(__file__).parent / "templates"
_CALLOUT_START_RE = re.compile(r"^>\s*\[!([A-Za-z0-9_-]+)\][+-]?\s*(.*)$")
_WIKILINK_RE = re.compile(r"\[\[([^\]|]+)(?:\|([^\]]+))?\]\]")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


def _strip_frontmatter(md_text: str) -> str:
    if md_text.startswith("---\n"):
        end_idx = md_text.find("\n---\n", 4)
        if end_idx != -1:
            return md_text[end_idx + 5 :]
    return md_text


def _replace_wikilinks(text: str, interactive: bool = False) -> str:
    def _sub(match: re.Match[str]) -> str:
        target = match.group(1).strip()
        alias = match.group(2).strip() if match.group(2) else target
        if interactive:
            return (
                f'<a href="#" class="wikilink" data-wikilink="{html.escape(target)}">'
                f"{html.escape(alias)}</a>"
            )
        return f'<span class="wikilink">{html.escape(alias)}</span>'

    return _WIKILINK_RE.sub(_sub, text)


def _convert_obsidian_callouts(
    md_text: str,
    md_engine: MarkdownIt,
    interactive_wikilinks: bool = False,
) -> str:
    """Convert Obsidian `> [!type] title` blocks into styled HTML callout divs."""
    lines = md_text.splitlines()
    out_lines: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        match = _CALLOUT_START_RE.match(lines[i])
        if not match:
            out_lines.append(lines[i])
            i += 1
            continue

        ctype = match.group(1).lower()
        title = match.group(2).strip() or ctype.capitalize()
        body_lines: list[str] = []
        i += 1
        while i < n and lines[i].startswith(">"):
            stripped = lines[i][1:]
            if stripped.startswith(" "):
                stripped = stripped[1:]
            body_lines.append(stripped)
            i += 1

        inner_md = "\n".join(body_lines)
        inner_md = inner_md.replace("- [ ] ", "- &#9744; ").replace("- [x] ", "- &#9745; ")
        inner_md = _replace_wikilinks(inner_md, interactive=interactive_wikilinks)
        body_html = md_engine.render(inner_md)
        title_html = _replace_wikilinks(html.escape(title), interactive=interactive_wikilinks)
        callout_html = (
            f'<div class="callout callout-{html.escape(ctype)}">'
            f'<div class="callout-title">{title_html}</div>'
            f'<div class="callout-body">{body_html}</div>'
            f"</div>\n"
        )
        out_lines.append(callout_html)

    return "\n".join(out_lines)


def obsidian_markdown_to_body_html(
    md_text: str,
    interactive_wikilinks: bool = False,
) -> str:
    """Render Obsidian Markdown (excluding YAML frontmatter) into an HTML fragment."""
    md_engine = MarkdownIt("commonmark", {"html": True, "linkify": True}).enable("table")
    body = _strip_frontmatter(md_text)
    body = _HTML_COMMENT_RE.sub("", body)
    body = _convert_obsidian_callouts(body, md_engine, interactive_wikilinks=interactive_wikilinks)
    body = body.replace("- [ ] ", "- &#9744; ").replace("- [x] ", "- &#9745; ")
    body = _replace_wikilinks(body, interactive=interactive_wikilinks)
    return md_engine.render(body)


def obsidian_markdown_to_html(md_text: str, doc_title: str) -> str:
    """Preprocess Obsidian Markdown (frontmatter, callouts, wiki-links) into print HTML."""
    body_html = obsidian_markdown_to_body_html(md_text, interactive_wikilinks=False)

    env = Environment(
        loader=FileSystemLoader(str(_TEMPLATES_DIR)),
        autoescape=select_autoescape(enabled_extensions=("html", "xml")),
    )
    tmpl = env.get_template("report_print.html.j2")
    return tmpl.render(doc_title=doc_title, body_html=body_html)


def _find_cached_chromium_executables() -> list[Path]:
    """Locate any already-downloaded Playwright Chromium/headless-shell binaries."""
    roots: list[Path] = []
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        roots.append(Path(local_app) / "ms-playwright")
    roots.append(Path.home() / ".cache" / "ms-playwright")

    candidates: list[Path] = []
    for root in roots:
        if not root.exists():
            continue
        for pattern in (
            "chromium_headless_shell-*/chrome-headless-shell-*/chrome-headless-shell*",
            "chromium-*/chrome-*/chrome*",
        ):
            for match in sorted(root.glob(pattern), reverse=True):
                if match.is_file() and match.name in {
                    "chrome-headless-shell.exe",
                    "chrome-headless-shell",
                    "chrome.exe",
                    "chrome",
                }:
                    candidates.append(match)
    return candidates


async def _launch_chromium(p: Playwright) -> Browser:
    """Launch Playwright Chromium, falling back to cached revisions or Edge/Chrome."""
    try:
        return await p.chromium.launch()
    except Exception as primary_exc:
        for exe in _find_cached_chromium_executables():
            try:
                return await p.chromium.launch(executable_path=str(exe))
            except Exception:
                continue
        for channel in ("msedge", "chrome"):
            try:
                return await p.chromium.launch(channel=channel)
            except Exception:
                continue
        raise RuntimeError(
            f"Could not launch Chromium for PDF export ({primary_exc}). "
            "Run `.venv\\Scripts\\playwright.exe install chromium`."
        ) from primary_exc


async def export_markdown_files_to_pdf(
    pairs: list[tuple[Path, Path]],
) -> list[Path]:
    """Render multiple (markdown_path, pdf_output_path) pairs reusing one Chromium instance."""
    if not pairs:
        return []

    generated: list[Path] = []
    async with async_playwright() as p:
        browser = await _launch_chromium(p)
        try:
            page = await browser.new_page()
            for md_path, pdf_path in pairs:
                if not md_path.exists():
                    continue
                md_text = md_path.read_text(encoding="utf-8")
                html_doc = obsidian_markdown_to_html(md_text, doc_title=md_path.stem)
                pdf_path.parent.mkdir(parents=True, exist_ok=True)
                await page.set_content(html_doc, wait_until="load")
                await page.pdf(
                    path=str(pdf_path),
                    format="A4",
                    print_background=True,
                    margin={"top": "16mm", "bottom": "18mm", "left": "14mm", "right": "14mm"},
                )
                generated.append(pdf_path)
        finally:
            await browser.close()

    return generated
