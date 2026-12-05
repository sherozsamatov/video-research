# `vresearch` — Hybrid YouTube Research & Obsidian Knowledge Base Pipeline

`vresearch` processes YouTube playlists and video lists into verified, citation-grounded individual video notes, consolidated cross-video research reports, native Obsidian Bases (`.base`) dashboards, and print-ready PDF exports.

## Quickstart

1. Create environment and install dependencies:
   ```powershell
   uv venv .venv
   .\.venv\Scripts\Activate.ps1
   uv pip install -e ".[dev]"
   ```
2. Copy `.env.example` to `.env` and add at least `GEMINI_API_KEY`.
3. Run a playlist or URL file:
   ```powershell
   vresearch run "https://www.youtube.com/playlist?list=..." --name ecommerce_research --pdf
   ```
4. Open `./vault` as a vault in **Obsidian** and browse `00 - Dashboards/Research Home.md` and `00 - Dashboards/Video Research Library.base`.
