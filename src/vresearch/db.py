"""Async SQLite state persistence for resumable ingestion, analysis, and synthesis."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import aiosqlite


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS batches (
    name TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS videos (
    video_id TEXT PRIMARY KEY,
    url TEXT NOT NULL,
    title TEXT NOT NULL DEFAULT '',
    channel TEXT NOT NULL DEFAULT '',
    duration_sec INTEGER NOT NULL DEFAULT 0,
    upload_date TEXT NOT NULL DEFAULT '',
    metadata_json TEXT NOT NULL DEFAULT '{}',
    transcript_hash TEXT NOT NULL DEFAULT '',
    transcript_source TEXT NOT NULL DEFAULT '',
    language TEXT NOT NULL DEFAULT '',
    transcript_path TEXT NOT NULL DEFAULT '',
    report_path TEXT NOT NULL DEFAULT '',
    model_used TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL DEFAULT 'discovered',
    error_message TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS batch_videos (
    batch_name TEXT NOT NULL,
    video_id TEXT NOT NULL,
    position INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (batch_name, video_id),
    FOREIGN KEY (batch_name) REFERENCES batches(name) ON DELETE CASCADE,
    FOREIGN KEY (video_id) REFERENCES videos(video_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS stt_usage (
    usage_date TEXT PRIMARY KEY,
    groq_audio_seconds INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS syntheses (
    batch_name TEXT PRIMARY KEY,
    report_path TEXT NOT NULL,
    video_count INTEGER NOT NULL,
    model_used TEXT NOT NULL DEFAULT '',
    generated_at TEXT NOT NULL,
    FOREIGN KEY (batch_name) REFERENCES batches(name) ON DELETE CASCADE
);
"""


class StateDB:
    """SQLite state store for idempotent, resumable pipeline runs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    async def __aenter__(self) -> StateDB:
        await self.connect()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.close()

    async def connect(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.db_path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.executescript(SCHEMA_SQL)
        await self._conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("StateDB is not connected")
        return self._conn

    async def upsert_batch(self, name: str, source: str) -> None:
        now = _utc_now()
        await self.conn.execute(
            """
            INSERT INTO batches (name, source, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                source = excluded.source,
                updated_at = excluded.updated_at
            """,
            (name, source, now, now),
        )
        await self.conn.commit()

    async def register_discovered_video(
        self,
        batch_name: str,
        video_id: str,
        url: str,
        position: int,
        title: str = "",
        channel: str = "",
        duration_sec: int = 0,
    ) -> None:
        now = _utc_now()
        await self.conn.execute(
            """
            INSERT INTO videos (video_id, url, title, channel, duration_sec, status, updated_at)
            VALUES (?, ?, ?, ?, ?, 'discovered', ?)
            ON CONFLICT(video_id) DO UPDATE SET
                url = excluded.url,
                title = CASE WHEN videos.title = '' THEN excluded.title ELSE videos.title END,
                channel = CASE WHEN videos.channel = '' THEN excluded.channel ELSE videos.channel END,
                duration_sec = CASE WHEN videos.duration_sec = 0 THEN excluded.duration_sec ELSE videos.duration_sec END,
                updated_at = excluded.updated_at
            """,
            (video_id, url, title, channel, duration_sec, now),
        )
        await self.conn.execute(
            """
            INSERT OR IGNORE INTO batch_videos (batch_name, video_id, position)
            VALUES (?, ?, ?)
            """,
            (batch_name, video_id, position),
        )
        await self.conn.commit()

    async def mark_transcribed(
        self,
        video_id: str,
        metadata_json: str,
        title: str,
        channel: str,
        duration_sec: int,
        upload_date: str,
        transcript_hash: str,
        transcript_source: str,
        language: str,
        transcript_path: Path,
    ) -> None:
        now = _utc_now()
        await self.conn.execute(
            """
            UPDATE videos
            SET title = ?,
                channel = ?,
                duration_sec = ?,
                upload_date = ?,
                metadata_json = ?,
                transcript_hash = ?,
                transcript_source = ?,
                language = ?,
                transcript_path = ?,
                status = CASE WHEN status = 'analyzed' AND transcript_hash = ? THEN 'analyzed' ELSE 'transcribed' END,
                error_message = '',
                updated_at = ?
            WHERE video_id = ?
            """,
            (
                title,
                channel,
                duration_sec,
                upload_date,
                metadata_json,
                transcript_hash,
                transcript_source,
                language,
                str(transcript_path),
                transcript_hash,
                now,
                video_id,
            ),
        )
        await self.conn.commit()

    async def mark_analyzed(
        self,
        video_id: str,
        report_path: Path,
        model_used: str,
    ) -> None:
        await self.conn.execute(
            """
            UPDATE videos
            SET report_path = ?,
                model_used = ?,
                status = 'analyzed',
                error_message = '',
                updated_at = ?
            WHERE video_id = ?
            """,
            (str(report_path), model_used, _utc_now(), video_id),
        )
        await self.conn.commit()

    async def mark_failed(self, video_id: str, error_message: str) -> None:
        await self.conn.execute(
            """
            UPDATE videos
            SET status = 'failed',
                error_message = ?,
                updated_at = ?
            WHERE video_id = ?
            """,
            (error_message[:2000], _utc_now(), video_id),
        )
        await self.conn.commit()

    async def get_video(self, video_id: str) -> dict[str, Any] | None:
        cursor = await self.conn.execute("SELECT * FROM videos WHERE video_id = ?", (video_id,))
        row = await cursor.fetchone()
        return dict(row) if row else None

    async def get_batch_videos(self, batch_name: str) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            """
            SELECT v.*, bv.position
            FROM videos v
            JOIN batch_videos bv ON v.video_id = bv.video_id
            WHERE bv.batch_name = ?
            ORDER BY bv.position ASC
            """,
            (batch_name,),
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_all_analyzed_reports(self) -> list[dict[str, Any]]:
        cursor = await self.conn.execute(
            "SELECT * FROM videos WHERE status = 'analyzed' AND report_path != '' ORDER BY updated_at ASC"
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def list_batches(self) -> list[dict[str, Any]]:
        """List all batches with video counts and latest synthesis info for CLI/Web UI."""
        cursor = await self.conn.execute(
            """
            SELECT b.name,
                   b.source,
                   b.created_at,
                   b.updated_at,
                   COUNT(bv.video_id) AS total_videos,
                   SUM(CASE WHEN v.status = 'analyzed' THEN 1 ELSE 0 END) AS analyzed_videos,
                   SUM(CASE WHEN v.status = 'failed' THEN 1 ELSE 0 END) AS failed_videos,
                   s.report_path AS synthesis_path,
                   s.generated_at AS synthesized_at
            FROM batches b
            LEFT JOIN batch_videos bv ON b.name = bv.batch_name
            LEFT JOIN videos v ON bv.video_id = v.video_id
            LEFT JOIN syntheses s ON b.name = s.batch_name
            GROUP BY b.name
            ORDER BY b.updated_at DESC
            """
        )
        rows = await cursor.fetchall()
        return [dict(r) for r in rows]

    async def get_groq_audio_seconds_today(self) -> int:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        cursor = await self.conn.execute(
            "SELECT groq_audio_seconds FROM stt_usage WHERE usage_date = ?",
            (today,),
        )
        row = await cursor.fetchone()
        return int(row["groq_audio_seconds"]) if row else 0

    async def add_groq_audio_seconds_today(self, seconds: int) -> None:
        today = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        await self.conn.execute(
            """
            INSERT INTO stt_usage (usage_date, groq_audio_seconds)
            VALUES (?, ?)
            ON CONFLICT(usage_date) DO UPDATE SET
                groq_audio_seconds = stt_usage.groq_audio_seconds + excluded.groq_audio_seconds
            """,
            (today, max(0, int(seconds))),
        )
        await self.conn.commit()

    async def record_synthesis(
        self,
        batch_name: str,
        report_path: Path,
        video_count: int,
        model_used: str,
    ) -> None:
        await self.conn.execute(
            """
            INSERT INTO syntheses (batch_name, report_path, video_count, model_used, generated_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(batch_name) DO UPDATE SET
                report_path = excluded.report_path,
                video_count = excluded.video_count,
                model_used = excluded.model_used,
                generated_at = excluded.generated_at
            """,
            (batch_name, str(report_path), video_count, model_used, _utc_now()),
        )
        await self.conn.commit()

    async def get_batch_summary_counts(self, batch_name: str) -> dict[str, int]:
        cursor = await self.conn.execute(
            """
            SELECT v.status, COUNT(*) AS cnt
            FROM videos v
            JOIN batch_videos bv ON v.video_id = bv.video_id
            WHERE bv.batch_name = ?
            GROUP BY v.status
            """,
            (batch_name,),
        )
        rows = await cursor.fetchall()
        counts = {"discovered": 0, "transcribed": 0, "analyzed": 0, "failed": 0, "total": 0}
        for row in rows:
            status = row["status"]
            cnt = int(row["cnt"])
            counts[status] = counts.get(status, 0) + cnt
            counts["total"] += cnt
        return counts

    @staticmethod
    def load_cached_json(path_str: str) -> dict[str, Any] | None:
        if not path_str:
            return None
        path = Path(path_str)
        if not path.exists():
            return None
        return json.loads(path.read_text(encoding="utf-8"))
