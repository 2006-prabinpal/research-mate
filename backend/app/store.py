"""SQLite storage for documents and their passages.

Documents and passages survive restarts. The search index lives in memory and
is rebuilt from the database after any change.
"""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from .chunking import Chunk
from .retrieval import ChunkRecord, Hit, SearchIndex

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id            TEXT PRIMARY KEY,
    filename      TEXT NOT NULL,
    title         TEXT NOT NULL,
    ext           TEXT NOT NULL,
    content_hash  TEXT NOT NULL UNIQUE,
    size_bytes    INTEGER NOT NULL,
    page_count    INTEGER,
    uploaded_at   TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id   TEXT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    idx      INTEGER NOT NULL,
    page     INTEGER,
    section  TEXT,
    text     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
"""

DOC_COLUMNS = "d.id, d.filename, d.title, d.ext, d.size_bytes, d.page_count, d.uploaded_at"


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(SCHEMA)
        self._lock = threading.RLock()
        self._index: SearchIndex | None = None

    # ------------------------------------------------------------ documents

    def find_by_hash(self, content_hash: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {DOC_COLUMNS}, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count "
                "FROM documents d WHERE d.content_hash = ?",
                (content_hash,),
            ).fetchone()
            return dict(row) if row else None

    def list_documents(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                f"SELECT {DOC_COLUMNS}, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count "
                "FROM documents d ORDER BY d.uploaded_at DESC"
            ).fetchall()
            return [dict(r) for r in rows]

    def get_document(self, doc_id: str) -> dict | None:
        with self._lock:
            row = self._conn.execute(
                f"SELECT {DOC_COLUMNS}, (SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunk_count "
                "FROM documents d WHERE d.id = ?",
                (doc_id,),
            ).fetchone()
            return dict(row) if row else None

    def add_document(
        self,
        *,
        doc_id: str,
        filename: str,
        title: str,
        ext: str,
        content_hash: str,
        size_bytes: int,
        page_count: int | None,
        chunks: list[Chunk],
    ) -> dict:
        uploaded_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self._lock:
            with self._conn:  # one transaction: the document and all its passages, or nothing
                self._conn.execute(
                    "INSERT INTO documents (id, filename, title, ext, content_hash, size_bytes, page_count, uploaded_at) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (doc_id, filename, title, ext, content_hash, size_bytes, page_count, uploaded_at),
                )
                self._conn.executemany(
                    "INSERT INTO chunks (doc_id, idx, page, section, text) VALUES (?, ?, ?, ?, ?)",
                    [(doc_id, c.index, c.page, c.section, c.text) for c in chunks],
                )
            self._index = None
        return self.get_document(doc_id)

    def delete_document(self, doc_id: str) -> dict | None:
        with self._lock:
            doc = self.get_document(doc_id)
            if doc is None:
                return None
            with self._conn:
                self._conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))  # cascades to chunks
            self._index = None
            return doc

    # ------------------------------------------------------------ search

    def search(self, query: str, top_k: int, doc_ids: set[str] | None) -> list[Hit]:
        with self._lock:
            if self._index is None:
                self._index = SearchIndex(self._load_records())
            index = self._index
        return index.search(query, top_k=top_k, doc_ids=doc_ids)

    def _load_records(self) -> list[ChunkRecord]:
        rows = self._conn.execute(
            "SELECT c.id, c.doc_id, c.page, c.section, c.text, d.filename, d.title "
            "FROM chunks c JOIN documents d ON d.id = c.doc_id "
            "ORDER BY d.uploaded_at, c.doc_id, c.idx"
        ).fetchall()
        return [
            ChunkRecord(
                chunk_id=r["id"],
                doc_id=r["doc_id"],
                filename=r["filename"],
                title=r["title"],
                page=r["page"],
                section=r["section"],
                text=r["text"],
            )
            for r in rows
        ]
