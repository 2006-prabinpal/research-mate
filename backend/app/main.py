"""DocQA HTTP server.

Serves the REST API under /api and the browser UI from the frontend folder,
so the whole app runs on one address: http://127.0.0.1:8000
"""
from __future__ import annotations

import hashlib
import logging
import os
import uuid
from typing import Literal, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import config, llm, qa
from .chunking import chunk_segments
from .extract import ExtractionError, extract
from .retrieval import keyword_coverage, tokenize
from .store import Store

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("docqa")

config.FILES_DIR.mkdir(parents=True, exist_ok=True)
store = Store(config.DB_PATH)

app = FastAPI(title="DocQA", version="1.0.0", description="Ask questions about your documents.")

# Lets a frontend on another domain (for example Netlify) call this API.
app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)

MIME_TYPES = {
    ".pdf": "application/pdf",
    ".docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    ".txt": "text/plain; charset=utf-8",
    ".md": "text/markdown; charset=utf-8",
}
MAX_FILES_PER_UPLOAD = 20


# ------------------------------------------------------------------ models

class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=10000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    document_ids: Optional[list[str]] = None  # None = search every document
    history: list[HistoryMessage] = Field(default_factory=list, max_length=20)


# ------------------------------------------------------------------ health

@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "ai_provider": llm.provider_name(),
        "mode": "ai" if llm.provider_name() else "extractive",
        "documents": len(store.list_documents()),
    }


# ------------------------------------------------------------------ documents

@app.get("/api/documents")
def list_documents():
    return store.list_documents()


@app.post("/api/documents", status_code=201)
def upload_documents(files: list[UploadFile] = File(...)):
    """Upload one or more files. Each file is processed independently, so one bad file does not block the rest."""
    if len(files) > MAX_FILES_PER_UPLOAD:
        raise HTTPException(status_code=400, detail=f"Upload at most {MAX_FILES_PER_UPLOAD} files at a time.")

    results = []
    for upload in files:
        name = os.path.basename(upload.filename or "untitled")
        try:
            data = upload.file.read(config.MAX_UPLOAD_BYTES + 1)
            if len(data) > config.MAX_UPLOAD_BYTES:
                raise ExtractionError(f"The file is larger than {config.MAX_UPLOAD_MB} MB.")

            content_hash = hashlib.sha256(data).hexdigest()
            existing = store.find_by_hash(content_hash)
            if existing is not None:
                results.append({"filename": name, "status": "duplicate", "document": existing, "error": None})
                continue

            extracted = extract(name, data)
            chunks = chunk_segments(extracted.segments, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
            if not chunks:
                raise ExtractionError("No passages could be created from this file.")

            doc_id = uuid.uuid4().hex
            ext = os.path.splitext(name)[1].lower()
            (config.FILES_DIR / f"{doc_id}{ext}").write_bytes(data)
            document = store.add_document(
                doc_id=doc_id,
                filename=name,
                title=extracted.title,
                ext=ext,
                content_hash=content_hash,
                size_bytes=len(data),
                page_count=extracted.page_count,
                chunks=chunks,
            )
            log.info("Indexed %s: %d passages", name, len(chunks))
            results.append({"filename": name, "status": "completed", "document": document, "error": None})
        except ExtractionError as exc:
            results.append({"filename": name, "status": "failed", "document": None, "error": str(exc)})
        except Exception:
            log.exception("Failed to process %s", name)
            results.append({
                "filename": name,
                "status": "failed",
                "document": None,
                "error": "An unexpected error occurred while processing this file.",
            })
    return {"results": results}


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str):
    doc = store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@app.get("/api/documents/{doc_id}/file")
def get_document_file(doc_id: str):
    """Return the original file so the browser can open it, e.g. a PDF at a specific page."""
    doc = store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    path = config.FILES_DIR / f"{doc_id}{doc['ext']}"
    if not path.exists():
        raise HTTPException(status_code=404, detail="The original file is missing from storage.")
    return FileResponse(path, media_type=MIME_TYPES.get(doc["ext"], "application/octet-stream"))


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str):
    doc = store.delete_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    (config.FILES_DIR / f"{doc_id}{doc['ext']}").unlink(missing_ok=True)
    return {"deleted": doc_id}


# ------------------------------------------------------------------ questions

@app.post("/api/ask")
def ask(req: AskRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="The question is empty.")

    all_ids = {d["id"] for d in store.list_documents()}
    if not all_ids:
        return _empty_response(question, "no_documents", "Upload a PDF, DOCX, TXT or MD file first.")

    if req.document_ids is None:
        allowed = all_ids
    else:
        allowed = set(req.document_ids) & all_ids
    if not allowed:
        return _empty_response(question, "no_documents", "Select at least one document in the sidebar.")

    question_terms = set(tokenize(question))
    hits = store.search(question, config.TOP_K, allowed)

    # Short follow-ups such as "and in the second paper?" often only make sense with the previous
    # question. Use that context only when the question alone finds nothing, and never accept a
    # passage unless it covers keywords from the current question itself.
    if not _has_evidence(hits, question_terms) and req.history and len(question_terms) <= 4:
        previous = next((m.content for m in reversed(req.history) if m.role == "user"), "")
        if previous:
            hits = store.search(f"{previous} {question}", config.TOP_K, allowed)

    if not _has_evidence(hits, question_terms):
        return _empty_response(
            question,
            "no_evidence",
            "I couldn't find anything about that in the selected documents. "
            "Try different keywords, or check that the right documents are selected.",
        )

    history = [{"role": m.role, "content": m.content} for m in req.history]
    result = qa.answer_question(question, hits, history)
    result["question"] = question
    return result


def _has_evidence(hits, question_terms: set[str]) -> bool:
    return any(keyword_coverage(question_terms, h.record) >= config.MIN_COVERAGE for h in hits)


def _empty_response(question: str, mode: str, message: str) -> dict:
    return {
        "question": question,
        "answer": message,
        "mode": mode,
        "provider": None,
        "notice": None,
        "citations": [],
        "unverified_quotes": [],
    }


# ------------------------------------------------------------------ frontend

if config.FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=config.FRONTEND_DIR, html=True), name="frontend")
