"""Tests for DocQA. Run from the backend folder with: python -m pytest -q"""
import io
import os
import tempfile

# Use an isolated data folder and force verbatim mode, whatever keys are set on the machine.
os.environ["DOCQA_DATA_DIR"] = tempfile.mkdtemp(prefix="docqa-test-")
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""

import docx  # noqa: E402
import pymupdf  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app import config, qa  # noqa: E402
from app.chunking import chunk_segments, split_text  # noqa: E402
from app.extract import ExtractionError, extract  # noqa: E402
from app.main import app  # noqa: E402
from app.retrieval import ChunkRecord, SearchIndex, tokenize  # noqa: E402


def make_pdf() -> bytes:
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 80), "Retrieval Systems Survey", fontsize=20)
    page1.insert_text((72, 120), "Introduction", fontsize=16)
    page1.insert_textbox(
        pymupdf.Rect(72, 135, 520, 400),
        "Retrieval augmented generation combines a retriever with a language model. "
        "This survey covers dense retrievers and their training.",
        fontsize=11,
    )
    page2 = doc.new_page()
    page2.insert_text((72, 80), "Limitations", fontsize=16)
    page2.insert_textbox(
        pymupdf.Rect(72, 100, 520, 400),
        "A major limitation is hallucination when retrieved passages are missing. "
        "Latency grows with the number of retrieved chunks. "
        "The evaluation used 3,412 questions from the NQ dataset.",
        fontsize=11,
    )
    data = doc.tobytes()
    doc.close()
    return data


def make_docx() -> bytes:
    document = docx.Document()
    document.add_heading("Methods", level=1)
    document.add_paragraph("We fine-tune BERT on the SQuAD dataset for extractive question answering.")
    buffer = io.BytesIO()
    document.save(buffer)
    return buffer.getvalue()


def record(chunk_id, text, page=1, section=None, doc_id="d1", filename="a.pdf"):
    return ChunkRecord(chunk_id=chunk_id, doc_id=doc_id, filename=filename, title="T",
                       page=page, section=section, text=text)


# ---------------------------------------------------------------- extraction

def test_pdf_extraction_keeps_pages_sections_and_title():
    result = extract("survey.pdf", make_pdf())
    assert result.title == "Retrieval Systems Survey"
    assert result.page_count == 2
    limitation = [s for s in result.segments if s.section == "Limitations"]
    assert limitation and limitation[0].number == 2
    assert "hallucination" in limitation[0].text


def test_docx_extraction_detects_heading_section():
    result = extract("paper.docx", make_docx())
    methods = [s for s in result.segments if s.section == "Methods"]
    assert methods and "SQuAD" in methods[0].text
    assert methods[0].number is None


def test_markdown_headings_become_sections():
    result = extract("notes.md", b"# Intro\nHello world.\n\n## Results\nAccuracy was high.\n")
    sections = {s.section: s.text for s in result.segments}
    assert "Accuracy was high." in sections["Results"]


def test_unsupported_and_invalid_files_are_rejected():
    for name, data in [("virus.exe", b"MZ..."), ("fake.pdf", b"not a pdf"), ("empty.txt", b"")]:
        try:
            extract(name, data)
        except ExtractionError:
            continue
        raise AssertionError(f"{name} should have been rejected")


# ---------------------------------------------------------------- chunking

def test_chunks_never_mix_pages_or_sections():
    result = extract("survey.pdf", make_pdf())
    chunks = chunk_segments(result.segments, size=120, overlap=30)
    for chunk in chunks:
        if "hallucination" in chunk.text or "Latency" in chunk.text:
            assert chunk.page == 2 and chunk.section == "Limitations"
        if "dense retrievers" in chunk.text:
            assert chunk.page == 1 and chunk.section == "Introduction"


def test_long_text_is_split_within_size_and_keeps_all_sentences():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    pieces = split_text(text, size=300, overlap=60)
    assert all(len(p) <= 300 for p in pieces)
    assert "Sentence number 0 is here." in pieces[0]
    assert "Sentence number 199 is here." in pieces[-1]


# ---------------------------------------------------------------- retrieval

def build_index():
    result = extract("survey.pdf", make_pdf())
    chunks = chunk_segments(result.segments, size=900, overlap=150)
    records = [
        ChunkRecord(chunk_id=i, doc_id="d1", filename="survey.pdf", title=result.title,
                    page=c.page, section=c.section, text=c.text)
        for i, c in enumerate(chunks)
    ]
    return SearchIndex(records)


def test_stemming_matches_word_variants():
    assert tokenize("limitations") == tokenize("limitation")
    assert tokenize("evaluated") == tokenize("evaluation")


def test_retrieval_returns_the_correct_page_first():
    index = build_index()
    hits = index.search("What are the limitations when passages are missing?", top_k=3)
    assert hits and hits[0].record.page == 2
    assert hits[0].coverage > 0.5


def test_unrelated_question_has_low_coverage():
    index = build_index()
    hits = index.search("stock market dividend yields", top_k=3)
    assert all(h.coverage < 0.25 for h in hits)


def test_document_filter_excludes_other_documents():
    index = build_index()
    hits = index.search("hallucination limitation", top_k=3, doc_ids={"someone-else"})
    assert hits == []


# ---------------------------------------------------------------- answers

def test_citation_validation_drops_invented_tags():
    text, used = qa.validate_citations("Fact one [S1]. Fact two [S9].", source_count=2)
    assert used == [1]
    assert "[S9]" not in text and "[S1]" in text


def test_quote_verification_flags_fabricated_quotes():
    sources = [record(0, "The evaluation used 3,412 questions from the NQ dataset.")]
    assert qa.find_unverified_quotes('It used "3,412 questions from the NQ dataset" here.', sources) == []
    assert qa.find_unverified_quotes('It used "5,000 questions from the NQ dataset" here.', sources)


def test_extractive_answer_quotes_real_sentences():
    sources = [record(0, "A major limitation is hallucination when retrieved passages are missing. Other text.")]
    answer = qa.extractive_answer("What is the major limitation?", sources)
    assert "hallucination when retrieved passages are missing." in answer
    assert "[S1]" in answer
    assert qa.find_unverified_quotes(answer, sources) == []


# ---------------------------------------------------------------- HTTP API

client = TestClient(app)


def upload(name, data, mime="application/octet-stream"):
    return client.post("/api/documents", files=[("files", (name, data, mime))])


def test_health_reports_extractive_mode():
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["mode"] == "extractive"


def test_full_flow_upload_ask_duplicate_delete():
    pdf_bytes = make_pdf()
    response = upload("survey.pdf", pdf_bytes, "application/pdf")
    assert response.status_code == 201
    result = response.json()["results"][0]
    assert result["status"] == "completed"
    doc_id = result["document"]["id"]

    again = upload("survey_copy.pdf", pdf_bytes, "application/pdf").json()["results"][0]
    assert again["status"] == "duplicate"

    answer = client.post("/api/ask", json={
        "question": "How many questions were used in the evaluation?",
        "document_ids": [doc_id],
        "history": [],
    }).json()
    assert answer["mode"] == "extractive"
    assert "3,412 questions" in answer["answer"]
    assert answer["citations"] and answer["citations"][0]["page"] == 2
    assert answer["citations"][0]["section"] == "Limitations"

    file_response = client.get(f"/api/documents/{doc_id}/file")
    assert file_response.status_code == 200
    assert file_response.content[:5] == b"%PDF-"

    assert client.delete(f"/api/documents/{doc_id}").status_code == 200
    assert client.get(f"/api/documents/{doc_id}").status_code == 404


def test_unsupported_upload_is_reported_not_stored():
    result = upload("virus.exe", b"MZ\x90\x00").json()["results"][0]
    assert result["status"] == "failed"
    assert "not supported" in result["error"]


def test_question_without_evidence_is_declined():
    upload("survey.pdf", make_pdf(), "application/pdf")
    answer = client.post("/api/ask", json={"question": "Who won the 1998 cricket world cup?"}).json()
    assert answer["mode"] == "no_evidence"
    assert answer["citations"] == []


def test_follow_up_question_uses_previous_question_for_retrieval():
    upload("survey.pdf", make_pdf(), "application/pdf")
    answer = client.post("/api/ask", json={
        "question": "Which datasets?",
        "history": [
            {"role": "user", "content": "What is the evaluation dataset used in the survey?"},
            {"role": "assistant", "content": "The NQ dataset."},
        ],
    }).json()
    assert answer["mode"] == "extractive"
    assert answer["citations"]


def test_empty_question_is_rejected():
    response = client.post("/api/ask", json={"question": "   "})
    assert response.status_code == 422


def test_frontend_is_served():
    response = client.get("/")
    assert response.status_code == 200
    assert "Ask your documents" in response.text
    assert config.FRONTEND_DIR.exists()


# ---------------------------------------------------------------- AI path (provider mocked)

def test_ai_answer_citations_and_quotes_are_checked(monkeypatch):
    from app import llm

    captured = {}
    model_text = (
        'The main limitation is hallucination when passages are missing [S1]. '
        'It was measured as "exactly 99 percent of cases" [S7].'
    )

    class FakeResponse:
        status_code = 200
        text = ""

        def json(self):
            return {"content": [{"type": "text", "text": model_text}]}

    def fake_post(url, headers=None, json=None, timeout=None):
        captured["url"] = url
        captured["body"] = json
        return FakeResponse()

    monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "test-key")
    monkeypatch.setattr(llm, "config", config)
    monkeypatch.setattr(llm.httpx, "post", fake_post)
    try:
        upload("survey.pdf", make_pdf(), "application/pdf")
        answer = client.post("/api/ask", json={"question": "What is the major limitation?"}).json()
    finally:
        monkeypatch.setattr(config, "ANTHROPIC_API_KEY", "")

    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    sources_block = captured["body"]["messages"][-1]["content"]
    assert "[S1]" in sources_block and "hallucination" in sources_block
    assert answer["mode"] == "ai" and answer["provider"] == "anthropic"
    assert "[S7]" not in answer["answer"]                                   # invented citation removed
    assert [c["n"] for c in answer["citations"]] == [1]
    assert answer["unverified_quotes"] == ["exactly 99 percent of cases"]  # fabricated quote flagged


def test_unrelated_short_question_is_not_answered_from_previous_topic():
    upload("survey.pdf", make_pdf(), "application/pdf")
    history = [
        {"role": "user", "content": "What are the limitations when passages are missing?"},
        {"role": "assistant", "content": "Hallucination [S1]."},
    ]
    answer = client.post("/api/ask", json={"question": "What is the GDP of France?", "history": history}).json()
    assert answer["mode"] == "no_evidence"
    assert answer["citations"] == []


def test_cors_allows_configured_origin_only():
    allowed = client.options("/api/health", headers={
        "Origin": "http://127.0.0.1:8000",
        "Access-Control-Request-Method": "GET",
    })
    assert allowed.headers.get("access-control-allow-origin") == "http://127.0.0.1:8000"
    blocked = client.options("/api/health", headers={
        "Origin": "https://evil.example.com",
        "Access-Control-Request-Method": "GET",
    })
    assert "access-control-allow-origin" not in blocked.headers
