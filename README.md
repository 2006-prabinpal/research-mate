# DocQA: Ask Your Documents

A browser app that reads the documents you upload (PDF, Word, text, Markdown) and answers your questions using only what those documents say. Every answer shows the source passages it came from, with file name, page and section.

## Features

- **Upload** one or many files by drag-and-drop or browse. Files are validated, duplicates are detected, and failures are reported per file.
- **Document library**: see each file's title, page count and passage count. Choose which documents a question searches. Open the original file, or open a PDF at the cited page.
- **Grounded answers.** Two modes:
  - **AI mode** (add an Anthropic or OpenAI API key): a language model writes a synthesized answer, but only from the retrieved passages, with numbered citations.
  - **Verbatim mode** (no key needed): the most relevant sentences are quoted word for word, each with its source.
- **Accuracy checks on every answer**:
  - Citations that point to nothing retrieved are removed.
  - Quoted text is checked against the documents. Anything that doesn't match is flagged.
  - If the documents don't contain the answer, the app says so instead of guessing.
  - Follow-up questions use the previous question for context, but a passage is only accepted if it matches the current question's keywords.
- **Persistent**: documents and their passages are stored in SQLite and survive restarts.

## Quick start

Requirements: Python 3.10 or newer.

**Windows (PowerShell)**

```powershell
cd docqa\backend
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run.py
```

**macOS / Linux**

```bash
cd docqa/backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python run.py
```

Then open **http://127.0.0.1:8000** in your browser. The server also serves the UI, so there is nothing else to start.

### Turning on AI answers

Copy `backend/.env.example` to `backend/.env` and add a key:

```
ANTHROPIC_API_KEY=your-key-here
```

Or set it for one session. PowerShell: `$env:ANTHROPIC_API_KEY="your-key-here"`. macOS/Linux: `export ANTHROPIC_API_KEY=your-key-here`.

Restart the server. The sidebar shows which mode is active. `OPENAI_API_KEY` also works. Models can be changed with `ANTHROPIC_MODEL` or `OPENAI_MODEL`.

### Scanned PDFs

Scanned PDFs have no text layer. To read them, install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and make sure the `tesseract` command works in a terminal. Then upload the file again. Without it, the app reports that no readable text was found.

## How it works

```
Upload ─► extract text per page and section (PyMuPDF / python-docx)
        ─► split into passages that never cross a page or section boundary
        ─► index passages (BM25 with Porter stemming, stored in SQLite)

Question ─► retrieve the best passages from the selected documents
         ─► check that they actually cover the question's keywords
         ─► AI mode: the model writes an answer from numbered SOURCES
            Verbatim mode: the best sentences are quoted
         ─► validate citations and quotes ─► show answer + evidence
```

The model never searches the documents itself. The app retrieves the evidence first, and the model is only allowed to use it.

## Project structure

```
docqa/
├── backend/
│   ├── app/
│   │   ├── config.py      settings from environment variables
│   │   ├── extract.py     PDF / DOCX / TXT / MD extraction with pages and sections
│   │   ├── chunking.py    sentence-aware passages that keep page and section labels
│   │   ├── retrieval.py   BM25 search, stemming and keyword coverage
│   │   ├── store.py       SQLite storage for documents and passages
│   │   ├── llm.py         optional Anthropic / OpenAI answer generation
│   │   ├── qa.py          answer assembly, citation and quote validation
│   │   └── main.py        FastAPI routes and static file serving
│   ├── tests/test_docqa.py
│   ├── run.py
│   ├── requirements.txt
│   └── .env.example
└── frontend/
    ├── index.html
    ├── styles.css
    └── app.js
```

## API

Interactive docs are at http://127.0.0.1:8000/docs.

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/health` | Status and answer mode |
| GET | `/api/documents` | List documents |
| POST | `/api/documents` | Upload one or more files (multipart field `files`) |
| GET | `/api/documents/{id}` | Document details |
| GET | `/api/documents/{id}/file` | Original file (for opening a PDF at a page) |
| DELETE | `/api/documents/{id}` | Delete a document and its passages |
| POST | `/api/ask` | Ask a question. Body: `question`, optional `document_ids`, optional `history` |

## Tests

```bash
cd backend
python -m pytest -q
```

The suite covers extraction of each file type, that passages never mix pages or sections, retrieval ranking, citation and quote validation, the AI path (with the provider mocked), and the HTTP API.

## Configuration

All settings are environment variables (see `backend/.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `CHUNK_SIZE` | 900 | Target passage length in characters |
| `CHUNK_OVERLAP` | 150 | Characters shared between neighbouring passages |
| `TOP_K` | 6 | Passages passed to the answer step |
| `MIN_COVERAGE` | 0.25 | Share of question keywords a passage must contain |
| `MAX_UPLOAD_MB` | 25 | Per-file size limit |
| `DOCQA_DATA_DIR` | `backend/data` | Where the database and uploaded files are kept |

## Limitations

- **Keyword retrieval, not semantic.** Search matches words (with stemming), not meaning. A question that uses completely different vocabulary from the document can miss. Rephrasing with the document's own terms helps.
- **Verbatim mode is not a summary.** Without an AI key, you get the most relevant sentences, not a synthesized answer.
- **AI answers are only as good as the retrieved passages.** The citation and quote checks catch fabricated references and quotes, but they cannot confirm that a paraphrase is faithful. Check important claims against the cited passage. The app shows the passage for each citation.
- **Tables and figures.** Table text is extracted row by row in Word files. In PDFs, tables are read as plain text lines, so column alignment can be lost. Charts and images are not read.
- **Single user, no login.** The app is meant for running on your own computer. Do not expose it to the internet without adding authentication.
- **Processing runs inside the upload request.** Very large PDFs (hundreds of pages) can take a while. The UI shows a progress message while this happens.

## Possible next steps

- Add semantic (embedding-based) retrieval alongside keyword search for better paraphrase matching.
- Add user accounts and per-user document isolation for hosted deployment.
- Stream AI answers token by token.
- Add a page-level PDF highlight of the cited sentence.
