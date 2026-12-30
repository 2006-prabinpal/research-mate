"""Central configuration. Every tunable value is read from an environment variable
so nothing needs to be edited in code. Defaults work out of the box."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent  # backend/


def _load_dotenv(path: Path) -> None:
    """Load KEY=VALUE lines from a .env file. Variables already set in the environment win."""
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(BASE_DIR / ".env")
FRONTEND_DIR = BASE_DIR.parent / "frontend"

DATA_DIR = Path(os.getenv("DOCQA_DATA_DIR", BASE_DIR / "data"))
FILES_DIR = DATA_DIR / "files"
DB_PATH = DATA_DIR / "docqa.db"

# Browser origins allowed to call the API when the frontend is hosted elsewhere (e.g. Netlify).
# Comma-separated, e.g. "https://myapp.netlify.app,http://localhost:8000"
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "http://127.0.0.1:8000,http://localhost:8000").split(",") if o.strip()]

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
MAX_UPLOAD_BYTES = MAX_UPLOAD_MB * 1024 * 1024

# Chunking: passages are packed up to CHUNK_SIZE characters, with CHUNK_OVERLAP
# characters of repeated context between neighbouring passages.
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "900"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "150"))

# Retrieval: how many passages to pass to the answer step, and the minimum share
# of the question's keywords a passage must contain before we trust it.
TOP_K = int(os.getenv("TOP_K", "6"))
MIN_COVERAGE = float(os.getenv("MIN_COVERAGE", "0.25"))

# Optional AI answer providers. With no key set, the app uses extractive mode.
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "").strip()
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-6")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "").strip()
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
