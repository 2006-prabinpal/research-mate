# Backend container (FastAPI + SQLite + PyMuPDF). Built and run by Render.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY backend/requirements.txt backend/requirements.txt
RUN pip install --no-cache-dir -r backend/requirements.txt

COPY backend backend
COPY frontend frontend

WORKDIR /app/backend

# Listen on all interfaces. Render provides PORT. Data goes to the mounted disk at /data.
ENV HOST=0.0.0.0 \
    DOCQA_DATA_DIR=/data

EXPOSE 8000
CMD ["python", "run.py"]
