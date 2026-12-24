FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY moderation/ moderation/
COPY scripts/ scripts/
COPY data/dataset.tsv data/dataset.tsv
COPY artifacts/ artifacts/

# run as an unprivileged user
RUN useradd --create-home --uid 10001 app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "moderation.api:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "2"]
