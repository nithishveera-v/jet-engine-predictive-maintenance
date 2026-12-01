# syntax=docker/dockerfile:1
# One slim image for both services; compose picks the command.
FROM python:3.12-slim AS base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TURBOFAN_MODELS_DIR=/app/models \
    TURBOFAN_RAW_DIR=/app/data/raw

WORKDIR /app

# CPU-only torch keeps the image small (the default PyPI wheel pulls CUDA libraries).
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu ".[serve]"

COPY configs ./configs
COPY reports ./reports

# Models and raw data are mounted at runtime (gitignored), never baked in.
RUN useradd --create-home --uid 10001 appuser \
    && mkdir -p /app/models /app/data/raw /app/mlruns \
    && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status==200 else 1)"

CMD ["uvicorn", "turbofan_pdm.api.app:app", "--host", "0.0.0.0", "--port", "8000"]
