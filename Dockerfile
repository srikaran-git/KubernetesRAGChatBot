# syntax=docker/dockerfile:1
FROM python:3.13-slim-bookworm AS base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    LOGFIRE_SEND_TO_LOGFIRE=if-token-present
WORKDIR /app

COPY requirements.txt .
RUN --mount=from=ghcr.io/astral-sh/uv:0.13.10,source=/uv,target=/bin/uv \
    apt-get update \
    && apt-get install -y --no-install-recommends build-essential libgomp1 libmagic1 \
    && uv pip install --system --no-cache --torch-backend cpu -r requirements.txt \
    && apt-get purge -y --auto-remove build-essential \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home --uid 10001 chatbot \
    && install -d -o chatbot -g chatbot /app/processed_data
COPY app/ app/
COPY ui/ ui/
USER chatbot

FROM base AS test
USER root
RUN python -m pip install --no-cache-dir pytest
COPY tests/ tests/
COPY evals/ evals/
USER chatbot
CMD ["python", "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider"]

FROM base AS runtime
EXPOSE 8000 8501
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
