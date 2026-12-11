# Single-container CPU deployment (Hugging Face Spaces Docker SDK & production demo)
# Stage 1: Build React + Vite + Tailwind frontend bundle
FROM node:20-alpine AS frontend-builder

WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci

COPY frontend ./
ARG VITE_API_BASE_URL=/api
ENV VITE_API_BASE_URL=$VITE_API_BASE_URL
RUN npm run build

# Stage 2: Build Python virtualenv with CPU PyTorch and backend dependencies
FROM python:3.11-slim AS backend-builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY backend/pyproject.toml ./
RUN pip install --upgrade pip \
    && pip install torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install .

# Stage 3: Non-root single-container runtime serving FastAPI + SPA + prebuilt indexes
FROM python:3.11-slim AS runtime

ARG EMBEDDING_MODEL=BAAI/bge-small-en-v1.5
ARG RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
# BUNDLE_DATA options:
#   samples - (default, public-safe) skip non-sample files and ingest only data/raw/samples/
#   none    - build empty data dirs without build-time ingestion
#   all     - ingest all supported documents in data/raw (requires REDISTRIBUTION_CONFIRMED=yes)
ARG BUNDLE_DATA=samples
ARG REDISTRIBUTION_CONFIRMED=no

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    HF_HOME="/app/.cache/huggingface" \
    APP_ENV="production" \
    DEMO_MODE="true" \
    GUARDRAILS_ENABLED="true" \
    RATE_LIMIT_PER_MINUTE="20" \
    MAX_QUERY_LENGTH="1000" \
    RERANK_ABSTAIN_THRESHOLD="0.35" \
    WARMUP_ON_STARTUP="true" \
    LLM_PROVIDER="gemini" \
    GEMINI_MODEL="gemini-2.5-flash" \
    GROQ_MODEL="llama-3.1-8b-instant" \
    EMBEDDING_MODEL="$EMBEDDING_MODEL" \
    RERANKER_MODEL="$RERANKER_MODEL" \
    CHROMA_PERSIST_DIR="/app/data/chroma" \
    BM25_INDEX_PATH="/app/data/bm25/index.pkl" \
    RAW_DATA_DIR="/app/data/raw" \
    STATIC_DIR="/app/static" \
    PORT="7860"

RUN useradd --create-home --uid 10001 appuser
WORKDIR /app

COPY --from=backend-builder /opt/venv /opt/venv
COPY backend/app ./app
COPY --from=frontend-builder /frontend/dist ./static

# Download and cache local embedding and reranker models at image build time
RUN mkdir -p /app/.cache/huggingface /app/data/raw /app/data/chroma /app/data/bm25 \
    && python -c "from sentence_transformers import CrossEncoder, SentenceTransformer; SentenceTransformer('${EMBEDDING_MODEL}'); CrossEncoder('${RERANKER_MODEL}')"

ENV HF_HUB_OFFLINE="1" \
    TRANSFORMERS_OFFLINE="1"

# Copy corpus sources and build ChromaDB + BM25 + SQLite manifest at build time
COPY data/raw /app/data/raw
RUN if [ "$BUNDLE_DATA" = "all" ]; then \
      if [ "$REDISTRIBUTION_CONFIRMED" != "yes" ]; then \
        echo "ERROR: BUNDLE_DATA=all is blocked unless REDISTRIBUTION_CONFIRMED=yes" >&2; \
        exit 1; \
      fi; \
    elif [ "$BUNDLE_DATA" = "samples" ]; then \
      find /app/data/raw -mindepth 1 -maxdepth 1 ! -name samples ! -name .gitkeep -exec rm -rf {} + ; \
    elif [ "$BUNDLE_DATA" = "none" ]; then \
      find /app/data/raw -mindepth 1 -maxdepth 1 ! -name .gitkeep -exec rm -rf {} + ; \
    else \
      echo "ERROR: Invalid BUNDLE_DATA='$BUNDLE_DATA' (must be samples, none, or all with REDISTRIBUTION_CONFIRMED=yes)" >&2; \
      exit 1; \
    fi \
    && if [ "$BUNDLE_DATA" != "none" ]; then \
      python -m app.ingestion.cli --dir /app/data/raw ; \
    fi \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://127.0.0.1:{os.environ.get(\"PORT\", \"7860\")}/health', timeout=3)" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
