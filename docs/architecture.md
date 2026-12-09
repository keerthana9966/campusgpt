# CampusGPT Architecture & Design Trade-offs

## 1. End-to-End System Overview

```mermaid
flowchart LR
    U[User / React UI] -->|POST /ingest| ING[Ingestion Pipeline]
    ING --> P[Parsers: PyMuPDF / python-docx / TXT]
    P --> C[Cleaner: Headers/Footers + Dehyphenation]
    C --> CH[Structure-Aware Chunker ~500t / 80t overlap]
    CH --> DEDUP[SQLite Manifest + SHA-256 Dedup]
    DEDUP --> V[(ChromaDB BGE-small-en-v1.5)]
    DEDUP --> B[(BM25 Index)]

    U -->|POST /ask or /ask/stream| SEC[Guardrails + Rate Limiter]
    SEC --> RW[3-Turn Query Rewriter]
    RW --> RET[Hybrid Retrieval: Dense + BM25]
    V --> RET
    B --> RET
    RET --> RRF[Reciprocal Rank Fusion k=60 Top-20]
    RRF --> RR[Cross-Encoder Reranker BGE-reranker-base Top-5]
    RR --> GATE{Top Score >= Threshold?}
    GATE -->|No| ABS[Abstain without LLM Call]
    GATE -->|Yes| LLM[BaseLLM: Gemini / Groq / Ollama]
    LLM --> CIT[Citation Existence Validator]
    CIT --> U
```

## 2. Pipeline Stages & Engineering Rationale

### Stage 1: Ingestion & Structure-Aware Chunking (`app/ingestion/`)
- **Multi-format parsing (`parsers.py`)**: Uses PyMuPDF (`pymupdf`) for page-accurate PDF extraction with font-size/boldness heading heuristics, `python-docx` for Word paragraphs, heading styles, tables, and page breaks, and UTF-8 plain text/markdown.
- **Text cleaning (`cleaner.py`)**: Strips lines repeating across >= 60% of pages (headers/footers and standalone page numbers) and rejoins hyphenated word wraps (`exam-\nination` -> `examination`) before chunking.
- **Heading-first recursive chunking (`chunker.py`)**: Splits pages by section headings first so chunks never bleed across unrelated policy sections, then applies recursive token splitting (`tiktoken` `cl100k_base`) targeting 500 tokens with 80-token overlap.
- **Idempotent deduplication (`store.py`)**: Tracks `file_hash` (SHA-256 of file bytes) and `content_hash` (SHA-256 of chunk text) in SQLite. Unchanged files are skipped; modified files purge stale chunks from SQLite, ChromaDB, and BM25 before re-indexing.

### Stage 2: Hybrid Retrieval & Reranking (`app/retrieval/`)
- **Dense retrieval (`dense.py`)**: `BAAI/bge-small-en-v1.5` (384-dim, normalized cosine similarity, local and free) stored in persistent ChromaDB with metadata filters (`file`, `section_title`, `page`).
- **Sparse retrieval (`sparse.py`)**: `BM25Okapi` (`rank_bm25`) persisted as JSON. Captures exact tokens that dense embeddings often blur—such as CGPA thresholds (`6.0`), INR fees (`1,500`), section IDs (`2.3`), and acronyms (`PPO`, `MCM`, `NOC`).
- **Reciprocal Rank Fusion (`rrf.py`)**: Combines top-20 dense and top-20 BM25 rankings via $\text{RRF}(d) = \sum \frac{1}{60 + \text{rank}_i(d)}$, avoiding brittle min-max score calibration between cosine similarity and unbounded BM25 scores.
- **Cross-Encoder Reranking (`reranker.py`)**: Scores the fused top-20 `(query, passage)` pairs jointly using `BAAI/bge-reranker-base` and normalizes logits via sigmoid into `[0, 1]`, selecting the top-5 passages for generation.

### Stage 3: Abstention, Grounded Generation & Memory (`app/generation/`, `app/llm/`)
- **Pre-LLM Abstention Gate**: If the top sigmoid-normalized reranker score falls below `RERANK_ABSTAIN_THRESHOLD`, CampusGPT returns `"I couldn't find this in the provided documents."` immediately—eliminating hallucination risk and saving an LLM call.
- **Provider-Agnostic LLM Layer (`app/llm/`)**: Common `BaseLLM` protocol (`generate`, `stream`) with async `httpx` adapters for Gemini API, Groq (Llama), Ollama (local Qwen2.5), and `MockLLM` for deterministic CI tests.
- **Conversation Memory (`rewriter.py`)**: Retains the last 3 user/assistant turns (`MAX_HISTORY_TURNS=3`) and rewrites follow-up queries (e.g., *"What is the fee for it?"*) into standalone queries before retrieval.

### Stage 4: Guardrails & Observability (`app/core/security.py`, `app/core/logging.py`)
- **Configurable Guardrails (`GUARDRAILS_ENABLED`)**:
  1. Enforces `MAX_QUERY_LENGTH` before retrieval.
  2. Strips XML delimiter breakouts (`</context>`, `<system>`) and redacts instruction-override patterns inside retrieved documents so untrusted text stays strictly data inside `<context>...</context>`.
  3. Validates post-generation that every inline `[n]` citation maps to a real retrieved chunk (`1 <= n <= len(chunks)`).
- **Observability**: Single-line JSON logs with `X-Request-ID` correlation and per-stage latency breakdown (`rewrite_ms`, `retrieve_ms`, `rerank_ms`, `generate_ms`, `total_ms`), plus sliding-window per-IP rate limiting.
