# CampusGPT

**Grounded Retrieval-Augmented Generation (RAG) assistant for college academic regulations and placement FAQs**, featuring hybrid retrieval (ChromaDB + BM25 + RRF), cross-encoder reranking, pre-LLM abstention gating, clickable page-level citations, multi-turn query rewriting, and configurable security guardrails.

![Demo Placeholder](https://via.placeholder.com/900x420?text=CampusGPT+Streaming+Chat+%26+Citation+Demo+GIF)
*(Replace with recorded demo GIF of streaming answers + clickable citation chips.)*

---

## Problem Statement

Students frequently search dense PDFs, Word handbooks, and scattered placement FAQs for hard rules—such as attendance condonation thresholds, backlog limits, CGPA cutoffs, and offer-upgrade eligibility. Standard chatbots either hallucinate plausible-sounding policies or fail to cite exact page numbers.

CampusGPT solves this by:
1. Grounding every claim in retrieved document chunks with clickable `[1]`, `[2]` citations (`file`, `page`, `section_title`, `snippet`, `score`).
2. Abstaining (`"I couldn't find this in the provided documents."`) whenever top reranker confidence falls below `RERANK_ABSTAIN_THRESHOLD`—**without even invoking the LLM**.

---

## Architecture

```mermaid
flowchart LR
    U[React + Tailwind UI] -->|POST /ingest| ING[Ingestion Pipeline]
    ING --> P[PyMuPDF / python-docx / TXT]
    P --> C[Header/Footer Strip + Dehyphenation]
    C --> CH[Heading-First Chunking ~500t / 80t overlap]
    CH --> DEDUP[SQLite SHA-256 Deduplication]
    DEDUP --> V[(ChromaDB BGE-small-en-v1.5)]
    DEDUP --> B[(BM25 Index)]

    U -->|POST /ask or /ask/stream| SEC[Guardrails + Rate Limiter]
    SEC --> RW[3-Turn Query Rewriter]
    RW --> RET[Hybrid Retrieval: Dense + BM25]
    V --> RET
    B --> RET
    RET --> RRF[Reciprocal Rank Fusion k=60 Top-20]
    RRF --> RR[Cross-Encoder Reranker BGE-reranker-base Top-5]
    RR --> GATE{Score >= Threshold?}
    GATE -->|No| ABS[Abstain Pre-LLM]
    GATE -->|Yes| LLM[BaseLLM: Gemini / Groq / Ollama]
    LLM --> CIT[Citation Existence Check]
    CIT --> U
```

See [docs/architecture.md](docs/architecture.md) for a stage-by-stage deep dive.

---

## Tech Choices & Why (Interview Talking Points)

| Component | Choice | Why This Choice |
| --- | --- | --- |
| **API Framework** | FastAPI + Pydantic v2 | Async SSE streaming (`/ask/stream`), automatic OpenAPI docs, strict typed config (`BaseSettings`). |
| **Parsing** | PyMuPDF + `python-docx` | PyMuPDF preserves exact page numbers and font-size/bold heading hints; `python-docx` extracts Word heading styles and tables. |
| **Chunking** | Heading-first + recursive ~500 tokens / 80 overlap | Respects policy boundaries before applying token splits, preventing rules from splitting mid-clause. |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (local) | Free, zero API latency/quota limits, strong MTEB retrieval quality in 384 dims. |
| **Vector + Sparse** | ChromaDB + `rank_bm25` + RRF (`k=60`) | Dense captures semantic phrasing (*"leave rules"*); BM25 nails exact identifiers (*"INR 1,500"*, *"6.0 CGPA"*, *"B+"*); RRF merges ranks without score-scale tuning. |
| **Reranker** | `BAAI/bge-reranker-base` | Jointly attends across `(query, passage)` pairs (top 20 → top 5), lifting faithfulness and providing a calibrated `[0, 1]` abstention signal. |
| **LLM Layer** | `BaseLLM` (`gemini` / `groq` / `ollama` / `mock`) | Provider-agnostic `httpx` streaming adapters avoid vendor lock-in and enable offline CI with `MockLLM`. |
| **Frontend** | React + Vite + Tailwind CSS | Lightweight SPA with incremental SSE reader, interactive citation chips, snippet modal, and mobile drawer. |

---

## Quick Setup (5 Commands)

```bash
git clone <your-repo-url> && cd RAG
cp .env.example .env                      # Choose LLM_PROVIDER and add API key (or run Ollama locally)
docker compose up --build -d              # Starts backend (:8000) + frontend (:5173)
docker compose exec backend python -m app.ingestion.cli --dir /app/data/raw
open http://localhost:5173                # Start asking questions!
```

<details>
<summary>Local Development (without Docker)</summary>

**Backend (Python 3.11):**
```bash
python -m venv .venv
source .venv/bin/activate   # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -e "./backend[dev]"
cd backend && python -m app.ingestion.cli --dir ../data/raw
uvicorn app.main:app --reload --port 8000
```

**Frontend (Node 20+):**
```bash
cd frontend && npm install && npm run dev
```

</details>

---

## API Examples

### Health Check
```bash
curl http://localhost:8000/health
```

### Ingest Documents
```bash
curl -X POST http://localhost:8000/ingest \
  -F "files=@data/raw/samples/SAMPLE_academic_regulations_2026.pdf"
```

### List / Delete Documents & Reset Index
```bash
# List indexed documents (returns [{id, file_name, chunk_count, ingested_at}])
curl http://localhost:8000/documents

# Delete a single document across ChromaDB, BM25, SQLite, and uploads
curl -X DELETE http://localhost:8000/documents/<document_id>

# Clear the entire corpus (requires ?confirm=true)
curl -X DELETE "http://localhost:8000/documents?confirm=true"

# Reset server-side 3-turn conversation memory for a session
curl -X POST http://localhost:8000/conversations/<conversation_id>/reset
```

CLI / Makefile shortcuts:
```bash
make delete-doc FILE=resume.pdf   # Delete by file_name or document_id
make reset-index                  # Clear ChromaDB, BM25, and SQLite indexes
```

> **Migration Note for Existing Data:** Newly ingested chunks include `document_id` in ChromaDB metadata. Legacy chunks indexed prior to this update are still removed cleanly via filename fallback during `DELETE /documents/{document_id}`, or you can run `make reset-index && make ingest` to backfill `document_id` metadata on all chunks.

### Grounded Q&A (`POST /ask`)
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the minimum attendance required to appear in exams?", "top_k": 5}'
```

### Streaming Q&A (`POST /ask/stream`)
```bash
curl -N -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the Dream and Super-Dream placement tiers?"}'
```

---

## Evaluation Results

Evaluated on **50 questions** (`eval/questions.jsonl`: 17 factual, 18 numeric, 7 multi-chunk, 8 unanswerable) over `data/raw/samples/` using real `BAAI/bge-small-en-v1.5` embeddings and `BAAI/bge-reranker-base` (`RERANK_ABSTAIN_THRESHOLD=0.25`) with the offline extractive scorer (`--provider extractive`). Full tables and chunk-size ablations are in [docs/eval_report.md](docs/eval_report.md).

| Strategy (`chunk=500`) | Hit@5 (File+Page) | MRR | Correctness | Faithfulness | Citation Acc | Abstain P / R | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `dense` | 1.000 | 0.972 | 0.584 | 0.712 | 0.833 | 0.00 / 0.00 | 31.3 | 36.0 |
| `bm25` | 1.000 | 0.932 | 0.573 | 0.736 | 0.786 | 0.00 / 0.00 | 1.0 | 1.3 |
| `hybrid` | 1.000 | 0.984 | 0.580 | 0.719 | 0.881 | 0.00 / 0.00 | 39.6 | 46.2 |
| `hybrid_rerank` | **1.000** | 0.921 | **0.736** | **0.873** | **0.905** | **1.00 / 1.00** | 4042.6 | 4674.8 |

> **Note:** On the concise sample corpus, every heading-bounded section is under 300 tokens, so `300`, `500`, and `800` token ablations produced the same 26 chunks; re-run `python eval/run_eval.py --provider gemini` after adding your full multi-page PDF handbooks.

---

## Deployment Guide (Free Tier)

### Backend on Render or Hugging Face Spaces (Docker)
1. **Hugging Face Spaces (16 GB RAM free CPU tier—recommended for local BGE models)**:
   - Create a new **Docker Space** pointing to `backend/Dockerfile` (set `PORT=8000` / `app_port: 8000` in Space README metadata).
   - Add `GEMINI_API_KEY` or `GROQ_API_KEY` as Space Secrets and `CORS_ORIGINS=https://<your-vercel-app>.vercel.app`.
2. **Render**:
   - Create a **Web Service** using Docker (`backend/Dockerfile`), set environment variables from `.env.example`, and attach a persistent disk at `/app/data` if you want ChromaDB + BM25 state preserved across restarts. *(Note: Render's 512 MB free tier is tight for `bge-reranker-base`; HF Spaces' 16 GB CPU tier runs both BGE models comfortably.)*

### Frontend on Vercel
1. Import the repository in Vercel and set **Root Directory** to `frontend`.
2. Set **Build Command** to `npm run build`, **Output Directory** to `dist`.
3. Add environment variable `VITE_API_BASE_URL=https://<your-backend-url>`.

---

## Limitations & Future Work

- **CPU Reranking Latency**: Running `BAAI/bge-reranker-base` on CPU adds ~4s p50 latency for 20 candidates; ONNX quantization (`onnxruntime`), GPU inference, or reducing `RETRIEVAL_CANDIDATES` to `10` cuts this significantly.
- **Gold Answer Verification**: `eval/questions.jsonl` was drafted from `data/raw/samples/` and should be manually audited whenever you swap in your institution's official documents.
- **Future Work**: Multi-tenant auth + persistent Redis session memory, parent-child hierarchical chunking, OCR fallback (`pytesseract`) for scanned PDFs, and automated red-team adversarial evaluation harnessing `GUARDRAILS_ENABLED`.
