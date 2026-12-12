# CampusGPT

[![CI](https://github.com/keerthana9966/campusgpt/actions/workflows/ci.yml/badge.svg)](https://github.com/keerthana9966/campusgpt/actions/workflows/ci.yml)

**Grounded Retrieval-Augmented Generation (RAG) assistant for college academic regulations and placement FAQs**, featuring hybrid retrieval (ChromaDB + BM25 + RRF), cross-encoder reranking, pre-LLM abstention gating, clickable page-level citations, multi-turn query rewriting, resilient multi-provider failover, and configurable security guardrails.

## Demo

[▶ Watch the CampusGPT demo](https://github.com/user-attachments/assets/7802eb67-9d18-4edb-a3ee-5d40d943f52e)
*(Replace with recorded demo GIF of streaming answers, Demo Mode banner, and clickable citation chips.)*

---

## Problem Statement

Students frequently search dense PDFs, Word handbooks, and scattered placement FAQs for strict academic rules—such as attendance condonation thresholds, credit promotion cutoffs, graduation requirements, and exam malpractice rules. Standard chatbots either hallucinate plausible-sounding policies or fail to cite exact page numbers.

CampusGPT solves this by:
1. **Grounding every claim** in retrieved document chunks with clickable `[1]`, `[2]` citations (`file`, `page`, `section_title`, `snippet`, `score`).
2. **Abstaining pre-LLM** (`"I couldn't find this in the provided documents."`) whenever top reranker confidence falls below `RERANK_ABSTAIN_THRESHOLD` (`0.35`), and refusing unanswerable sub-details in generation instead of inventing numbers.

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

    U -->|POST /ask or /ask/stream| SEC[Guardrails + Per-IP Rate Limiter]
    SEC --> RW[3-Turn Query Rewriter]
    RW --> RET[Parallel Hybrid Retrieval: Dense + BM25]
    V --> RET
    B --> RET
    RET --> RRF[Reciprocal Rank Fusion k=60 Top-10]
    RRF --> RR[Cross-Encoder MiniLM-L-6-v2 Top-5]
    RR --> GATE{Score >= Threshold?}
    GATE -->|No| ABS[Abstain Pre-LLM]
    GATE -->|Yes| LLM[Resilient BaseLLM: Gemini -> Groq / Ollama]
    LLM --> CIT[Citation Existence Check]
    CIT --> U
```

See [docs/architecture.md](docs/architecture.md) for a stage-by-stage deep dive.

---

## Tech Choices & Why (Interview Talking Points)

| Component | Choice | Why This Choice |
| --- | --- | --- |
| **API Framework** | FastAPI + Pydantic v2 | Async SSE streaming (`/ask/stream`), OpenAPI docs, strict typed config (`BaseSettings`), and startup warm-up `/health` readiness gating. |
| **Parsing** | PyMuPDF + `python-docx` | PyMuPDF preserves exact page numbers and font/bold layout; `_looks_like_heading` filters noisy inline bold fragments; `python-docx` extracts Word heading styles and tables. |
| **Chunking** | Heading-first + recursive ~500 tokens / 80 overlap | Respects policy boundaries before splitting tokens so multi-clause rules stay coherent. |
| **Embeddings** | `BAAI/bge-small-en-v1.5` (local) | Free, deterministic CPU inference with zero embedding API latency or quota cost in 384 dimensions. |
| **Vector + Sparse** | ChromaDB + `rank_bm25` + RRF (`k=60`) | Run in parallel via `ThreadPoolExecutor`; dense handles semantic phrasing while BM25 captures exact tokens (`120 credits`, `28.3`, `CGPA`, `ECET`); RRF fuses ranks without score calibration. |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` (Top-10 → Top-5) | Jointly scores `(query, truncated passage)` pairs in ~6x lower CPU latency than larger cross-encoders while providing a `[0, 1]` abstention signal. |
| **LLM Resilience** | `ResilientLLM` (`gemini` → `groq` / `ollama` / `mock`) | Exponential backoff (`1s / 2s / 4s` + jitter, honoring `Retry-After`) on `429/5xx`, single-shot fallback provider, and key-redacted error logging. |
| **Public Demo Safety** | `DEMO_MODE` + Sliding-Window Rate Limiter | Read-only flag returns `403` on upload/delete/reset routes, hides corpus mutation UI, enforces `MAX_QUERY_LENGTH`, and limits requests per forwarded client IP (`20 req/min`). |
| **Frontend** | React + Vite + Tailwind CSS | Lightweight SPA with abortable SSE reader, Demo Mode banner, interactive citation chips, snippet modal, and mobile drawer. |

---

## Quick Start

### 1. Docker Compose (Dev / Full Stack: Backend + Nginx Frontend)
```bash
git clone <your-repo-url> && cd RAG
cp .env.example .env                      # Set LLM_PROVIDER, GEMINI_API_KEY, and optional GROQ fallback
docker compose up --build -d              # Starts backend (:8000) + frontend (:5173)
docker compose exec backend python -m app.ingestion.cli --dir /app/data/raw
open http://localhost:5173                # Open UI
```

### 2. Single-Container Demo Build (Hugging Face Spaces Compatible)
```bash
docker build --build-arg BUNDLE_DATA=samples -t campusgpt-demo .
docker run --rm -p 7860:7860 --env-file .env -e DEMO_MODE=true campusgpt-demo
open http://localhost:7860
```

See [DEPLOY.md](DEPLOY.md) for full step-by-step Hugging Face Docker Space deployment, Secrets setup, and `BUNDLE_DATA` instructions.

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

## API & CLI Examples

```bash
# Readiness check (returns 503 until startup warm-up completes, then 200 with demo_mode flag)
curl http://localhost:8000/health

# Ingest documents (disabled with HTTP 403 when DEMO_MODE=true)
curl -X POST http://localhost:8000/ingest \
  -F "files=@data/raw/samples/SAMPLE_academic_regulations_2026.pdf"

# List indexed documents / delete one / reset all
curl http://localhost:8000/documents
curl -X DELETE http://localhost:8000/documents/<document_id>
curl -X DELETE "http://localhost:8000/documents?confirm=true"

# Grounded Q&A and SSE streaming
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Under VNR VJIET R22, how many credits must a lateral-entry student earn?", "top_k": 5}'

curl -N -X POST http://localhost:8000/ask/stream \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the attendance condonation rules?"}'
```

Makefile shortcuts: `make ingest`, `make delete-doc FILE=<name_or_id>`, `make reset-index`, `make test`, `make lint`, `make typecheck`.

---

## Evaluation Results (VNR VJIET R22 Handbook, Held-Out Split)

Evaluated on the **372-chunk** index of `VNR-R22-BTech-Academic-Regulations-08-11-2023.pdf` using the stratified held-out split (`eval/vnr_r22_questions_splits.json`, **`n = 25`**: `20` answerable [`10` factual, `5` numeric, `5` multi-chunk] + `5` unanswerable), with live `gemini` answers and `judge_v1.txt` scoring (`eval/vnr_r22_questions.jsonl`).

| Metric (Held-Out `test` Split) | Denominator (`n`) | Baseline (`0.35`) | Dev-Tuned (`0.70`) |
| --- | ---: | ---: | ---: |
| **Any-Page Hit@5** | `20` | **`1.000`** (`20/20`) | `1.000` (`20/20`) |
| **All-Required-Pages Hit@5** | `20` | **`1.000`** (`20/20`) | `1.000` (`20/20`) |
| **Multi-Chunk All-Req Hit@5** | `5` | **`1.000`** (`5/5`) | `1.000` (`5/5`) |
| **MRR** | `20` | **`0.9225`** | `0.9225` |
| **Answer Correctness (Binary `>=0.8`)** | `25` | **`0.880`** (`22/25`) | `0.840` (`21/25`) |
| **Answer Correctness (Mean Judge)** | `25` | **`0.940`** | `0.900` |
| **Numeric Exact Match** | `5` | **`1.000`** | `1.000` |
| **Unanswerable Handled Correctly** | `5` | **`1.000`** (`5/5`) | `1.000` (`5/5`) |
| **Citation Accuracy** | `20` | **`1.000`** (`20/20`) | `0.950` (`19/20`) |
| **False Abstentions** | `20` | **`0`** (`0/20`) | `1` (`1/20`, `r38`) |
| **Unsupported Answers** | `25` | **`0`** (`0/25`) | `0` (`0/25`) |
| **Latency `p50` / `p95` / `mean`** | `25` | **`2961.2` / `10793.3` / `4393.0 ms`** | `3075.5` / `11832.8` / `4669.8 ms` |

- **Separate Multi-Turn Regression** (`eval/vnr_r22_multiturn_regression.jsonl`): tested independently (`natural` and `pinned_rewrite` variants). Both passed (`160` credits regular-entry cited `p.10` → Turn 2 lateral-entry follow-up resolved `120` credits cited `p.40` without false abstention).

> **Evaluation Caveats:**
> - **LLM-as-judge:** Overall answer correctness and faithfulness were graded by Gemini using `judge_v1.txt`, complemented by deterministic citation page verification and numeric exact match (`1.000`).
> - **Small sample size:** Held-out evaluation uses `n = 25` (`20` answerable, `5` unanswerable), where a single question changes aggregate accuracy by `4–5` percentage points.
> - **Threshold selection:** `0.70` was selected purely by sweeping reranker F1 on the separate `dev` split (`n = 25`), then confirmed on the unseen `test` split (`n = 25`). On held-out, `0.70` caused `1` false abstention (`r38`, score `0.5268`) while yielding zero improvement on unanswerables (`5/5` scored `<= 0.0267` and already abstained at `0.35`), confirming `0.35` as the better production threshold.

---

## Retrieval Ablation (All 50 R22 Questions, Untuned `threshold=0.35`)

Measured across all **`n = 50`** VNR-R22 questions (`40` answerable, `10` unanswerable) on the live 372-chunk index with `gemini` (full tables including the sample-corpus benchmark are in [docs/eval_report.md](docs/eval_report.md)):

| Strategy (`chunk=500/80`) | Any-Page Hit@5 (`40`) | All-Req Hit@5 (`40`) | Multi-Chunk All-Req (`10`) | MRR (`40`) | Judge Correctness (`50`) | Binary Acc (`50`) | Citation Acc (`40`) | False Abstain (`40`) | Unsupported (`50`) | p50 / p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` | `0.950` | `0.850` | `0.600` (`6/10`) | `0.843` | `0.860` | `0.820` (`41/50`) | `0.850` (`34/40`) | `4` | `0` | `2422.8` / `11924.7` |
| `bm25` | `0.950` | `0.900` | `0.800` (`8/10`) | `0.873` | `0.890` | `0.840` (`42/50`) | `0.875` (`35/40`) | `3` | `1` | `2534.4` / `11517.8` |
| `hybrid` | `1.000` | `0.950` | `0.800` (`8/10`) | `0.907` | `0.920` | `0.900` (`45/50`) | `0.925` (`37/40`) | `3` | `0` | `2682.9` / `10099.2` |
| `hybrid_rerank` | **`1.000`** | **`0.975`** | **`0.900`** (`9/10`) | `0.887` | **`0.930`** | `0.880` (`44/50`) | **`0.975`** (`39/40`) | **`1`** | `1` | `2695.3` / `7944.4` |

---

## Known Limitations & Future Work

### Known Limitations
- **Answer Completeness on Multi-Clause & Cross-Table Questions (`r08`, `r32`, `r40`)**: Even when `hybrid_rerank` retrieved every required page (`20/20` on held-out), the generator occasionally earned `0.5` by omitting secondary clauses (`r08` re-registration after dropping a course, `r40` *"no exemption of credits"* alongside syllabus substitution/remedial rules) or misaligning table values across sections (`r32` OE-I–OE-IV semesters vs curriculum summary table).
- **LLM Provider Tail Latency**: Local retrieval + MiniLM reranking run quickly on CPU, so end-to-end `p50` (`~2.7–3.0 s`) and `p95` (`~7.9–11.8 s`) tails come predominantly from external LLM API latency and `429/503` backoff retries.
- **Unanswerable Sub-Details on Present Topics**: Queries asking for missing specific numbers on policies discussed in general terms (e.g., *"exact rupee amount"* when the PDF says *"stipulated fee"*) still score high with the cross-encoder and rely on prompt-level honesty rather than the `0.35` gate.

### Future Work
- Structured PDF table parsing (extracting curriculum credit/semester matrices as Markdown/JSON tables rather than flattened text).
- Sub-question decomposition / completeness checking for multi-part comparison queries.
- Semantic query caching to cut repeat-question latency and provider quota usage.
- Multi-tenant authentication with Redis-backed conversation state and automated red-team testing over `GUARDRAILS_ENABLED`.
