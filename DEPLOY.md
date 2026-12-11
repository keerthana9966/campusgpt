# Deploying CampusGPT to Hugging Face Spaces (CPU Docker Space)

This guide covers deploying CampusGPT as a **single-container Docker Space** on Hugging Face Spaces (16 GB RAM free CPU tier), serving both the FastAPI backend (`/api/*`, `/health`) and the built React frontend (`/`) with pre-cached models, a build-time vector/BM25 index, read-only `DEMO_MODE`, and per-IP rate limiting.

---

## Architecture in Single-Container Mode

- **Root `Dockerfile`** builds the React SPA (`VITE_API_BASE_URL=/api`), installs CPU PyTorch + backend packages, caches `BAAI/bge-small-en-v1.5` and `cross-encoder/ms-marco-MiniLM-L-6-v2` under `/app/.cache/huggingface`, runs ingestion at build time from `data/raw/`, and serves everything on port `7860`.
- **Warm-up Readiness Gate**: on container startup, FastAPI executes a warm-up `hybrid_rerank` query during `lifespan`. `GET /health` returns HTTP `503` (`ready: false`) until warm-up succeeds, then switches to HTTP `200` (`ready: true`).
- **Read-Only Public Demo (`DEMO_MODE=true`)**:
  - Rejects `POST /ingest`, `DELETE /documents/{id}`, `DELETE /documents`, and `POST /conversations/{id}/reset` with HTTP `403`.
  - Hides the upload panel and delete buttons in the UI and displays the Demo Mode banner.
  - Enforces `MAX_QUERY_LENGTH=1000` and sliding-window per-IP rate limiting (`RATE_LIMIT_PER_MINUTE=20`, reading `X-Forwarded-For` behind the HF Spaces proxy).

---

## Step 1: Decide Which Documents to Bundle (`BUNDLE_DATA`)

Institutional PDF handbooks (such as VNR VJIET's R22 Regulations) may have redistribution restrictions:

- **Public Space without third-party PDFs (`BUNDLE_DATA=samples`, default)**:
  - `Dockerfile` defaults to `ARG BUNDLE_DATA=samples` and `ARG REDISTRIBUTION_CONFIRMED=no`, skipping any non-sample files in `data/raw/` and bundling only the redistributable corpus under `data/raw/samples/`.
  - Setting `BUNDLE_DATA` to `all` (or anything other than `samples`/`none`) fails the build unless `--build-arg REDISTRIBUTION_CONFIRMED=yes` is also explicitly passed.
- **Private Space / Custom Institutional Corpus (`BUNDLE_DATA=all`)**:
  1. Download the official VNR VJIET R22 B.Tech Academic Regulations PDF (`VNR-R22-BTech-Academic-Regulations-08-11-2023.pdf`) from VNR VJIET's official website (**Academics -> Academic Regulations -> R22**).
  2. Place it inside `data/raw/` locally before building (`data/raw/*.pdf` outside `data/raw/samples/` is gitignored so proprietary PDFs are not pushed unintentionally to public Git remotes).
  3. Build explicitly with `--build-arg BUNDLE_DATA=all --build-arg REDISTRIBUTION_CONFIRMED=yes` so the image ingests `data/raw/` into `/app/data/chroma` and `/app/data/bm25/index.pkl` at build time.
- **Empty Index (`BUNDLE_DATA=none`)**:
  - Caches embedding and reranker weights cleanly without pre-ingesting documents (intended only when `DEMO_MODE=false` with persistent storage).

---

## Step 2: Create the Hugging Face Docker Space

1. Sign in to [Hugging Face](https://huggingface.co) and click **New Space**.
2. Choose:
   - **Space name**: e.g. `campusgpt`
   - **License**: `mit` (or matching your repo)
   - **Select the Space SDK**: **Docker** -> **Blank**
   - **Hardware**: **CPU basic · 2 vCPU · 16 GB RAM** (free tier)
   - **Visibility**: **Public** (use `BUNDLE_DATA=samples`) or **Private** (safe for `BUNDLE_DATA=all` with institutional handbooks).

3. In the Space's root `README.md`, add the required Hugging Face YAML frontmatter at the very top:

```yaml
---
title: CampusGPT
emoji: 🎓
colorFrom: indigo
colorTo: slate
sdk: docker
app_port: 7860
---
```

---

## Step 3: Add Secrets and Environment Variables

Open your Space **Settings -> Variables and secrets** and add:

### Secrets (Encrypted — never commit to `.env` or Git)
| Secret Name | Value | Required |
| --- | --- | --- |
| `GEMINI_API_KEY` | Your Google AI Studio Gemini API key | Yes (if `LLM_PROVIDER=gemini`) |
| `GROQ_API_KEY` | Your Groq Cloud API key for fallback/failover | Recommended |

### Variables (Non-sensitive)
| Variable Name | Recommended Value | Purpose |
| --- | --- | --- |
| `DEMO_MODE` | `true` | Locks corpus to read-only (`403` on upload/delete/reset) & hides upload/delete UI |
| `LLM_PROVIDER` | `gemini` | Primary generation/rewriting provider |
| `GEMINI_MODEL` | `gemini-flash-lite-latest` | Fast free-tier Gemini model |
| `LLM_FALLBACK_PROVIDER` | `groq` | Automatic single-attempt failover when primary retries fail |
| `LLM_FALLBACK_MODEL` | `llama-3.1-8b-instant` | Groq fallback model |
| `GUARDRAILS_ENABLED` | `true` | Prompt-injection neutralization, max query length, citation validation |
| `RATE_LIMIT_PER_MINUTE` | `20` | Per-client-IP sliding window limit |
| `MAX_QUERY_LENGTH` | `1000` | Maximum characters per question |
| `RERANK_ABSTAIN_THRESHOLD` | `0.35` | Pre-LLM abstention confidence gate |

---

## Step 4: Push & Deploy

```bash
git remote add space https://huggingface.co/spaces/<your-username>/campusgpt
git push space master
```

Monitor the **Logs** tab in Hugging Face Spaces:
1. **Build logs** show `npm run build`, PyTorch/backend installation, model pre-caching (`SentenceTransformer` + `CrossEncoder`), and `ingestion.cli` building chunks.
2. **Container logs** show `warmup_completed` followed by Uvicorn listening on port `7860`.
3. Once `/health` returns `200 OK`, open the Space URL and confirm the **Demo Mode** banner is visible and document uploads/deletions are disabled.

---

## Local Verification of the HF Image

Build and smoke-test the exact HF single-container image locally before pushing:

```bash
# Public-safe build using redistributable samples only:
docker build --build-arg BUNDLE_DATA=samples -t campusgpt-hf:samples .

# Full build including any custom PDF placed in data/raw/:
docker build -t campusgpt-hf:full .

# Run locally with env vars (never bake .env into the image):
docker run --rm -p 7860:7860 --env-file .env -e DEMO_MODE=true campusgpt-hf:samples
```

Verify endpoints:
- `GET http://localhost:7860/health` returns `503` while warming up, then `200` with `"ready": true, "demo_mode": true`.
- `POST http://localhost:7860/api/ingest` and `DELETE http://localhost:7860/api/documents/<id>` return `403`.
- Open `http://localhost:7860/` in a browser to verify the UI loads with the Demo Mode banner and pre-indexed corpus.

---

## Alternative Free-Tier Option (Render Backend + Vercel Frontend)

If deploying backend and frontend separately:
- **Backend (Render Docker Web Service)**: point to `backend/Dockerfile`, set `CORS_ORIGINS=https://<your-app>.vercel.app`, and attach a persistent disk at `/app/data` *(note: Render's 512 MB free RAM limit is tight for PyTorch + BGE reranker; HF Spaces' 16 GB CPU tier is strongly recommended)*.
- **Frontend (Vercel)**: set Root Directory to `frontend`, Build Command `npm run build`, Output Directory `dist`, and `VITE_API_BASE_URL=https://<your-backend-url>`.
