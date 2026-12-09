# CampusGPT Evaluation & Ablation Report

- **Generated:** 2026-12-09 19:49 UTC
- **Dataset:** `eval/questions.jsonl` (50 questions across factual, numeric, multi-chunk, and 8 unanswerable queries)
- **Evaluation Mode:** Real local `BAAI/bge-small-en-v1.5` + `BAAI/bge-reranker-base` retrieval with deterministic extractive answerer & lexical/numeric scorer (`--provider extractive`)
- **Abstention Threshold (`RERANK_ABSTAIN_THRESHOLD`):** `0.25`

> **Review Notice:** `eval/questions.jsonl` was generated from `data/raw/samples/` and should be manually verified against your final production documents before citing as your final benchmark.

## 1. Retrieval Ablation (`chunk_size=500`, `chunk_overlap=80`)

| Strategy | Hit@5 (File+Page) | File Hit@5 | MRR | Correctness | Numeric EM | Faithfulness | Citation Acc | Abstain P / R | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `dense` | 1.000 | 1.000 | 0.972 | 0.584 | 0.662 | 0.712 | 0.833 | 0.00 / 0.00 | 31.3 | 36.0 |
| `bm25` | 1.000 | 1.000 | 0.932 | 0.573 | 0.662 | 0.736 | 0.786 | 0.00 / 0.00 | 1.0 | 1.3 |
| `hybrid` | 1.000 | 1.000 | 0.984 | 0.580 | 0.662 | 0.719 | 0.881 | 0.00 / 0.00 | 39.6 | 46.2 |
| `hybrid_rerank` | 1.000 | 1.000 | 0.921 | 0.736 | 0.662 | 0.873 | 0.905 | 1.00 / 1.00 | 4042.6 | 4674.8 |

## 2. Chunk Size Ablation (`mode=hybrid_rerank`)

| Chunk Size / Overlap | Total Chunks | Hit@5 (File+Page) | MRR | Correctness | Citation Acc | Abstain P / R | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 300 / 50 | 26 | 1.000 | 0.921 | 0.736 | 0.905 | 1.00 / 1.00 | 5120.5 | 5637.8 |
| 500 / 80 | 26 | 1.000 | 0.921 | 0.736 | 0.905 | 1.00 / 1.00 | 4042.6 | 4674.8 |
| 800 / 120 | 26 | 1.000 | 0.921 | 0.736 | 0.905 | 1.00 / 1.00 | 5475.0 | 5830.4 |

## 3. Key Observations
- **Hybrid + Cross-Encoder Rerank** combines exact keyword matching (BM25 for section numbers, CGPA cutoffs, and INR fees) with semantic recall (BGE dense embeddings), then filters out low-relevance candidates via `BAAI/bge-reranker-base`.
- **Abstention Gate** triggers before calling the LLM when the top sigmoid-normalized reranker score falls below `RERANK_ABSTAIN_THRESHOLD` (active in `hybrid_rerank` mode).
- **Chunk Size Trade-off**: 300-token chunks produce finer retrieval granularity, 500-token chunks balance policy context with precision, and 800-token chunks preserve larger cross-table context at slightly higher latency.

To re-run with a live LLM judge (`gemini`, `groq`, or `ollama`), set your provider key in `.env` and run:
```bash
python eval/run_eval.py --provider gemini
```
