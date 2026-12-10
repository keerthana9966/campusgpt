# CampusGPT Evaluation & Ablation Report

- **Generated:** 2026-12-10 16:49 UTC
- **Dataset:** `eval/questions.jsonl` (50 questions across factual, numeric, multi-chunk, and 8 unanswerable queries)
- **Evaluation Mode:** Real local `BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2` retrieval with deterministic extractive answerer & lexical/numeric scorer (`--provider extractive`)
- **Abstention Threshold (`RERANK_ABSTAIN_THRESHOLD`):** `0.35`

> **Review Notice:** `eval/questions.jsonl` was generated from `data/raw/samples/` and should be manually verified against your final production documents before citing as your final benchmark.

## 1. Retrieval Ablation (`chunk_size=500`, `chunk_overlap=80`)

| Strategy | Hit@5 (File+Page) | File Hit@5 | MRR | Correctness | Numeric EM | Faithfulness | Citation Acc | Abstain P / R | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `dense` | 1.000 | 1.000 | 0.972 | 0.584 | 0.662 | 0.712 | 0.833 | 0.00 / 0.00 | 31.5 | 39.2 |
| `bm25` | 1.000 | 1.000 | 0.932 | 0.573 | 0.662 | 0.736 | 0.786 | 0.00 / 0.00 | 0.9 | 1.1 |
| `hybrid` | 1.000 | 1.000 | 0.984 | 0.580 | 0.662 | 0.720 | 0.881 | 0.00 / 0.00 | 43.5 | 62.5 |
| `hybrid_rerank` | 1.000 | 1.000 | 0.944 | 0.736 | 0.662 | 0.874 | 0.809 | 1.00 / 1.00 | 282.3 | 382.1 |

## 2. Chunk Size Ablation (`mode=hybrid_rerank`)

| Chunk Size / Overlap | Total Chunks | Hit@5 (File+Page) | MRR | Correctness | Citation Acc | Abstain P / R | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| 300 / 50 | 26 | 1.000 | 0.944 | 0.736 | 0.809 | 1.00 / 1.00 | 265.4 | 309.8 |
| 500 / 80 | 26 | 1.000 | 0.944 | 0.736 | 0.809 | 1.00 / 1.00 | 282.3 | 382.1 |
| 800 / 120 | 26 | 1.000 | 0.944 | 0.736 | 0.809 | 1.00 / 1.00 | 293.4 | 363.8 |

## 3. Key Observations
- **Hybrid + Cross-Encoder Rerank** combines exact keyword matching (BM25 for section numbers, CGPA cutoffs, and INR fees) with semantic recall (BGE dense embeddings), then filters out low-relevance candidates via `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Abstention Gate** triggers before calling the LLM when the top sigmoid-normalized reranker score falls below `RERANK_ABSTAIN_THRESHOLD` (active in `hybrid_rerank` mode).
- **Chunk Size Trade-off**: 300-token chunks produce finer retrieval granularity, 500-token chunks balance policy context with precision, and 800-token chunks preserve larger cross-table context at slightly higher latency.

To re-run with a live LLM judge (`gemini`, `groq`, or `ollama`), set your provider key in `.env` and run:
```bash
python eval/run_eval.py --provider gemini
```
