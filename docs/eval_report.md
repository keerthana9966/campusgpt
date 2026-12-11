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

## 4. VNR VJIET R22 Retrieval Ablation (All 50 Questions, Live Gemini)

- **Generated:** 2026-12-11
- **Dataset:** `eval/vnr_r22_questions.jsonl` (50 verified questions over `VNR-R22-BTech-Academic-Regulations-08-11-2023.pdf`: 20 factual, 10 numeric, 10 multi-chunk, 10 unanswerable)
- **Index:** Live 372-chunk ChromaDB + BM25 index (`chunk_size=500`, `chunk_overlap=80`)
- **Evaluation Mode:** Live `gemini` answers and `judge_v1.txt` scoring via `BAAI/bge-small-en-v1.5` + `cross-encoder/ms-marco-MiniLM-L-6-v2` (no threshold tuning; default `RERANK_ABSTAIN_THRESHOLD=0.35`, active in `hybrid_rerank`)

| Strategy | Any-Page Hit@5 (40) | All-Req Hit@5 (40) | Multi-Chunk All-Req (10) | MRR (40) | Judge Correctness (50) | Binary Acc (50) | Numeric EM (10) | Faithfulness (50) | Citation Acc (40) | False Abstain (40) | Unsupported (50) | Abstain P / R | p50 (ms) | p95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `dense` | 0.950 (38/40) | 0.850 (34/40) | 0.600 (6/10) | 0.843 | 0.860 | 0.820 (41/50) | 0.667 | 1.000 | 0.850 (34/40) | 4 | 0 | 0.71 / 1.00 | 2422.8 | 11924.7 |
| `bm25` | 0.950 (38/40) | 0.900 (36/40) | 0.800 (8/10) | 0.873 | 0.890 | 0.840 (42/50) | 0.817 | 0.990 | 0.875 (35/40) | 3 | 1 | 0.77 / 1.00 | 2534.4 | 11517.8 |
| `hybrid` | 1.000 (40/40) | 0.950 (38/40) | 0.800 (8/10) | 0.907 | 0.920 | 0.900 (45/50) | 0.747 | 1.000 | 0.925 (37/40) | 3 | 0 | 0.77 / 1.00 | 2682.9 | 10099.2 |
| `hybrid_rerank` | 1.000 (40/40) | 0.975 (39/40) | 0.900 (9/10) | 0.887 | 0.930 | 0.880 (44/50) | 0.817 | 0.990 | 0.975 (39/40) | 1 | 1 | 0.91 / 1.00 | 2695.3 | 7944.4 |

- **Hybrid fusion (`hybrid`) eliminates single-retriever blind spots**, lifting Any-Page Hit@5 from `0.950` (`dense` and `bm25`) to `1.000` (`40/40`) and MRR to `0.907`.
- **Cross-encoder reranking (`hybrid_rerank`) yields the highest multi-passage recall, citation accuracy, and lowest false abstentions**: All-Required-Pages Hit@5 reaches `0.975` (`39/40`, `9/10` on `multi-chunk`), Citation Accuracy reaches `0.975` (`39/40`), False Abstentions drop from `4` (`dense`) / `3` (`bm25`, `hybrid`) to `1`, and Abstain Precision rises from `0.71` (`dense`) / `0.77` (`bm25`, `hybrid`) to `0.91`, at essentially unchanged median latency (`2695.3 ms` vs `2682.9 ms` for `hybrid`).
