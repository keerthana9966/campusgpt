# CampusGPT Evaluation Harness

> **Important Note on Gold Answers:**
> The initial 50 questions in `eval/questions.jsonl` were drafted directly from the sample documents in `data/raw/samples/`. **Please manually review and verify every `gold_answer`, `gold_source_file`, and `gold_page`** (especially when replacing `data/raw/samples/` with your own college regulation and placement documents) before treating the numbers as final benchmark ground truth.

## Question Breakdown (`eval/questions.jsonl`)
- `factual`: 17 questions
- `numeric`: 18 questions
- `multi-chunk`: 7 questions
- `unanswerable`: 8 questions (tests abstention precision/recall)

## Running Evaluation & Ablations
```bash
# Full evaluation + retrieval/chunk-size ablations (writes eval/results/ and docs/eval_report.md)
python eval/run_eval.py --data-dir data/raw --questions eval/questions.jsonl

# Force a specific LLM provider for generation + LLM-as-judge (requires API key or local Ollama)
python eval/run_eval.py --provider gemini
python eval/run_eval.py --provider groq
python eval/run_eval.py --provider ollama

# Run retrieval + extractive/heuristic baseline without external LLM calls
python eval/run_eval.py --provider extractive
```
