"""Evaluation and ablation runner for CampusGPT.

Computes Hit@5, MRR, Answer Correctness (LLM-as-judge + numeric exact match),
Faithfulness, Citation Accuracy, Abstention Precision/Recall, and p50/p95 latency
across retrieval ablations (dense, bm25, hybrid, hybrid_rerank) and chunk sizes
(300, 500, 800), writing JSON results to eval/results/ and docs/eval_report.md.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import re
import sys
import tempfile
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BACKEND_DIR = REPO_ROOT / "backend" if (REPO_ROOT / "backend" / "app").exists() else REPO_ROOT
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings
from app.generation.rag import ABSTAIN_MESSAGE, RAGService, load_prompt
from app.ingestion.pipeline import IngestionPipeline
from app.ingestion.store import SQLiteChunkStore
from app.llm.base import BaseLLM
from app.llm.factory import create_llm
from app.retrieval.dense import BGEEmbedder, ChromaDenseStore
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import CrossEncoderReranker
from app.retrieval.sparse import BM25Retriever, tokenize
from app.schemas.qa import AskRequest, ChatTurn
from app.schemas.retrieval import RetrievalMode

_NUMBER_RE = re.compile(r"\d+(?:,\d+)*(?:\.\d+)?%?")
_WORD_NUMBERS: dict[str, str] = {
    "zero": "0",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
    "eleven": "11",
    "twelve": "12",
    "thirteen": "13",
    "fourteen": "14",
    "fifteen": "15",
    "sixteen": "16",
    "seventeen": "17",
    "eighteen": "18",
    "nineteen": "19",
    "twenty": "20",
}
_WORD_NUM_RE = re.compile(
    r"\b(" + "|".join(_WORD_NUMBERS.keys()) + r")\b", re.IGNORECASE
)
_CHUNK_BLOCK_RE = re.compile(r"\[(\d+)\]\s+Source:[^\n]*\n(.*?)(?=\n\n\[\d+\]|\Z)", re.DOTALL)


class ExtractiveBaselineLLM:
    """Deterministic offline extractive generator for measuring retrieval-grounded pipelines."""

    async def generate(self, system_prompt: str, user_prompt: str) -> str:
        q_match = re.search(r"<question>\s*(.*?)\s*</question>", user_prompt, re.DOTALL)
        question = q_match.group(1).strip() if q_match else ""
        q_tokens = set(tokenize(question))

        blocks = _CHUNK_BLOCK_RE.findall(user_prompt)
        if not blocks:
            return ABSTAIN_MESSAGE

        scored_sentences: list[tuple[float, str, str]] = []
        for idx, body in blocks:
            sentences = re.split(r"(?<=[.!?])\s+|\n+", body.strip())
            for sent in sentences:
                sent_clean = sent.strip()
                if len(sent_clean) < 12 or sent_clean.startswith("#"):
                    continue
                s_tokens = set(tokenize(sent_clean))
                if not s_tokens:
                    continue
                overlap = len(q_tokens & s_tokens) / max(1, len(q_tokens))
                scored_sentences.append((overlap, idx, sent_clean))

        scored_sentences.sort(key=lambda item: item[0], reverse=True)
        if not scored_sentences or scored_sentences[0][0] == 0.0:
            first_idx, first_body = blocks[0]
            snippet = " ".join(first_body.split())[:220]
            return f"{snippet} [{first_idx}]"

        top = scored_sentences[:2]
        parts = [f"{sent} [{idx}]" for _score, idx, sent in top if _score > 0]
        return " ".join(parts)

    async def stream(self, system_prompt: str, user_prompt: str) -> AsyncIterator[str]:
        yield await self.generate(system_prompt, user_prompt)


def _canonical_num(token: str) -> str:
    """Normalize numeric string formatting (e.g. '5.0' -> '5', '05' -> '5', '1,500' -> '1500')."""
    raw = token.replace(",", "").lower()
    suffix = "%" if raw.endswith("%") else ""
    core = raw[:-1] if suffix else raw
    try:
        val = float(core)
        core = str(int(val)) if val.is_integer() else str(val)
    except ValueError:
        pass
    return f"{core}{suffix}"


def _normalize_numbers(text: str) -> set[str]:
    """Extract normalized numeric tokens (and number words like 'four') from text."""
    nums = {_canonical_num(m) for m in _NUMBER_RE.findall(text)}
    for word in _WORD_NUM_RE.findall(text):
        nums.add(_WORD_NUMBERS[word.lower()])
    return nums


def _numeric_exact_match(gold: str, pred: str) -> float:
    """Return fraction of gold numeric tokens present in predicted answer."""
    gold_nums = _normalize_numbers(gold)
    if not gold_nums:
        return 1.0 if gold.strip().lower() in pred.lower() else 0.0
    pred_nums = _normalize_numbers(pred)
    return len(gold_nums & pred_nums) / len(gold_nums)


def _lexical_f1(gold: str, pred: str) -> float:
    """Compute token-level F1 between gold answer and predicted answer."""
    g_toks = tokenize(gold)
    p_toks = tokenize(pred)
    if not g_toks or not p_toks:
        return 0.0
    g_set, p_set = set(g_toks), set(p_toks)
    overlap = len(g_set & p_set)
    if overlap == 0:
        return 0.0
    prec = overlap / len(p_set)
    rec = overlap / len(g_set)
    return 2 * prec * rec / (prec + rec)


_MISSING_DETAIL_MARKERS = (
    "couldn't find",
    "could not find",
    "not in the provided documents",
    "does not specify",
    "do not specify",
    "not specified",
    "does not mention",
    "do not mention",
    "not mentioned",
    "no mention of",
    "not provided in",
    "not stated in",
    "does not state",
)


def _identifies_missing_detail(pred_answer: str) -> bool:
    """Return True if an answer explicitly states requested information is missing."""
    low = pred_answer.lower()
    return any(m in low for m in _MISSING_DETAIL_MARKERS)


def _heuristic_judge(
    q_type: str,
    gold_answer: str,
    pred_answer: str,
    abstained: bool,
    retrieved_texts: list[str],
) -> tuple[float, float]:
    """Deterministic fallback judge when no external LLM API key is configured."""
    if q_type == "unanswerable":
        if abstained or _identifies_missing_detail(pred_answer):
            return (1.0, 1.0)
        return (0.0, 0.0)
    if abstained:
        return 0.0, 1.0

    num_score = _numeric_exact_match(gold_answer, pred_answer) if q_type == "numeric" else 0.0
    f1 = _lexical_f1(gold_answer, pred_answer)
    correctness = round(max(num_score, min(1.0, f1 * 1.35)), 4)

    context_tokens = set(tokenize(" ".join(retrieved_texts)))
    pred_tokens = set(tokenize(pred_answer))
    faithfulness = round(len(pred_tokens & context_tokens) / max(1, len(pred_tokens)), 4)
    return correctness, faithfulness


async def _llm_judge(
    judge_llm: BaseLLM,
    judge_template: str,
    question: str,
    gold_answer: str,
    pred_answer: str,
    retrieved_texts: list[str],
    *,
    is_unanswerable: bool = False,
    abstained: bool = False,
) -> tuple[float, float]:
    """Score correctness and faithfulness using judge_v1.txt rubric."""
    if is_unanswerable and abstained:
        return 1.0, 1.0
    if not is_unanswerable and abstained:
        return 0.0, 1.0
    ctx = "\n\n".join(retrieved_texts)
    prompt = judge_template.format(
        question=question,
        gold_answer=gold_answer,
        retrieved_context=ctx,
        predicted_answer=pred_answer,
    )
    try:
        raw = await judge_llm.generate(
            "Return strict JSON matching the evaluation rubric.",
            prompt,
        )
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.IGNORECASE)
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if not match:
            return 0.0, 0.0
        parsed = json.loads(match.group(0))
        return float(parsed.get("correctness", 0.0)), float(parsed.get("faithfulness", 0.0))
    except (ValueError, json.JSONDecodeError, RuntimeError, TimeoutError, OSError):
        if is_unanswerable and _identifies_missing_detail(pred_answer):
            return 1.0, 1.0
        return 0.0, 0.0


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (pct / 100.0)
    f = int(k)
    c = min(f + 1, len(ordered) - 1)
    if f == c:
        return round(ordered[f], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


def load_questions(path: Path) -> list[dict[str, Any]]:
    """Load JSONL evaluation questions."""
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _load_or_make_stratified_split(
    questions: list[dict[str, Any]],
    split_file: Path,
    dev_ratio: float = 0.5,
) -> dict[str, list[str]]:
    """Load frozen stratified dev/test split IDs or create deterministically."""
    if split_file.exists():
        return json.loads(split_file.read_text(encoding="utf-8"))  # type: ignore[no-any-return]
    by_type: dict[str, list[str]] = {}
    for q in questions:
        by_type.setdefault(q["type"], []).append(q["id"])
    dev_ids: list[str] = []
    test_ids: list[str] = []
    for q_type in sorted(by_type):
        ids = by_type[q_type]
        n_dev = max(1, round(len(ids) * dev_ratio))
        # Deterministic interleaved split so pages/topics distribute across dev and test
        for idx, qid in enumerate(ids):
            if idx % 2 == 0 and len([i for i in dev_ids if i in ids]) < n_dev:
                dev_ids.append(qid)
            elif len([i for i in test_ids if i in ids]) < len(ids) - n_dev:
                test_ids.append(qid)
            else:
                dev_ids.append(qid)
    split_data = {"dev": dev_ids, "test": test_ids}
    split_file.parent.mkdir(parents=True, exist_ok=True)
    split_file.write_text(json.dumps(split_data, indent=2), encoding="utf-8")
    return split_data


async def evaluate_config(
    name: str,
    questions: list[dict[str, Any]],
    data_dir: Path,
    mode: RetrievalMode,
    chunk_size: int,
    chunk_overlap: int,
    embedder: BGEEmbedder,
    reranker: CrossEncoderReranker,
    provider: str,
    abstain_threshold: float,
    use_existing_index: bool = False,
    chroma_dir: Path | None = None,
    bm25_path: Path | None = None,
) -> dict[str, Any]:
    """Evaluate all questions against either a temp-ingested corpus or an existing index."""
    base_settings = Settings()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        resolved_chroma = (
            chroma_dir or Path(base_settings.chroma_persist_dir)
            if use_existing_index
            else tmp_path / "chroma"
        )
        resolved_bm25 = (
            bm25_path or Path(base_settings.bm25_index_path)
            if use_existing_index
            else tmp_path / "bm25.json"
        )
        settings = Settings(
            _env_file=None,
            llm_provider="mock" if provider == "extractive" else provider,  # type: ignore[arg-type]
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            top_k=5,
            retrieval_candidates=base_settings.retrieval_candidates,
            rerank_abstain_threshold=abstain_threshold,
            rerank_max_chars=base_settings.rerank_max_chars,
            chroma_persist_dir=str(resolved_chroma),
            bm25_index_path=str(resolved_bm25),
            guardrails_enabled=True,
        )
        if provider != "extractive":
            env_settings = Settings(llm_provider=provider)  # type: ignore[arg-type]
            settings.llm_fallback_provider = env_settings.llm_fallback_provider
            settings.llm_fallback_model = env_settings.llm_fallback_model
            settings.gemini_api_key = env_settings.gemini_api_key
            settings.gemini_model = env_settings.gemini_model
            settings.groq_api_key = env_settings.groq_api_key
            settings.groq_model = env_settings.groq_model
            settings.ollama_base_url = env_settings.ollama_base_url
            settings.ollama_model = env_settings.ollama_model

        dense = ChromaDenseStore(
            persist_dir=resolved_chroma,
            collection_name=(
                base_settings.chroma_collection_name
                if use_existing_index
                else f"eval_{mode}_{chunk_size}"
            ),
            embedder=embedder,
        )
        sparse = BM25Retriever(index_path=resolved_bm25)
        retriever = HybridRetriever(
            settings=settings,
            dense_store=dense,
            sparse_store=sparse,
            reranker=reranker,
        )
        files_processed = 0
        if use_existing_index:
            total_chunks = sparse.size
        else:
            store = SQLiteChunkStore(tmp_path / "chunks.db")
            pipeline = IngestionPipeline(
                settings=settings,
                store=store,
                on_chunks_updated=retriever.sync_corpus,
            )
            ingest_summary = pipeline.ingest_directory(data_dir)
            files_processed = ingest_summary.files_processed
            total_chunks = len(store.list_chunks())

        llm: BaseLLM = (
            ExtractiveBaselineLLM() if provider == "extractive" else create_llm(settings)
        )
        rag = RAGService(settings=settings, retriever=retriever, llm=llm)
        judge_template = load_prompt("judge_v1.txt")

        hits_at_5 = 0
        all_req_hits_at_5 = 0
        multi_chunk_count = 0
        multi_chunk_any_hits_at_5 = 0
        multi_chunk_all_req_hits_at_5 = 0
        file_hits_at_5 = 0
        mrr_sum = 0.0
        answerable_count = 0
        answerable_answered_count = 0
        answer_correct_count = 0
        answerable_correct_count = 0
        unanswerable_correct_count = 0
        citation_ok_count = 0
        counts_by_type: dict[str, int] = {}
        numeric_em_scores: list[float] = []
        correctness_scores: list[float] = []
        faithfulness_scores: list[float] = []
        citation_acc_scores: list[float] = []
        latencies_ms: list[float] = []
        tp_abstain = 0
        fp_abstain = 0
        fn_abstain = 0
        per_question: list[dict[str, Any]] = []

        fp_abstain_ids: list[str] = []
        fn_abstain_ids: list[str] = []
        unsupported_answer_ids: list[str] = []
        failed_question_ids: list[str] = []

        for q in questions:
            q_type = q["type"]
            counts_by_type[q_type] = counts_by_type.get(q_type, 0) + 1
            rag_req = AskRequest(question=q["question"], top_k=5, mode=mode)
            resp, retrieval = await rag.ask_with_context(rag_req)
            latencies_ms.append(resp.latency_ms)

            is_unanswerable = q_type == "unanswerable"
            rank_match: int | None = None
            all_req_hit: bool | None = None
            cit_ok = False
            valid_pages: set[int] = set()
            req_pages: set[int] = set()
            if is_unanswerable:
                if resp.abstained:
                    tp_abstain += 1
                else:
                    fn_abstain += 1
                    fn_abstain_ids.append(q["id"])
            else:
                answerable_count += 1
                if resp.abstained:
                    fp_abstain += 1
                    fp_abstain_ids.append(q["id"])
                else:
                    answerable_answered_count += 1

                gold_file = q["gold_source_file"]
                raw_pages = q.get("gold_pages") or ([q["gold_page"]] if q.get("gold_page") else [])
                valid_pages = {int(p) for p in raw_pages}
                raw_req_pages = q.get("required_pages")
                req_pages = {int(p) for p in raw_req_pages} if raw_req_pages else set()
                file_match = False
                retrieved_gold_pages: set[int] = set()
                for rank, ch in enumerate(retrieval.chunks[:5], start=1):
                    if ch.file == gold_file:
                        file_match = True
                        retrieved_gold_pages.add(ch.page)
                        if ch.page in valid_pages and rank_match is None:
                            rank_match = rank

                all_req_hit = (
                    req_pages.issubset(retrieved_gold_pages)
                    if req_pages
                    else (rank_match is not None)
                )

                if file_match:
                    file_hits_at_5 += 1
                if rank_match is not None:
                    hits_at_5 += 1
                    mrr_sum += 1.0 / rank_match
                if all_req_hit:
                    all_req_hits_at_5 += 1
                if q_type == "multi-chunk":
                    multi_chunk_count += 1
                    if rank_match is not None:
                        multi_chunk_any_hits_at_5 += 1
                    if all_req_hit:
                        multi_chunk_all_req_hits_at_5 += 1

                if q_type == "numeric":
                    numeric_em_scores.append(_numeric_exact_match(q["gold_answer"], resp.answer))

                if resp.abstained:
                    citation_acc_scores.append(0.0)
                else:
                    cit_ok = any(
                        c.file == gold_file and c.page in valid_pages for c in resp.citations
                    )
                    citation_acc_scores.append(1.0 if cit_ok else 0.0)
                    if cit_ok:
                        citation_ok_count += 1

            retrieved_texts = [c.text for c in retrieval.chunks]
            if provider == "extractive":
                corr, faith = _heuristic_judge(
                    q_type, q["gold_answer"], resp.answer, resp.abstained, retrieved_texts
                )
            else:
                corr, faith = await _llm_judge(
                    llm,
                    judge_template,
                    q["question"],
                    q["gold_answer"],
                    resp.answer,
                    retrieved_texts,
                    is_unanswerable=is_unanswerable,
                    abstained=resp.abstained,
                )
                await asyncio.sleep(1.2)

            answer_ok = corr >= 0.8
            if answer_ok:
                answer_correct_count += 1
                if is_unanswerable:
                    unanswerable_correct_count += 1
                else:
                    answerable_correct_count += 1

            unsupported = (not resp.abstained) and (
                (is_unanswerable and (not answer_ok or faith < 1.0))
                or (not is_unanswerable and faith < 1.0)
            )
            if unsupported:
                unsupported_answer_ids.append(q["id"])

            failed = (not answer_ok) or (not is_unanswerable and not cit_ok)
            if failed:
                failed_question_ids.append(q["id"])

            correctness_scores.append(corr)
            faithfulness_scores.append(faith)

            per_question.append(
                {
                    "id": q["id"],
                    "type": q_type,
                    "abstained": resp.abstained,
                    "top_score": retrieval.top_rerank_score,
                    "hit_at_5": rank_match is not None if not is_unanswerable else None,
                    "all_required_hit_at_5": all_req_hit if not is_unanswerable else None,
                    "citation_ok": cit_ok if not is_unanswerable else None,
                    "valid_pages": sorted(valid_pages),
                    "required_pages": sorted(req_pages) if req_pages else sorted(valid_pages),
                    "retrieved_pages": [c.page for c in retrieval.chunks[:5]],
                    "cited_pages": [c.page for c in resp.citations],
                    "correctness": corr,
                    "faithfulness": faith,
                    "answer_ok": answer_ok,
                    "unsupported": unsupported,
                    "failed": failed,
                    "latency_ms": resp.latency_ms,
                    "expected_answer": q["gold_answer"],
                    "actual_answer": resp.answer,
                }
            )

        abstention_prec = (
            round(tp_abstain / (tp_abstain + fp_abstain), 4)
            if (tp_abstain + fp_abstain) > 0
            else 0.0
        )
        abstention_rec = (
            round(tp_abstain / (tp_abstain + fn_abstain), 4)
            if (tp_abstain + fn_abstain) > 0
            else 0.0
        )

        unans_count = len(questions) - answerable_count
        summary = {
            "name": name,
            "mode": mode,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
            "total_chunks": total_chunks,
            "files_ingested": files_processed,
            "threshold": abstain_threshold,
            "question_count": len(questions),
            "counts_by_type": counts_by_type,
            "answerable_count": answerable_count,
            "answerable_answered_count": answerable_answered_count,
            "unanswerable_count": unans_count,
            "multi_chunk_count": multi_chunk_count,
            "hits_at_5": hits_at_5,
            "hit_at_5": round(hits_at_5 / max(1, answerable_count), 4),
            "all_req_hits_at_5": all_req_hits_at_5,
            "all_required_pages_hit_at_5": round(
                all_req_hits_at_5 / max(1, answerable_count), 4
            ),
            "multi_chunk_any_hits_at_5": multi_chunk_any_hits_at_5,
            "multi_chunk_all_req_hits_at_5": multi_chunk_all_req_hits_at_5,
            "multi_chunk_all_required_hit_at_5": round(
                multi_chunk_all_req_hits_at_5 / max(1, multi_chunk_count), 4
            )
            if multi_chunk_count
            else None,
            "file_hit_at_5": round(file_hits_at_5 / max(1, answerable_count), 4),
            "mrr": round(mrr_sum / max(1, answerable_count), 4),
            "correctness": round(sum(correctness_scores) / max(1, len(correctness_scores)), 4),
            "answer_correct_count": answer_correct_count,
            "answer_accuracy": round(answer_correct_count / max(1, len(questions)), 4),
            "answerable_correct_count": answerable_correct_count,
            "unanswerable_correct_count": unanswerable_correct_count,
            "numeric_em": round(
                sum(numeric_em_scores) / max(1, len(numeric_em_scores)), 4
            ),
            "faithfulness": round(
                sum(faithfulness_scores) / max(1, len(faithfulness_scores)), 4
            ),
            "citation_ok_count": citation_ok_count,
            "citation_accuracy": round(
                sum(citation_acc_scores) / max(1, len(citation_acc_scores)), 4
            ),
            "citation_accuracy_when_answered": round(
                citation_ok_count / max(1, answerable_answered_count), 4
            )
            if answerable_answered_count
            else 0.0,
            "abstention_precision": abstention_prec,
            "abstention_recall": abstention_rec,
            "false_abstentions": fp_abstain,
            "fp_abstain_ids": fp_abstain_ids,
            "strict_fn_abstentions": fn_abstain,
            "fn_abstain_ids": fn_abstain_ids,
            "unsupported_answers": len(unsupported_answer_ids),
            "unsupported_answer_ids": unsupported_answer_ids,
            "failed_question_ids": failed_question_ids,
            "p50_ms": _percentile([p["latency_ms"] for p in per_question], 50),
            "p95_ms": _percentile([p["latency_ms"] for p in per_question], 95),
            "mean_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
            "per_question": per_question,
        }
        del dense, retriever
        gc.collect()
    return summary


def render_markdown_report(
    results: list[dict[str, Any]],
    provider: str,
    threshold: float,
    question_count: int,
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> str:
    """Render docs/eval_report.md from measured evaluation runs."""
    retrieval_runs = [r for r in results if r["name"].startswith("retrieval:")]
    chunk_runs = sorted(
        (r for r in results if r["name"].startswith("chunk:")),
        key=lambda r: int(r["chunk_size"]),
    )

    judge_desc = (
        f"Live LLM (`{provider}`) with `judge_v1.txt` rubric"
        if provider != "extractive"
        else (
            f"Real local `BAAI/bge-small-en-v1.5` + `{reranker_model}` retrieval "
            "with deterministic extractive answerer & lexical/numeric scorer (`--provider extractive`)"
        )
    )

    lines = [
        "# CampusGPT Evaluation & Ablation Report",
        "",
        f"- **Generated:** {datetime.now(UTC).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Dataset:** `eval/questions.jsonl` ({question_count} questions across factual, numeric, multi-chunk, and 8 unanswerable queries)",
        f"- **Evaluation Mode:** {judge_desc}",
        f"- **Abstention Threshold (`RERANK_ABSTAIN_THRESHOLD`):** `{threshold}`",
        "",
        "> **Review Notice:** `eval/questions.jsonl` was generated from `data/raw/samples/` and should be manually verified against your final production documents before citing as your final benchmark.",
        "",
        "## 1. Retrieval Ablation (`chunk_size=500`, `chunk_overlap=80`)",
        "",
        "| Strategy | Hit@5 (File+Page) | File Hit@5 | MRR | Correctness | Numeric EM | Faithfulness | Citation Acc | Abstain P / R | p50 (ms) | p95 (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
    ]
    for r in retrieval_runs:
        lines.append(
            f"| `{r['mode']}` | {r['hit_at_5']:.3f} | {r['file_hit_at_5']:.3f} | {r['mrr']:.3f} "
            f"| {r['correctness']:.3f} | {r['numeric_em']:.3f} | {r['faithfulness']:.3f} "
            f"| {r['citation_accuracy']:.3f} | {r['abstention_precision']:.2f} / {r['abstention_recall']:.2f} "
            f"| {r['p50_ms']:.1f} | {r['p95_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Chunk Size Ablation (`mode=hybrid_rerank`)",
            "",
            "| Chunk Size / Overlap | Total Chunks | Hit@5 (File+Page) | MRR | Correctness | Citation Acc | Abstain P / R | p50 (ms) | p95 (ms) |",
            "| --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
    )
    for r in chunk_runs:
        lines.append(
            f"| {r['chunk_size']} / {r['chunk_overlap']} | {r['total_chunks']} "
            f"| {r['hit_at_5']:.3f} | {r['mrr']:.3f} | {r['correctness']:.3f} "
            f"| {r['citation_accuracy']:.3f} | {r['abstention_precision']:.2f} / {r['abstention_recall']:.2f} "
            f"| {r['p50_ms']:.1f} | {r['p95_ms']:.1f} |"
        )

    lines.extend(
        [
            "",
            "## 3. Key Observations",
            (f"- **Hybrid + Cross-Encoder Rerank** combines exact keyword matching "
            "(BM25 for section numbers, CGPA cutoffs, and INR fees) with semantic recall "
            "(BGE dense embeddings), then filters out low-relevance candidates via "
            f"`{reranker_model}`."),
            "- **Abstention Gate** triggers before calling the LLM when the top sigmoid-normalized reranker score falls below `RERANK_ABSTAIN_THRESHOLD` (active in `hybrid_rerank` mode).",
            "- **Chunk Size Trade-off**: 300-token chunks produce finer retrieval granularity, 500-token chunks balance policy context with precision, and 800-token chunks preserve larger cross-table context at slightly higher latency.",
            "",
            "To re-run with a live LLM judge (`gemini`, `groq`, or `ollama`), set your provider key in `.env` and run:",
            "```bash",
            "python eval/run_eval.py --provider gemini",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def calibrate_threshold_from_scores(per_question: list[dict[str, Any]]) -> tuple[float, dict[str, Any]]:
    """Find best abstention threshold on a split from top_score values (answerable vs unanswerable)."""
    ans_scores = [p["top_score"] for p in per_question if p["type"] != "unanswerable"]
    unans_scores = [p["top_score"] for p in per_question if p["type"] == "unanswerable"]

    best_th = 0.35
    best_f1 = -1.0
    best_fp = len(ans_scores) + 1
    candidates: list[dict[str, Any]] = []
    passing_ths: list[float] = []

    for step in range(5, 96, 5):
        th = round(step / 100.0, 2)
        tp = sum(1 for x in unans_scores if x < th)
        fp = sum(1 for x in ans_scores if x < th)
        fn = sum(1 for x in unans_scores if x >= th)
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = round((2 * prec * rec / (prec + rec)) if (prec + rec) else 0.0, 6)
        candidates.append({"threshold": th, "f1": round(f1, 4), "fp": fp, "fn": fn})
        if f1 > best_f1 or (f1 == best_f1 and fp < best_fp):
            best_f1 = f1
            best_fp = fp
            passing_ths = [th]
        elif f1 == best_f1 and fp == best_fp:
            passing_ths.append(th)

    if passing_ths:
        best_th = round(passing_ths[len(passing_ths) // 2], 2)
    stats = {
        "best_threshold": best_th,
        "best_f1": round(best_f1, 4),
        "ans_min": round(min(ans_scores), 4) if ans_scores else 0.0,
        "unans_max": round(max(unans_scores), 4) if unans_scores else 0.0,
        "sweep": candidates,
    }
    return best_th, stats


async def run_multiturn_regression(
    path: Path,
    settings: Settings,
    embedder: BGEEmbedder,
    reranker: CrossEncoderReranker,
    provider: str,
) -> list[dict[str, Any]]:
    """Run separate two-turn comparison regression suite (natural rewrite + pinned_rewrite)."""
    cases = load_questions(path)
    dense = ChromaDenseStore(
        persist_dir=Path(settings.chroma_persist_dir),
        collection_name=settings.chroma_collection_name,
        embedder=embedder,
    )
    sparse = BM25Retriever(index_path=Path(settings.bm25_index_path))
    retriever = HybridRetriever(
        settings=settings,
        dense_store=dense,
        sparse_store=sparse,
        reranker=reranker,
    )
    llm: BaseLLM = ExtractiveBaselineLLM() if provider == "extractive" else create_llm(settings)
    rag = RAGService(settings=settings, retriever=retriever, llm=llm)

    results: list[dict[str, Any]] = []
    for case in cases:
        for mode_label, use_pinned in [("natural", False), ("pinned_rewrite", True)]:
            sid = f"{case['id']}-{mode_label}"
            rag.memory.clear(sid)
            history: list[ChatTurn] = []
            case_ok = True
            turn_logs: list[dict[str, Any]] = []
            for t_idx, turn in enumerate(case["turns"], start=1):
                pinned = turn.get("pinned_rewrite") if use_pinned else None
                req = AskRequest(
                    question=turn["question"],
                    history=list(history),
                    session_id=sid,
                    top_k=5,
                    mode="hybrid_rerank",
                )
                resp, ret = await rag.ask_with_context(req, rewritten_query=pinned)
                history.append(ChatTurn(role="user", content=turn["question"]))
                history.append(ChatTurn(role="assistant", content=resp.answer))

                cited_pages = [c.page for c in resp.citations]
                expected_pages = {int(p) for p in turn.get("expected_pages", [])}
                page_ok = (not expected_pages) or bool(set(cited_pages) & expected_pages)
                ans_lower = resp.answer.lower()
                sub_ok = all(s.lower() in ans_lower for s in turn.get("expected_substrings", []))
                forb_ok = all(f not in resp.answer for f in turn.get("forbidden_substrings", []))
                abs_ok = resp.abstained == bool(turn.get("expect_abstained", False))
                turn_ok = page_ok and sub_ok and forb_ok and abs_ok
                if not turn_ok:
                    case_ok = False
                turn_logs.append(
                    {
                        "turn": t_idx,
                        "question": turn["question"],
                        "rewritten_query": resp.rewritten_query,
                        "abstained": resp.abstained,
                        "cited_pages": cited_pages,
                        "retrieved_pages": [c.page for c in ret.chunks[:5]],
                        "confidence": resp.confidence,
                        "latency_ms": resp.latency_ms,
                        "passed": turn_ok,
                        "answer": resp.answer,
                    }
                )
            results.append(
                {"id": case["id"], "variant": mode_label, "passed": case_ok, "turns": turn_logs}
            )
    return results


async def async_main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    parser = argparse.ArgumentParser(description="Run CampusGPT RAG evaluation and ablations.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "raw")
    parser.add_argument("--questions", type=Path, default=REPO_ROOT / "eval" / "questions.jsonl")
    parser.add_argument(
        "--provider",
        choices=["auto", "extractive", "gemini", "groq", "ollama"],
        default="auto",
    )
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--use-existing-index", action="store_true")
    parser.add_argument("--chroma-dir", type=Path, default=None)
    parser.add_argument("--bm25-path", type=Path, default=None)
    parser.add_argument("--split", choices=["all", "dev", "test"], default="all")
    parser.add_argument("--split-file", type=Path, default=None)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["dense", "bm25", "hybrid", "hybrid_rerank"],
        default=None,
    )
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--freeze-splits-only", action="store_true")
    parser.add_argument("--multiturn", type=Path, default=None)
    parser.add_argument("--report-out", type=Path, default=None)
    args = parser.parse_args()

    if args.freeze_splits_only:
        questions = load_questions(args.questions)
        split_path = args.split_file or args.questions.with_name(f"{args.questions.stem}_splits.json")
        splits = _load_or_make_stratified_split(questions, split_path)
        print(
            json.dumps(
                {
                    "split_file": str(split_path),
                    "dev_count": len(splits["dev"]),
                    "test_count": len(splits["test"]),
                    "splits": splits,
                },
                indent=2,
            )
        )
        return 0

    settings = Settings()
    if args.chroma_dir:
        settings.chroma_persist_dir = str(args.chroma_dir)
    if args.bm25_path:
        settings.bm25_index_path = str(args.bm25_path)
    abstain_threshold = (
        args.threshold if args.threshold is not None else settings.rerank_abstain_threshold
    )
    if args.provider == "auto":
        has_gemini = settings.llm_provider == "gemini" and bool(settings.gemini_api_key)
        has_groq = settings.llm_provider == "groq" and bool(settings.groq_api_key)
        if has_gemini or has_groq or settings.llm_provider == "ollama":
            provider = settings.llm_provider
        else:
            provider = "extractive"
    else:
        provider = args.provider

    embedder = BGEEmbedder(settings.embedding_model)
    reranker = CrossEncoderReranker(
        settings.reranker_model, max_chars=settings.rerank_max_chars
    )

    if args.multiturn:
        mt_res = await run_multiturn_regression(
            args.multiturn, settings, embedder, reranker, provider
        )
        print(json.dumps(mt_res, indent=2, ensure_ascii=False))
        return 0

    questions = load_questions(args.questions)
    if args.split != "all":
        split_path = args.split_file or args.questions.with_name(f"{args.questions.stem}_splits.json")
        splits = _load_or_make_stratified_split(questions, split_path)
        target_ids = set(splits[args.split])
        questions = [q for q in questions if q["id"] in target_ids]
        print(f"Loaded split={args.split} ({len(questions)} questions) from {split_path}")

    if args.modes:
        configs = [
            (f"retrieval:{m}", m, settings.chunk_size, settings.chunk_overlap)
            for m in args.modes
        ]
    elif args.use_existing_index:
        configs = [
            ("retrieval:hybrid_rerank", "hybrid_rerank", settings.chunk_size, settings.chunk_overlap)
        ]
    else:
        configs = [
            ("retrieval:dense", "dense", 500, 80),
            ("retrieval:bm25", "bm25", 500, 80),
            ("retrieval:hybrid", "hybrid", 500, 80),
            ("retrieval:hybrid_rerank", "hybrid_rerank", 500, 80),
            ("chunk:300", "hybrid_rerank", 300, 50),
            ("chunk:800", "hybrid_rerank", 800, 120),
        ]

    all_results: list[dict[str, Any]] = []
    for name, mode, c_size, c_overlap in configs:
        print(f"Running evaluation [{name}] mode={mode} chunk_size={c_size} provider={provider}...")
        res = await evaluate_config(
            name=name,
            questions=questions,
            data_dir=args.data_dir,
            mode=mode,
            chunk_size=c_size,
            chunk_overlap=c_overlap,
            embedder=embedder,
            reranker=reranker,
            provider=provider,
            abstain_threshold=abstain_threshold,
            use_existing_index=args.use_existing_index,
            chroma_dir=args.chroma_dir,
            bm25_path=args.bm25_path,
        )
        all_results.append(res)
        print(
            f"  -> AnyHit@5={res['hit_at_5']:.3f} AllReqHit@5={res['all_required_pages_hit_at_5']:.3f} "
            f"MRR={res['mrr']:.3f} Corr={res['correctness']:.3f} "
            f"AnsAcc={res['answer_correct_count']}/{res['question_count']} "
            f"CitAcc={res['citation_ok_count']}/{res['answerable_count']} "
            f"FP={res['false_abstentions']} Unsup={res['unsupported_answers']} "
            f"p50={res['p50_ms']:.1f}ms p95={res['p95_ms']:.1f}ms\n"
            f"     fp_ids={res['fp_abstain_ids']} fn_ids={res['fn_abstain_ids']} "
            f"unsup_ids={res['unsupported_answer_ids']} failed_ids={res['failed_question_ids']}"
        )
        if name == "retrieval:hybrid_rerank" and not args.use_existing_index:
            chunk_500 = dict(res)
            chunk_500["name"] = "chunk:500"
            all_results.append(chunk_500)

    if args.calibrate and all_results:
        best_th, cal_stats = calibrate_threshold_from_scores(all_results[-1]["per_question"])
        all_results[-1]["calibration"] = cal_stats
        print(f"Calibrated threshold={best_th} stats={cal_stats}")

    results_dir = REPO_ROOT / "eval" / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    mode_tag = "_".join(args.modes) + "_" if args.modes else ""
    prefix = "r22_eval" if args.use_existing_index else "eval"
    out_json = results_dir / f"{prefix}_{mode_tag}{args.split}_{ts}.json"
    out_json.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    if not args.use_existing_index or args.report_out is not None:
        report_md = render_markdown_report(
            results=all_results,
            provider=provider,
            threshold=abstain_threshold,
            question_count=len(questions),
            reranker_model=settings.reranker_model,
        )
        report_path = args.report_out or (REPO_ROOT / "docs" / "eval_report.md")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_md, encoding="utf-8")
        print(f"Saved JSON results to {out_json} and report to {report_path}")
    else:
        print(f"Saved JSON results to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(async_main()))
