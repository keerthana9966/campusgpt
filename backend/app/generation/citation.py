"""Citation extraction, existence validation, and snippet formatting."""

import re

from app.schemas.qa import Citation
from app.schemas.retrieval import RetrievedChunk

_CITATION_GROUP_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")


def extract_citation_indices(text: str) -> list[int]:
    """Extract unique 1-based citation numbers in order of appearance (e.g. [1], [2, 3])."""
    seen: set[int] = set()
    ordered: list[int] = []
    for group in _CITATION_GROUP_RE.findall(text):
        for part in group.split(","):
            num = int(part.strip())
            if num not in seen:
                seen.add(num)
                ordered.append(num)
    return ordered


def find_invalid_citations(text: str, num_sources: int) -> list[int]:
    """Return any citation indices referenced in text that do not map to [1..num_sources]."""
    return [idx for idx in extract_citation_indices(text) if idx < 1 or idx > num_sources]


def strip_invalid_citations(text: str, num_sources: int) -> str:
    """Remove out-of-range citation markers while preserving valid ones."""

    def _replace(match: re.Match[str]) -> str:
        valid = [
            part.strip()
            for part in match.group(1).split(",")
            if 1 <= int(part.strip()) <= num_sources
        ]
        return f"[{', '.join(valid)}]" if valid else ""

    cleaned = _CITATION_GROUP_RE.sub(_replace, text)
    return re.sub(r" {2,}", " ", cleaned).strip()


def make_snippet(text: str, max_chars: int = 320) -> str:
    """Create a clean preview snippet from a chunk's text."""
    single_line = " ".join(text.split())
    if len(single_line) <= max_chars:
        return single_line
    return single_line[: max_chars - 3].rstrip() + "..."


def build_citations(
    answer: str,
    chunks: list[RetrievedChunk],
    validate_existence: bool = True,
) -> tuple[str, list[Citation], list[int]]:
    """Validate citation markers and map referenced chunks into Citation schemas.

    Returns (cleaned_answer, citations, invalid_indices).
    """
    num_sources = len(chunks)
    invalid = find_invalid_citations(answer, num_sources)
    cleaned_answer = (
        strip_invalid_citations(answer, num_sources) if (validate_existence and invalid) else answer
    )

    valid_indices = [
        idx for idx in extract_citation_indices(cleaned_answer) if 1 <= idx <= num_sources
    ]
    citations: list[Citation] = []
    for idx in valid_indices:
        chunk = chunks[idx - 1]
        citations.append(
            Citation(
                index=idx,
                chunk_id=chunk.chunk_id,
                file=chunk.file,
                page=chunk.page,
                section_title=chunk.section_title,
                snippet=make_snippet(chunk.text),
                score=chunk.score,
            )
        )
    return cleaned_answer, citations, invalid
