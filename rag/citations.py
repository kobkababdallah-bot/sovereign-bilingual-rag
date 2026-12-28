"""Structured citation builder and strict ID validator."""

from __future__ import annotations

from rag.models import CitationRecord, RetrievedItem


def validate_and_build_citations(
    cited_chunk_ids: list[str],
    retrieved_items: list[RetrievedItem],
    quote_max_chars: int = 200,
) -> tuple[tuple[CitationRecord, ...], tuple[str, ...]]:
    """Validate that every cited chunk_id exists in retrieved_items.

    Returns (valid_citations, dropped_invalid_ids). Any fabricated or out-of-context
    citation ID is rejected rather than emitted to the caller.
    """
    by_id = {item.chunk.chunk_id: item.chunk for item in retrieved_items}
    valid: list[CitationRecord] = []
    invalid: list[str] = []
    seen: set[str] = set()

    for cid in cited_chunk_ids:
        if cid in seen:
            continue
        seen.add(cid)
        chunk = by_id.get(cid)
        if chunk is None:
            invalid.append(cid)
            continue
        snippet = chunk.text.strip().replace("\n", " ")
        if len(snippet) > quote_max_chars:
            snippet = snippet[:quote_max_chars].rstrip() + "..."
        valid.append(
            CitationRecord(
                chunk_id=chunk.chunk_id,
                doc_id=chunk.doc_id,
                page=chunk.page,
                language=chunk.language,
                quote=snippet,
            )
        )

    return tuple(valid), tuple(invalid)
