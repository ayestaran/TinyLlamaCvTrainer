from __future__ import annotations

import re
from collections import Counter


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def _is_recency_query(query: str) -> bool:
    q = query.lower()
    recency_hints = (
        "most recent",
        "latest",
        "current",
        "present",
        "newest",
        "last role",
        "recent role",
        "most recent role",
    )
    return any(h in q for h in recency_hints)


def _latest_year_in_text(text: str) -> int:
    years = [int(y) for y in re.findall(r"\b(19\d{2}|20\d{2})\b", text)]
    return max(years) if years else 0


def chunk_cv_text(cv_text: str, chunk_size: int = 420, overlap: int = 80) -> list[str]:
    """Create overlapping text chunks from CV content."""
    cleaned = re.sub(r"\s+", " ", cv_text).strip()
    if not cleaned:
        return []

    chunks: list[str] = []
    step = max(1, chunk_size - overlap)
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if piece:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def _score_chunk(query: str, chunk: str) -> float:
    q_tokens = _tokenize(query)
    c_tokens = _tokenize(chunk)
    if not q_tokens or not c_tokens:
        return 0.0

    q_counts = Counter(q_tokens)
    c_counts = Counter(c_tokens)

    overlap = 0.0
    for token, q_count in q_counts.items():
        overlap += min(q_count, c_counts.get(token, 0))

    base = overlap / (len(q_tokens) ** 0.5)

    # Phrase bonus for direct inclusion of long query spans.
    query_norm = " ".join(q_tokens)
    chunk_norm = " ".join(c_tokens)
    if len(query_norm) > 12 and query_norm in chunk_norm:
        base += 1.5

    return base


def retrieve_relevant_chunks(query: str, chunks: list[str], top_k: int = 3) -> list[str]:
    scored: list[tuple[float, str]] = []
    for chunk in chunks:
        score = _score_chunk(query, chunk)
        if score > 0:
            scored.append((score, chunk))

    scored.sort(key=lambda x: x[0], reverse=True)
    if scored:
        return [text for _, text in scored[:top_k]]

    # Fallback for recency-style questions that may have little lexical overlap
    # with CV lines but should still surface latest role entries.
    if _is_recency_query(query):
        recency_ranked: list[tuple[int, int, str]] = []
        for chunk in chunks:
            lower = chunk.lower()
            present_bonus = 1 if ("present" in lower or "current" in lower) else 0
            latest_year = _latest_year_in_text(chunk)
            recency_ranked.append((present_bonus, latest_year, chunk))

        recency_ranked.sort(key=lambda x: (x[0], x[1]), reverse=True)
        return [text for _, _, text in recency_ranked[:top_k] if text.strip()]

    return []


def format_grounding_context(chunks: list[str]) -> str:
    if not chunks:
        return "No relevant CV context found."
    lines = [f"[{idx}] {chunk}" for idx, chunk in enumerate(chunks, start=1)]
    return "\n".join(lines)
