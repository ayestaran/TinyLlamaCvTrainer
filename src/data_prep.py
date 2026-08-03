from __future__ import annotations

import re
from typing import Iterable


WORK_SECTION_HINTS = ("work experience", "experience", "employment history", "professional experience")
STOP_SECTION_HINTS = ("education", "skills", "projects", "certifications", "awards", "publications")


def _normalize_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def load_cv_text(cv_path: str) -> str:
    with open(cv_path, "r", encoding="utf-8") as f:
        return f.read().strip()


def _looks_like_heading(line: str) -> bool:
    cleaned = line.strip()
    if not cleaned:
        return False
    # A simple heading heuristic: mostly uppercase, or explicit section words.
    alpha = "".join(ch for ch in cleaned if ch.isalpha())
    if alpha and alpha.isupper() and len(alpha) >= 4:
        return True
    lower = cleaned.lower()
    return any(h in lower for h in STOP_SECTION_HINTS)


def _split_sections(cv_text: str) -> dict[str, list[str]]:
    """Split CV into rough sections based on heading-like lines."""
    lines = [ln.rstrip() for ln in cv_text.splitlines()]
    sections: dict[str, list[str]] = {}
    current = "general"
    sections[current] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        alpha = "".join(ch for ch in line if ch.isalpha())
        lower = line.lower()
        is_heading = (alpha and alpha.isupper() and len(alpha) >= 4) or any(
            key in lower for key in WORK_SECTION_HINTS + STOP_SECTION_HINTS
        )

        if is_heading and len(line.split()) <= 6:
            current = lower
            sections.setdefault(current, [])
            continue

        sections.setdefault(current, []).append(line)

    return sections


def extract_work_history_lines(cv_text: str) -> list[str]:
    lines = [ln.strip(" -\t") for ln in cv_text.splitlines() if ln.strip()]

    in_work_section = False
    selected: list[str] = []

    for line in lines:
        lower = line.lower()
        if any(hint in lower for hint in WORK_SECTION_HINTS):
            in_work_section = True
            continue

        if in_work_section and _looks_like_heading(line):
            break

        if in_work_section:
            selected.append(line)

    if selected:
        return selected

    # Fallback: detect lines that resemble job entries using year patterns.
    year_pattern = re.compile(r"(19|20)\d{2}")
    return [line for line in lines if year_pattern.search(line)]


def _group_jobs(work_lines: list[str]) -> list[dict[str, str | list[str]]]:
    """Group work lines into job blocks for richer supervision examples."""
    jobs: list[dict[str, str | list[str]]] = []
    current: dict[str, str | list[str]] | None = None
    header_pattern = re.compile(r"(19|20)\d{2}.*(present|(19|20)\d{2})", re.IGNORECASE)

    for line in work_lines:
        is_header = bool(header_pattern.search(line)) or (" at " in line and len(line.split()) <= 18)
        if is_header:
            current = {"header": line, "bullets": []}
            jobs.append(current)
            continue

        if current is None:
            current = {"header": line, "bullets": []}
            jobs.append(current)
            continue

        bullets = current["bullets"]
        assert isinstance(bullets, list)
        bullets.append(line)

    return jobs


def extract_work_snippets(cv_text: str, max_snippets: int = 60) -> list[str]:
    """Return unique work-focused snippets used for optional retrieval grounding."""
    sections = _split_sections(cv_text)
    section_lines: list[str] = []
    for key, value in sections.items():
        if any(h in key for h in WORK_SECTION_HINTS):
            section_lines.extend(value)

    base_lines = section_lines if section_lines else extract_work_history_lines(cv_text)
    snippets = _unique_preserve_order(_normalize_whitespace(x) for x in base_lines)
    return [x for x in snippets if x][:max_snippets]


def _unique_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        key = item.lower().strip()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def build_training_examples(cv_text: str, max_examples: int = 120) -> list[dict[str, str]]:
    sections = _split_sections(cv_text)
    work_lines: list[str] = []
    for key, value in sections.items():
        if any(h in key for h in WORK_SECTION_HINTS):
            work_lines.extend(value)

    if not work_lines:
        work_lines = extract_work_history_lines(cv_text)

    if not work_lines:
        work_lines = [ln.strip() for ln in cv_text.splitlines() if ln.strip()][:20]

    work_lines = _unique_preserve_order(_normalize_whitespace(x) for x in work_lines)

    examples: list[dict[str, str]] = []

    joined = "\n".join(work_lines)
    examples.append(
        {
            "question": "Summarize the candidate's work history.",
            "answer": joined,
        }
    )

    examples.append(
        {
            "question": "What roles and responsibilities are mentioned in the CV?",
            "answer": joined,
        }
    )

    jobs = _group_jobs(work_lines)
    for idx, job in enumerate(jobs, start=1):
        header = str(job["header"])
        bullets = [str(x) for x in (job["bullets"] if isinstance(job["bullets"], list) else [])]
        detail = "\n".join([header] + bullets).strip()
        if not detail:
            continue

        examples.append(
            {
                "question": f"Describe job #{idx} from the candidate's work history.",
                "answer": detail,
            }
        )

        company_match = re.search(r" at ([A-Za-z0-9&,.'\- ]+)", header)
        if company_match:
            company = company_match.group(1).strip()
            examples.append(
                {
                    "question": f"What did the candidate do at {company}?",
                    "answer": detail,
                }
            )

        if bullets:
            examples.append(
                {
                    "question": f"List key achievements for job #{idx}.",
                    "answer": "\n".join(bullets),
                }
            )

    for line in work_lines:
        examples.append(
            {
                "question": "What does the CV say about this work-history item?",
                "answer": line,
            }
        )

        company_match = re.search(r" at ([A-Za-z0-9&,.\- ]+)", line)
        if company_match:
            company = company_match.group(1).strip()
            examples.append(
                {
                    "question": f"What work is described at {company}?",
                    "answer": line,
                }
            )

    # Keep examples bounded for quick local fine-tuning.
    deduped: list[dict[str, str]] = []
    seen_pairs: set[tuple[str, str]] = set()
    for ex in examples:
        key = (_normalize_whitespace(ex["question"]).lower(), _normalize_whitespace(ex["answer"]).lower())
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        deduped.append(ex)

    return deduped[:max_examples]


def format_example(question: str, answer: str) -> str:
    system = (
        "You are an assistant answering questions only about the candidate's past work history "
        "from the training CV. If information is missing, say you do not have that detail in the CV."
    )
    return (
        f"<|system|>\n{system}\n"
        f"<|user|>\n{question}\n"
        f"<|assistant|>\n{answer}"
    )
