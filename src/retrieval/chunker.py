import math
import re
from pathlib import Path

from pydantic import BaseModel, Field

DEFAULT_POLICY_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "policies" / "support_policy.md"
)

_SECTION_HEADER_RE = re.compile(r"^###\s+(§\d+\.\d+)\s+(.+?)\s*$", flags=re.MULTILINE)
_CATEGORY_LINE_RE = re.compile(r"^\*\*Category:\*\*\s*([a-z0-9_]+)\s*$", flags=re.MULTILINE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class PolicyChunk(BaseModel):
    """Single section-scoped policy chunk ready for embedding and Postgres indexing."""

    chunk_id: str
    section_id: str
    section_title: str
    category: str
    chunk_index: int = Field(ge=0)
    token_count: int = Field(gt=0)
    content: str


def estimate_tokens(text: str) -> int:
    """Fast offline subword-token estimator (~1.3 tokens per whitespace word)."""
    words = text.split()
    if not words:
        return 0
    return max(1, math.ceil(len(words) * 1.3))


def _take_overlap_tail(text: str, overlap_tokens: int) -> str:
    """Return roughly the last overlap_tokens of text on clean word boundaries."""
    if overlap_tokens <= 0:
        return ""
    words = text.split()
    keep_words = max(1, math.floor(overlap_tokens / 1.3))
    if len(words) <= keep_words:
        return text
    return " ".join(words[-keep_words:])


def _split_oversized_paragraph(paragraph: str, max_body_tokens: int) -> list[str]:
    """Split an unusually long single paragraph on sentence boundaries."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(paragraph) if s.strip()]
    if len(sentences) <= 1:
        return [paragraph]

    pieces: list[str] = []
    current: list[str] = []
    for sentence in sentences:
        candidate = " ".join([*current, sentence])
        if current and estimate_tokens(candidate) > max_body_tokens:
            pieces.append(" ".join(current))
            current = [sentence]
        else:
            current.append(sentence)

    if current:
        pieces.append(" ".join(current))
    return pieces


def _clean_section_body(raw_body: str) -> tuple[str, str]:
    """Extract required **Category:** tag and return (category, cleaned_body)."""
    category_match = _CATEGORY_LINE_RE.search(raw_body)
    if category_match is None:
        raise ValueError("Policy section is missing a '**Category:** <name>' tag.")

    category = category_match.group(1).strip()
    body_without_cat = _CATEGORY_LINE_RE.sub("", raw_body, count=1)

    # Strip trailing horizontal rules or next-chapter markdown headings (## Chapter ...)
    cleaned_lines: list[str] = []
    for line in body_without_cat.splitlines():
        stripped = line.strip()
        if stripped == "---" or stripped.startswith("## "):
            break
        cleaned_lines.append(line)

    body = "\n".join(cleaned_lines).strip()
    if not body:
        raise ValueError("Policy section body is empty after removing metadata.")
    return category, body


def _chunk_section_body(
    *,
    section_id: str,
    section_title: str,
    category: str,
    body: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[PolicyChunk]:
    """Split one section's paragraphs into bounded chunks with contextual headers."""
    header_prefix = f"[{section_id} — {section_title}]"
    header_tokens = estimate_tokens(header_prefix)
    max_body_tokens = max(60, max_tokens - header_tokens)

    raw_paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    units: list[str] = []
    for paragraph in raw_paragraphs:
        if estimate_tokens(paragraph) > max_body_tokens:
            units.extend(_split_oversized_paragraph(paragraph, max_body_tokens))
        else:
            units.append(paragraph)

    body_chunks: list[str] = []
    current_parts: list[str] = []

    for unit in units:
        candidate = "\n\n".join([*current_parts, unit])
        if current_parts and estimate_tokens(candidate) > max_body_tokens:
            finished_body = "\n\n".join(current_parts)
            body_chunks.append(finished_body)

            overlap_tail = _take_overlap_tail(finished_body, overlap_tokens)
            if overlap_tail and estimate_tokens(f"{overlap_tail}\n\n{unit}") <= max_body_tokens:
                current_parts = [overlap_tail, unit]
            else:
                current_parts = [unit]
        else:
            current_parts.append(unit)

    if current_parts:
        body_chunks.append("\n\n".join(current_parts))

    section_slug = section_id.lstrip("§")
    chunks: list[PolicyChunk] = []
    for idx, body_chunk in enumerate(body_chunks):
        content = f"{header_prefix}\n{body_chunk}"
        chunks.append(
            PolicyChunk(
                chunk_id=f"POLICY-{section_slug}-{idx}",
                section_id=section_id,
                section_title=section_title,
                category=category,
                chunk_index=idx,
                token_count=estimate_tokens(content),
                content=content,
            )
        )
    return chunks


def chunk_policy_markdown(
    markdown_text: str,
    *,
    max_tokens: int = 300,
    overlap_tokens: int = 45,
) -> list[PolicyChunk]:
    """Parse a structured policy Markdown document into section-scoped PolicyChunks."""
    if max_tokens < 100:
        raise ValueError("max_tokens must be at least 100.")
    if overlap_tokens < 0 or overlap_tokens >= max_tokens // 2:
        raise ValueError("overlap_tokens must be >= 0 and less than half of max_tokens.")

    matches = list(_SECTION_HEADER_RE.finditer(markdown_text))
    if not matches:
        raise ValueError("No policy sections matching '### §X.Y Title' were found.")

    all_chunks: list[PolicyChunk] = []
    for i, match in enumerate(matches):
        section_id = match.group(1).strip()
        section_title = match.group(2).strip()
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(markdown_text)
        raw_body = markdown_text[start:end]

        category, body = _clean_section_body(raw_body)
        section_chunks = _chunk_section_body(
            section_id=section_id,
            section_title=section_title,
            category=category,
            body=body,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )
        all_chunks.extend(section_chunks)

    return all_chunks


def load_and_chunk_policy(
    policy_path: Path | None = None,
    *,
    max_tokens: int = 300,
    overlap_tokens: int = 45,
) -> list[PolicyChunk]:
    """Load the policy Markdown file from disk and return validated PolicyChunks."""
    target = policy_path or DEFAULT_POLICY_PATH
    text = target.read_text(encoding="utf-8")
    return chunk_policy_markdown(
        text,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
    )
