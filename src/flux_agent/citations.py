import re
from collections.abc import Iterable

from flux_agent.models import EvidenceRecord

_CITATION_RE = re.compile(r"\[(\d+)\]")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
_BARE_URL_RE = re.compile(r"https?://[^\s)]+")


def validate_citations(answer: str, evidence: Iterable[EvidenceRecord]) -> tuple[str, list[int]]:
    """Remove citation markers and markdown links that the application cannot resolve."""
    records = list(evidence)
    valid_ids = {record.citation_id for record in records}
    cited: list[int] = []

    def replace_marker(match: re.Match[str]) -> str:
        citation_id = int(match.group(1))
        if citation_id not in valid_ids:
            return ""
        if citation_id not in cited:
            cited.append(citation_id)
        return match.group(0)

    claim_text = answer.split("Sources:", 1)[0]
    cleaned = _CITATION_RE.sub(replace_marker, claim_text)
    allowed_urls = {record.source_url for record in records if record.source_url}

    def replace_link(match: re.Match[str]) -> str:
        return match.group(0) if match.group(2) in allowed_urls else match.group(1)

    cleaned = _MARKDOWN_LINK_RE.sub(replace_link, cleaned)
    cleaned = _BARE_URL_RE.sub(
        lambda match: match.group(0) if match.group(0) in allowed_urls else "", cleaned
    )
    return cleaned.strip(), cited


def render_sources(evidence: Iterable[EvidenceRecord], cited_ids: Iterable[int]) -> str:
    by_id = {record.citation_id: record for record in evidence}
    lines = ["Sources:"]
    seen: set[tuple[str, str, str | None]] = set()
    for citation_id in cited_ids:
        record = by_id.get(citation_id)
        if record is None:
            continue
        identity = (
            record.source,
            record.knowledge_document_id or record.retrieval_unit_id or record.title or "",
            record.source_url,
        )
        if identity in seen:
            continue
        seen.add(identity)
        label = record.title or record.knowledge_document_id or record.retrieval_unit_id or "record"
        date = record.created_at.date().isoformat() if record.created_at else "undated"
        location = record.source_url or record.knowledge_document_id or record.retrieval_unit_id or "unknown"
        lines.append(f"[{citation_id}] {record.source} — {label} — {date} — {location}")
    return "\n".join(lines) if len(lines) > 1 else ""
