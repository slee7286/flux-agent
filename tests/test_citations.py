from datetime import UTC, datetime

from flux_agent.citations import render_sources, validate_citations
from flux_agent.models import EvidenceRecord


def evidence() -> list[EvidenceRecord]:
    return [
        EvidenceRecord(
            citation_id=1,
            source="slack",
            source_type="slack_message",
            title="Provenance discussion",
            content="The team chose the bounded API.",
            source_url="https://slack.example/1",
            created_at=datetime(2026, 8, 1, tzinfo=UTC),
            knowledge_document_id="doc-1",
            retrieval_unit_id="unit-1",
        )
    ]


def test_unknown_citations_and_urls_are_removed() -> None:
    answer, cited = validate_citations(
        "Supported [1], fake [99], [bad](https://evil.example), [source](https://slack.example/1).",
        evidence(),
    )
    assert cited == [1]
    assert "[99]" not in answer
    assert "https://evil.example" not in answer
    assert "https://slack.example/1" in answer


def test_model_sources_section_and_untrusted_bare_urls_are_not_preserved() -> None:
    answer, cited = validate_citations(
        "Claim [1].\n\nSources:\n[1] fabricated — https://evil.example",
        evidence(),
    )
    assert cited == [1]
    assert "fabricated" not in answer
    assert "evil.example" not in answer


def test_sources_are_deterministic_and_resolve_to_evidence() -> None:
    rendered = render_sources(evidence(), [1, 1, 99])
    assert rendered.count("[1]") == 1
    assert "https://slack.example/1" in rendered
