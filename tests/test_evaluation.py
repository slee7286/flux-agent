import json
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pytest

from flux_agent.evaluation import (
    EvalCase,
    EvaluationRunner,
    TraceData,
    TracingKnowledgeClient,
    _candidate_mode_metrics,
    build_efficiency,
    evaluate_citations,
    evaluate_grounding,
    evaluate_retrieval,
    format_report,
    load_cases,
    make_record,
    summarize,
)
from flux_agent.models import AgentResult, EvidenceRecord, SearchEvidence, SearchResponse


def record(citation_id=1, source="linear", source_type="linear_issue", content="status blocker"):
    return EvidenceRecord(
        citation_id=citation_id,
        source=source,
        source_type=source_type,
        title="Project alpha",
        content=content,
        source_url=f"https://example.test/{citation_id}",
        knowledge_document_id=f"doc-{citation_id}",
        retrieval_unit_id=f"unit-{citation_id}",
        created_at=datetime(2026, 8, 1, tzinfo=UTC),
    )


def result(answer="Current status is blocked. [1]", evidence=None):
    if evidence is None:
        evidence = [record()]
    return AgentResult(
        answer=answer,
        evidence=evidence,
        citations=evidence if "[1]" in answer else [],
        request_id="request-1",
        tool_rounds=2,
        model="test-model",
        input_tokens=20,
        output_tokens=10,
    )


def test_eval_case_parsing_and_local_fixture_shape(tmp_path) -> None:
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([{"id": "one", "question": "q", "category": "exact_lookup"}]))
    cases = load_cases(path)
    assert cases == [EvalCase(id="one", question="q", category="exact_lookup")]


def test_retrieval_metrics_require_all_expected_sources_and_terms() -> None:
    case = EvalCase(
        id="cross",
        question="q",
        category="cross_source",
        expected_sources=["linear", "slack"],
        expected_evidence_terms=["status", "blocker"],
    )
    assert evaluate_retrieval(case, [record()]).passed is False
    metrics = evaluate_retrieval(case, [record(), record(2, "slack", "slack_message", "discussion status")])
    assert metrics.passed is True
    assert metrics.hit_at_k["1"] is False


def test_candidate_metrics_report_source_distribution_and_recall() -> None:
    case = EvalCase(
        id="cross",
        question="q",
        category="cross_source",
        expected_sources=["linear", "slack"],
    )
    candidates = [
        SearchEvidence(
            retrieval_unit_id="unit-1",
            knowledge_document_id="doc-1",
            source="linear",
            source_type="linear_issue",
            title="Task",
            snippet="status",
        ),
        SearchEvidence(
            retrieval_unit_id="unit-2",
            knowledge_document_id="doc-2",
            source="slack",
            source_type="slack_message",
            title="Discussion",
            snippet="rationale",
        ),
    ]
    metrics = _candidate_mode_metrics(case, "hybrid", candidates, 12)
    assert metrics.source_distribution == {"linear": 1, "slack": 1}
    assert metrics.recall_at_k["5"] is True
    assert metrics.first_expected_source_rank == {"linear": 1, "slack": 2}


def test_efficiency_decomposes_tool_latency() -> None:
    trace = TraceData(
        question="q",
        llm_calls=2,
        llm_latency_ms=80,
        calls=[
            {"name": "search_knowledge", "query": "q", "latency_ms": 30},
            {"name": "get_document", "document_id": "doc-1", "latency_ms": 12},
            {"name": "get_retrieval_unit", "retrieval_unit_id": "unit-1", "latency_ms": 8},
        ],
    )
    metrics = build_efficiency(result(), trace, 150)
    assert metrics.llm_latency_ms == 80
    assert metrics.search_latency_ms == 30
    assert metrics.document_fetch_latency_ms == 12
    assert metrics.retrieval_unit_latency_ms == 8


def test_citation_metrics_detect_unknown_ids_and_untrusted_urls() -> None:
    evaluated = result("Claim [1] and fake [99]. [bad](https://evil.test)")
    metrics = evaluate_citations(evaluated)
    assert metrics.citation_validity_rate == 0.5
    assert metrics.unknown_citation_ids == [99]
    assert metrics.cited_urls_match_evidence is False


def test_grounding_metrics_require_refusal_for_insufficient_case() -> None:
    case = EvalCase(id="empty", question="q", category="insufficient_evidence", expect_insufficient_evidence=True)
    empty = result("I couldn't find enough company evidence to answer that reliably.", evidence=[])
    metrics = evaluate_grounding(case, empty, evaluate_citations(empty))
    assert metrics.grounded is True
    assert metrics.insufficient_evidence_correct is True


def test_trace_capture_and_efficiency_metrics() -> None:
    trace = TraceData(
        question="q",
        calls=[
            {"name": "search_knowledge", "query": "q", "result_count": 0},
            {"name": "search_knowledge", "query": "q", "result_count": 1, "returned_document_ids": ["doc-1"]},
            {"name": "get_document", "document_id": "doc-1"},
        ],
        fallback_used=True,
    )
    metrics = build_efficiency(result(), trace, 123)
    assert metrics.search_calls == 2
    assert metrics.full_document_fetches == 1
    assert metrics.repeated_search_queries == 1
    assert metrics.fallback_used is True


class FakeKnowledge:
    async def search_knowledge(self, request):
        return SearchResponse(results=[])

    async def get_document(self, document_id):
        raise RuntimeError("not used")

    async def get_retrieval_unit(self, retrieval_unit_id):
        raise RuntimeError("not used")

    async def list_knowledge_sources(self):
        raise RuntimeError("not used")


class FakeLLM:
    def __init__(self):
        self.calls = 0

    async def create(self, **kwargs):
        self.calls += 1
        if self.calls == 1:
            return SimpleNamespace(
                output=[
                    SimpleNamespace(
                        type="function_call",
                        name="search_knowledge",
                        arguments=json.dumps({"query": "q"}),
                        call_id="call-1",
                    )
                ],
                output_text="",
                model="test",
            )
        return SimpleNamespace(output=[], output_text="I couldn't find enough company evidence to answer that reliably.", model="test")


@pytest.mark.asyncio
async def test_tracing_client_preserves_contract_without_content_logging() -> None:
    client = TracingKnowledgeClient(FakeKnowledge(), "q")
    await client.search_knowledge(type("Request", (), {"query": "q", "mode": "hybrid", "sources": None, "source_types": None})())
    assert client.trace.calls[0].name == "search_knowledge"
    assert not hasattr(client.trace.calls[0], "content")


@pytest.mark.asyncio
async def test_evaluation_runner_captures_trace_and_insufficient_result() -> None:
    from flux_agent.config import Settings

    case = EvalCase(id="empty", question="q", category="insufficient_evidence", expect_insufficient_evidence=True)
    runner = EvaluationRunner(Settings(_env_file=None), FakeKnowledge(), FakeLLM)
    records = await runner.run([case])
    assert len(records) == 1
    assert records[0].grounding.insufficient_evidence_correct is True
    assert records[0].trace.calls[0].result_count == 0


def test_summary_and_baseline_report_are_compact() -> None:
    case = EvalCase(id="one", question="q", category="exact_lookup")
    evaluated = make_record(case, result(), TraceData(question="q"), 100)
    summary = summarize([evaluated])
    report = format_report(summary)
    assert summary.total_cases == 1
    assert "Total cases: 1" in report
    assert "tool rounds:" in report


def test_jsonl_local_case_loading(tmp_path) -> None:
    path = tmp_path / "cases.jsonl"
    path.write_text('{"id":"one","question":"q","category":"exact_lookup"}\n')
    assert load_cases(path)[0].id == "one"


def test_local_eval_outputs_are_ignored() -> None:
    ignored = Path(".gitignore").read_text(encoding="utf-8")
    assert "evals/local_cases.json" in ignored
    assert "evals/results*.jsonl" in ignored
    assert "evals/*diagnostic*.jsonl" in ignored
