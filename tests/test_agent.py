import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest

from flux_agent.agent import FluxAgent
from flux_agent.config import Settings
from flux_agent.models import (
    DocumentDetails,
    EvidenceRecord,
    KnowledgeSourcesResponse,
    RetrievalUnitDetails,
    SearchEvidence,
    SearchResponse,
)


def call(name: str, arguments: dict, call_id: str = "call-1"):
    return SimpleNamespace(type="function_call", name=name, arguments=json.dumps(arguments), call_id=call_id)


def response(*, output=None, text="", response_id="resp-1"):
    return SimpleNamespace(id=response_id, output=output or [], output_text=text, model="test-model", usage=None)


class FakeKnowledge:
    def __init__(self, results: list[SearchEvidence] | None = None):
        self.results = results or []
        self.calls: list[tuple[str, object]] = []

    async def search_knowledge(self, request):
        self.calls.append(("search_knowledge", request))
        return SearchResponse(results=self.results)

    async def get_document(self, document_id):
        self.calls.append(("get_document", document_id))
        return DocumentDetails(id=document_id, source="linear", source_type="linear_issue", content="Full task context")

    async def get_retrieval_unit(self, retrieval_unit_id):
        self.calls.append(("get_retrieval_unit", retrieval_unit_id))
        return RetrievalUnitDetails(
            id=retrieval_unit_id,
            knowledge_document_id="doc-1",
            source="slack",
            source_type="slack_message",
            content="Complete discussion",
        )

    async def list_knowledge_sources(self):
        self.calls.append(("list_knowledge_sources", None))
        return KnowledgeSourcesResponse(sources=[])


class FallbackKnowledge(FakeKnowledge):
    async def search_knowledge(self, request):
        self.calls.append(("search_knowledge", request))
        return SearchResponse(results=[] if request.query == "over-specific query" else [result_evidence()])


def settings(**kwargs):
    return Settings(_env_file=None, **kwargs)


def result_evidence() -> SearchEvidence:
    return SearchEvidence(
        retrieval_unit_id="unit-1",
        knowledge_document_id="doc-1",
        source="linear",
        source_type="linear_issue",
        title="Provenance API",
        snippet="The API status is blocked on schema review.",
        source_url="https://linear.example/PRO-1",
        created_at_source=datetime(2026, 8, 1, tzinfo=UTC),
    )


class SearchThenAnswer:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return response(output=[call("search_knowledge", {"query": "provenance API", "mode": "hybrid"})])
        return response(text="The API is blocked on schema review. [1]")


@pytest.mark.asyncio
async def test_agent_searches_then_returns_grounded_citation() -> None:
    knowledge = FakeKnowledge([result_evidence()])
    llm = SearchThenAnswer()
    result = await FluxAgent(settings(), knowledge, llm).answer("What is the API status?")
    assert len(knowledge.calls) == 1
    assert result.citations[0].citation_id == 1
    assert "[1]" in result.answer
    assert "https://linear.example/PRO-1" in result.answer
    assert llm.calls[0]["tools"]


class IterativeLLM:
    def __init__(self):
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if len(self.calls) == 1:
            return response(output=[call("search_knowledge", {"query": "crawler"})])
        if len(self.calls) == 2:
            return response(output=[call("get_retrieval_unit", {"retrieval_unit_id": "unit-1"})])
        return response(text="The complete discussion identifies a blocker. [1]")


@pytest.mark.asyncio
async def test_agent_supports_iterative_retrieval() -> None:
    result = await FluxAgent(settings(), FakeKnowledge([result_evidence()]), IterativeLLM()).answer("What is blocked?")
    assert result.tool_names == ["search_knowledge", "get_retrieval_unit"]
    assert result.tool_rounds == 2


@pytest.mark.asyncio
async def test_empty_narrow_search_retries_original_question() -> None:
    class OneSearch:
        async def create(self, **kwargs):
            if len(kwargs["input"]) == 1:
                return response(output=[call("search_knowledge", {"query": "over-specific query"})])
            return response(text="The evidence supports the API status. [1]")

    knowledge = FallbackKnowledge()
    result = await FluxAgent(settings(), knowledge, OneSearch()).answer("provenance API status")
    assert len(result.evidence) == 1
    assert [request.query for name, request in knowledge.calls if name == "search_knowledge"] == [
        "over-specific query",
        "provenance API status",
    ]


@pytest.mark.asyncio
async def test_original_question_fallback_is_attempted_once() -> None:
    class RepeatingSearch:
        def __init__(self):
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            if self.calls <= 3:
                return response(output=[call("search_knowledge", {"query": "over-specific query"})])
            return response(text="I couldn't find enough company evidence to answer that reliably.")

    knowledge = FallbackKnowledge()
    await FluxAgent(settings(max_tool_rounds=3), knowledge, RepeatingSearch()).answer("original question")
    assert [request.query for name, request in knowledge.calls if name == "search_knowledge"] == [
        "over-specific query",
        "original question",
    ]


@pytest.mark.asyncio
async def test_max_tool_rounds_are_enforced() -> None:
    class Endless:
        async def create(self, **kwargs):
            return response(output=[call("search_knowledge", {"query": "loop"})])

    result = await FluxAgent(settings(max_tool_rounds=2), FakeKnowledge([result_evidence()]), Endless()).answer("loop")
    assert result.tool_rounds == 2
    assert "safety limit" in result.answer


@pytest.mark.asyncio
async def test_empty_retrieval_never_returns_model_factual_answer() -> None:
    class EmptyLLM:
        def __init__(self):
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return response(output=[call("search_knowledge", {"query": "fictional project"})])
            return response(text="The company decided to launch it. [1]")

    result = await FluxAgent(settings(), FakeKnowledge(), EmptyLLM()).answer("What happened to the fictional project?")
    assert result.answer == "I couldn't find enough company evidence to answer that reliably."
    assert result.citations == []


@pytest.mark.asyncio
async def test_irrelevant_retrieval_is_treated_as_insufficient_evidence() -> None:
    class IrrelevantLLM:
        async def create(self, **kwargs):
            if len(kwargs["input"]) == 1:
                return response(output=[call("search_knowledge", {"query": "Aurora moonbase"})])
            return response(text="The company launched Aurora moonbase. [1]")

    result = await FluxAgent(settings(), FakeKnowledge([result_evidence()]), IrrelevantLLM()).answer(
        "What happened to the Aurora moonbase?"
    )
    assert result.answer == "I couldn't find enough company evidence to answer that reliably."
    assert result.citations == []


def test_meaningful_evidence_requires_two_non_identifier_terms_for_broad_questions() -> None:
    evidence = [
        EvidenceRecord(
            citation_id=1,
            source="linear",
            source_type="linear_issue",
            title="Unrelated project",
            content="A discussion mentions an unknown status.",
        )
    ]
    assert not FluxAgent._has_meaningful_evidence("What happened to the fictional moonbase?", evidence)


def test_meaningful_evidence_accepts_a_single_exact_identifier() -> None:
    evidence = [
        EvidenceRecord(
            citation_id=1,
            source="linear",
            source_type="linear_issue",
            title="COR-4",
            content="The issue is active.",
        )
    ]
    assert FluxAgent._has_meaningful_evidence("What is the status of COR-4?", evidence)


@pytest.mark.asyncio
async def test_followup_has_bounded_process_local_history() -> None:
    llm = SearchThenAnswer()
    agent = FluxAgent(settings(max_history_turns=1), FakeKnowledge([result_evidence()]), llm)
    await agent.answer("What is the API status?")
    llm.calls.clear()
    await agent.answer("Which issue supports that?")
    assert any(item.get("role") == "assistant" for item in llm.calls[0]["input"])
    assert len(agent._history) == 2


@pytest.mark.asyncio
async def test_openai_or_loop_failure_is_safe() -> None:
    class Broken:
        async def create(self, **kwargs):
            raise RuntimeError("secret provider detail")

    result = await FluxAgent(settings(), FakeKnowledge(), Broken()).answer("question")
    assert "secret provider detail" not in result.answer
    assert "safely" in result.answer


@pytest.mark.asyncio
async def test_missing_citations_trigger_bounded_grounded_synthesis() -> None:
    class UngroundedThenGrounded:
        def __init__(self):
            self.calls = 0

        async def create(self, **kwargs):
            self.calls += 1
            if self.calls == 1:
                return response(output=[call("search_knowledge", {"query": "provenance API"})])
            if self.calls == 2:
                return response(text="The API is blocked.")
            return response(text="The API status is blocked. [1]")

    llm = UngroundedThenGrounded()
    result = await FluxAgent(settings(), FakeKnowledge([result_evidence()]), llm).answer("What is the API status?")
    assert result.citations
    assert llm.calls == 3
