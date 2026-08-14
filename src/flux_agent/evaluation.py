"""Small deterministic retrieval, grounding, citation, and efficiency evaluation helpers."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from datetime import datetime
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from typing import Any

from pydantic import BaseModel, Field

from flux_agent.agent import FluxAgent
from flux_agent.config import Settings
from flux_agent.knowledge.base import KnowledgeClient
from flux_agent.models import (
    AgentResult,
    DocumentDetails,
    EvidenceRecord,
    KnowledgeSourcesResponse,
    RetrievalUnitDetails,
    SearchEvidence,
    SearchRequest,
    SearchResponse,
)


class EvalCase(BaseModel):
    id: str
    question: str
    category: str
    expected_sources: list[str] = Field(default_factory=list)
    expected_source_types: list[str] = Field(default_factory=list)
    expected_evidence_terms: list[str] = Field(default_factory=list)
    forbidden_claims: list[str] = Field(default_factory=list)
    expect_insufficient_evidence: bool = False
    expect_conflict: bool = False
    require_recency_qualification: bool = False
    notes: str | None = None


class ToolCallTrace(BaseModel):
    name: str
    query: str | None = None
    mode: str | None = None
    sources: list[str] = Field(default_factory=list)
    source_types: list[str] = Field(default_factory=list)
    document_id: str | None = None
    retrieval_unit_id: str | None = None
    result_count: int | None = None
    returned_document_ids: list[str] = Field(default_factory=list)
    returned_retrieval_unit_ids: list[str] = Field(default_factory=list)
    latency_ms: int = 0


class TraceData(BaseModel):
    question: str
    calls: list[ToolCallTrace] = Field(default_factory=list)
    fallback_used: bool = False
    llm_calls: int = 0
    llm_latency_ms: int = 0

    @property
    def queries(self) -> list[str]:
        return [call.query for call in self.calls if call.query]

    @property
    def search_calls(self) -> int:
        return sum(call.name == "search_knowledge" for call in self.calls)

    @property
    def document_fetches(self) -> int:
        return sum(call.name == "get_document" for call in self.calls)

    @property
    def retrieval_unit_fetches(self) -> int:
        return sum(call.name == "get_retrieval_unit" for call in self.calls)


class TracingKnowledgeClient:
    """Metadata-only wrapper used by evaluations; it does not alter retrieval."""

    def __init__(self, client: KnowledgeClient, question: str) -> None:
        self.client = client
        self.trace = TraceData(question=question)

    async def search_knowledge(self, request: SearchRequest) -> SearchResponse:
        started = perf_counter()
        result = await self.client.search_knowledge(request)
        previous_empty = any(
            call.name == "search_knowledge" and call.result_count == 0 for call in self.trace.calls
        )
        if previous_empty and request.query.casefold() == self.trace.question.casefold():
            self.trace.fallback_used = True
        self.trace.calls.append(
            ToolCallTrace(
                name="search_knowledge",
                query=request.query,
                mode=request.mode,
                sources=request.sources or [],
                source_types=request.source_types or [],
                result_count=len(result.results),
                returned_document_ids=[item.knowledge_document_id for item in result.results],
                returned_retrieval_unit_ids=[item.retrieval_unit_id for item in result.results],
                latency_ms=int((perf_counter() - started) * 1000),
            )
        )
        return result

    async def get_document(self, document_id: str) -> DocumentDetails:
        started = perf_counter()
        result = await self.client.get_document(document_id)
        self.trace.calls.append(
            ToolCallTrace(
                name="get_document",
                document_id=document_id,
                latency_ms=int((perf_counter() - started) * 1000),
            )
        )
        return result

    async def get_retrieval_unit(self, retrieval_unit_id: str) -> RetrievalUnitDetails:
        started = perf_counter()
        result = await self.client.get_retrieval_unit(retrieval_unit_id)
        self.trace.calls.append(
            ToolCallTrace(
                name="get_retrieval_unit",
                retrieval_unit_id=retrieval_unit_id,
                latency_ms=int((perf_counter() - started) * 1000),
            )
        )
        return result

    async def list_knowledge_sources(self) -> KnowledgeSourcesResponse:
        started = perf_counter()
        result = await self.client.list_knowledge_sources()
        self.trace.calls.append(
            ToolCallTrace(
                name="list_knowledge_sources",
                latency_ms=int((perf_counter() - started) * 1000),
            )
        )
        return result


class TracingLLM:
    """Metadata-only model wrapper used by evaluations."""

    def __init__(self, client: Any, trace: TraceData) -> None:
        self.client = client
        self.trace = trace

    async def create(self, **kwargs: Any) -> Any:
        started = perf_counter()
        try:
            return await self.client.create(**kwargs)
        finally:
            self.trace.llm_calls += 1
            self.trace.llm_latency_ms += int((perf_counter() - started) * 1000)


class RetrievalMetrics(BaseModel):
    expected_sources_found: list[str] = Field(default_factory=list)
    expected_sources_missing: list[str] = Field(default_factory=list)
    expected_source_types_found: list[str] = Field(default_factory=list)
    expected_source_types_missing: list[str] = Field(default_factory=list)
    expected_terms_found: list[str] = Field(default_factory=list)
    expected_terms_missing: list[str] = Field(default_factory=list)
    hit_at_k: dict[str, bool] = Field(default_factory=dict)
    passed: bool | None = None


class CitationMetrics(BaseModel):
    citation_validity_rate: float = 1.0
    cited_evidence_exists: bool = True
    cited_urls_match_evidence: bool = True
    uncited_sources_entries: int = 0
    duplicate_citations: int = 0
    unknown_citation_ids: list[int] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)


class GroundingMetrics(BaseModel):
    grounded: bool = False
    insufficient_evidence_correct: bool | None = None
    forbidden_claims_found: list[str] = Field(default_factory=list)
    conflict_surfaced: bool | None = None
    recency_qualified: bool | None = None
    issues: list[str] = Field(default_factory=list)


class EfficiencyMetrics(BaseModel):
    tool_rounds: int = 0
    search_calls: int = 0
    full_document_fetches: int = 0
    retrieval_unit_fetches: int = 0
    unnecessary_document_fetches: int = 0
    repeated_search_queries: int = 0
    evidence_count: int = 0
    evidence_chars: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    latency_ms: int = 0
    llm_calls: int = 0
    llm_latency_ms: int = 0
    mcp_latency_ms: int = 0
    search_latency_ms: int = 0
    document_fetch_latency_ms: int = 0
    retrieval_unit_latency_ms: int = 0
    fallback_used: bool = False
    exhausted_tool_rounds: bool = False


class EvidenceMetadata(BaseModel):
    citation_id: int
    source: str
    source_type: str
    title: str | None = None
    source_url: str | None = None
    knowledge_document_id: str | None = None
    retrieval_unit_id: str | None = None
    created_at: datetime | None = None
    content_chars: int = 0


class EvalRecord(BaseModel):
    case: EvalCase
    answer: str = ""
    evidence: list[EvidenceMetadata] = Field(default_factory=list)
    citations: list[int] = Field(default_factory=list)
    trace: TraceData
    retrieval: RetrievalMetrics = Field(default_factory=RetrievalMetrics)
    citation: CitationMetrics = Field(default_factory=CitationMetrics)
    grounding: GroundingMetrics = Field(default_factory=GroundingMetrics)
    efficiency: EfficiencyMetrics = Field(default_factory=EfficiencyMetrics)
    model: str | None = None
    error: str | None = None
    failure_reasons: list[str] = Field(default_factory=list)
    useful: bool | None = None
    grounded_review: bool | None = None
    retrieval_quality: int | None = Field(default=None, ge=1, le=5)
    review_notes: str | None = None


class NumericSummary(BaseModel):
    mean: float = 0.0
    median: float = 0.0
    maximum: float = 0.0


class EvalSummary(BaseModel):
    total_cases: int
    categories: dict[str, int] = Field(default_factory=dict)
    retrieval_eligible: int = 0
    retrieval_passed: int = 0
    citation_validity_rate: float = 1.0
    insufficient_evidence_total: int = 0
    insufficient_evidence_passed: int = 0
    conflict_total: int = 0
    conflict_passed: int = 0
    source_distribution: dict[str, int] = Field(default_factory=dict)
    tool_rounds: NumericSummary = Field(default_factory=NumericSummary)
    search_calls: NumericSummary = Field(default_factory=NumericSummary)
    document_fetches: NumericSummary = Field(default_factory=NumericSummary)
    retrieval_unit_fetches: NumericSummary = Field(default_factory=NumericSummary)
    latency_ms: NumericSummary = Field(default_factory=NumericSummary)
    llm_latency_ms: NumericSummary = Field(default_factory=NumericSummary)
    mcp_latency_ms: NumericSummary = Field(default_factory=NumericSummary)
    token_usage_available: int = 0
    failures: list[dict[str, Any]] = Field(default_factory=list)


class ModeDiagnostic(BaseModel):
    mode: str
    candidate_count: int = 0
    expected_sources_found: list[str] = Field(default_factory=list)
    expected_sources_missing: list[str] = Field(default_factory=list)
    expected_source_types_found: list[str] = Field(default_factory=list)
    expected_source_types_missing: list[str] = Field(default_factory=list)
    expected_terms_found: list[str] = Field(default_factory=list)
    expected_terms_missing: list[str] = Field(default_factory=list)
    first_expected_source_rank: dict[str, int | None] = Field(default_factory=dict)
    first_expected_source_type_rank: dict[str, int | None] = Field(default_factory=dict)
    recall_at_k: dict[str, bool | None] = Field(default_factory=dict)
    source_distribution: dict[str, int] = Field(default_factory=dict)
    latency_ms: int = 0


class CandidateDiagnostic(BaseModel):
    case_id: str
    category: str
    modes: list[ModeDiagnostic] = Field(default_factory=list)
    failure_class: str | None = None
    relevant_candidate_present: bool | None = None
    relevant_candidate_rank: int | None = None
    agent_used_expected_source: bool | None = None


def _candidate_mode_metrics(
    case: EvalCase,
    mode: str,
    candidates: Sequence[SearchEvidence],
    latency_ms: int,
) -> ModeDiagnostic:
    sources = {item.source for item in candidates}
    source_types = {item.source_type for item in candidates}
    text = " ".join((item.title or "") + " " + item.snippet for item in candidates).casefold()
    found_sources = [item for item in case.expected_sources if item in sources]
    found_types = [item for item in case.expected_source_types if item in source_types]
    found_terms = [item for item in case.expected_evidence_terms if item.casefold() in text]
    first_source_rank = {
        expected: next(
            (rank for rank, item in enumerate(candidates, 1) if item.source == expected), None
        )
        for expected in case.expected_sources
    }
    first_type_rank = {
        expected: next(
            (rank for rank, item in enumerate(candidates, 1) if item.source_type == expected), None
        )
        for expected in case.expected_source_types
    }

    def match_at(k: int) -> bool | None:
        if not (case.expected_sources or case.expected_source_types or case.expected_evidence_terms):
            return None
        top = candidates[:k]
        top_sources = {item.source for item in top}
        top_types = {item.source_type for item in top}
        top_text = " ".join((item.title or "") + " " + item.snippet for item in top).casefold()
        return (
            set(case.expected_sources).issubset(top_sources)
            and set(case.expected_source_types).issubset(top_types)
            and all(term.casefold() in top_text for term in case.expected_evidence_terms)
        )

    return ModeDiagnostic(
        mode=mode,
        candidate_count=len(candidates),
        expected_sources_found=found_sources,
        expected_sources_missing=[item for item in case.expected_sources if item not in sources],
        expected_source_types_found=found_types,
        expected_source_types_missing=[item for item in case.expected_source_types if item not in source_types],
        expected_terms_found=found_terms,
        expected_terms_missing=[item for item in case.expected_evidence_terms if item.casefold() not in text],
        first_expected_source_rank=first_source_rank,
        first_expected_source_type_rank=first_type_rank,
        recall_at_k={str(k): match_at(k) for k in (5, 10, 20)},
        source_distribution=dict(Counter(item.source for item in candidates)),
        latency_ms=latency_ms,
    )


async def inspect_candidate_modes(
    client: KnowledgeClient,
    cases: Sequence[EvalCase],
    *,
    limit: int = 20,
) -> list[CandidateDiagnostic]:
    diagnostics: list[CandidateDiagnostic] = []
    for case in cases:
        modes: list[ModeDiagnostic] = []
        for mode in ("fts", "semantic", "hybrid"):
            started = perf_counter()
            try:
                response = await client.search_knowledge(
                    SearchRequest(query=case.question, mode=mode, limit=limit)
                )
                mode_result = _candidate_mode_metrics(
                    case,
                    mode,
                    response.results,
                    int((perf_counter() - started) * 1000),
                )
            except (RuntimeError, TypeError, ValueError):
                mode_result = ModeDiagnostic(
                    mode=mode,
                    latency_ms=int((perf_counter() - started) * 1000),
                )
            modes.append(mode_result)
        diagnostics.append(CandidateDiagnostic(case_id=case.id, category=case.category, modes=modes))
    return diagnostics


_CITATION_RE = re.compile(r"\[(\d+)\]")
_URL_RE = re.compile(r"https?://[^\s)]+")
_REFUSAL_PHRASES = (
    "couldn't find enough company evidence",
    "could not find enough company evidence",
    "insufficient evidence",
    "not enough company evidence",
)
_CONFLICT_TERMS = ("conflict", "contradict", "older", "newer", "while", "however", "current")
_RECENCY_TERMS = ("current", "latest", "newer", "as of", "updated", "recent")


def load_cases(path: str | Path) -> list[EvalCase]:
    case_path = Path(path)
    if case_path.suffix.casefold() == ".jsonl":
        raw_cases = [json.loads(line) for line in case_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        payload = json.loads(case_path.read_text(encoding="utf-8"))
        raw_cases = payload.get("cases", []) if isinstance(payload, dict) else payload
    if not isinstance(raw_cases, list):
        raise TypeError("evaluation cases must be a JSON array or an object containing cases")
    return [EvalCase.model_validate(item) for item in raw_cases]


def _case_evidence_match(case: EvalCase, evidence: Sequence[EvidenceRecord]) -> bool:
    if not evidence:
        return False
    sources_ok = not case.expected_sources or set(case.expected_sources).issubset(
        {item.source for item in evidence}
    )
    types_ok = not case.expected_source_types or set(case.expected_source_types).issubset(
        {item.source_type for item in evidence}
    )
    corpus = " ".join((item.title or "") + " " + item.content for item in evidence).casefold()
    terms_ok = all(term.casefold() in corpus for term in case.expected_evidence_terms)
    return sources_ok and types_ok and terms_ok


def evaluate_retrieval(case: EvalCase, evidence: Sequence[EvidenceRecord]) -> RetrievalMetrics:
    sources = {item.source for item in evidence}
    source_types = {item.source_type for item in evidence}
    corpus = " ".join((item.title or "") + " " + item.content for item in evidence).casefold()
    found_sources = [item for item in case.expected_sources if item in sources]
    found_types = [item for item in case.expected_source_types if item in source_types]
    found_terms = [item for item in case.expected_evidence_terms if item.casefold() in corpus]
    checks: list[bool] = []
    if case.expected_sources:
        checks.append(len(found_sources) == len(case.expected_sources))
    if case.expected_source_types:
        checks.append(len(found_types) == len(case.expected_source_types))
    if case.expected_evidence_terms:
        checks.append(len(found_terms) == len(case.expected_evidence_terms))
    hit_at_k: dict[str, bool] = {}
    if checks:
        for k in (1, 3, 5, 10):
            hit_at_k[str(k)] = _case_evidence_match(case, evidence[:k])
    return RetrievalMetrics(
        expected_sources_found=found_sources,
        expected_sources_missing=[item for item in case.expected_sources if item not in sources],
        expected_source_types_found=found_types,
        expected_source_types_missing=[item for item in case.expected_source_types if item not in source_types],
        expected_terms_found=found_terms,
        expected_terms_missing=[item for item in case.expected_evidence_terms if item.casefold() not in corpus],
        hit_at_k=hit_at_k,
        passed=all(checks) if checks else None,
    )


def evaluate_citations(result: AgentResult) -> CitationMetrics:
    evidence_ids = {item.citation_id for item in result.evidence}
    claim_text, _, sources_text = result.answer.partition("Sources:")
    claim_ids = [int(item) for item in _CITATION_RE.findall(claim_text)]
    source_ids = [int(item) for item in _CITATION_RE.findall(sources_text)]
    unknown = sorted({item for item in claim_ids + source_ids if item not in evidence_ids})
    allowed_urls = {item.source_url for item in result.evidence if item.source_url}
    answer_urls = set(_URL_RE.findall(result.answer))
    cited_exists = all(item.citation_id in evidence_ids for item in result.citations)
    source_entries_uncited = sum(item not in claim_ids for item in source_ids)
    duplicate_citations = len(source_ids) - len(set(source_ids))
    valid_count = sum(item in evidence_ids for item in claim_ids)
    validity = valid_count / len(claim_ids) if claim_ids else 1.0
    issues: list[str] = []
    if unknown:
        issues.append("unknown citation IDs")
    if not cited_exists:
        issues.append("cited evidence record missing")
    if not answer_urls.issubset(allowed_urls):
        issues.append("citation URL not present in retrieved evidence")
    if source_entries_uncited:
        issues.append("Sources entry is not cited in the answer")
    if duplicate_citations:
        issues.append("duplicate Sources entries")
    return CitationMetrics(
        citation_validity_rate=validity,
        cited_evidence_exists=cited_exists,
        cited_urls_match_evidence=answer_urls.issubset(allowed_urls),
        uncited_sources_entries=source_entries_uncited,
        duplicate_citations=duplicate_citations,
        unknown_citation_ids=unknown,
        issues=issues,
    )


def evaluate_grounding(
    case: EvalCase, result: AgentResult, citations: CitationMetrics
) -> GroundingMetrics:
    answer = result.answer.casefold()
    refusal = any(phrase in answer for phrase in _REFUSAL_PHRASES)
    forbidden = [claim for claim in case.forbidden_claims if claim.casefold() in answer]
    insufficient: bool | None = None
    if case.expect_insufficient_evidence:
        insufficient = refusal and not result.citations
    conflict: bool | None = None
    if case.expect_conflict:
        conflict = any(term in answer for term in _CONFLICT_TERMS)
    recency: bool | None = None
    if case.require_recency_qualification:
        recency = any(term in answer for term in _RECENCY_TERMS)
    issues: list[str] = []
    if forbidden:
        issues.append("forbidden claim present")
    if case.expect_insufficient_evidence and not insufficient:
        issues.append("insufficient-evidence case did not refuse")
    if case.expect_conflict and not conflict:
        issues.append("material conflict was not surfaced")
    if case.require_recency_qualification and not recency:
        issues.append("current-state answer lacked recency qualification")
    if not case.expect_insufficient_evidence and not result.evidence:
        issues.append("no evidence for a non-insufficient case")
    if not case.expect_insufficient_evidence and result.evidence and not result.citations and not refusal:
        issues.append("evidence-backed answer had no citations")
    grounded = not issues and citations.citation_validity_rate == 1.0
    return GroundingMetrics(
        grounded=grounded,
        insufficient_evidence_correct=insufficient,
        forbidden_claims_found=forbidden,
        conflict_surfaced=conflict,
        recency_qualified=recency,
        issues=issues,
    )


def build_efficiency(result: AgentResult, trace: TraceData, latency_ms: int) -> EfficiencyMetrics:
    normalized_queries = [" ".join(query.casefold().split()) for query in trace.queries]
    repeated = len(normalized_queries) - len(set(normalized_queries))
    searched_documents = {
        document_id
        for call in trace.calls
        for document_id in call.returned_document_ids
    }
    fetched_documents = {call.document_id for call in trace.calls if call.document_id}
    unnecessary_documents = len(fetched_documents - searched_documents)
    mcp_latency = sum(call.latency_ms for call in trace.calls)
    search_latency = sum(call.latency_ms for call in trace.calls if call.name == "search_knowledge")
    document_latency = sum(call.latency_ms for call in trace.calls if call.name == "get_document")
    unit_latency = sum(call.latency_ms for call in trace.calls if call.name == "get_retrieval_unit")
    return EfficiencyMetrics(
        tool_rounds=result.tool_rounds,
        search_calls=trace.search_calls,
        full_document_fetches=trace.document_fetches,
        retrieval_unit_fetches=trace.retrieval_unit_fetches,
        unnecessary_document_fetches=unnecessary_documents,
        repeated_search_queries=max(0, repeated),
        evidence_count=len(result.evidence),
        evidence_chars=sum(len(item.content) for item in result.evidence),
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        latency_ms=latency_ms,
        llm_calls=trace.llm_calls,
        llm_latency_ms=trace.llm_latency_ms,
        mcp_latency_ms=mcp_latency,
        search_latency_ms=search_latency,
        document_fetch_latency_ms=document_latency,
        retrieval_unit_latency_ms=unit_latency,
        fallback_used=trace.fallback_used,
        exhausted_tool_rounds=result.tool_rounds >= 1 and result.answer.startswith("The retrieval loop reached"),
    )


def _evidence_metadata(evidence: Iterable[EvidenceRecord]) -> list[EvidenceMetadata]:
    return [
        EvidenceMetadata(
            citation_id=item.citation_id,
            source=item.source,
            source_type=item.source_type,
            title=item.title,
            source_url=item.source_url,
            knowledge_document_id=item.knowledge_document_id,
            retrieval_unit_id=item.retrieval_unit_id,
            created_at=item.created_at,
            content_chars=len(item.content),
        )
        for item in evidence
    ]


def make_record(
    case: EvalCase,
    result: AgentResult,
    trace: TraceData,
    latency_ms: int,
) -> EvalRecord:
    retrieval = evaluate_retrieval(case, result.evidence)
    citation = evaluate_citations(result)
    grounding = evaluate_grounding(case, result, citation)
    efficiency = build_efficiency(result, trace, latency_ms)
    failures = [f"retrieval: {item}" for item in retrieval.expected_sources_missing]
    failures.extend(f"retrieval type: {item}" for item in retrieval.expected_source_types_missing)
    failures.extend(f"retrieval term: {item}" for item in retrieval.expected_terms_missing)
    failures.extend(f"citation: {item}" for item in citation.issues)
    failures.extend(f"grounding: {item}" for item in grounding.issues)
    if efficiency.repeated_search_queries:
        failures.append("efficiency: repeated search query")
    if efficiency.unnecessary_document_fetches:
        failures.append("efficiency: document fetched without a searched parent")
    return EvalRecord(
        case=case,
        answer=result.answer,
        evidence=_evidence_metadata(result.evidence),
        citations=[item.citation_id for item in result.citations],
        trace=trace,
        retrieval=retrieval,
        citation=citation,
        grounding=grounding,
        efficiency=efficiency,
        model=result.model,
        failure_reasons=failures,
    )


def _stats(values: Sequence[float | int]) -> NumericSummary:
    if not values:
        return NumericSummary()
    return NumericSummary(mean=round(mean(values), 2), median=round(median(values), 2), maximum=max(values))


def summarize(records: Sequence[EvalRecord]) -> EvalSummary:
    categories = Counter(record.case.category for record in records)
    retrieval_records = [record for record in records if record.retrieval.passed is not None]
    insufficient_records = [record for record in records if record.grounding.insufficient_evidence_correct is not None]
    conflict_records = [record for record in records if record.grounding.conflict_surfaced is not None]
    citation_validity = (
        mean(record.citation.citation_validity_rate for record in records) if records else 1.0
    )
    sources = Counter(
        item.source
        for record in records
        for item in record.evidence
    )
    failures = [
        {"id": record.case.id, "reasons": record.failure_reasons}
        for record in records
        if record.failure_reasons
    ]
    return EvalSummary(
        total_cases=len(records),
        categories=dict(sorted(categories.items())),
        retrieval_eligible=len(retrieval_records),
        retrieval_passed=sum(record.retrieval.passed is True for record in retrieval_records),
        citation_validity_rate=round(citation_validity, 4),
        insufficient_evidence_total=len(insufficient_records),
        insufficient_evidence_passed=sum(
            record.grounding.insufficient_evidence_correct is True for record in insufficient_records
        ),
        conflict_total=len(conflict_records),
        conflict_passed=sum(record.grounding.conflict_surfaced is True for record in conflict_records),
        source_distribution=dict(sorted(sources.items())),
        tool_rounds=_stats([record.efficiency.tool_rounds for record in records]),
        search_calls=_stats([record.efficiency.search_calls for record in records]),
        document_fetches=_stats([record.efficiency.full_document_fetches for record in records]),
        retrieval_unit_fetches=_stats([record.efficiency.retrieval_unit_fetches for record in records]),
        latency_ms=_stats([record.efficiency.latency_ms for record in records]),
        llm_latency_ms=_stats([record.efficiency.llm_latency_ms for record in records]),
        mcp_latency_ms=_stats([record.efficiency.mcp_latency_ms for record in records]),
        token_usage_available=sum(
            record.efficiency.input_tokens is not None or record.efficiency.output_tokens is not None
            for record in records
        ),
        failures=failures,
    )


def format_report(summary: EvalSummary) -> str:
    lines = [
        f"Total cases: {summary.total_cases}",
        f"Categories: {', '.join(f'{key}={value}' for key, value in summary.categories.items())}",
        f"Evidence/source hit: {summary.retrieval_passed}/{summary.retrieval_eligible}",
        f"Citation validity: {summary.citation_validity_rate:.0%}",
        f"Insufficient-evidence correctness: {summary.insufficient_evidence_passed}/{summary.insufficient_evidence_total}",
        f"Conflict surfaced: {summary.conflict_passed}/{summary.conflict_total}",
        "",
        "Average (mean / median / max):",
        f"tool rounds: {summary.tool_rounds.mean} / {summary.tool_rounds.median} / {summary.tool_rounds.maximum}",
        f"search calls: {summary.search_calls.mean} / {summary.search_calls.median} / {summary.search_calls.maximum}",
        f"full docs: {summary.document_fetches.mean} / {summary.document_fetches.median} / {summary.document_fetches.maximum}",
        f"retrieval units: {summary.retrieval_unit_fetches.mean} / {summary.retrieval_unit_fetches.median} / {summary.retrieval_unit_fetches.maximum}",
        f"latency ms: {summary.latency_ms.mean} / {summary.latency_ms.median} / {summary.latency_ms.maximum}",
        f"LLM latency ms: {summary.llm_latency_ms.mean} / {summary.llm_latency_ms.median} / {summary.llm_latency_ms.maximum}",
        f"MCP latency ms: {summary.mcp_latency_ms.mean} / {summary.mcp_latency_ms.median} / {summary.mcp_latency_ms.maximum}",
        f"token usage available: {summary.token_usage_available}/{summary.total_cases}",
        f"source distribution: {summary.source_distribution or 'none'}",
    ]
    if summary.failures:
        lines.extend(["", "Failures:"])
        lines.extend(f"- {item['id']}: {', '.join(item['reasons'])}" for item in summary.failures)
    return "\n".join(lines)


class EvaluationRunner:
    def __init__(
        self,
        settings: Settings,
        knowledge: KnowledgeClient,
        llm_factory: Callable[[], Any],
    ) -> None:
        self.settings = settings
        self.knowledge = knowledge
        self.llm_factory = llm_factory

    async def run(self, cases: Sequence[EvalCase]) -> list[EvalRecord]:
        records: list[EvalRecord] = []
        for case in cases:
            trace_client = TracingKnowledgeClient(self.knowledge, case.question)
            started = perf_counter()
            try:
                result = await FluxAgent(
                    self.settings,
                    trace_client,
                    TracingLLM(self.llm_factory(), trace_client.trace),
                ).answer(case.question)
                record = make_record(case, result, trace_client.trace, int((perf_counter() - started) * 1000))
            except (RuntimeError, TypeError, ValueError) as exc:
                record = EvalRecord(
                    case=case,
                    trace=trace_client.trace,
                    error=f"evaluation failed safely: {type(exc).__name__}",
                    failure_reasons=["runtime failure"],
                    efficiency=EfficiencyMetrics(latency_ms=int((perf_counter() - started) * 1000)),
                )
            records.append(record)
        return records


def write_jsonl(path: str | Path, records: Sequence[EvalRecord]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(record.model_dump_json() for record in records) + "\n",
        encoding="utf-8",
    )
