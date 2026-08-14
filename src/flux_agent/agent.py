import json
import logging
import re
from collections.abc import AsyncIterator
from time import perf_counter
from typing import Any
from uuid import uuid4

from flux_agent.citations import render_sources, validate_citations
from flux_agent.config import Settings
from flux_agent.knowledge.base import KnowledgeClient
from flux_agent.models import (
    AgentResult,
    DocumentDetails,
    EvidenceRecord,
    RetrievalUnitDetails,
    SearchRequest,
    SearchResponse,
    StreamEvent,
)
from flux_agent.prompts import system_prompt

logger = logging.getLogger(__name__)

TOOL_NAMES = ("search_knowledge", "get_document", "get_retrieval_unit", "list_knowledge_sources")
AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "name": "search_knowledge",
        "description": "Search company knowledge across indexed sources. Use hybrid for conceptual questions and fts for exact identifiers. Results contain snippets, provenance, and IDs for selective follow-up retrieval.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "mode": {"type": "string", "enum": ["hybrid", "semantic", "fts"]},
                "sources": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
                "source_types": {"anyOf": [{"type": "array", "items": {"type": "string"}}, {"type": "null"}]},
                "created_after": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "created_before": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 10},
            },
            "required": [
                "query",
                "mode",
                "sources",
                "source_types",
                "created_after",
                "created_before",
                "limit",
            ],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_document",
        "description": "Retrieve a fuller canonical company document after search identifies a useful document. Use selectively for context.",
        "parameters": {
            "type": "object",
            "properties": {"knowledge_document_id": {"type": "string"}},
            "required": ["knowledge_document_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "get_retrieval_unit",
        "description": "Retrieve a complete bounded retrieval unit after search when a snippet is insufficient.",
        "parameters": {
            "type": "object",
            "properties": {"retrieval_unit_id": {"type": "string"}},
            "required": ["retrieval_unit_id"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "list_knowledge_sources",
        "description": "List available company source and source-type coverage without returning source content.",
        "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        "strict": True,
    },
]

_CALL_RE = re.compile(r"^function_call$")


def _get(value: object, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _usage_value(usage: object | None, name: str) -> int | None:
    value = _get(usage, name)
    return int(value) if isinstance(value, (int, float)) else None


class FluxAgent:
    def __init__(self, settings: Settings, knowledge: KnowledgeClient, llm: Any) -> None:
        self.settings = settings
        self.knowledge = knowledge
        self.llm = llm
        self._history: list[dict[str, str]] = []

    def reset_conversation(self) -> None:
        self._history.clear()

    async def answer(self, question: str) -> AgentResult:
        question = question.strip()
        if not question:
            raise ValueError("question must not be empty")
        request_id = uuid4().hex
        started = perf_counter()
        evidence: list[EvidenceRecord] = []
        tool_names: list[str] = []
        previous_response_id: str | None = None
        input_items: list[dict[str, Any]] = [*self._history, {"role": "user", "content": question}]
        rounds = 0
        last_response: object | None = None

        for rounds in range(1, self.settings.max_tool_rounds + 1):
            try:
                response = await self.llm.create(
                    input=input_items,
                    instructions=system_prompt(),
                    tools=AGENT_TOOLS,
                    previous_response_id=previous_response_id,
                )
            except (RuntimeError, TypeError, ValueError) as exc:
                logger.warning("agent LLM failure request_id=%s error=%s", request_id, type(exc).__name__)
                return self._safe_error_result(request_id, evidence, tool_names, rounds - 1)
            last_response = response
            calls = [item for item in (_get(response, "output", []) or []) if _CALL_RE.match(str(_get(item, "type", "")))]
            if not calls:
                answer = str(_get(response, "output_text", "") or "").strip()
                if not evidence:
                    answer = self._insufficient_answer()
                    cited: list[int] = []
                else:
                    answer, cited = validate_citations(answer, evidence)
                    sources = render_sources(evidence, cited)
                    if sources:
                        answer = f"{answer}\n\n{sources}"
                result = AgentResult(
                    answer=answer,
                    evidence=evidence,
                    citations=[record for record in evidence if record.citation_id in cited],
                    request_id=request_id,
                    tool_rounds=rounds - 1 if not calls else rounds,
                    tool_names=tool_names,
                    model=_get(last_response, "model"),
                    input_tokens=_usage_value(_get(last_response, "usage"), "input_tokens"),
                    output_tokens=_usage_value(_get(last_response, "usage"), "output_tokens"),
                )
                self._remember(question, result.answer)
                logger.info(
                    "agent complete request_id=%s model=%s rounds=%d tools=%s evidence=%d latency_ms=%d",
                    request_id,
                    result.model or "unknown",
                    result.tool_rounds,
                    tool_names,
                    len(evidence),
                    int((perf_counter() - started) * 1000),
                )
                return result

            previous_response_id = _get(response, "id")
            outputs: list[dict[str, str]] = []
            for call in calls:
                name = str(_get(call, "name", ""))
                tool_names.append(name)
                output = await self._execute_tool(name, _get(call, "arguments", "{}"), evidence)
                outputs.append(
                    {
                        "type": "function_call_output",
                        "call_id": str(_get(call, "call_id", "")),
                        "output": json.dumps(output, ensure_ascii=False, default=str),
                    }
                )
            input_items = outputs

        logger.warning("agent max tool rounds request_id=%s rounds=%d", request_id, rounds)
        answer = self._insufficient_answer("The retrieval loop reached its safety limit before a reliable answer was produced.")
        result = AgentResult(
            answer=answer,
            evidence=evidence,
            citations=[],
            request_id=request_id,
            tool_rounds=self.settings.max_tool_rounds,
            tool_names=tool_names,
            model=_get(last_response, "model"),
        )
        self._remember(question, result.answer)
        return result

    async def stream(self, question: str) -> AsyncIterator[StreamEvent]:
        result = await self.answer(question)
        yield StreamEvent(type="meta", request_id=result.request_id)
        for chunk in result.answer.splitlines(keepends=True):
            yield StreamEvent(type="token", request_id=result.request_id, text=chunk)
        yield StreamEvent(type="citations", request_id=result.request_id, citations=result.citations)
        yield StreamEvent(type="done", request_id=result.request_id, result=result)

    async def _execute_tool(
        self, name: str, raw_arguments: object, evidence: list[EvidenceRecord]
    ) -> dict[str, Any]:
        if name not in TOOL_NAMES:
            return {"error": "tool is not available"}
        try:
            arguments = json.loads(raw_arguments) if isinstance(raw_arguments, str) else raw_arguments
            if not isinstance(arguments, dict):
                raise TypeError("arguments must be an object")
            if name == "search_knowledge":
                request = SearchRequest.model_validate(
                    {"limit": self.settings.max_search_results, **arguments}
                )
                data = await self.knowledge.search_knowledge(request)
                self._add_search_evidence(data, evidence)
                payload = data.model_dump(mode="json")
                for result in payload.get("results", []):
                    match = next(
                        (
                            item
                            for item in evidence
                            if item.retrieval_unit_id == result.get("retrieval_unit_id")
                        ),
                        None,
                    )
                    if match:
                        result["citation_id"] = match.citation_id
                return self._bounded_tool_data(payload, evidence)
            if name == "get_document":
                document = await self.knowledge.get_document(str(arguments["knowledge_document_id"]))
                self._add_document_evidence(document, evidence)
                return self._bounded_tool_data(
                    {**document.model_dump(mode="json"), "citation_id": evidence[-1].citation_id},
                    evidence,
                )
            if name == "get_retrieval_unit":
                unit = await self.knowledge.get_retrieval_unit(str(arguments["retrieval_unit_id"]))
                self._add_unit_evidence(unit, evidence)
                return self._bounded_tool_data(
                    {**unit.model_dump(mode="json"), "citation_id": evidence[-1].citation_id},
                    evidence,
                )
            sources = await self.knowledge.list_knowledge_sources()
            return self._bounded_tool_data(sources, evidence)
        except (RuntimeError, TypeError, ValueError, KeyError) as exc:
            logger.warning("knowledge tool failure name=%s error=%s", name, type(exc).__name__)
            return {"error": f"knowledge retrieval failed for {name}"}

    def _bounded_tool_data(self, value: Any, evidence: list[EvidenceRecord]) -> dict[str, Any]:
        data = value.model_dump(mode="json") if hasattr(value, "model_dump") else value
        encoded = json.dumps(data, ensure_ascii=False, default=str)
        remaining = max(1_000, self.settings.max_evidence_chars - sum(len(item.content) for item in evidence))
        if len(encoded) <= remaining:
            return data
        return {"truncated": True, "content": encoded[:remaining]}

    def _add_search_evidence(self, response: SearchResponse, evidence: list[EvidenceRecord]) -> None:
        for item in response.results:
            self._add_record(
                evidence,
                source=item.source,
                source_type=item.source_type,
                title=item.title,
                content=item.snippet,
                source_url=item.source_url,
                author=item.author_name,
                created_at=item.created_at_source,
                knowledge_document_id=item.knowledge_document_id,
                retrieval_unit_id=item.retrieval_unit_id,
            )

    def _add_document_evidence(self, document: DocumentDetails, evidence: list[EvidenceRecord]) -> None:
        self._add_record(
            evidence,
            source=document.source,
            source_type=document.source_type,
            title=document.title,
            content=document.content,
            source_url=document.source_url,
            author=document.author_name,
            created_at=document.created_at_source,
            knowledge_document_id=document.id,
        )

    def _add_unit_evidence(self, unit: RetrievalUnitDetails, evidence: list[EvidenceRecord]) -> None:
        self._add_record(
            evidence,
            source=unit.source,
            source_type=unit.source_type,
            title=unit.title,
            content=unit.content,
            source_url=unit.source_url,
            author=unit.author_name,
            created_at=unit.created_at_source,
            knowledge_document_id=unit.knowledge_document_id,
            retrieval_unit_id=unit.id,
        )

    def _add_record(self, evidence: list[EvidenceRecord], **values: Any) -> None:
        content = str(values.get("content") or "").strip()
        if not content:
            return
        identity = (
            values.get("retrieval_unit_id") or values.get("knowledge_document_id"),
            content,
        )
        if any((item.retrieval_unit_id or item.knowledge_document_id, item.content) == identity for item in evidence):
            return
        if sum(len(item.content) for item in evidence) + len(content) > self.settings.max_evidence_chars:
            return
        evidence.append(
            EvidenceRecord(citation_id=len(evidence) + 1, **{**values, "content": content})
        )

    def _remember(self, question: str, answer: str) -> None:
        self._history.extend(
            [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]
        )
        self._history = self._history[-(self.settings.max_history_turns * 2) :]

    @staticmethod
    def _insufficient_answer(reason: str | None = None) -> str:
        return reason or "I couldn't find enough company evidence to answer that reliably."

    @staticmethod
    def _safe_error_result(
        request_id: str,
        evidence: list[EvidenceRecord],
        tool_names: list[str],
        rounds: int,
    ) -> AgentResult:
        return AgentResult(
            answer="I couldn't complete that knowledge request safely. Please try again.",
            evidence=evidence,
            citations=[],
            request_id=request_id,
            tool_rounds=rounds,
            tool_names=tool_names,
        )
