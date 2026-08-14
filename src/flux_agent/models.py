from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    mode: Literal["hybrid", "semantic", "fts"] = "hybrid"
    sources: list[str] | None = None
    source_types: list[str] | None = None
    created_after: datetime | None = None
    created_before: datetime | None = None
    limit: int = Field(default=10, ge=1, le=50)


class SearchEvidence(BaseModel):
    model_config = ConfigDict(extra="ignore")

    retrieval_unit_id: str
    knowledge_document_id: str
    source: str
    source_type: str
    title: str | None = None
    snippet: str = ""
    score: float | None = None
    rrf_score: float | None = None
    source_url: str | None = None
    author_name: str | None = None
    author_external_id: str | None = None
    created_at_source: datetime | None = None
    updated_at_source: datetime | None = None
    unit_index: int | None = None
    unit_count: int | None = None


class SearchResponse(BaseModel):
    results: list[SearchEvidence] = Field(default_factory=list)


class DocumentDetails(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    source: str
    source_type: str
    external_id: str | None = None
    title: str | None = None
    content: str = ""
    content_truncated: bool = False
    source_url: str | None = None
    author_name: str | None = None
    author_external_id: str | None = None
    created_at_source: datetime | None = None
    updated_at_source: datetime | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    retrieval_unit_count: int | None = None


class RetrievalUnitDetails(BaseModel):
    model_config = ConfigDict(extra="ignore")

    id: str
    knowledge_document_id: str
    source: str
    source_type: str
    title: str | None = None
    content: str = ""
    unit_index: int | None = None
    unit_count: int | None = None
    source_url: str | None = None
    author_name: str | None = None
    author_external_id: str | None = None
    created_at_source: datetime | None = None


class KnowledgeSource(BaseModel):
    model_config = ConfigDict(extra="ignore")

    source: str
    source_type: str
    document_count: int | None = None
    count: int | None = None


class KnowledgeSourcesResponse(BaseModel):
    sources: list[KnowledgeSource] = Field(default_factory=list)


class EvidenceRecord(BaseModel):
    citation_id: int
    source: str
    source_type: str
    title: str | None = None
    content: str
    source_url: str | None = None
    author: str | None = None
    created_at: datetime | None = None
    knowledge_document_id: str | None = None
    retrieval_unit_id: str | None = None

    @property
    def marker(self) -> str:
        return f"[{self.citation_id}]"


class AgentResult(BaseModel):
    answer: str
    evidence: list[EvidenceRecord] = Field(default_factory=list)
    citations: list[EvidenceRecord] = Field(default_factory=list)
    request_id: str
    tool_rounds: int = 0
    tool_names: list[str] = Field(default_factory=list)
    model: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None


class StreamEvent(BaseModel):
    type: Literal["meta", "token", "citations", "done", "error"]
    request_id: str
    text: str | None = None
    citations: list[EvidenceRecord] | None = None
    result: AgentResult | None = None
