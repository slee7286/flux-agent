from datetime import datetime
from typing import Protocol

from flux_agent.models import (
    DocumentDetails,
    KnowledgeSourcesResponse,
    RetrievalUnitDetails,
    SearchRequest,
    SearchResponse,
)


class KnowledgeClient(Protocol):
    """Transport-neutral, read-only boundary to company knowledge."""

    async def search_knowledge(self, request: SearchRequest) -> SearchResponse: ...

    async def get_document(self, document_id: str) -> DocumentDetails: ...

    async def get_retrieval_unit(self, retrieval_unit_id: str) -> RetrievalUnitDetails: ...

    async def list_knowledge_sources(self) -> KnowledgeSourcesResponse: ...


def isoformat_or_none(value: datetime | None) -> str | None:
    return value.isoformat() if value else None
