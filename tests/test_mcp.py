import json
from types import SimpleNamespace

import pytest

from flux_agent.config import Settings
from flux_agent.knowledge.mcp import MCPKnowledgeClient, MCPKnowledgeError
from flux_agent.models import SearchRequest


class FakeSession:
    def __init__(self, names: list[str]) -> None:
        self.names = names
        self.calls: list[tuple[str, dict]] = []

    async def list_tools(self):
        return SimpleNamespace(tools=[SimpleNamespace(name=name) for name in self.names])

    async def call_tool(self, name: str, arguments: dict):
        self.calls.append((name, arguments))
        payload = {"results": []} if name == "search_knowledge" else {"sources": []}
        return SimpleNamespace(content=[SimpleNamespace(text=json.dumps(payload))], isError=False)


REQUIRED = ["search_knowledge", "get_document", "get_retrieval_unit", "list_knowledge_sources"]


@pytest.mark.asyncio
async def test_required_mcp_tools_are_checked_and_search_is_mapped() -> None:
    session = FakeSession(REQUIRED)
    client = MCPKnowledgeClient(Settings(_env_file=None), session=session)
    await client.connect()
    result = await client.search_knowledge(SearchRequest(query="provenance"))
    assert result.results == []
    assert session.calls == [("search_knowledge", {"query": "provenance", "mode": "hybrid", "limit": 10})]


@pytest.mark.asyncio
async def test_missing_required_mcp_tool_fails_clearly() -> None:
    client = MCPKnowledgeClient(Settings(_env_file=None), session=FakeSession(REQUIRED[:-1]))
    with pytest.raises(MCPKnowledgeError, match="missing required tools"):
        await client.connect()


def test_agent_tool_allowlist_excludes_unknown_tools() -> None:
    from flux_agent.agent import AGENT_TOOLS

    assert {tool["name"] for tool in AGENT_TOOLS} == set(REQUIRED)
