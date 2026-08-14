import json
import logging
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Self

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

from flux_agent.config import Settings
from flux_agent.models import (
    DocumentDetails,
    KnowledgeSourcesResponse,
    RetrievalUnitDetails,
    SearchRequest,
    SearchResponse,
)

logger = logging.getLogger(__name__)

REQUIRED_TOOLS = frozenset(
    {"search_knowledge", "get_document", "get_retrieval_unit", "list_knowledge_sources"}
)


class MCPKnowledgeError(RuntimeError):
    """A safe, user-facing MCP integration error."""


def _field(value: object, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


def _result_data(result: object) -> dict[str, Any]:
    structured = _field(result, "structuredContent")
    if isinstance(structured, dict):
        return structured
    structured = _field(result, "structured_content")
    if isinstance(structured, dict):
        return structured
    for content in _field(result, "content", []) or []:
        text = _field(content, "text")
        if not text:
            continue
        try:
            data = json.loads(text)
        except (TypeError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            return data
    return {}


class MCPKnowledgeClient:
    """MCP stdio adapter; the agent never sees MCP or database internals."""

    def __init__(
        self,
        settings: Settings,
        *,
        session: ClientSession | None = None,
    ) -> None:
        self.settings = settings
        self._session = session
        self._exit_stack: AsyncExitStack | None = None
        self.available_tools: frozenset[str] = frozenset()

    @property
    def session(self) -> ClientSession:
        if self._session is None:
            raise MCPKnowledgeError("knowledge MCP client is not connected")
        return self._session

    async def connect(self) -> "MCPKnowledgeClient":
        if self._session is not None and self.available_tools:
            return self
        if self._session is not None:
            tools = await self._session.list_tools()
            self._check_required_tools(tools)
            return self

        parameters = StdioServerParameters(
            command=self.settings.knowledge_mcp_command,
            args=self.settings.knowledge_mcp_args,
            cwd=Path(self.settings.knowledge_mcp_working_directory)
            if self.settings.knowledge_mcp_working_directory
            else None,
        )
        self._exit_stack = AsyncExitStack()
        try:
            read_stream, write_stream = await self._exit_stack.enter_async_context(
                stdio_client(parameters)
            )
            self._session = await self._exit_stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await self._session.initialize()
            tools = await self._session.list_tools()
            self._check_required_tools(tools)
            logger.info("knowledge MCP ready; tools=%s", sorted(self.available_tools))
            return self
        except Exception:
            await self.close()
            raise

    def _check_required_tools(self, response: object) -> None:
        tools = _field(response, "tools", []) or []
        names = frozenset(
            name for tool in tools if (name := _field(tool, "name")) and isinstance(name, str)
        )
        missing = REQUIRED_TOOLS - names
        if missing:
            raise MCPKnowledgeError(
                "knowledge MCP server is missing required tools: " + ", ".join(sorted(missing))
            )
        self.available_tools = names

    async def close(self) -> None:
        if self._exit_stack is not None:
            await self._exit_stack.aclose()
        self._exit_stack = None
        self._session = None
        self.available_tools = frozenset()

    async def __aenter__(self) -> Self:
        return await self.connect()

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        await self.close()

    async def _call(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name not in REQUIRED_TOOLS:
            raise MCPKnowledgeError(f"MCP tool is not allowlisted: {name}")
        try:
            result = await self.session.call_tool(name, arguments)
            if _field(result, "isError", False) or _field(result, "is_error", False):
                raise MCPKnowledgeError(f"knowledge MCP tool failed: {name}")
            return _result_data(result)
        except MCPKnowledgeError:
            raise
        except Exception as exc:
            logger.warning("knowledge MCP call failed tool=%s error=%s", name, type(exc).__name__)
            raise MCPKnowledgeError(f"knowledge MCP tool failed: {name}") from exc

    async def search_knowledge(self, request: SearchRequest) -> SearchResponse:
        arguments = request.model_dump(mode="json", exclude_none=True)
        arguments["limit"] = min(request.limit, self.settings.max_search_results)
        return SearchResponse.model_validate(await self._call("search_knowledge", arguments))

    async def get_document(self, document_id: str) -> DocumentDetails:
        data = await self._call("get_document", {"knowledge_document_id": document_id})
        return DocumentDetails.model_validate(data)

    async def get_retrieval_unit(self, retrieval_unit_id: str) -> RetrievalUnitDetails:
        data = await self._call("get_retrieval_unit", {"retrieval_unit_id": retrieval_unit_id})
        return RetrievalUnitDetails.model_validate(data)

    async def list_knowledge_sources(self) -> KnowledgeSourcesResponse:
        data = await self._call("list_knowledge_sources", {})
        return KnowledgeSourcesResponse.model_validate(data)
