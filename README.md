# Flux Agent V1

Flux Agent is a local, read-only company knowledge analyst. It uses the official OpenAI Responses API for reasoning and calls the separate `knowledge-base` repository through its local MCP server for evidence.

It does not connect to Supabase, run SQL, ingest data, regenerate embeddings, expose source-system write actions, browse the web, or execute shell commands as agent tools. Retrieval, connectors, embeddings, and provenance URLs remain owned by `knowledge-base`.

## Architecture

```text
User -> Flux Agent -> OpenAI Responses API tool loop
                   -> KnowledgeClient
                   -> MCPKnowledgeClient -> knowledge-base MCP -> retrieval system
```

`agent.py` depends only on the small `KnowledgeClient` contract. A future hosted deployment can replace `MCPKnowledgeClient` with an `HTTPKnowledgeClient` without changing the agent loop, evidence models, or citation code.

## Setup

This repository expects Python 3.12+, `uv`, and a separately configured checkout of `knowledge-base`.

```powershell
uv sync
Copy-Item .env.example .env
```

Set `OPENAI_API_KEY`. Configure the knowledge server using JSON arguments and a working directory; do not put a machine-specific path in source code. The default is equivalent to:

```text
KNOWLEDGE_MCP_COMMAND=uv
KNOWLEDGE_MCP_ARGS=["run","python","-m","knowledge.mcp.server"]
KNOWLEDGE_MCP_WORKING_DIRECTORY=C:\path\to\knowledge-base
```

The client launches that process automatically over stdio. If the knowledge repository needs environment-specific credentials, configure them in the environment used to launch the MCP process. The agent does not log secrets or source contents.

## Run

Interactive:

```powershell
uv run python scripts/chat.py
```

One-shot:

```powershell
uv run python scripts/chat.py --question "What are the current blockers on the provenance layer?"
```

At startup, the MCP client verifies that only the required read-only knowledge operations are available: `search_knowledge`, `get_document`, `get_retrieval_unit`, and `list_knowledge_sources`.

## Evidence and citations

The model can search iteratively and selectively fetch a document or retrieval unit. Evidence is kept as explicit application records containing source, title, content, timestamp, IDs, and provenance URL. Citation markers are assigned by the application (`[1]`, `[2]`, ...); unknown model-generated markers and untrusted URLs are removed before the answer is returned. If no meaningful evidence is found, Flux Agent returns an insufficient-evidence response instead of a factual internal-company answer.

Conversation history is process-local and bounded. It is context, not company truth; factual follow-ups are expected to retrieve again.

## Development

```powershell
uv run ruff check .
uv run pytest
```

The tests use mocked OpenAI and MCP boundaries and do not require live company data. No company content or credentials belong in this repository.
