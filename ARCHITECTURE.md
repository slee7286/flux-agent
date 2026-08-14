# Flux Agent V1 architecture

```text
User
  ↓
Flux Agent
  ↓ OpenAI Responses API + bounded tool loop
KnowledgeClient
  ↓
MCPKnowledgeClient (local stdio, V1)
  ↓
flux-knowledge-base MCP server
  ↓
hybrid retrieval / company evidence
```

The agent uses an explicit allowlist of four read-only knowledge operations. It has no direct database access, SQL access, connector logic, ingestion, embedding code, or source-system write actions. `knowledge-base` remains a separate repository and the source of retrieval truth.

The transport boundary is intentionally small:

```text
KnowledgeClient
  ├── MCPKnowledgeClient (V1)
  └── HTTPKnowledgeClient (future hosted service)
```

Evidence models and citation validation are transport-neutral, so a future hosted transport does not change the main agent logic.

Evaluation follows the same boundary without changing agent behavior:

```text
questions
  ↓
agent traces
  ↓
retrieval / citation / grounding metrics
  ↓
concise baseline report
```
