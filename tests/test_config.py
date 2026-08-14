from flux_agent.config import Settings


def test_mcp_args_accept_json_and_command_string() -> None:
    assert Settings(_env_file=None, knowledge_mcp_args='["uv", "run"]').knowledge_mcp_args == ["uv", "run"]
    assert Settings(_env_file=None, knowledge_mcp_args="uv run python -m knowledge.mcp.server").knowledge_mcp_args == [
        "uv",
        "run",
        "python",
        "-m",
        "knowledge.mcp.server",
    ]


def test_document_fetch_budget_is_configurable() -> None:
    assert Settings(_env_file=None, max_document_fetches=1).max_document_fetches == 1
