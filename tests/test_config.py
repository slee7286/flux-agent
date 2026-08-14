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
