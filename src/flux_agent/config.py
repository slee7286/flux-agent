import json
import shlex
from functools import lru_cache

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: SecretStr | None = None
    default_model: str = "gpt-5.4-mini"
    reasoning_model: str = "gpt-5.4-mini"
    knowledge_mcp_command: str = "uv"
    knowledge_mcp_args: list[str] = Field(
        default_factory=lambda: ["run", "python", "-m", "knowledge.mcp.server"]
    )
    knowledge_mcp_working_directory: str | None = None
    max_tool_rounds: int = 8
    max_search_results: int = 10
    max_evidence_chars: int = 30_000
    max_output_tokens: int = 1_200
    max_history_turns: int = 6
    max_document_fetches: int = 2
    request_timeout_seconds: float = 60.0

    @field_validator("knowledge_mcp_args", mode="before")
    @classmethod
    def parse_mcp_args(cls, value: object) -> object:
        if isinstance(value, list):
            return value
        if not isinstance(value, str):
            return value
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError:
            return shlex.split(value, posix=False)
        if not isinstance(parsed, list) or not all(isinstance(item, str) for item in parsed):
            raise ValueError("KNOWLEDGE_MCP_ARGS must be a JSON array of strings or a command string")
        return parsed

    @property
    def openai_key(self) -> str:
        if not self.openai_api_key or not self.openai_api_key.get_secret_value():
            raise ValueError("OPENAI_API_KEY is required to run the agent")
        return self.openai_api_key.get_secret_value()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
