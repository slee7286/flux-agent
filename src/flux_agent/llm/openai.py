import logging
from typing import Any

from openai import AsyncOpenAI

from flux_agent.config import Settings

logger = logging.getLogger(__name__)


class OpenAIResponsesError(RuntimeError):
    """Safe wrapper for provider failures."""


class OpenAIResponsesClient:
    """Small official SDK wrapper for the Responses API."""

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        self.settings = settings
        self.client = client or AsyncOpenAI(api_key=settings.openai_key)
        self.last_usage: Any | None = None

    async def create(
        self,
        *,
        input: Any,
        instructions: str,
        tools: list[dict[str, Any]],
        previous_response_id: str | None = None,
    ) -> Any:
        kwargs: dict[str, Any] = {
            "model": self.settings.default_model,
            "instructions": instructions,
            "input": input,
            "tools": tools,
            "store": False,
            "max_output_tokens": self.settings.max_output_tokens,
        }
        if previous_response_id:
            kwargs["previous_response_id"] = previous_response_id
        try:
            response = await self.client.responses.create(**kwargs)
        except Exception as exc:
            logger.warning("OpenAI Responses request failed error=%s", type(exc).__name__)
            raise OpenAIResponsesError("OpenAI request failed safely") from exc
        self.last_usage = getattr(response, "usage", None)
        return response
