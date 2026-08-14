from types import SimpleNamespace

import pytest

from flux_agent.config import Settings
from flux_agent.llm.openai import OpenAIResponsesClient, OpenAIResponsesError


class FakeResponses:
    def __init__(self, response=None, error=None):
        self.response = response
        self.error = error
        self.calls = []

    async def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error:
            raise self.error
        return self.response


@pytest.mark.asyncio
async def test_openai_responses_uses_store_false_and_configured_model() -> None:
    responses = FakeResponses(SimpleNamespace(usage=None))
    client = OpenAIResponsesClient(Settings(_env_file=None, openai_api_key="test-key"), SimpleNamespace(responses=responses))
    await client.create(input="question", instructions="system", tools=[])
    assert responses.calls[0]["store"] is False
    assert responses.calls[0]["model"] == "gpt-5.4-mini"
    assert "test-key" not in str(responses.calls[0])


@pytest.mark.asyncio
async def test_openai_failure_is_safe() -> None:
    responses = FakeResponses(error=RuntimeError("private provider detail"))
    client = OpenAIResponsesClient(Settings(_env_file=None, openai_api_key="test-key"), SimpleNamespace(responses=responses))
    with pytest.raises(OpenAIResponsesError, match="failed safely"):
        await client.create(input="question", instructions="system", tools=[])
