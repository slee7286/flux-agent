import argparse
import asyncio
import logging

from flux_agent.agent import FluxAgent
from flux_agent.config import get_settings
from flux_agent.knowledge.mcp import MCPKnowledgeClient
from flux_agent.llm.openai import OpenAIResponsesClient

logger = logging.getLogger(__name__)


async def run(question: str | None) -> None:
    settings = get_settings()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    async with MCPKnowledgeClient(settings) as knowledge:
        agent = FluxAgent(settings, knowledge, OpenAIResponsesClient(settings))
        if question:
            print((await agent.answer(question)).answer)
            return
        print("Flux Agent (read-only). Type exit or quit to leave.")
        while True:
            try:
                value = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return
            if value.casefold() in {"exit", "quit"}:
                return
            if not value:
                continue
            try:
                print((await agent.answer(value)).answer)
            except (RuntimeError, TypeError, ValueError) as exc:
                logger.error("request failed safely: %s", type(exc).__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chat with the read-only Flux company knowledge agent")
    parser.add_argument("--question", help="run one question and exit")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.question))
    except Exception as exc:
        raise SystemExit(f"Flux Agent could not start safely: {type(exc).__name__}") from exc


if __name__ == "__main__":
    main()
