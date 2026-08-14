import argparse
import asyncio
import logging
from pathlib import Path

from flux_agent.config import Settings
from flux_agent.evaluation import (
    EvaluationRunner,
    format_report,
    load_cases,
    summarize,
    write_jsonl,
)
from flux_agent.knowledge.mcp import MCPKnowledgeClient
from flux_agent.llm.openai import OpenAIResponsesClient


async def run(args: argparse.Namespace) -> None:
    settings = Settings()
    cases = load_cases(args.cases)
    if args.category:
        cases = [case for case in cases if case.category == args.category]
    if args.limit is not None:
        cases = cases[: args.limit]
    if not cases:
        raise ValueError("no evaluation cases selected")
    if not settings.openai_api_key or not settings.openai_api_key.get_secret_value():
        raise ValueError("OPENAI_API_KEY is required to run evaluations")
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")
    async with MCPKnowledgeClient(settings) as knowledge:
        runner = EvaluationRunner(settings, knowledge, lambda: OpenAIResponsesClient(settings))
        records = await runner.run(cases)
    write_jsonl(args.output, records)
    print(format_report(summarize(records)))
    print(f"\nResults: {Path(args.output)}")
    if args.verbose:
        for record in records:
            print(
                f"{record.case.id}: tools={record.trace.calls and [call.name for call in record.trace.calls]} "
                f"evidence={len(record.evidence)} fallback={record.trace.fallback_used}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run deterministic Flux Agent retrieval and grounding evals")
    parser.add_argument("--cases", default="evals/questions.json")
    parser.add_argument("--output", default="evals/results.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--category")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (RuntimeError, TypeError, ValueError, OSError) as exc:
        raise SystemExit(f"Evaluation could not run safely: {type(exc).__name__}") from exc


if __name__ == "__main__":
    main()
