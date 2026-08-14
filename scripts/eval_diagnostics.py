import argparse
import asyncio
import json
from collections import defaultdict
from pathlib import Path

from flux_agent.config import Settings
from flux_agent.evaluation import (
    CandidateDiagnostic,
    EvalCase,
    inspect_candidate_modes,
    load_cases,
)
from flux_agent.knowledge.mcp import MCPKnowledgeClient


def classify(case: EvalCase, baseline: dict, diagnostic: CandidateDiagnostic) -> str | None:
    failures = baseline.get("failure_reasons", [])
    if not failures:
        return None
    hybrid = next((mode for mode in diagnostic.modes if mode.mode == "hybrid"), None)
    if hybrid is None:
        return "unclassified"
    retrieval_failure = any(reason.startswith("retrieval") for reason in failures)
    if retrieval_failure:
        if hybrid.recall_at_k.get("20") is True:
            return "ranking_or_agent_selection"
        return "candidate_miss"
    if any("conflict" in reason for reason in failures):
        if hybrid.expected_sources_missing:
            return "candidate_miss"
        return "agent_selection_or_synthesis"
    if any(reason.startswith("grounding") for reason in failures):
        return "synthesis_or_grounding"
    if any(reason.startswith("efficiency") for reason in failures):
        return "agent_query_efficiency"
    return "unclassified"


def summarize_modes(diagnostics: list[CandidateDiagnostic]) -> str:
    by_category: dict[str, list[CandidateDiagnostic]] = defaultdict(list)
    for diagnostic in diagnostics:
        by_category[diagnostic.category].append(diagnostic)
    lines: list[str] = []
    for category, items in sorted(by_category.items()):
        for mode in ("fts", "semantic", "hybrid"):
            values = [
                diagnostic_mode.recall_at_k["10"]
                for item in items
                for diagnostic_mode in item.modes
                if diagnostic_mode.mode == mode and diagnostic_mode.recall_at_k.get("10") is not None
            ]
            if values:
                lines.append(f"{category} {mode} Recall@10={sum(values)}/{len(values)}")
    return "\n".join(lines)


async def run(args: argparse.Namespace) -> None:
    cases = load_cases(args.cases)
    if args.limit is not None:
        cases = cases[: args.limit]
    settings = Settings(
        _env_file=args.env_file,
        max_search_results=20,
        knowledge_mcp_command=args.knowledge_command,
        knowledge_mcp_args=["-m", "knowledge.mcp.server"],
        knowledge_mcp_working_directory=args.knowledge_directory,
    )
    async with MCPKnowledgeClient(settings) as knowledge:
        diagnostics = await inspect_candidate_modes(knowledge, cases, limit=20)
    baseline_by_id: dict[str, dict] = {}
    if args.baseline and Path(args.baseline).exists():
        baseline_by_id = {
            item["case"]["id"]: item
            for item in (
                json.loads(line)
                for line in Path(args.baseline).read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        }
    for diagnostic in diagnostics:
        baseline = baseline_by_id.get(diagnostic.case_id)
        if baseline:
            case = next(case for case in cases if case.id == diagnostic.case_id)
            hybrid = next((mode for mode in diagnostic.modes if mode.mode == "hybrid"), None)
            if hybrid:
                diagnostic.relevant_candidate_present = hybrid.recall_at_k.get("20")
                ranks = [rank for rank in hybrid.first_expected_source_rank.values() if rank is not None]
                diagnostic.relevant_candidate_rank = min(ranks) if ranks else None
                found_sources = set(baseline.get("retrieval", {}).get("expected_sources_found", []))
                diagnostic.agent_used_expected_source = (
                    bool(found_sources.intersection(case.expected_sources))
                    if case.expected_sources
                    else None
                )
            diagnostic.failure_class = classify(
                case,
                baseline,
                diagnostic,
            )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(
        "\n".join(item.model_dump_json() for item in diagnostics) + "\n",
        encoding="utf-8",
    )
    print(summarize_modes(diagnostics))
    print(f"Diagnostics: {args.output}")
    for item in diagnostics:
        if item.failure_class:
            hybrid = next(mode for mode in item.modes if mode.mode == "hybrid")
            print(
                f"{item.case_id}: {item.failure_class}; "
                f"hybrid Recall@5/10/20={hybrid.recall_at_k.get('5')}/"
                f"{hybrid.recall_at_k.get('10')}/{hybrid.recall_at_k.get('20')}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect FTS, semantic, and hybrid candidate quality")
    parser.add_argument("--cases", default="evals/questions.json")
    parser.add_argument("--baseline", default="evals/results-full-baseline-defaults.jsonl")
    parser.add_argument("--output", default="evals/candidate-diagnostics.jsonl")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--env-file", default=".env")
    parser.add_argument("--knowledge-command", default="uv")
    parser.add_argument("--knowledge-directory")
    args = parser.parse_args()
    try:
        asyncio.run(run(args))
    except (RuntimeError, TypeError, ValueError, OSError) as exc:
        raise SystemExit(f"Diagnostics could not run safely: {type(exc).__name__}") from exc


if __name__ == "__main__":
    main()
