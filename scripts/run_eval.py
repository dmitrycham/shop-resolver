import argparse
import math
import sys
from collections.abc import Sequence
from pathlib import Path

if __name__ == "__main__":
    _REPO_ROOT = str(Path(__file__).resolve().parent.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)

from langgraph.checkpoint.memory import InMemorySaver  # noqa: E402

from app.ai.evaluation import (  # noqa: E402
    DEFAULT_EVAL_DATASET_PATH,
    EvalCase,
    EvalGraphProtocol,
    EvaluationRunner,
    LLMJudge,
    format_eval_summary_table,
    load_eval_dataset,
)
from app.ai.graph import build_chat_graph  # noqa: E402
from app.ai.llm import LLMConfigurationError  # noqa: E402
from app.ai.observability import (  # noqa: E402
    flush_langfuse,
    initialize_langfuse,
    shutdown_langfuse,
)
from app.db.session import DatabaseConfigurationError, SessionLocal, dispose_engine  # noqa: E402
from app.repositories.knowledge import KnowledgeRepository  # noqa: E402
from app.repositories.order import OrderRepository  # noqa: E402
from app.repositories.product import ProductRepository  # noqa: E402
from app.repositories.ticket import TicketRepository  # noqa: E402
from app.schemas.chat import IntentType  # noqa: E402
from app.services.order import OrderService  # noqa: E402
from app.services.product import ProductService  # noqa: E402
from app.services.rag import RAGService  # noqa: E402
from app.services.ticket import TicketService  # noqa: E402

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    """Build the command-line argument parser for golden dataset evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Run the Shop Resolver Electronics golden evaluation dataset against the LangGraph "
            "support workflow and score each turn with an LLM-as-a-Judge. Note: ticket-creation "
            "evaluation scenarios commit eval-* support_tickets rows to DATABASE_URL; run against "
            "a development or disposable database."
        )
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_EVAL_DATASET_PATH,
        help=f"Path to the golden evaluation JSON dataset (default: {DEFAULT_EVAL_DATASET_PATH}).",
    )
    parser.add_argument(
        "--category",
        choices=[intent.value for intent in IntentType],
        default=None,
        help="Optional intent category filter.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        default=None,
        help="Optional scenario ID filter (repeatable).",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional positive maximum number of scenarios to run.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional file path to write the full EvalRunReport JSON.",
    )
    parser.add_argument(
        "--no-langfuse",
        action="store_true",
        default=False,
        help="Disable Langfuse tracing and score logging for this run.",
    )
    parser.add_argument(
        "--fail-under",
        type=float,
        default=None,
        help="Optional minimum overall score in [0.0, 1.0]; exit 1 if overall_score is below it.",
    )
    return parser


def _build_default_graph() -> EvalGraphProtocol:
    """Assemble the real LangGraph support workflow with an ephemeral in-memory checkpointer.

    Ticket-creation evaluation scenarios commit ``eval-*`` ``support_tickets`` rows via
    ``SessionLocal`` to ``DATABASE_URL``; run against a development or disposable database.
    """
    return build_chat_graph(
        rag_service=RAGService(repository=KnowledgeRepository(session_factory=SessionLocal)),
        product_service=ProductService(repository=ProductRepository(session_factory=SessionLocal)),
        order_service=OrderService(repository=OrderRepository(session_factory=SessionLocal)),
        ticket_service=TicketService(repository=TicketRepository(session_factory=SessionLocal)),
        checkpointer=InMemorySaver(),
    )


def _filter_cases(
    cases: Sequence[EvalCase],
    *,
    category: str | None,
    case_ids: Sequence[str] | None,
    limit: int | None,
) -> tuple[EvalCase, ...]:
    selected = list(cases)
    if category is not None:
        selected = [case for case in selected if case.category.value == category]
    if case_ids:
        requested = {case_id.strip() for case_id in case_ids if case_id.strip()}
        selected = [case for case in selected if case.id in requested]
    if limit is not None:
        selected = selected[:limit]
    return tuple(selected)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the golden evaluation CLI and return a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.limit is not None and args.limit < 1:
        print("Invalid --limit: must be a positive integer.", file=sys.stderr)
        return 1

    if args.fail_under is not None and (
        not math.isfinite(args.fail_under) or args.fail_under < 0.0 or args.fail_under > 1.0
    ):
        print("Invalid --fail-under: must be a finite number in [0.0, 1.0].", file=sys.stderr)
        return 1

    try:
        all_cases = load_eval_dataset(args.dataset)
    except (FileNotFoundError, OSError, ValueError) as exc:
        print(f"Failed to load evaluation dataset: {exc}", file=sys.stderr)
        return 1

    selected_cases = _filter_cases(
        all_cases,
        category=args.category,
        case_ids=args.case_id,
        limit=args.limit,
    )
    if not selected_cases:
        print("No evaluation scenarios matched the provided filters.", file=sys.stderr)
        return 1

    enable_langfuse = not args.no_langfuse
    try:
        if enable_langfuse:
            initialize_langfuse()
        graph = _build_default_graph()
        judge = LLMJudge()
        runner = EvaluationRunner(
            graph=graph,
            judge=judge,
            enable_langfuse=enable_langfuse,
        )
        report = runner.run(selected_cases, dataset_path=args.dataset)
    except (DatabaseConfigurationError, LLMConfigurationError, ValueError) as exc:
        print(f"Evaluation failed: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"Evaluation failed ({type(exc).__name__}).", file=sys.stderr)
        return 1
    finally:
        try:
            if enable_langfuse:
                try:
                    flush_langfuse()
                finally:
                    shutdown_langfuse()
        finally:
            dispose_engine()

    print(format_eval_summary_table(report))

    if args.output_json is not None:
        try:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                report.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
        except OSError as exc:
            print(f"Failed to write evaluation report JSON: {exc}", file=sys.stderr)
            return 1

    if report.summary.failed_cases > 0:
        return 1
    if args.fail_under is not None and report.summary.overall_score < args.fail_under:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
