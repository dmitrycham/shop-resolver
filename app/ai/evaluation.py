from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from app.ai.graph import DEFAULT_GRAPH_RECURSION_LIMIT
from app.ai.llm import (
    get_chat_model,
    get_fallback_chat_model,
    with_provider_structured_output,
)
from app.ai.middleware import with_model_fallback
from app.ai.observability import (
    build_langfuse_runnable_config,
    create_langfuse_trace_id,
    flush_langfuse,
    is_langfuse_configured,
    record_langfuse_score,
)
from app.ai.prompts import build_eval_judge_messages
from app.schemas.chat import IntentType

logger = logging.getLogger(__name__)

__all__ = [
    "ALLOWED_EVAL_TOOLS",
    "DEFAULT_EVAL_DATASET_PATH",
    "EVAL_SCORE_METRICS",
    "MAX_CONTEXT_CHARS",
    "MAX_TOOL_TRACE_CHARS",
    "EvalCase",
    "EvalCaseResult",
    "EvalGraphProtocol",
    "EvalJudgeProtocol",
    "EvalJudgeScores",
    "EvalRunReport",
    "EvalSummary",
    "EvalTurnExecution",
    "EvaluationRunner",
    "LLMJudge",
    "extract_eval_turn_artifacts",
    "format_eval_summary_table",
    "load_eval_dataset",
]

DEFAULT_EVAL_DATASET_PATH = Path("data/eval_dataset.json")
EVAL_SCORE_METRICS: tuple[str, str, str] = ("relevance", "groundedness", "tool_accuracy")
ALLOWED_EVAL_TOOLS: frozenset[str] = frozenset(
    {
        "search_knowledge_base",
        "search_products",
        "get_order_status",
        "get_customer_orders",
        "create_support_ticket",
    }
)
MAX_CONTEXT_CHARS = 6_000
MAX_TOOL_TRACE_CHARS = 4_000
_MAX_EVAL_THREAD_ID_LENGTH = 128
_EVAL_THREAD_HASH_LENGTH = 12
_UNSAFE_THREAD_CHARS_RE = re.compile(r"[^A-Za-z0-9._-]+")


class EvalGraphProtocol(Protocol):
    """Structural protocol for a synchronous chat graph invoked during evaluation."""

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any: ...


class EvalJudgeProtocol(Protocol):
    """Structural protocol for scoring an evaluated assistant turn."""

    def evaluate(
        self,
        *,
        case: EvalCase,
        execution: EvalTurnExecution,
    ) -> EvalJudgeScores: ...


def _validate_non_blank_str(value: object, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a non-blank string.")
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must be a non-blank string.")
    return stripped


def _dedupe_str_sequence(
    value: object,
    *,
    field_name: str,
    allowed_values: frozenset[str] | None = None,
) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str | bytes | bytearray) or not isinstance(value, Sequence):
        raise ValueError(f"{field_name} must be a sequence of strings.")
    seen: set[str] = set()
    items: list[str] = []
    for raw in value:
        if not isinstance(raw, str):
            raise ValueError(f"{field_name} must contain only strings.")
        stripped = raw.strip()
        if not stripped:
            raise ValueError(f"{field_name} must not contain blank entries.")
        if allowed_values is not None and stripped not in allowed_values:
            raise ValueError(
                f"{field_name} contains unsupported entry {stripped!r}; "
                f"allowed: {sorted(allowed_values)}."
            )
        if stripped not in seen:
            seen.add(stripped)
            items.append(stripped)
    return tuple(items)


def _validate_unit_score(value: object, *, field_name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field_name} must be a finite number in [0.0, 1.0].")
    numeric = float(value)
    if not math.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
        raise ValueError(f"{field_name} must be a finite number in [0.0, 1.0].")
    return numeric


class EvalCase(BaseModel):
    """Validated golden evaluation scenario loaded from the benchmark dataset."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    category: IntentType
    customer_id: str
    question: str
    expected_intent: IntentType
    expected_tools: tuple[str, ...] = ()
    expected_sources: tuple[str, ...] = ()
    expects_ticket: bool = False
    reference_answer: str
    evaluation_notes: str = ""

    @field_validator("id", mode="before")
    @classmethod
    def _validate_id(cls, value: object) -> str:
        return _validate_non_blank_str(value, field_name="id")

    @field_validator("customer_id", mode="before")
    @classmethod
    def _validate_customer_id(cls, value: object) -> str:
        return _validate_non_blank_str(value, field_name="customer_id")

    @field_validator("question", mode="before")
    @classmethod
    def _validate_question(cls, value: object) -> str:
        return _validate_non_blank_str(value, field_name="question")

    @field_validator("reference_answer", mode="before")
    @classmethod
    def _validate_reference_answer(cls, value: object) -> str:
        return _validate_non_blank_str(value, field_name="reference_answer")

    @field_validator("evaluation_notes", mode="before")
    @classmethod
    def _validate_evaluation_notes(cls, value: object) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("evaluation_notes must be a string.")
        return value.strip()

    @field_validator("category", "expected_intent", mode="before")
    @classmethod
    def _normalize_intent_fields(cls, value: object) -> object:
        if isinstance(value, str):
            return value.strip().lower()
        return value

    @field_validator("expected_tools", mode="before")
    @classmethod
    def _validate_expected_tools(cls, value: object) -> tuple[str, ...]:
        return _dedupe_str_sequence(
            value,
            field_name="expected_tools",
            allowed_values=ALLOWED_EVAL_TOOLS,
        )

    @field_validator("expected_sources", mode="before")
    @classmethod
    def _validate_expected_sources(cls, value: object) -> tuple[str, ...]:
        return _dedupe_str_sequence(value, field_name="expected_sources")

    @field_validator("expects_ticket", mode="before")
    @classmethod
    def _validate_expects_ticket(cls, value: object) -> bool:
        if not isinstance(value, bool):
            raise ValueError("expects_ticket must be a boolean.")
        return value


class EvalJudgeScores(BaseModel):
    """Structured LLM-as-a-Judge quality scores for one evaluated assistant turn."""

    model_config = ConfigDict(frozen=True)

    relevance: float = Field(
        ge=0.0,
        le=1.0,
        description="Score in [0.0, 1.0] measuring directness, completeness, and helpfulness.",
    )
    groundedness: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Score in [0.0, 1.0] measuring factual grounding in retrieved context, "
            "tool outputs, and reference facts without fabrication."
        ),
    )
    tool_accuracy: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Score in [0.0, 1.0] measuring appropriate tool invocation, ticket policy compliance, "
            "and faithful reflection of tool payloads."
        ),
    )
    rationale: str = Field(
        default="",
        description="Concise 1-2 sentence explanation justifying the assigned scores.",
    )

    @field_validator("relevance", mode="before")
    @classmethod
    def _validate_relevance(cls, value: object) -> float:
        return _validate_unit_score(value, field_name="relevance")

    @field_validator("groundedness", mode="before")
    @classmethod
    def _validate_groundedness(cls, value: object) -> float:
        return _validate_unit_score(value, field_name="groundedness")

    @field_validator("tool_accuracy", mode="before")
    @classmethod
    def _validate_tool_accuracy(cls, value: object) -> float:
        return _validate_unit_score(value, field_name="tool_accuracy")

    @field_validator("rationale", mode="before")
    @classmethod
    def _validate_rationale(cls, value: object) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("rationale must be a string.")
        return value.strip()


class EvalTurnExecution(BaseModel):
    """Captured graph execution artifacts for a single evaluated scenario."""

    model_config = ConfigDict(frozen=True)

    thread_id: str
    trace_id: str | None = None
    actual_intent: str
    answer: str
    sources: tuple[str, ...] = ()
    ticket_code: str | None = None
    called_tools: tuple[str, ...] = ()
    retrieved_context: str = ""
    tool_trace: str = ""
    latency_ms: float = 0.0


class EvalCaseResult(BaseModel):
    """Per-case evaluation outcome combining execution artifacts, scores, and errors."""

    model_config = ConfigDict(frozen=True)

    case_id: str
    category: str
    expected_intent: str
    actual_intent: str | None = None
    intent_matched: bool = False
    expected_tools: tuple[str, ...] = ()
    called_tools: tuple[str, ...] = ()
    expects_ticket: bool = False
    ticket_code: str | None = None
    sources: tuple[str, ...] = ()
    answer: str = ""
    scores: EvalJudgeScores | None = None
    latency_ms: float = 0.0
    trace_id: str | None = None
    langfuse_logged: bool = False
    error: str | None = None


class EvalSummary(BaseModel):
    """Aggregate benchmark metrics across an evaluation run."""

    model_config = ConfigDict(frozen=True)

    total_cases: int
    succeeded_cases: int
    failed_cases: int
    intent_accuracy: float
    avg_relevance: float
    avg_groundedness: float
    avg_tool_accuracy: float
    overall_score: float
    avg_latency_ms: float
    langfuse_scores_logged: int


class EvalRunReport(BaseModel):
    """Complete evaluation run report containing case-level results and summary metrics."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    dataset_path: str
    results: tuple[EvalCaseResult, ...]
    summary: EvalSummary


def load_eval_dataset(path: Path = DEFAULT_EVAL_DATASET_PATH) -> tuple[EvalCase, ...]:
    """Load and validate a golden evaluation dataset from a UTF-8 JSON file."""
    dataset_path = Path(path)
    if not dataset_path.is_file():
        raise FileNotFoundError(f"Evaluation dataset file not found: {dataset_path}")

    raw_text = dataset_path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in evaluation dataset {dataset_path}: {exc.msg}") from None

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("Evaluation dataset must be a non-empty JSON array of scenario objects.")

    cases: list[EvalCase] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(parsed):
        if not isinstance(entry, Mapping):
            raise ValueError(f"Evaluation case at index {index} must be a JSON object.")
        try:
            case = EvalCase.model_validate(entry)
        except ValidationError as exc:
            raise ValueError(f"Invalid evaluation case at index {index}: {exc}") from exc
        if case.id in seen_ids:
            raise ValueError(f"Duplicate evaluation case id: {case.id!r}.")
        seen_ids.add(case.id)
        cases.append(case)

    return tuple(cases)


def _truncate_text(text: str, *, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    if max_chars <= 3:
        return text[:max_chars]
    return text[: max_chars - 3].rstrip() + "..."


def _extract_content_text(content: object) -> str:
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str) and block:
                parts.append(block)
            elif isinstance(block, Mapping) and block.get("type") == "text":
                text_value = block.get("text")
                if isinstance(text_value, str) and text_value:
                    parts.append(text_value)
        return "".join(parts).strip()
    if isinstance(content, Mapping):
        try:
            return json.dumps(content, ensure_ascii=False, separators=(",", ":"))
        except (TypeError, ValueError):
            return str(content).strip()
    return ""


def _extract_message_text(message: BaseMessage) -> str:
    return _extract_content_text(message.content)


def _slice_current_turn_messages(messages: Sequence[BaseMessage]) -> Sequence[BaseMessage]:
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return messages[index + 1 :]
    return messages


def _format_retrieved_context(raw_docs: object, *, max_chars: int = MAX_CONTEXT_CHARS) -> str:
    if isinstance(raw_docs, str | bytes | bytearray) or not isinstance(raw_docs, Sequence):
        return ""
    blocks: list[str] = []
    for doc in raw_docs:
        if not isinstance(doc, Mapping):
            continue
        raw_content = doc.get("content")
        if not isinstance(raw_content, str) or not raw_content.strip():
            continue
        content = raw_content.strip()
        metadata = doc.get("metadata")
        citation = "unknown source"
        if isinstance(metadata, Mapping):
            raw_source = metadata.get("source")
            if isinstance(raw_source, str) and raw_source.strip():
                citation = raw_source.strip()
                raw_page = metadata.get("page")
                if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page > 0:
                    citation = f"{citation} (page {raw_page})"
        blocks.append(f"[{citation}]\n{content}")
    if not blocks:
        return ""
    return _truncate_text("\n\n".join(blocks), max_chars=max_chars)


def _format_tool_trace(
    current_turn_messages: Sequence[BaseMessage],
    *,
    max_chars: int = MAX_TOOL_TRACE_CHARS,
) -> tuple[tuple[str, ...], str]:
    seen_tools: set[str] = set()
    called_tools: list[str] = []
    tool_call_names: dict[str, str] = {}
    trace_lines: list[str] = []

    for msg in current_turn_messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                if not isinstance(tc, Mapping):
                    continue
                raw_name = tc.get("name")
                tool_name = raw_name.strip() if isinstance(raw_name, str) else ""
                tc_id = tc.get("id")
                if isinstance(tc_id, str) and tc_id and tool_name:
                    tool_call_names[tc_id] = tool_name
                if tool_name and tool_name not in seen_tools:
                    seen_tools.add(tool_name)
                    called_tools.append(tool_name)
                raw_args = tc.get("args", {})
                try:
                    serialized_args = json.dumps(raw_args, ensure_ascii=False, sort_keys=True)
                except (TypeError, ValueError):
                    serialized_args = str(raw_args)
                trace_lines.append(f"CALL {tool_name or 'unknown'}({serialized_args})")
        elif isinstance(msg, ToolMessage):
            raw_msg_name = msg.name.strip() if isinstance(msg.name, str) else ""
            mapped_name = tool_call_names.get(msg.tool_call_id, "")
            tool_name = raw_msg_name or mapped_name
            if tool_name and tool_name not in seen_tools:
                seen_tools.add(tool_name)
                called_tools.append(tool_name)
            payload_text = _extract_message_text(msg)
            trace_lines.append(f"RESULT {tool_name or 'tool'}: {payload_text}")

    trace_text = _truncate_text("\n".join(trace_lines), max_chars=max_chars) if trace_lines else ""
    return tuple(called_tools), trace_text


def extract_eval_turn_artifacts(
    raw_state: object,
) -> tuple[str, str, tuple[str, ...], str | None, tuple[str, ...], str, str]:
    """Extract evaluation artifacts from a compiled chat graph invocation state."""
    if not isinstance(raw_state, Mapping):
        raise ValueError("Graph invocation returned a non-mapping state payload.")

    raw_intent = raw_state.get("intent")
    actual_intent = raw_intent.strip().lower() if isinstance(raw_intent, str) else ""

    raw_messages = raw_state.get("messages")
    messages: list[BaseMessage] = []
    if not isinstance(raw_messages, str | bytes | bytearray) and isinstance(raw_messages, Sequence):
        messages = [msg for msg in raw_messages if isinstance(msg, BaseMessage)]
    current_turn = _slice_current_turn_messages(messages)

    raw_final_response = raw_state.get("final_response")
    answer = raw_final_response.strip() if isinstance(raw_final_response, str) else ""
    if not answer:
        for msg in reversed(current_turn):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                candidate = _extract_message_text(msg)
                if candidate:
                    answer = candidate
                    break

    raw_sources = raw_state.get("sources")
    sources: list[str] = []
    seen_sources: set[str] = set()
    if not isinstance(raw_sources, str | bytes | bytearray) and isinstance(raw_sources, Sequence):
        for source in raw_sources:
            if isinstance(source, str):
                stripped = source.strip()
                if stripped and stripped not in seen_sources:
                    seen_sources.add(stripped)
                    sources.append(stripped)

    raw_ticket = raw_state.get("ticket_code")
    ticket_code = raw_ticket.strip() if isinstance(raw_ticket, str) and raw_ticket.strip() else None

    called_tools, tool_trace = _format_tool_trace(current_turn)
    retrieved_context = _format_retrieved_context(raw_state.get("retrieved_docs"))

    return (
        actual_intent,
        answer,
        tuple(sources),
        ticket_code,
        called_tools,
        retrieved_context,
        tool_trace,
    )


def _parse_judge_scores(raw: Any) -> EvalJudgeScores:
    if isinstance(raw, EvalJudgeScores):
        return raw
    if isinstance(raw, Mapping):
        return EvalJudgeScores.model_validate(raw)
    if isinstance(raw, BaseModel):
        return EvalJudgeScores.model_validate(raw.model_dump())
    raise ValueError("Evaluation judge returned an unsupported payload.")


def _build_structured_judge_runnable(
    primary: BaseChatModel,
    fallback: BaseChatModel | None,
) -> Runnable[LanguageModelInput, EvalJudgeScores]:
    parser: Runnable[Any, EvalJudgeScores] = RunnableLambda(_parse_judge_scores)
    primary_chain: Runnable[LanguageModelInput, EvalJudgeScores] = (
        with_provider_structured_output(primary, EvalJudgeScores) | parser
    )
    fallback_chain: Runnable[LanguageModelInput, EvalJudgeScores] | None = (
        with_provider_structured_output(fallback, EvalJudgeScores) | parser
        if fallback is not None
        else None
    )
    return with_model_fallback(
        primary_chain,
        fallback_chain,
        operation="eval_judge",
    )


class LLMJudge:
    """Structured-output LLM-as-a-Judge scorer with primary/fallback model support."""

    def __init__(
        self,
        *,
        model: BaseChatModel | None = None,
        fallback_model: BaseChatModel | None = None,
        judge_runnable: Runnable[Any, Any] | None = None,
    ) -> None:
        if judge_runnable is not None and (model is not None or fallback_model is not None):
            raise ValueError("Provide either judge_runnable or model/fallback_model, not both.")
        self._model = model
        self._fallback_model = fallback_model
        self._judge_runnable = judge_runnable

    def _get_runnable(self) -> Runnable[Any, Any]:
        if self._judge_runnable is None:
            if self._model is not None:
                primary = self._model
                fallback = self._fallback_model
            else:
                primary = get_chat_model()
                fallback = (
                    self._fallback_model
                    if self._fallback_model is not None
                    else get_fallback_chat_model()
                )
            self._judge_runnable = _build_structured_judge_runnable(primary, fallback)
        return self._judge_runnable

    def evaluate(
        self,
        *,
        case: EvalCase,
        execution: EvalTurnExecution,
    ) -> EvalJudgeScores:
        """Score a single completed assistant turn against its golden evaluation scenario."""
        messages = build_eval_judge_messages(
            question=case.question,
            reference_answer=case.reference_answer,
            assistant_answer=execution.answer,
            expected_intent=case.expected_intent.value,
            actual_intent=execution.actual_intent,
            expected_tools=case.expected_tools,
            called_tools=execution.called_tools,
            expects_ticket=case.expects_ticket,
            ticket_code=execution.ticket_code,
            retrieved_context=execution.retrieved_context,
            tool_trace=execution.tool_trace,
            evaluation_notes=case.evaluation_notes,
        )
        raw_result = self._get_runnable().invoke(messages)
        return _parse_judge_scores(raw_result)


def _build_eval_thread_id(run_id: str, case_id: str) -> str:
    digest = hashlib.sha256(f"{run_id}\0{case_id}".encode()).hexdigest()[:_EVAL_THREAD_HASH_LENGTH]
    clean_run = _UNSAFE_THREAD_CHARS_RE.sub("-", run_id.strip()).strip("-") or "run"
    clean_case = _UNSAFE_THREAD_CHARS_RE.sub("-", case_id.strip()).strip("-") or "case"
    max_prefix_len = _MAX_EVAL_THREAD_ID_LENGTH - len(digest) - 1
    prefix = f"eval-{clean_run}-{clean_case}"[:max_prefix_len].rstrip("-") or "eval"
    return f"{prefix}-{digest}"


def _resolve_callback_trace_id(
    callbacks: Sequence[Any],
    *,
    fallback_trace_id: str | None,
) -> str | None:
    for callback in callbacks:
        candidate = getattr(callback, "last_trace_id", None)
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return fallback_trace_id


class EvaluationRunner:
    """Batch evaluation runner executing chat graph scenarios and scoring via LLM-as-a-Judge."""

    def __init__(
        self,
        *,
        graph: EvalGraphProtocol,
        judge: EvalJudgeProtocol,
        enable_langfuse: bool = True,
        recursion_limit: int = DEFAULT_GRAPH_RECURSION_LIMIT,
        score_recorder: Callable[..., bool] = record_langfuse_score,
        trace_config_builder: Callable[..., dict[str, Any]] = build_langfuse_runnable_config,
        flush_fn: Callable[[], None] = flush_langfuse,
        langfuse_enabled_fn: Callable[[], bool] = is_langfuse_configured,
    ) -> None:
        if isinstance(recursion_limit, bool) or recursion_limit < 1:
            raise ValueError("recursion_limit must be a positive integer.")
        self._graph = graph
        self._judge = judge
        self._enable_langfuse = enable_langfuse
        self._recursion_limit = recursion_limit
        self._score_recorder = score_recorder
        self._trace_config_builder = trace_config_builder
        self._flush_fn = flush_fn
        self._langfuse_enabled_fn = langfuse_enabled_fn

    def _build_trace_config(
        self,
        *,
        thread_id: str,
        customer_id: str,
        trace_id: str,
        run_id: str,
    ) -> tuple[list[Any], dict[str, Any]]:
        try:
            raw = self._trace_config_builder(
                thread_id=thread_id,
                customer_id=customer_id,
                trace_id=trace_id,
                extra_tags=("eval", f"eval-run:{run_id}"),
            )
        except Exception as exc:
            logger.warning("Evaluation trace config setup failed (%s)", type(exc).__name__)
            return [], {}

        if not isinstance(raw, Mapping):
            return [], {}

        callbacks: list[Any] = []
        raw_callbacks = raw.get("callbacks")
        if not isinstance(raw_callbacks, str | bytes | bytearray) and isinstance(
            raw_callbacks, Sequence
        ):
            callbacks = [cb for cb in raw_callbacks if cb is not None]

        metadata: dict[str, Any] = {}
        raw_metadata = raw.get("metadata")
        if isinstance(raw_metadata, Mapping):
            metadata = {str(key): value for key, value in raw_metadata.items()}

        return callbacks, metadata

    def _record_case_scores(
        self,
        *,
        trace_id: str,
        run_id: str,
        case: EvalCase,
        scores: EvalJudgeScores,
    ) -> int:
        recorded_count = 0
        score_metadata = {
            "eval_run_id": run_id,
            "case_id": case.id,
            "category": case.category.value,
        }
        comment = scores.rationale or None
        for metric_name in EVAL_SCORE_METRICS:
            metric_value = float(getattr(scores, metric_name))
            try:
                ok = bool(
                    self._score_recorder(
                        trace_id=trace_id,
                        name=metric_name,
                        value=metric_value,
                        comment=comment,
                        metadata=score_metadata,
                    )
                )
            except Exception as exc:
                logger.warning("Evaluation score logging failed (%s)", type(exc).__name__)
                ok = False
            if ok:
                recorded_count += 1
        return recorded_count

    def _run_case_with_score_count(
        self,
        case: EvalCase,
        *,
        run_id: str,
    ) -> tuple[EvalCaseResult, int]:
        thread_id = _build_eval_thread_id(run_id, case.id)
        use_langfuse = self._enable_langfuse and bool(self._langfuse_enabled_fn())
        trace_id: str | None = None
        callbacks: list[Any] = []
        metadata: dict[str, Any] = {}

        if use_langfuse:
            trace_id = create_langfuse_trace_id()
            callbacks, metadata = self._build_trace_config(
                thread_id=thread_id,
                customer_id=case.customer_id,
                trace_id=trace_id,
                run_id=run_id,
            )

        has_trace = use_langfuse and bool(callbacks)

        config: RunnableConfig = {
            "configurable": {
                "thread_id": thread_id,
                "customer_id": case.customer_id,
            },
            "recursion_limit": self._recursion_limit,
        }
        if callbacks:
            config["callbacks"] = callbacks
        if metadata:
            config["metadata"] = metadata

        execution: EvalTurnExecution | None = None
        started = time.perf_counter()
        try:
            raw_state = self._graph.invoke(
                {
                    "messages": [HumanMessage(content=case.question)],
                    "customer_id": case.customer_id,
                    "thread_id": thread_id,
                },
                config=config,
            )
            latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
            resolved_trace_id = (
                _resolve_callback_trace_id(callbacks, fallback_trace_id=trace_id)
                if has_trace
                else None
            )
            (
                actual_intent,
                answer,
                sources,
                ticket_code,
                called_tools,
                retrieved_context,
                tool_trace,
            ) = extract_eval_turn_artifacts(raw_state)

            execution = EvalTurnExecution(
                thread_id=thread_id,
                trace_id=resolved_trace_id,
                actual_intent=actual_intent,
                answer=answer,
                sources=sources,
                ticket_code=ticket_code,
                called_tools=called_tools,
                retrieved_context=retrieved_context,
                tool_trace=tool_trace,
                latency_ms=latency_ms,
            )
            scores = self._judge.evaluate(case=case, execution=execution)

            scores_logged = 0
            if has_trace and resolved_trace_id is not None:
                scores_logged = self._record_case_scores(
                    trace_id=resolved_trace_id,
                    run_id=run_id,
                    case=case,
                    scores=scores,
                )

            result = EvalCaseResult(
                case_id=case.id,
                category=case.category.value,
                expected_intent=case.expected_intent.value,
                actual_intent=actual_intent or None,
                intent_matched=(actual_intent == case.expected_intent.value),
                expected_tools=case.expected_tools,
                called_tools=called_tools,
                expects_ticket=case.expects_ticket,
                ticket_code=ticket_code,
                sources=sources,
                answer=answer,
                scores=scores,
                latency_ms=latency_ms,
                trace_id=resolved_trace_id,
                langfuse_logged=(scores_logged == len(EVAL_SCORE_METRICS)),
                error=None,
            )
            return result, scores_logged
        except Exception as exc:
            error_type = type(exc).__name__
            logger.warning("Evaluation case %s failed (%s)", case.id, error_type)
            if execution is not None:
                failed_result = EvalCaseResult(
                    case_id=case.id,
                    category=case.category.value,
                    expected_intent=case.expected_intent.value,
                    actual_intent=execution.actual_intent or None,
                    intent_matched=(execution.actual_intent == case.expected_intent.value),
                    expected_tools=case.expected_tools,
                    called_tools=execution.called_tools,
                    expects_ticket=case.expects_ticket,
                    ticket_code=execution.ticket_code,
                    sources=execution.sources,
                    answer=execution.answer,
                    scores=None,
                    latency_ms=execution.latency_ms,
                    trace_id=execution.trace_id,
                    langfuse_logged=False,
                    error=error_type,
                )
            else:
                latency_ms = round((time.perf_counter() - started) * 1000.0, 2)
                resolved_trace_id = (
                    _resolve_callback_trace_id(callbacks, fallback_trace_id=trace_id)
                    if has_trace
                    else None
                )
                failed_result = EvalCaseResult(
                    case_id=case.id,
                    category=case.category.value,
                    expected_intent=case.expected_intent.value,
                    actual_intent=None,
                    intent_matched=False,
                    expected_tools=case.expected_tools,
                    called_tools=(),
                    expects_ticket=case.expects_ticket,
                    ticket_code=None,
                    sources=(),
                    answer="",
                    scores=None,
                    latency_ms=latency_ms,
                    trace_id=resolved_trace_id,
                    langfuse_logged=False,
                    error=error_type,
                )
            return failed_result, 0

    def run_case(self, case: EvalCase, *, run_id: str) -> EvalCaseResult:
        """Execute and score a single evaluation scenario with per-case error isolation."""
        result, _ = self._run_case_with_score_count(case, run_id=run_id)
        return result

    def run(
        self,
        cases: Sequence[EvalCase],
        *,
        dataset_path: Path | str = DEFAULT_EVAL_DATASET_PATH,
        run_id: str | None = None,
    ) -> EvalRunReport:
        """Run all provided evaluation scenarios and compute aggregate benchmark metrics."""
        resolved_run_id = (
            run_id.strip() if isinstance(run_id, str) and run_id.strip() else uuid.uuid4().hex[:12]
        )
        results: list[EvalCaseResult] = []
        total_scores_logged = 0

        try:
            for case in cases:
                case_result, case_scores_logged = self._run_case_with_score_count(
                    case,
                    run_id=resolved_run_id,
                )
                results.append(case_result)
                total_scores_logged += case_scores_logged
        finally:
            if self._enable_langfuse:
                try:
                    self._flush_fn()
                except Exception as exc:
                    logger.warning("Evaluation Langfuse flush failed (%s)", type(exc).__name__)

        total_cases = len(results)
        succeeded = [res for res in results if res.error is None and res.scores is not None]
        succeeded_cases = len(succeeded)
        failed_cases = total_cases - succeeded_cases

        intent_accuracy = (
            sum(1 for res in results if res.intent_matched) / total_cases
            if total_cases > 0
            else 0.0
        )
        if succeeded_cases > 0:
            avg_relevance = (
                sum(res.scores.relevance for res in succeeded if res.scores is not None)
                / succeeded_cases
            )
            avg_groundedness = (
                sum(res.scores.groundedness for res in succeeded if res.scores is not None)
                / succeeded_cases
            )
            avg_tool_accuracy = (
                sum(res.scores.tool_accuracy for res in succeeded if res.scores is not None)
                / succeeded_cases
            )
            overall_score = (avg_relevance + avg_groundedness + avg_tool_accuracy) / 3.0
        else:
            avg_relevance = 0.0
            avg_groundedness = 0.0
            avg_tool_accuracy = 0.0
            overall_score = 0.0

        avg_latency_ms = (
            sum(res.latency_ms for res in results) / total_cases if total_cases > 0 else 0.0
        )

        summary = EvalSummary(
            total_cases=total_cases,
            succeeded_cases=succeeded_cases,
            failed_cases=failed_cases,
            intent_accuracy=intent_accuracy,
            avg_relevance=avg_relevance,
            avg_groundedness=avg_groundedness,
            avg_tool_accuracy=avg_tool_accuracy,
            overall_score=overall_score,
            avg_latency_ms=avg_latency_ms,
            langfuse_scores_logged=total_scores_logged,
        )
        return EvalRunReport(
            run_id=resolved_run_id,
            dataset_path=str(dataset_path),
            results=tuple(results),
            summary=summary,
        )


def format_eval_summary_table(report: EvalRunReport) -> str:
    """Render a console-friendly aligned table of per-case and aggregate evaluation metrics."""
    headers = ("ID", "Category", "Intent", "Rel", "Grnd", "Tool", "Latency", "Status")
    right_aligned = {3, 4, 5, 6}
    rows: list[tuple[str, ...]] = []

    for res in report.results:
        if res.actual_intent is None:
            intent_display = "-"
        elif res.intent_matched:
            intent_display = res.actual_intent
        else:
            intent_display = f"{res.actual_intent}*"

        if res.scores is not None:
            rel_display = f"{res.scores.relevance:.2f}"
            grnd_display = f"{res.scores.groundedness:.2f}"
            tool_display = f"{res.scores.tool_accuracy:.2f}"
        else:
            rel_display = "-"
            grnd_display = "-"
            tool_display = "-"

        latency_display = f"{res.latency_ms:.0f}ms"
        status_display = "OK" if res.error is None else f"ERR({res.error})"
        rows.append(
            (
                res.case_id,
                res.category,
                intent_display,
                rel_display,
                grnd_display,
                tool_display,
                latency_display,
                status_display,
            )
        )

    widths = [len(header) for header in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _format_row(cells: Sequence[str]) -> str:
        formatted: list[str] = []
        for idx, cell in enumerate(cells):
            if idx in right_aligned:
                formatted.append(cell.rjust(widths[idx]))
            else:
                formatted.append(cell.ljust(widths[idx]))
        return " | ".join(formatted)

    divider = "-+-".join("-" * width for width in widths)
    lines = [
        f"Evaluation Run: {report.run_id}  (dataset: {report.dataset_path})",
        "",
        _format_row(headers),
        divider,
    ]
    if rows:
        lines.extend(_format_row(row) for row in rows)
    else:
        lines.append("(no cases executed)")

    summary = report.summary
    lines.extend(
        [
            divider,
            "Aggregate Summary",
            f"  Cases                 : {summary.succeeded_cases}/{summary.total_cases} "
            f"succeeded ({summary.failed_cases} failed)",
            f"  Intent Accuracy       : {summary.intent_accuracy:.1%}",
            f"  Avg Relevance         : {summary.avg_relevance:.3f}",
            f"  Avg Groundedness      : {summary.avg_groundedness:.3f}",
            f"  Avg Tool Accuracy     : {summary.avg_tool_accuracy:.3f}",
            f"  Overall Score         : {summary.overall_score:.3f}",
            f"  Avg Latency           : {summary.avg_latency_ms:.1f} ms",
            f"  Langfuse Scores Logged: {summary.langfuse_scores_logged}",
        ]
    )
    return "\n".join(lines)
