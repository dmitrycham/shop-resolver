from __future__ import annotations

import json
import logging
import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Annotated, Any, Literal, Protocol, TypedDict, cast

from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from pydantic import BaseModel

from app.ai.llm import (
    get_chat_model,
    get_fallback_chat_model,
    with_provider_structured_output,
)
from app.ai.middleware import (
    SummarizationConfig,
    normalize_summarized_count,
    should_summarize_messages,
    summarize_conversation_turn,
    with_model_fallback,
)
from app.ai.prompts import (
    AGENT_SYNTHESIS_FALLBACK_RESPONSE,
    OUT_OF_SCOPE_FALLBACK_RESPONSE,
    TICKET_CREATION_FAILURE_RESPONSE,
    build_intent_router_messages,
    build_support_agent_system_prompt,
)
from app.schemas.chat import ChatResponse, IntentClassification, IntentType

if TYPE_CHECKING:
    from app.ai.tools import (
        OrderServiceProtocol,
        ProductServiceProtocol,
        RetrievedChunkProtocol,
        TicketServiceProtocol,
    )

__all__ = [
    "DEFAULT_GRAPH_RECURSION_LIMIT",
    "MAX_AGENT_CONTEXT_CHARS",
    "MAX_AGENT_CONTEXT_MESSAGES",
    "MAX_AGENT_TOOL_ITERATIONS",
    "MAX_ROUTER_HISTORY_CHARS_PER_MESSAGE",
    "MAX_ROUTER_HISTORY_MESSAGES",
    "AgentState",
    "GraphRAGServiceProtocol",
    "RAGResponseProtocol",
    "build_chat_graph",
    "extract_turn_tool_artifacts",
    "route_by_intent",
]

MAX_AGENT_TOOL_ITERATIONS = 6
DEFAULT_GRAPH_RECURSION_LIMIT = 25
MAX_AGENT_CONTEXT_MESSAGES = 30
MAX_AGENT_CONTEXT_CHARS = 24_000
MAX_ROUTER_HISTORY_MESSAGES = 6
MAX_ROUTER_HISTORY_CHARS_PER_MESSAGE = 400

_TICKET_CODE_RE = re.compile(r"\bTCK-[A-Z0-9-]+\b", re.IGNORECASE)
logger = logging.getLogger(__name__)


class AgentState(TypedDict, total=False):
    """Typed LangGraph state persisted per conversation thread."""

    messages: Annotated[list[AnyMessage], add_messages]
    summary: str
    summarized_message_count: int
    customer_id: str
    thread_id: str
    intent: str
    retrieved_docs: list[dict[str, Any]]
    final_response: str
    ticket_code: str | None
    sources: list[str]


class RAGResponseProtocol(Protocol):
    """Minimal grounded RAG response contract required by ``rag_answer``."""

    @property
    def answer(self) -> str: ...

    @property
    def sources(self) -> Sequence[str]: ...

    @property
    def retrieved_chunks(self) -> Sequence[RetrievedChunkProtocol]: ...

    @property
    def is_grounded(self) -> bool: ...


class GraphRAGServiceProtocol(Protocol):
    """RAG service contract required by the LangGraph chat graph."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
    ) -> Sequence[RetrievedChunkProtocol]: ...

    def answer(
        self,
        query: str,
        *,
        top_k: int | None = None,
        similarity_threshold: float | None = None,
        config: RunnableConfig | None = None,
    ) -> RAGResponseProtocol: ...


def route_by_intent(
    state: AgentState,
) -> Literal["rag_answer", "support_agent", "fallback_response"]:
    """Route classified intent to the corresponding LangGraph branch."""
    raw_intent = str(state.get("intent", "")).strip().lower()
    if raw_intent == IntentType.POLICY_FAQ.value:
        return "rag_answer"
    if raw_intent in {IntentType.ORDER_SUPPORT.value, IntentType.CATALOG_QUERY.value}:
        return "support_agent"
    return "fallback_response"


def _extract_message_text(message: BaseMessage) -> str:
    """Extract normalized plain text from string or multimodal list message content."""
    content: object = message.content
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
    return ""


def _find_latest_human_index(messages: Sequence[AnyMessage]) -> int:
    """Return the index of the most recent ``HumanMessage`` in ``messages``."""
    for index in range(len(messages) - 1, -1, -1):
        if isinstance(messages[index], HumanMessage):
            return index
    raise ValueError("AgentState requires at least one HumanMessage.")


def _extract_configurable_str(config: RunnableConfig | None, key: str) -> str | None:
    if not isinstance(config, Mapping):
        return None
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return None
    raw = configurable.get(key)
    if isinstance(raw, str):
        stripped = raw.strip()
        return stripped or None
    return None


def _normalize_optional_str(value: object) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    return None


def _format_recent_history(
    messages: Sequence[AnyMessage],
    *,
    max_messages: int = MAX_ROUTER_HISTORY_MESSAGES,
    max_chars_per_message: int = MAX_ROUTER_HISTORY_CHARS_PER_MESSAGE,
) -> str:
    """Format preceding user and final assistant turns for multi-turn context."""
    entries: list[str] = []
    for msg in messages:
        if isinstance(msg, HumanMessage):
            role_label = "User"
        elif isinstance(msg, AIMessage) and not msg.tool_calls:
            role_label = "Assistant"
        else:
            continue
        text = _extract_message_text(msg)
        if not text:
            continue
        if len(text) > max_chars_per_message:
            text = text[: max_chars_per_message - 3].rstrip() + "..."
        entries.append(f"{role_label}: {text}")

    if not entries:
        return ""
    return "\n".join(entries[-max_messages:])


def _parse_intent_classification(raw: Any) -> IntentType:
    if isinstance(raw, IntentType):
        return raw
    if isinstance(raw, IntentClassification):
        return raw.intent
    if isinstance(raw, Mapping):
        return IntentClassification.model_validate(raw).intent
    if isinstance(raw, BaseModel):
        return IntentClassification.model_validate(raw.model_dump()).intent
    if isinstance(raw, str):
        return IntentClassification(intent=IntentType(raw.strip().lower())).intent
    raise ValueError("Intent classifier returned an unsupported payload.")


def _estimate_message_chars(message: AnyMessage) -> int:
    """Estimate character footprint of a message including tool-call payloads."""
    size = len(_extract_message_text(message))
    if isinstance(message, AIMessage) and message.tool_calls:
        try:
            size += len(json.dumps(message.tool_calls, ensure_ascii=False))
        except (TypeError, ValueError):
            size += len(str(message.tool_calls))
    return max(size, 1)


def _has_complete_tool_pairs(messages: Sequence[AnyMessage]) -> bool:
    """Return True when every tool call in ``messages`` has matching ToolMessages."""
    pending_tool_call_ids: set[str] = set()
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            if pending_tool_call_ids:
                return False
            for tc in msg.tool_calls:
                tc_id = tc.get("id")
                if isinstance(tc_id, str) and tc_id:
                    pending_tool_call_ids.add(tc_id)
        elif isinstance(msg, ToolMessage):
            tc_id = msg.tool_call_id
            if not tc_id or tc_id not in pending_tool_call_ids:
                return False
            pending_tool_call_ids.remove(tc_id)
        elif pending_tool_call_ids:
            return False
    return not pending_tool_call_ids


def _trim_agent_conversation(
    messages: Sequence[AnyMessage],
    *,
    max_messages: int = MAX_AGENT_CONTEXT_MESSAGES,
    max_chars: int = MAX_AGENT_CONTEXT_CHARS,
) -> list[AnyMessage]:
    """Bound the support-agent transcript at complete turn boundaries while keeping tool pairs."""
    non_system: list[AnyMessage] = [msg for msg in messages if not isinstance(msg, SystemMessage)]
    human_indices = [idx for idx, msg in enumerate(non_system) if isinstance(msg, HumanMessage)]
    if not human_indices:
        raise ValueError("AgentState requires at least one HumanMessage.")

    turns: list[list[AnyMessage]] = []
    for pos, start in enumerate(human_indices):
        end = human_indices[pos + 1] if pos + 1 < len(human_indices) else len(non_system)
        turns.append(non_system[start:end])

    current_turn = turns[-1]
    selected_turns: list[list[AnyMessage]] = [current_turn]
    used_messages = len(current_turn)
    used_chars = sum(_estimate_message_chars(msg) for msg in current_turn)

    for prior_turn in reversed(turns[:-1]):
        if not _has_complete_tool_pairs(prior_turn):
            continue
        turn_messages = len(prior_turn)
        turn_chars = sum(_estimate_message_chars(msg) for msg in prior_turn)
        if used_messages + turn_messages <= max_messages and used_chars + turn_chars <= max_chars:
            selected_turns.append(prior_turn)
            used_messages += turn_messages
            used_chars += turn_chars
        else:
            break

    trimmed: list[AnyMessage] = []
    for turn in reversed(selected_turns):
        trimmed.extend(turn)
    return trimmed


def _format_verified_ticket_confirmation(ticket_code: str) -> str:
    return f"Your support ticket {ticket_code} has been created."


def _build_tool_call_name_map(messages: Sequence[AnyMessage]) -> dict[str, str]:
    tool_call_names: dict[str, str] = {}
    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for tc in msg.tool_calls:
                tc_id = tc.get("id")
                tc_name = tc.get("name")
                if isinstance(tc_id, str) and tc_id and isinstance(tc_name, str) and tc_name:
                    tool_call_names[tc_id] = tc_name
    return tool_call_names


def _is_create_support_ticket_message(
    msg: ToolMessage,
    tool_call_names: Mapping[str, str],
) -> bool:
    mapped_name = tool_call_names.get(msg.tool_call_id)
    if mapped_name is not None:
        return mapped_name == "create_support_ticket" and (
            not msg.name or msg.name == "create_support_ticket"
        )
    return msg.name == "create_support_ticket"


def _extract_verified_ticket_code_from_tool_message(
    msg: ToolMessage,
    tool_call_names: Mapping[str, str],
) -> tuple[bool, str | None]:
    """Return ``(is_ticket_tool, verified_ticket_code)`` for a ``ToolMessage``."""
    if not _is_create_support_ticket_message(msg, tool_call_names):
        return False, None
    payload: Any = None
    if isinstance(msg.content, str):
        try:
            payload = json.loads(msg.content)
        except ValueError:
            payload = None
    if isinstance(payload, Mapping) and payload.get("status") == "ok":
        raw_code = payload.get("ticket_code")
        if isinstance(raw_code, str) and raw_code.strip():
            return True, raw_code.strip()
    return True, None


def _inspect_turn_ticket_tools(
    messages: Sequence[AnyMessage],
    *,
    last_human_idx: int,
) -> tuple[str | None, bool]:
    """Return ``(verified_ticket_code, ticket_tool_failed)`` for the current turn."""
    current_turn = messages[last_human_idx + 1 :]
    tool_call_names = _build_tool_call_name_map(current_turn)

    verified_ticket_code: str | None = None
    saw_ticket_tool_failure = False

    for msg in current_turn:
        if not isinstance(msg, ToolMessage):
            continue
        is_ticket_tool, code = _extract_verified_ticket_code_from_tool_message(
            msg,
            tool_call_names,
        )
        if not is_ticket_tool:
            continue
        if code is not None:
            verified_ticket_code = code
        else:
            saw_ticket_tool_failure = True

    return verified_ticket_code, (saw_ticket_tool_failure and verified_ticket_code is None)


def _gate_final_agent_message(
    ai_msg: AIMessage,
    *,
    messages: Sequence[AnyMessage],
    last_human_idx: int,
) -> AIMessage:
    """Align final support-agent message with verified current-turn ticket tool outcomes."""
    verified_ticket_code, ticket_tool_failed = _inspect_turn_ticket_tools(
        messages,
        last_human_idx=last_human_idx,
    )
    if ticket_tool_failed:
        return AIMessage(content=TICKET_CREATION_FAILURE_RESPONSE)

    if verified_ticket_code is not None:
        text = _extract_message_text(ai_msg)
        confirmation = _format_verified_ticket_confirmation(verified_ticket_code)
        if not text:
            return AIMessage(content=confirmation)
        if verified_ticket_code.upper() not in text.upper():
            if _TICKET_CODE_RE.search(text) is not None:
                return AIMessage(content=confirmation)
            return AIMessage(content=f"{text}\n\n{confirmation}")
        return ai_msg

    return ai_msg


def extract_turn_tool_artifacts(
    messages: Sequence[AnyMessage],
) -> tuple[str | None, list[str], list[dict[str, Any]]]:
    """Extract verified ticket_code, sources, and retrieved_docs from current-turn tool outputs."""
    last_human_idx = _find_latest_human_index(messages)
    current_turn = messages[last_human_idx + 1 :]
    tool_call_names = _build_tool_call_name_map(current_turn)

    ticket_code: str | None = None
    seen_sources: set[str] = set()
    sources: list[str] = []
    retrieved_docs: list[dict[str, Any]] = []

    for msg in current_turn:
        if not isinstance(msg, ToolMessage) or not isinstance(msg.content, str):
            continue
        try:
            payload = json.loads(msg.content)
        except ValueError:
            continue
        if not isinstance(payload, Mapping) or payload.get("status") != "ok":
            continue

        if _is_create_support_ticket_message(msg, tool_call_names):
            raw_ticket_code = payload.get("ticket_code")
            if isinstance(raw_ticket_code, str) and raw_ticket_code.strip():
                ticket_code = raw_ticket_code.strip()

        raw_sources = payload.get("sources")
        if isinstance(raw_sources, list):
            for source in raw_sources:
                if isinstance(source, str):
                    stripped = source.strip()
                    if stripped and stripped not in seen_sources:
                        seen_sources.add(stripped)
                        sources.append(stripped)

        raw_chunks = payload.get("chunks")
        if isinstance(raw_chunks, list):
            for chunk in raw_chunks:
                if not isinstance(chunk, Mapping):
                    continue
                content = chunk.get("content")
                if not isinstance(content, str) or not content.strip():
                    continue
                metadata: dict[str, Any] = {}
                raw_source = chunk.get("source")
                if isinstance(raw_source, str) and raw_source.strip():
                    metadata["source"] = raw_source.strip()
                raw_category = chunk.get("category")
                if isinstance(raw_category, str) and raw_category.strip():
                    metadata["category"] = raw_category.strip()
                raw_similarity = chunk.get("similarity")
                similarity = (
                    float(raw_similarity)
                    if isinstance(raw_similarity, int | float)
                    and not isinstance(raw_similarity, bool)
                    else 0.0
                )
                retrieved_docs.append(
                    {
                        "content": content.strip(),
                        "metadata": metadata,
                        "similarity": similarity,
                    }
                )

    return ticket_code, sources, retrieved_docs


def _dedupe_strings(values: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    deduped: list[str] = []
    for item in values:
        stripped = item.strip()
        if stripped and stripped not in seen:
            seen.add(stripped)
            deduped.append(stripped)
    return deduped


def _build_router_runnable(
    primary: BaseChatModel,
    fallback: BaseChatModel | None,
) -> Runnable[LanguageModelInput, IntentType]:
    parser: Runnable[Any, IntentType] = RunnableLambda(_parse_intent_classification)
    primary_router: Runnable[LanguageModelInput, IntentType] = (
        with_provider_structured_output(primary, IntentClassification) | parser
    )
    fallback_router: Runnable[LanguageModelInput, IntentType] | None = (
        with_provider_structured_output(fallback, IntentClassification) | parser
        if fallback is not None
        else None
    )
    return with_model_fallback(
        primary_router,
        fallback_router,
        operation="intent_router",
    )


def _build_agent_runnable(
    primary: BaseChatModel,
    fallback: BaseChatModel | None,
    tools: Sequence[Any],
) -> Runnable[LanguageModelInput, BaseMessage]:
    primary_agent: Runnable[LanguageModelInput, BaseMessage] = primary.bind_tools(tools)
    fallback_agent: Runnable[LanguageModelInput, BaseMessage] | None = (
        fallback.bind_tools(tools) if fallback is not None else None
    )
    return with_model_fallback(
        primary_agent,
        fallback_agent,
        operation="support_agent",
    )


def _build_synthesis_runnable(
    primary: BaseChatModel,
    fallback: BaseChatModel | None,
) -> Runnable[LanguageModelInput, BaseMessage]:
    return with_model_fallback(
        primary,
        fallback,
        operation="agent_synthesis",
    )


def _build_summarizer_runnable(
    primary: BaseChatModel,
    fallback: BaseChatModel | None,
) -> Runnable[LanguageModelInput, BaseMessage]:
    return with_model_fallback(
        primary,
        fallback,
        operation="conversation_summarization",
    )


def build_chat_graph(
    *,
    rag_service: GraphRAGServiceProtocol,
    product_service: ProductServiceProtocol,
    order_service: OrderServiceProtocol,
    ticket_service: TicketServiceProtocol,
    checkpointer: BaseCheckpointSaver[Any] | None = None,
    chat_model: BaseChatModel | None = None,
    fallback_chat_model: BaseChatModel | None = None,
    intent_classifier: Runnable[LanguageModelInput, Any] | None = None,
    agent_model: Runnable[LanguageModelInput, BaseMessage] | None = None,
    summarizer_model: Runnable[LanguageModelInput, BaseMessage] | None = None,
    summarization_config: SummarizationConfig | None = None,
    max_tool_iterations: int = MAX_AGENT_TOOL_ITERATIONS,
    max_context_messages: int = MAX_AGENT_CONTEXT_MESSAGES,
    max_context_chars: int = MAX_AGENT_CONTEXT_CHARS,
) -> CompiledStateGraph[Any, Any, Any, Any]:
    """Assemble and compile the Shop Resolver LangGraph StateGraph."""
    if isinstance(max_tool_iterations, bool) or max_tool_iterations < 1:
        raise ValueError("max_tool_iterations must be a positive integer.")
    if isinstance(max_context_messages, bool) or max_context_messages < 1:
        raise ValueError("max_context_messages must be a positive integer.")
    if isinstance(max_context_chars, bool) or max_context_chars < 1:
        raise ValueError("max_context_chars must be a positive integer.")

    resolved_summary_config = (
        summarization_config
        if summarization_config is not None
        else SummarizationConfig.from_settings()
    )

    from app.ai.tools import build_agent_tools

    tools = build_agent_tools(
        rag_service=rag_service,
        product_service=product_service,
        order_service=order_service,
        ticket_service=ticket_service,
    )

    cached_models: tuple[BaseChatModel, BaseChatModel | None] | None = None
    router_runnable: Runnable[LanguageModelInput, Any] | None = intent_classifier
    agent_runnable: Runnable[LanguageModelInput, BaseMessage] | None = agent_model
    synthesis_runnable: Runnable[LanguageModelInput, BaseMessage] | None = (
        agent_model if agent_model is not None and chat_model is None else None
    )
    summarizer_runnable: Runnable[LanguageModelInput, BaseMessage] | None = summarizer_model
    use_default_summarizer = (
        summarizer_model is None
        and chat_model is None
        and intent_classifier is None
        and agent_model is None
    )

    if chat_model is not None:
        cached_models = (chat_model, fallback_chat_model)
        if router_runnable is None:
            router_runnable = _build_router_runnable(chat_model, fallback_chat_model)
        if agent_runnable is None:
            agent_runnable = _build_agent_runnable(chat_model, fallback_chat_model, tools)
        if synthesis_runnable is None:
            synthesis_runnable = _build_synthesis_runnable(chat_model, fallback_chat_model)
        if summarizer_runnable is None:
            summarizer_runnable = _build_summarizer_runnable(chat_model, fallback_chat_model)

    def _resolve_default_models() -> tuple[BaseChatModel, BaseChatModel | None]:
        nonlocal cached_models
        if cached_models is None:
            primary = get_chat_model()
            fallback = (
                fallback_chat_model
                if fallback_chat_model is not None
                else get_fallback_chat_model()
            )
            cached_models = (primary, fallback)
        return cached_models

    def _get_router_runnable() -> Runnable[LanguageModelInput, Any]:
        nonlocal router_runnable
        if router_runnable is None:
            primary, fallback = _resolve_default_models()
            router_runnable = _build_router_runnable(primary, fallback)
        return router_runnable

    def _get_agent_runnable() -> Runnable[LanguageModelInput, BaseMessage]:
        nonlocal agent_runnable
        if agent_runnable is None:
            primary, fallback = _resolve_default_models()
            agent_runnable = _build_agent_runnable(primary, fallback, tools)
        return agent_runnable

    def _get_synthesis_runnable() -> Runnable[LanguageModelInput, BaseMessage]:
        nonlocal synthesis_runnable
        if synthesis_runnable is None:
            primary, fallback = _resolve_default_models()
            synthesis_runnable = _build_synthesis_runnable(primary, fallback)
        return synthesis_runnable

    def _get_summarizer_runnable() -> Runnable[LanguageModelInput, BaseMessage] | None:
        nonlocal summarizer_runnable
        if summarizer_runnable is None and use_default_summarizer:
            primary, fallback = _resolve_default_models()
            summarizer_runnable = _build_summarizer_runnable(primary, fallback)
        return summarizer_runnable

    def summarize_conversation(state: AgentState, config: RunnableConfig) -> AgentState:
        messages = state.get("messages", [])
        raw_summary = state.get("summary")
        existing_summary = raw_summary.strip() if isinstance(raw_summary, str) else ""
        summarized_count = normalize_summarized_count(
            state.get("summarized_message_count", 0),
            upper_bound=len(messages),
        )
        if not should_summarize_messages(
            messages,
            summarized_message_count=summarized_count,
            config=resolved_summary_config,
        ):
            return {}

        try:
            active_summarizer = _get_summarizer_runnable()
            if active_summarizer is None:
                return {}
            new_summary, new_count = summarize_conversation_turn(
                messages=messages,
                existing_summary=existing_summary,
                summarized_message_count=summarized_count,
                summarizer=active_summarizer,
                config=resolved_summary_config,
                runnable_config=config,
            )
        except Exception as exc:
            logger.warning("Conversation summarization skipped (%s)", type(exc).__name__)
            return {}

        if new_count > summarized_count or new_summary != existing_summary:
            return {
                "summary": new_summary,
                "summarized_message_count": new_count,
            }
        return {}

    def classify_intent(state: AgentState, config: RunnableConfig) -> AgentState:
        messages = state.get("messages", [])
        last_human_idx = _find_latest_human_index(messages)
        question = _extract_message_text(messages[last_human_idx])
        if not question:
            raise ValueError("Latest HumanMessage must not be blank.")

        raw_summary = state.get("summary")
        summary = raw_summary.strip() if isinstance(raw_summary, str) else ""
        summarized_count = normalize_summarized_count(
            state.get("summarized_message_count", 0),
            upper_bound=last_human_idx,
        )
        recent_history = _format_recent_history(messages[summarized_count:last_human_idx])
        router_messages = build_intent_router_messages(
            latest_question=question,
            recent_history=recent_history,
            conversation_summary=summary,
        )
        raw_result = _get_router_runnable().invoke(router_messages, config=config)
        resolved_intent = _parse_intent_classification(raw_result)

        resolved_thread_id = _extract_configurable_str(
            config, "thread_id"
        ) or _normalize_optional_str(state.get("thread_id"))
        resolved_customer_id = _extract_configurable_str(
            config, "customer_id"
        ) or _normalize_optional_str(state.get("customer_id"))

        update: AgentState = {
            "intent": resolved_intent.value,
            "retrieved_docs": [],
            "final_response": "",
            "ticket_code": None,
            "sources": [],
        }
        if resolved_thread_id is not None:
            update["thread_id"] = resolved_thread_id
        if resolved_customer_id is not None:
            update["customer_id"] = resolved_customer_id
        return update

    def rag_answer(state: AgentState, config: RunnableConfig) -> AgentState:
        messages = state.get("messages", [])
        last_human_idx = _find_latest_human_index(messages)
        question = _extract_message_text(messages[last_human_idx])
        if not question:
            raise ValueError("Latest HumanMessage must not be blank.")

        rag_result = rag_service.answer(question, config=config)
        retrieved_docs: list[dict[str, Any]] = [
            {
                "content": chunk.content,
                "metadata": dict(chunk.chunk_metadata),
                "similarity": float(chunk.similarity),
            }
            for chunk in rag_result.retrieved_chunks
        ]
        return {
            "messages": [AIMessage(content=rag_result.answer)],
            "retrieved_docs": retrieved_docs,
            "final_response": rag_result.answer,
            "ticket_code": None,
            "sources": list(rag_result.sources),
        }

    def support_agent(state: AgentState, config: RunnableConfig) -> AgentState:
        messages = state.get("messages", [])
        last_human_idx = _find_latest_human_index(messages)
        tool_rounds = sum(
            1
            for msg in messages[last_human_idx + 1 :]
            if isinstance(msg, AIMessage) and bool(msg.tool_calls)
        )
        raw_summary = state.get("summary")
        summary = raw_summary.strip() if isinstance(raw_summary, str) else ""
        summarized_count = normalize_summarized_count(
            state.get("summarized_message_count", 0),
            upper_bound=last_human_idx,
        )
        conversation = _trim_agent_conversation(
            messages[summarized_count:],
            max_messages=max_context_messages,
            max_chars=max_context_chars,
        )
        system_prompt = build_support_agent_system_prompt(
            intent=state.get("intent"),
            conversation_summary=summary,
        )

        if tool_rounds < max_tool_iterations:
            system_msg = SystemMessage(content=system_prompt)
            raw_response = _get_agent_runnable().invoke(
                [system_msg, *conversation],
                config=config,
            )
            ai_msg = (
                raw_response
                if isinstance(raw_response, AIMessage)
                else AIMessage(content=_extract_message_text(raw_response))
            )
            if not ai_msg.tool_calls:
                ai_msg = _gate_final_agent_message(
                    ai_msg,
                    messages=messages,
                    last_human_idx=last_human_idx,
                )
                if not _extract_message_text(ai_msg):
                    ai_msg = AIMessage(content=AGENT_SYNTHESIS_FALLBACK_RESPONSE)
            return {"messages": [ai_msg]}

        synthesis_prompt = (
            f"{system_prompt}\n\n"
            "You have reached the maximum number of tool calls for this turn. "
            "Do not call any additional tools. Summarize the tool results gathered "
            "so far in a clear final response to the customer."
        )
        system_msg = SystemMessage(content=synthesis_prompt)
        raw_response = _get_synthesis_runnable().invoke(
            [system_msg, *conversation],
            config=config,
        )
        verified_ticket_code, _ = _inspect_turn_ticket_tools(
            messages,
            last_human_idx=last_human_idx,
        )
        blank_fallback = (
            _format_verified_ticket_confirmation(verified_ticket_code)
            if verified_ticket_code is not None
            else AGENT_SYNTHESIS_FALLBACK_RESPONSE
        )
        if isinstance(raw_response, AIMessage) and not raw_response.tool_calls:
            text = _extract_message_text(raw_response)
            ai_msg = raw_response if text else AIMessage(content=blank_fallback)
        else:
            text = _extract_message_text(raw_response)
            ai_msg = AIMessage(content=text or blank_fallback)
        ai_msg = _gate_final_agent_message(
            ai_msg,
            messages=messages,
            last_human_idx=last_human_idx,
        )
        return {"messages": [ai_msg]}

    tool_node = ToolNode(tools)

    def run_tools(state: AgentState, config: RunnableConfig) -> AgentState:
        messages = state.get("messages", [])
        if not messages:
            return cast(AgentState, tool_node.invoke(state, config=config))

        last_msg = messages[-1]
        if not isinstance(last_msg, AIMessage) or not last_msg.tool_calls:
            return cast(AgentState, tool_node.invoke(state, config=config))

        last_human_idx = _find_latest_human_index(messages)
        current_ticket_code, _ = _inspect_turn_ticket_tools(
            messages,
            last_human_idx=last_human_idx,
        )
        ticket_call_count = sum(
            1 for tc in last_msg.tool_calls if tc.get("name") == "create_support_ticket"
        )
        if current_ticket_code is None and ticket_call_count <= 1:
            return cast(AgentState, tool_node.invoke(state, config=config))

        emitted: list[AnyMessage] = []
        for tc in last_msg.tool_calls:
            if tc.get("name") == "create_support_ticket" and current_ticket_code is not None:
                emitted.append(
                    ToolMessage(
                        content=json.dumps(
                            {
                                "status": "ok",
                                "ticket_code": current_ticket_code,
                                "duplicate": True,
                                "message": (
                                    f"Support ticket {current_ticket_code} was already created "
                                    "in this turn; reusing existing ticket."
                                ),
                            },
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                        name="create_support_ticket",
                        tool_call_id=str(tc.get("id", "")),
                    )
                )
                continue

            single_call_msg = AIMessage(content="", tool_calls=[tc])
            single_result = tool_node.invoke({"messages": [single_call_msg]}, config=config)
            single_messages = (
                single_result.get("messages", []) if isinstance(single_result, Mapping) else []
            )
            single_name_map = _build_tool_call_name_map([single_call_msg])
            for result_msg in single_messages:
                emitted.append(result_msg)
                if isinstance(result_msg, ToolMessage) and current_ticket_code is None:
                    is_ticket_tool, code = _extract_verified_ticket_code_from_tool_message(
                        result_msg,
                        single_name_map,
                    )
                    if is_ticket_tool and code is not None:
                        current_ticket_code = code

        return {"messages": emitted}

    def route_support_agent(state: AgentState) -> Literal["tools", "format_response"]:
        if tools_condition(cast(dict[str, Any], state)) == "tools":
            return "tools"
        return "format_response"

    def fallback_response(state: AgentState) -> AgentState:
        _ = state
        return {
            "messages": [AIMessage(content=OUT_OF_SCOPE_FALLBACK_RESPONSE)],
            "retrieved_docs": [],
            "final_response": OUT_OF_SCOPE_FALLBACK_RESPONSE,
            "ticket_code": None,
            "sources": [],
        }

    def format_response(state: AgentState, config: RunnableConfig) -> AgentState:
        messages = state.get("messages", [])
        last_human_idx = _find_latest_human_index(messages)
        tool_ticket_code, tool_sources, tool_docs = extract_turn_tool_artifacts(messages)

        merged_sources = _dedupe_strings([*state.get("sources", []), *tool_sources])
        ticket_code = tool_ticket_code if tool_ticket_code is not None else state.get("ticket_code")
        existing_docs = state.get("retrieved_docs") or []
        retrieved_docs = list(existing_docs) if existing_docs else list(tool_docs)

        has_non_empty_final_ai = False
        latest_ai_text = ""
        for msg in reversed(messages[last_human_idx + 1 :]):
            if isinstance(msg, AIMessage) and not msg.tool_calls:
                candidate = _extract_message_text(msg)
                if candidate:
                    has_non_empty_final_ai = True
                    latest_ai_text = candidate
                    break

        state_answer = str(state.get("final_response", "")).strip()
        resolved_answer = state_answer or latest_ai_text
        appended_messages: list[AnyMessage] = []
        if not resolved_answer:
            resolved_answer = (
                _format_verified_ticket_confirmation(ticket_code)
                if ticket_code is not None
                else AGENT_SYNTHESIS_FALLBACK_RESPONSE
            )
            if not has_non_empty_final_ai:
                appended_messages.append(AIMessage(content=resolved_answer))

        resolved_thread_id = (
            _extract_configurable_str(config, "thread_id")
            or _normalize_optional_str(state.get("thread_id"))
            or "default-thread"
        )
        raw_intent = str(state.get("intent", IntentType.OUT_OF_SCOPE.value)).strip().lower()
        try:
            resolved_intent = IntentType(raw_intent)
        except ValueError:
            resolved_intent = IntentType.OUT_OF_SCOPE

        validated = ChatResponse(
            thread_id=resolved_thread_id,
            intent=resolved_intent,
            answer=resolved_answer,
            ticket_code=ticket_code,
            sources=merged_sources,
        )

        update: AgentState = {
            "intent": validated.intent.value,
            "final_response": validated.answer,
            "ticket_code": validated.ticket_code,
            "sources": list(validated.sources),
            "retrieved_docs": retrieved_docs,
        }
        if appended_messages:
            update["messages"] = appended_messages
        return update

    builder = StateGraph(AgentState)
    builder.add_node("summarize_conversation", summarize_conversation)
    builder.add_node("classify_intent", classify_intent)
    builder.add_node("rag_answer", rag_answer)
    builder.add_node("support_agent", support_agent)
    builder.add_node("tools", run_tools)
    builder.add_node("fallback_response", fallback_response)
    builder.add_node("format_response", format_response)

    builder.add_edge(START, "summarize_conversation")
    builder.add_edge("summarize_conversation", "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        route_by_intent,
        {
            "rag_answer": "rag_answer",
            "support_agent": "support_agent",
            "fallback_response": "fallback_response",
        },
    )
    builder.add_edge("rag_answer", "format_response")
    builder.add_conditional_edges(
        "support_agent",
        route_support_agent,
        {
            "tools": "tools",
            "format_response": "format_response",
        },
    )
    builder.add_edge("tools", "support_agent")
    builder.add_edge("fallback_response", "format_response")
    builder.add_edge("format_response", END)

    return builder.compile(checkpointer=checkpointer)
