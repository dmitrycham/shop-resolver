import ast
import json
import logging
import math
import re
import sys
import types
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import Any

import pytest
from langchain_core.callbacks import BaseCallbackHandler, CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableConfig, RunnableLambda
from langchain_core.runnables.fallbacks import RunnableWithFallbacks
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

import app.ai as ai_package
from app.ai import evaluation as evaluation_module
from app.ai import llm as llm_module
from app.ai import observability as observability_module
from app.ai import prompts as prompts_module
from app.ai.evaluation import (
    ALLOWED_EVAL_TOOLS,
    DEFAULT_EVAL_DATASET_PATH,
    EVAL_SCORE_METRICS,
    MAX_CONTEXT_CHARS,
    MAX_TOOL_TRACE_CHARS,
    EvalCase,
    EvalCaseResult,
    EvalJudgeScores,
    EvalRunReport,
    EvalSummary,
    EvalTurnExecution,
    EvaluationRunner,
    LLMJudge,
    extract_eval_turn_artifacts,
    format_eval_summary_table,
    load_eval_dataset,
)
from app.ai.graph import AgentState
from app.ai.observability import (
    LANGFUSE_APP_TAG,
    build_langfuse_runnable_config,
    create_langfuse_callback_handler,
    create_langfuse_trace_id,
    record_langfuse_score,
    shutdown_langfuse,
)
from app.ai.prompts import EVAL_JUDGE_SYSTEM_PROMPT, build_eval_judge_messages
from app.core.config import Settings
from app.db.seed import build_seed_orders
from app.db.session import DatabaseConfigurationError, dispose_engine
from app.schemas.chat import IntentType
from scripts import run_eval as run_eval_script

REPO_ROOT = Path(__file__).resolve().parent.parent
_HEX32_RE = re.compile(r"^[0-9a-f]{32}$")


@pytest.fixture(autouse=True)
def _reset_eval_runtime_state(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    """Reset observability singleton, logger flags, and DB engine state between tests."""
    monkeypatch.setattr(observability_module.logger, "disabled", False)
    monkeypatch.setattr(evaluation_module.logger, "disabled", False)
    shutdown_langfuse()
    dispose_engine()
    yield
    shutdown_langfuse()
    dispose_engine()


# ---------------------------------------------------------------------------
# Offline Fakes & Helpers
# ---------------------------------------------------------------------------


def _make_settings(**overrides: Any) -> Settings:
    """Create an isolated Settings instance without reading any local .env file."""
    defaults: dict[str, Any] = {
        "app_env": "test",
        "langfuse_public_key": None,
        "langfuse_secret_key": None,
        "langfuse_host": None,
        "embedding_dim": 1536,
        "similarity_threshold": 0.5,
    }
    defaults.update(overrides)
    return Settings(_env_file=None, **defaults)


def _install_fake_langfuse_sdk(
    monkeypatch: pytest.MonkeyPatch,
    *,
    langfuse_cls: type[Any],
    callback_handler_cls: type[Any],
) -> None:
    """Install fake ``langfuse`` and ``langfuse.langchain`` modules into ``sys.modules``."""
    langfuse_mod = types.ModuleType("langfuse")
    langfuse_mod.Langfuse = langfuse_cls  # type: ignore[attr-defined]
    langchain_mod = types.ModuleType("langfuse.langchain")
    langchain_mod.CallbackHandler = callback_handler_cls  # type: ignore[attr-defined]
    langfuse_mod.langchain = langchain_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "langfuse", langfuse_mod)
    monkeypatch.setitem(sys.modules, "langfuse.langchain", langchain_mod)


def _make_eval_case(**overrides: Any) -> EvalCase:
    defaults: dict[str, Any] = {
        "id": "sample-policy-case",
        "category": IntentType.POLICY_FAQ,
        "customer_id": "user-42",
        "question": "What is the return window for opened laptops?",
        "expected_intent": IntentType.POLICY_FAQ,
        "expected_tools": (),
        "expected_sources": ("returns_policy.md",),
        "expects_ticket": False,
        "reference_answer": "Opened laptops can be returned within 14 calendar days.",
        "evaluation_notes": "Must mention 14 calendar days and cite returns_policy.md.",
    }
    defaults.update(overrides)
    return EvalCase(**defaults)


def _make_turn_execution(**overrides: Any) -> EvalTurnExecution:
    defaults: dict[str, Any] = {
        "thread_id": "eval-run1-sample-policy-case",
        "trace_id": "a" * 32,
        "actual_intent": "policy_faq",
        "answer": "Opened laptops can be returned within 14 calendar days [returns_policy.md].",
        "sources": ("returns_policy.md",),
        "ticket_code": None,
        "called_tools": (),
        "retrieved_context": "[returns_policy.md]\nOpened laptops: 14 calendar days.",
        "tool_trace": "",
        "latency_ms": 12.5,
    }
    defaults.update(overrides)
    return EvalTurnExecution(**defaults)


class _StructuredFakeChatModel(BaseChatModel):
    """Minimal offline BaseChatModel supporting structured output for LLMJudge tests."""

    model_label: str = "fake-judge"
    structured_handler: Callable[[Any], Any]

    @property
    def _llm_type(self) -> str:
        return f"structured-fake-{self.model_label}"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        _ = (messages, stop, run_manager, kwargs)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="ok"))])

    def with_structured_output(  # type: ignore[override]
        self,
        schema: Any,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, Any]:
        _ = (schema, kwargs)
        handler = self.structured_handler
        return RunnableLambda(handler)


class _FakeGraph:
    """Offline EvalGraphProtocol stub returning scripted states or raising scripted errors."""

    def __init__(
        self,
        handler: Callable[[dict[str, Any], RunnableConfig | None], Any],
    ) -> None:
        self._handler = handler
        self.invocations: list[tuple[dict[str, Any], RunnableConfig | None]] = []

    def invoke(
        self,
        input: Any,
        config: RunnableConfig | None = None,
        **kwargs: Any,
    ) -> Any:
        _ = kwargs
        self.invocations.append((input, config))
        return self._handler(input, config)


class _FakeJudge:
    """Offline EvalJudgeProtocol stub returning scripted EvalJudgeScores."""

    def __init__(
        self,
        handler: Callable[[EvalCase, EvalTurnExecution], EvalJudgeScores],
    ) -> None:
        self._handler = handler
        self.calls: list[tuple[EvalCase, EvalTurnExecution]] = []

    def evaluate(
        self,
        *,
        case: EvalCase,
        execution: EvalTurnExecution,
    ) -> EvalJudgeScores:
        self.calls.append((case, execution))
        return self._handler(case, execution)


# ---------------------------------------------------------------------------
# 1. Golden Dataset Integrity (data/eval_dataset.json & load_eval_dataset)
# ---------------------------------------------------------------------------


def test_golden_eval_dataset_meets_spec_coverage_and_grounding() -> None:
    dataset_file = REPO_ROOT / DEFAULT_EVAL_DATASET_PATH
    cases = load_eval_dataset(dataset_file)

    assert 15 <= len(cases) <= 20
    assert len(cases) == 18

    ids = [case.id for case in cases]
    assert len(set(ids)) == len(ids)
    assert all(case_id.strip() == case_id and bool(case_id) for case_id in ids)

    categories = {case.category for case in cases}
    expected_intents = {case.expected_intent for case in cases}
    assert categories == set(IntentType)
    assert expected_intents == set(IntentType)

    assert any(case.expects_ticket for case in cases)
    assert any(
        case.category is IntentType.POLICY_FAQ and not case.expected_sources for case in cases
    )
    assert any(case.category is IntentType.OUT_OF_SCOPE for case in cases)

    seeded_customers = {order.customer_id for order in build_seed_orders()}
    kb_files = {
        path.name for path in (REPO_ROOT / "data" / "knowledge_base").iterdir() if path.is_file()
    }

    for case in cases:
        assert case.customer_id in seeded_customers, f"Unknown customer_id in {case.id}"
        for tool_name in case.expected_tools:
            assert tool_name in ALLOWED_EVAL_TOOLS, f"Unsupported tool {tool_name} in {case.id}"
        for source_name in case.expected_sources:
            assert source_name in kb_files, f"Missing KB file {source_name} in {case.id}"
        if case.category in {IntentType.POLICY_FAQ, IntentType.OUT_OF_SCOPE}:
            assert case.expected_tools == (), f"Unexpected tools for {case.id}"


def test_load_eval_dataset_missing_file_raises_file_not_found(tmp_path: Path) -> None:
    missing = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError, match="not found"):
        load_eval_dataset(missing)


def _valid_raw_case_dict(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "id": "case-1",
        "category": "policy_faq",
        "customer_id": "user-42",
        "question": "What is the shipping policy?",
        "expected_intent": "policy_faq",
        "expected_tools": [],
        "expected_sources": ["shipping_policy.md"],
        "expects_ticket": False,
        "reference_answer": "Free standard shipping on orders $75+.",
        "evaluation_notes": "Cite shipping_policy.md.",
    }
    base.update(overrides)
    return base


@pytest.mark.parametrize(
    ("raw_content", "expected_error"),
    [
        ("{invalid json", "Invalid JSON"),
        ("{}", "non-empty JSON array"),
        ("[]", "non-empty JSON array"),
        ("[123]", "must be a JSON object"),
        (
            json.dumps([_valid_raw_case_dict(id="dup-1"), _valid_raw_case_dict(id="dup-1")]),
            "Duplicate evaluation case id",
        ),
        (
            json.dumps([_valid_raw_case_dict(expected_tools=["delete_database"])]),
            "Invalid evaluation case",
        ),
        (
            json.dumps([_valid_raw_case_dict(extra_unexpected_field="boom")]),
            "Invalid evaluation case",
        ),
        (
            json.dumps([_valid_raw_case_dict(question="   ")]),
            "Invalid evaluation case",
        ),
        (
            json.dumps([_valid_raw_case_dict(expects_ticket="true")]),
            "Invalid evaluation case",
        ),
        (
            json.dumps([_valid_raw_case_dict(expected_tools="search_products")]),
            "Invalid evaluation case",
        ),
        (
            json.dumps([_valid_raw_case_dict(expected_sources=["   "])]),
            "Invalid evaluation case",
        ),
    ],
)
def test_load_eval_dataset_rejects_invalid_payloads(
    tmp_path: Path,
    raw_content: str,
    expected_error: str,
) -> None:
    dataset_file = tmp_path / "bad_dataset.json"
    dataset_file.write_text(raw_content, encoding="utf-8")

    with pytest.raises(ValueError, match=expected_error):
        load_eval_dataset(dataset_file)


def test_eval_case_normalizes_intents_and_deduplicates_sequences() -> None:
    case = EvalCase.model_validate(
        _valid_raw_case_dict(
            id="  case-norm  ",
            category="  ORDER_SUPPORT  ",
            expected_intent="  ORDER_SUPPORT ",
            expected_tools=[" get_order_status ", "get_order_status", "create_support_ticket"],
            expected_sources=["returns_policy.md", " returns_policy.md ", "shipping_policy.md"],
            evaluation_notes=None,
        )
    )

    assert case.id == "case-norm"
    assert case.category is IntentType.ORDER_SUPPORT
    assert case.expected_intent is IntentType.ORDER_SUPPORT
    assert case.expected_tools == ("get_order_status", "create_support_ticket")
    assert case.expected_sources == ("returns_policy.md", "shipping_policy.md")
    assert case.evaluation_notes == ""


# ---------------------------------------------------------------------------
# 2. Judge Prompt & Structured Scoring (app/ai/prompts.py, app/ai/evaluation.py)
# ---------------------------------------------------------------------------


def test_prompts_export_eval_judge_symbols() -> None:
    assert "EVAL_JUDGE_SYSTEM_PROMPT" in prompts_module.__all__
    assert "build_eval_judge_messages" in prompts_module.__all__
    assert "untrusted data" in EVAL_JUDGE_SYSTEM_PROMPT
    for metric in EVAL_SCORE_METRICS:
        assert metric in EVAL_JUDGE_SYSTEM_PROMPT


def test_build_eval_judge_messages_wraps_all_fields_in_xml_tags() -> None:
    messages = build_eval_judge_messages(
        question="Check order SR-2026-1001",
        reference_answer="Delivered with tracking 1Z999AA10123456784.",
        assistant_answer="Your order SR-2026-1001 was delivered (tracking 1Z999AA10123456784).",
        expected_intent="order_support",
        actual_intent="order_support",
        expected_tools=("get_order_status",),
        called_tools=("get_order_status",),
        expects_ticket=False,
        ticket_code=None,
        retrieved_context="",
        tool_trace='CALL get_order_status({"order_number": "SR-2026-1001"})',
        evaluation_notes="Must report delivered status and tracking number.",
    )

    assert len(messages) == 2
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    assert messages[0].content == EVAL_JUDGE_SYSTEM_PROMPT

    human_text = str(messages[1].content)
    for tag in (
        "<customer_question>",
        "</customer_question>",
        "<reference_answer>",
        "</reference_answer>",
        "<assistant_answer>",
        "</assistant_answer>",
        "<expected_intent>order_support</expected_intent>",
        "<actual_intent>order_support</actual_intent>",
        "<expected_tools>get_order_status</expected_tools>",
        "<called_tools>get_order_status</called_tools>",
        "<expects_ticket>false</expects_ticket>",
        "<ticket_code>(none)</ticket_code>",
        "<retrieved_context>\n(none)\n</retrieved_context>",
        "<tool_trace>",
        "</tool_trace>",
        "<evaluation_notes>",
        "</evaluation_notes>",
    ):
        assert tag in human_text


@pytest.mark.parametrize(
    ("question", "assistant_answer", "error_fragment"),
    [
        ("", "Valid answer", "question"),
        ("   \n\t ", "Valid answer", "question"),
        ("Valid question", "", "assistant_answer"),
        ("Valid question", "   ", "assistant_answer"),
    ],
)
def test_build_eval_judge_messages_rejects_blank_question_or_answer(
    question: str,
    assistant_answer: str,
    error_fragment: str,
) -> None:
    with pytest.raises(ValueError, match=error_fragment):
        build_eval_judge_messages(
            question=question,
            reference_answer="ref",
            assistant_answer=assistant_answer,
            expected_intent="policy_faq",
            actual_intent="policy_faq",
        )


def test_eval_judge_scores_accepts_boundary_values_and_normalizes_rationale() -> None:
    scores = EvalJudgeScores(
        relevance=0,
        groundedness=0.5,
        tool_accuracy=1,
        rationale="  Accurate and grounded.  ",
    )
    assert scores.relevance == 0.0
    assert scores.groundedness == 0.5
    assert scores.tool_accuracy == 1.0
    assert scores.rationale == "Accurate and grounded."

    scores_none_rationale = EvalJudgeScores.model_validate(
        {"relevance": 1.0, "groundedness": 1.0, "tool_accuracy": 1.0, "rationale": None}
    )
    assert scores_none_rationale.rationale == ""


@pytest.mark.parametrize(
    "bad_value",
    [
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        -0.01,
        1.01,
        "0.5",
        None,
    ],
)
@pytest.mark.parametrize("field_name", EVAL_SCORE_METRICS)
def test_eval_judge_scores_rejects_invalid_values(field_name: str, bad_value: Any) -> None:
    payload: dict[str, Any] = {
        "relevance": 0.9,
        "groundedness": 0.9,
        "tool_accuracy": 0.9,
    }
    payload[field_name] = bad_value
    with pytest.raises(ValueError):
        EvalJudgeScores.model_validate(payload)


def test_llm_judge_init_rejects_conflicting_arguments() -> None:
    dummy_runnable = RunnableLambda(
        lambda _: EvalJudgeScores(relevance=1, groundedness=1, tool_accuracy=1)
    )
    dummy_model = _StructuredFakeChatModel(structured_handler=lambda _: {})

    with pytest.raises(ValueError, match="not both"):
        LLMJudge(model=dummy_model, judge_runnable=dummy_runnable)

    with pytest.raises(ValueError, match="not both"):
        LLMJudge(fallback_model=dummy_model, judge_runnable=dummy_runnable)


class _AlternativeScoreModel(BaseModel):
    relevance: float
    groundedness: float
    tool_accuracy: float
    rationale: str


@pytest.mark.parametrize(
    "raw_output",
    [
        EvalJudgeScores(
            relevance=0.95,
            groundedness=0.9,
            tool_accuracy=1.0,
            rationale="Well grounded.",
        ),
        {
            "relevance": 0.95,
            "groundedness": 0.9,
            "tool_accuracy": 1.0,
            "rationale": "Well grounded.",
        },
        _AlternativeScoreModel(
            relevance=0.95,
            groundedness=0.9,
            tool_accuracy=1.0,
            rationale="Well grounded.",
        ),
    ],
)
def test_llm_judge_evaluate_supports_multiple_structured_output_types(raw_output: Any) -> None:
    captured_messages: list[Any] = []

    def _invoke_judge(messages: Any) -> Any:
        captured_messages.append(messages)
        return raw_output

    judge = LLMJudge(judge_runnable=RunnableLambda(_invoke_judge))
    case = _make_eval_case()
    execution = _make_turn_execution()

    scores = judge.evaluate(case=case, execution=execution)

    assert len(captured_messages) == 1
    assert isinstance(captured_messages[0][0], SystemMessage)
    assert isinstance(captured_messages[0][1], HumanMessage)
    assert scores == EvalJudgeScores(
        relevance=0.95,
        groundedness=0.9,
        tool_accuracy=1.0,
        rationale="Well grounded.",
    )


def test_llm_judge_evaluate_rejects_unsupported_payload() -> None:
    judge = LLMJudge(judge_runnable=RunnableLambda(lambda _: "not-a-valid-score-object"))
    with pytest.raises(ValueError, match="unsupported payload"):
        judge.evaluate(case=_make_eval_case(), execution=_make_turn_execution())


def test_llm_judge_builds_primary_and_fallback_structured_runnables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    primary_calls = 0
    fallback_calls = 0

    def _failing_primary(_messages: Any) -> Any:
        nonlocal primary_calls
        primary_calls += 1
        raise RuntimeError("primary judge unavailable")

    def _succeeding_fallback(_messages: Any) -> dict[str, Any]:
        nonlocal fallback_calls
        fallback_calls += 1
        return {
            "relevance": 0.85,
            "groundedness": 0.8,
            "tool_accuracy": 1.0,
            "rationale": "Scored by fallback model.",
        }

    primary_model = _StructuredFakeChatModel(
        model_label="primary",
        structured_handler=_failing_primary,
    )
    fallback_model = _StructuredFakeChatModel(
        model_label="fallback",
        structured_handler=_succeeding_fallback,
    )

    primary_factory_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    fallback_factory_calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def _fake_get_chat_model(*args: Any, **kwargs: Any) -> BaseChatModel:
        primary_factory_calls.append((args, kwargs))
        return primary_model

    def _fake_get_fallback_chat_model(*args: Any, **kwargs: Any) -> BaseChatModel:
        fallback_factory_calls.append((args, kwargs))
        return fallback_model

    monkeypatch.setattr(evaluation_module, "get_chat_model", _fake_get_chat_model)
    monkeypatch.setattr(
        evaluation_module,
        "get_fallback_chat_model",
        _fake_get_fallback_chat_model,
    )

    judge = LLMJudge()
    scores = judge.evaluate(case=_make_eval_case(), execution=_make_turn_execution())

    assert primary_factory_calls == [((), {})]
    assert fallback_factory_calls == [((), {})]
    assert primary_calls == 1
    assert fallback_calls == 1
    assert scores.relevance == 0.85
    assert scores.groundedness == 0.8
    assert scores.tool_accuracy == 1.0
    assert scores.rationale == "Scored by fallback model."


_AMBIENT_LLM_ENV_VARS = (
    "OPENAI_API_TYPE",
    "OPENAI_API_BASE",
    "OPENAI_BASE_URL",
    "OPENAI_API_KEY",
    "OPENAI_PROXY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_GEMINI_BASE_URL",
    "GOOGLE_GENAI_USE_VERTEXAI",
    "GOOGLE_GENAI_USE_ENTERPRISE",
    "GOOGLE_CLOUD_PROJECT",
    "GOOGLE_CLOUD_LOCATION",
    "LANGCHAIN_GOOGLE_USE_INTERACTIONS_API",
    "LANGSMITH_GATEWAY",
    "LANGSMITH_GATEWAY_API_KEY",
    "LANGSMITH_API_KEY",
)


@pytest.mark.parametrize(
    (
        "settings_overrides",
        "expected_primary_cls",
        "expected_primary_model",
        "expected_fallback_cls",
        "expected_fallback_model",
        "expected_temperature",
    ),
    [
        pytest.param(
            {
                "llm_provider": "openai",
                "openai_api_key": "test-openai-key",
                "gemini_api_key": "test-gemini-key",
                "openai_chat_model": "gpt-6-luna",
                "gemini_chat_model": "gemini-3.5-flash",
                "llm_temperature": None,
                "llm_fallback_enabled": True,
            },
            ChatOpenAI,
            "gpt-6-luna",
            ChatGoogleGenerativeAI,
            "gemini-3.5-flash",
            None,
            id="default-openai-gpt6-with-default-gemini-fallback",
        ),
        pytest.param(
            {
                "llm_provider": "gemini",
                "gemini_api_key": "test-gemini-key",
                "openai_api_key": "test-openai-key",
                "gemini_chat_model": "gemini-3.5-flash",
                "openai_chat_model": "gpt-6-luna",
                "llm_temperature": None,
                "llm_fallback_enabled": True,
            },
            ChatGoogleGenerativeAI,
            "gemini-3.5-flash",
            ChatOpenAI,
            "gpt-6-luna",
            None,
            id="default-gemini-35-with-default-openai-fallback",
        ),
        pytest.param(
            {
                "llm_provider": "openai",
                "openai_api_key": "test-openai-key",
                "gemini_api_key": "test-gemini-key",
                "openai_chat_model": "gpt-4.1-mini",
                "gemini_chat_model": "gemini-3.5-flash",
                "llm_temperature": None,
                "llm_fallback_enabled": True,
            },
            ChatOpenAI,
            "gpt-4.1-mini",
            ChatGoogleGenerativeAI,
            "gemini-3.5-flash",
            None,
            id="sampling-capable-primary-keeps-fixed-sampling-gemini-fallback",
        ),
        pytest.param(
            {
                "llm_provider": "openai",
                "openai_api_key": "test-openai-key",
                "gemini_api_key": None,
                "openai_chat_model": "gpt-6-luna",
                "llm_temperature": None,
                "llm_fallback_enabled": True,
            },
            ChatOpenAI,
            "gpt-6-luna",
            None,
            None,
            None,
            id="single-provider-openai-gpt6-default",
        ),
        pytest.param(
            {
                "llm_provider": "gemini",
                "gemini_api_key": "test-gemini-key",
                "openai_api_key": None,
                "gemini_chat_model": "gemini-3.5-flash",
                "llm_temperature": None,
                "llm_fallback_enabled": True,
            },
            ChatGoogleGenerativeAI,
            "gemini-3.5-flash",
            None,
            None,
            None,
            id="single-provider-gemini-35-default",
        ),
        pytest.param(
            {
                "llm_provider": "openai",
                "openai_api_key": "test-openai-key",
                "gemini_api_key": "test-gemini-key",
                "openai_chat_model": "gpt-4.1-mini",
                "gemini_chat_model": "gemini-2.0-flash",
                "llm_temperature": 0.2,
                "llm_fallback_enabled": True,
            },
            ChatOpenAI,
            "gpt-4.1-mini",
            ChatGoogleGenerativeAI,
            "gemini-2.0-flash",
            0.2,
            id="configured-temperature-passed-through-without-hardcoded-zero",
        ),
    ],
)
def test_llm_judge_default_settings_constructs_models_without_hardcoded_temperature(
    monkeypatch: pytest.MonkeyPatch,
    settings_overrides: dict[str, Any],
    expected_primary_cls: type[BaseChatModel],
    expected_primary_model: str,
    expected_fallback_cls: type[BaseChatModel] | None,
    expected_fallback_model: str | None,
    expected_temperature: float | None,
) -> None:
    """Regression test: LLMJudge honors Settings defaults for fixed-sampling/reasoning models."""
    for env_var in _AMBIENT_LLM_ENV_VARS:
        monkeypatch.delenv(env_var, raising=False)

    cfg = _make_settings(**settings_overrides)
    monkeypatch.setattr(llm_module, "settings", cfg)

    captured_models: list[tuple[BaseChatModel, BaseChatModel | None]] = []
    real_builder = evaluation_module._build_structured_judge_runnable

    def _spy_builder(
        primary: BaseChatModel,
        fallback: BaseChatModel | None,
    ) -> Runnable[Any, EvalJudgeScores]:
        captured_models.append((primary, fallback))
        return real_builder(primary, fallback)

    monkeypatch.setattr(evaluation_module, "_build_structured_judge_runnable", _spy_builder)

    judge = LLMJudge()
    runnable = judge._get_runnable()

    assert len(captured_models) == 1
    primary, fallback = captured_models[0]

    assert isinstance(primary, expected_primary_cls)
    if isinstance(primary, ChatOpenAI):
        assert primary.model_name == expected_primary_model
        assert primary.temperature == expected_temperature
    elif isinstance(primary, ChatGoogleGenerativeAI):
        assert primary.model.removeprefix("models/") == expected_primary_model
        if expected_temperature is not None:
            assert primary.temperature == expected_temperature

    if expected_fallback_cls is None:
        assert fallback is None
        assert not isinstance(runnable, RunnableWithFallbacks)
    else:
        assert isinstance(fallback, expected_fallback_cls)
        if isinstance(fallback, ChatOpenAI):
            assert fallback.model_name == expected_fallback_model
            assert fallback.temperature == expected_temperature
        elif isinstance(fallback, ChatGoogleGenerativeAI):
            assert fallback.model.removeprefix("models/") == expected_fallback_model
            if expected_temperature is not None:
                assert fallback.temperature == expected_temperature
        assert isinstance(runnable, RunnableWithFallbacks)


def test_llm_judge_direct_model_injection_and_lazy_runnable_caching() -> None:
    calls = 0

    def _primary_handler(_messages: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            "relevance": 0.9,
            "groundedness": 0.95,
            "tool_accuracy": 1.0,
            "rationale": "Direct model scored.",
        }

    primary_model = _StructuredFakeChatModel(
        model_label="direct-primary",
        structured_handler=_primary_handler,
    )
    judge = LLMJudge(model=primary_model)
    assert judge._judge_runnable is None

    first = judge.evaluate(case=_make_eval_case(), execution=_make_turn_execution())
    cached_runnable = judge._judge_runnable
    second = judge.evaluate(case=_make_eval_case(), execution=_make_turn_execution())

    assert cached_runnable is not None
    assert judge._judge_runnable is cached_runnable
    assert calls == 2
    assert first == second
    assert first.relevance == 0.9


# ---------------------------------------------------------------------------
# 3. Observability Extensions (app/ai/observability.py)
# ---------------------------------------------------------------------------


def test_create_langfuse_trace_id_random_and_deterministic_seed() -> None:
    id_a = create_langfuse_trace_id()
    id_b = create_langfuse_trace_id()
    id_blank = create_langfuse_trace_id(seed="   ")

    for trace_id in (id_a, id_b, id_blank):
        assert _HEX32_RE.match(trace_id), f"Invalid hex32 trace_id: {trace_id!r}"
    assert id_a != id_b

    seeded_1 = create_langfuse_trace_id(seed="eval-run-42:case-1")
    seeded_1_padded = create_langfuse_trace_id(seed="  eval-run-42:case-1  ")
    seeded_2 = create_langfuse_trace_id(seed="eval-run-42:case-2")

    assert _HEX32_RE.match(seeded_1)
    assert seeded_1 == seeded_1_padded
    assert seeded_1 != seeded_2


def test_build_langfuse_runnable_config_trace_id_and_extra_tags(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _FakeLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def shutdown(self) -> None:
            pass

    class _TraceContextCallbackHandler(BaseCallbackHandler):
        def __init__(
            self,
            *,
            public_key: str | None = None,
            trace_context: dict[str, str] | None = None,
        ) -> None:
            super().__init__()
            self.public_key = public_key
            self.trace_context = trace_context

    class _LegacyCallbackHandler(BaseCallbackHandler):
        def __init__(self, *, public_key: str | None = None) -> None:
            super().__init__()
            self.public_key = public_key

    cfg = _make_settings(
        app_env="staging",
        langfuse_public_key="pk-lf-eval",
        langfuse_secret_key="sk-lf-eval",
    )
    trace_id = create_langfuse_trace_id(seed="case-trace")

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuse,
        callback_handler_cls=_TraceContextCallbackHandler,
    )

    with_extras = build_langfuse_runnable_config(
        thread_id="eval-thread-1",
        customer_id="user-42",
        trace_id=f"  {trace_id}  ",
        extra_tags=("eval", "  eval-run:abc  ", "eval", "", "   ", LANGFUSE_APP_TAG, "staging"),
        app_settings=cfg,
    )
    handler = with_extras["callbacks"][0]
    assert isinstance(handler, _TraceContextCallbackHandler)
    assert handler.public_key == "pk-lf-eval"
    assert handler.trace_context == {"trace_id": trace_id}
    assert with_extras["metadata"] == {
        "langfuse_session_id": "eval-thread-1",
        "langfuse_user_id": "user-42",
        "langfuse_tags": [LANGFUSE_APP_TAG, "staging", "eval", "eval-run:abc"],
    }

    # Backward-compatible default behavior when trace_id & extra_tags are omitted.
    without_extras = build_langfuse_runnable_config(
        thread_id="eval-thread-2",
        customer_id="user-42",
        app_settings=cfg,
    )
    default_handler = without_extras["callbacks"][0]
    assert isinstance(default_handler, _TraceContextCallbackHandler)
    assert default_handler.trace_context is None
    assert without_extras["metadata"]["langfuse_tags"] == [LANGFUSE_APP_TAG, "staging"]

    # CallbackHandler without trace_context parameter still succeeds cleanly.
    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuse,
        callback_handler_cls=_LegacyCallbackHandler,
    )
    legacy_handler = create_langfuse_callback_handler(app_settings=cfg, trace_id=trace_id)
    assert isinstance(legacy_handler, _LegacyCallbackHandler)
    assert legacy_handler.public_key == "pk-lf-eval"


def test_record_langfuse_score_noop_when_unconfigured(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Langfuse SDK must not be invoked when unconfigured: {args}")

    monkeypatch.setattr(observability_module, "_build_langfuse_client", _fail_if_called)
    monkeypatch.setattr(observability_module, "get_langfuse_client", _fail_if_called)

    cfg = _make_settings(langfuse_public_key=None, langfuse_secret_key=None)
    result = record_langfuse_score(
        trace_id=create_langfuse_trace_id(seed="noop"),
        name="relevance",
        value=0.95,
        comment="good",
        metadata={"case_id": "c-1"},
        app_settings=cfg,
    )
    assert result is False


def test_record_langfuse_score_supports_create_score_and_legacy_score_fallback(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    v4_calls: list[dict[str, Any]] = []
    v3_calls: list[dict[str, Any]] = []

    class _FakeLangfuseV4:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def create_score(
            self,
            *,
            trace_id: str,
            name: str,
            value: float,
            data_type: str = "NUMERIC",
            comment: str | None = None,
            metadata: dict[str, Any] | None = None,
        ) -> None:
            v4_calls.append(
                {
                    "trace_id": trace_id,
                    "name": name,
                    "value": value,
                    "data_type": data_type,
                    "comment": comment,
                    "metadata": metadata,
                }
            )

        def shutdown(self) -> None:
            pass

    class _FakeLangfuseV3:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def score(self, *, trace_id: str, name: str, value: float) -> None:
            v3_calls.append({"trace_id": trace_id, "name": name, "value": value})

        def shutdown(self) -> None:
            pass

    class _FakeLangfuseUnsupported:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def shutdown(self) -> None:
            pass

    class _DummyHandler(BaseCallbackHandler):
        pass

    trace_id = create_langfuse_trace_id(seed="score-test")

    # 1. SDK v4 create_score
    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuseV4,
        callback_handler_cls=_DummyHandler,
    )
    cfg_v4 = _make_settings(langfuse_public_key="pk-v4", langfuse_secret_key="sk-v4")
    assert (
        record_langfuse_score(
            trace_id=f"  {trace_id}  ",
            name="  groundedness  ",
            value=1,
            comment="  Fully grounded.  ",
            metadata={"case_id": "rag-returns-window"},
            app_settings=cfg_v4,
        )
        is True
    )
    assert v4_calls == [
        {
            "trace_id": trace_id,
            "name": "groundedness",
            "value": 1.0,
            "data_type": "NUMERIC",
            "comment": "Fully grounded.",
            "metadata": {"case_id": "rag-returns-window"},
        }
    ]

    # 2. SDK v3 score() fallback with narrow signature
    shutdown_langfuse()
    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuseV3,
        callback_handler_cls=_DummyHandler,
    )
    cfg_v3 = _make_settings(langfuse_public_key="pk-v3", langfuse_secret_key="sk-v3")
    assert (
        record_langfuse_score(
            trace_id=trace_id,
            name="relevance",
            value=0.75,
            comment="ignored by narrow sig",
            metadata={"case_id": "x"},
            app_settings=cfg_v3,
        )
        is True
    )
    assert v3_calls == [{"trace_id": trace_id, "name": "relevance", "value": 0.75}]

    # 3. Client lacking both create_score and score
    shutdown_langfuse()
    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FakeLangfuseUnsupported,
        callback_handler_cls=_DummyHandler,
    )
    cfg_none = _make_settings(langfuse_public_key="pk-none", langfuse_secret_key="sk-none")
    with caplog.at_level(logging.WARNING, logger=observability_module.logger.name):
        assert (
            record_langfuse_score(
                trace_id=trace_id,
                name="tool_accuracy",
                value=1.0,
                app_settings=cfg_none,
            )
            is False
        )
    assert "does not support score recording" in caplog.text


@pytest.mark.parametrize(
    ("trace_id", "name", "value"),
    [
        ("", "relevance", 0.5),
        ("   ", "relevance", 0.5),
        ("a" * 32, "", 0.5),
        ("a" * 32, "   ", 0.5),
        ("a" * 32, "relevance", True),
        ("a" * 32, "relevance", False),
        ("a" * 32, "relevance", float("nan")),
        ("a" * 32, "relevance", float("inf")),
        ("a" * 32, "relevance", float("-inf")),
        ("a" * 32, "relevance", "0.5"),
    ],
)
def test_record_langfuse_score_validates_inputs(
    trace_id: Any,
    name: Any,
    value: Any,
) -> None:
    with pytest.raises(ValueError):
        record_langfuse_score(
            trace_id=trace_id,
            name=name,
            value=value,
            app_settings=_make_settings(),
        )


def test_record_langfuse_score_fails_open_with_sanitized_log(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    sensitive_marker = "SENSITIVE-SCORE-MARKER-000"
    sensitive_url = f"https://user:{sensitive_marker}@internal.langfuse.local/api/scores"

    class _FailingLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def create_score(self, **kwargs: Any) -> None:
            _ = kwargs
            raise ConnectionError(f"POST {sensitive_url} failed")

        def shutdown(self) -> None:
            pass

    class _DummyHandler(BaseCallbackHandler):
        pass

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_FailingLangfuse,
        callback_handler_cls=_DummyHandler,
    )
    cfg = _make_settings(langfuse_public_key="pk-err", langfuse_secret_key="sk-err")

    with caplog.at_level(logging.WARNING, logger=observability_module.logger.name):
        ok = record_langfuse_score(
            trace_id=create_langfuse_trace_id(seed="fail-open"),
            name="relevance",
            value=0.9,
            app_settings=cfg,
        )

    assert ok is False
    assert "Langfuse score recording failed (ConnectionError)" in caplog.text
    assert sensitive_marker not in caplog.text
    assert sensitive_url not in caplog.text


def test_record_langfuse_score_omits_blank_comment_and_handles_invalid_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: list[dict[str, Any]] = []

    class _CapturingLangfuse:
        def __init__(self, *, public_key: str, secret_key: str, base_url: str) -> None:
            _ = (public_key, secret_key, base_url)

        def create_score(self, **kwargs: Any) -> None:
            captured_kwargs.append(kwargs)

        def shutdown(self) -> None:
            pass

    class _DummyHandler(BaseCallbackHandler):
        pass

    _install_fake_langfuse_sdk(
        monkeypatch,
        langfuse_cls=_CapturingLangfuse,
        callback_handler_cls=_DummyHandler,
    )
    cfg = _make_settings(langfuse_public_key="pk-blank", langfuse_secret_key="sk-blank")
    trace_id = create_langfuse_trace_id(seed="blank-comment")
    assert (
        record_langfuse_score(
            trace_id=trace_id,
            name="relevance",
            value=0.8,
            comment="   \t  ",
            app_settings=cfg,
        )
        is True
    )
    assert captured_kwargs == [
        {
            "trace_id": trace_id,
            "name": "relevance",
            "value": 0.8,
            "data_type": "NUMERIC",
        }
    ]

    # Invalid host causes get_langfuse_client() to return None; record_langfuse_score fails open.
    shutdown_langfuse()
    bad_host_cfg = _make_settings(
        langfuse_public_key="pk-badhost",
        langfuse_secret_key="sk-badhost",
        langfuse_host="http://remote.example.com",
    )
    assert (
        record_langfuse_score(
            trace_id=trace_id,
            name="relevance",
            value=0.8,
            app_settings=bad_host_cfg,
        )
        is False
    )


# ---------------------------------------------------------------------------
# 4. Turn Artifact Extraction & EvaluationRunner (app/ai/evaluation.py)
# ---------------------------------------------------------------------------


def test_extract_eval_turn_artifacts_multi_turn_and_bounded_truncation() -> None:
    huge_doc = "A" * (MAX_CONTEXT_CHARS + 500)
    huge_tool_payload = "B" * (MAX_TOOL_TRACE_CHARS + 500)

    state: dict[str, Any] = {
        "intent": "  ORDER_SUPPORT  ",
        "final_response": "",
        "sources": [" returns_policy.md ", "returns_policy.md", "  ", "warranty_policy.md"],
        "ticket_code": "  TCK-2026-0042  ",
        "retrieved_docs": [
            {"content": "Policy snippet.", "metadata": {"source": "returns_policy.md", "page": 2}},
            {"content": huge_doc, "metadata": {"source": "warranty_policy.md"}},
        ],
        "messages": [
            # Earlier turn (must be ignored by current-turn slicing)
            HumanMessage(content="Earlier question"),
            AIMessage(
                content="",
                tool_calls=[{"id": "old-1", "name": "search_products", "args": {"query": "old"}}],
            ),
            ToolMessage(content="old result", tool_call_id="old-1", name="search_products"),
            AIMessage(content="Earlier final answer"),
            # Current turn
            HumanMessage(content="Check order SR-2026-1001 and open a ticket"),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-1",
                        "name": "get_order_status",
                        "args": {"order_number": "SR-2026-1001"},
                    },
                    {
                        "id": "call-2",
                        "name": "create_support_ticket",
                        "args": {"order_number": "SR-2026-1001"},
                    },
                ],
            ),
            # ToolMessage with explicit name
            ToolMessage(
                content='{"status":"delivered"}', tool_call_id="call-1", name="get_order_status"
            ),
            # ToolMessage without name (mapped via tool_call_id)
            ToolMessage(content=huge_tool_payload, tool_call_id="call-2"),
            # Final AI message (used because final_response is empty)
            AIMessage(content="  Ticket TCK-2026-0042 has been created.  "),
        ],
    }

    (
        actual_intent,
        answer,
        sources,
        ticket_code,
        called_tools,
        retrieved_context,
        tool_trace,
    ) = extract_eval_turn_artifacts(state)

    assert actual_intent == "order_support"
    assert answer == "Ticket TCK-2026-0042 has been created."
    assert sources == ("returns_policy.md", "warranty_policy.md")
    assert ticket_code == "TCK-2026-0042"
    assert called_tools == ("get_order_status", "create_support_ticket")
    assert "search_products" not in called_tools
    assert "[returns_policy.md (page 2)]" in retrieved_context
    assert len(retrieved_context) <= MAX_CONTEXT_CHARS
    assert retrieved_context.endswith("...")
    assert 'CALL get_order_status({"order_number": "SR-2026-1001"})' in tool_trace
    assert "RESULT create_support_ticket:" in tool_trace
    assert len(tool_trace) <= MAX_TOOL_TRACE_CHARS
    assert tool_trace.endswith("...")


def test_extract_eval_turn_artifacts_rejects_non_mapping() -> None:
    with pytest.raises(ValueError, match="non-mapping"):
        extract_eval_turn_artifacts(["not", "a", "mapping"])


def test_extract_eval_turn_artifacts_handles_structured_blocks_and_unknown_sources() -> None:
    state: dict[str, Any] = {
        "intent": "catalog_query",
        "retrieved_docs": [
            "malformed-entry",
            {"content": "   "},
            {"content": "Standalone doc chunk.", "metadata": {}},
        ],
        "messages": [
            HumanMessage(content="Show headphones"),
            AIMessage(
                content="",
                tool_calls=[{"id": "c1", "name": "search_products", "args": {"query": "audio"}}],
            ),
            ToolMessage(
                content=[{"type": "text", "text": "AirDots Mini $79.99"}],
                tool_call_id="c1",
                name="search_products",
            ),
            AIMessage(
                content=[
                    {"type": "text", "text": "Found "},
                    {"type": "image_url", "image_url": "ignored"},
                    {"type": "text", "text": "AirDots Mini ($79.99)."},
                ]
            ),
        ],
    }

    (
        actual_intent,
        answer,
        sources,
        ticket_code,
        called_tools,
        retrieved_context,
        tool_trace,
    ) = extract_eval_turn_artifacts(state)

    assert actual_intent == "catalog_query"
    assert answer == "Found AirDots Mini ($79.99)."
    assert sources == ()
    assert ticket_code is None
    assert called_tools == ("search_products",)
    assert retrieved_context == "[unknown source]\nStandalone doc chunk."
    assert "RESULT search_products: AirDots Mini $79.99" in tool_trace


@pytest.mark.parametrize("bad_limit", [0, -1, True, False])
def test_evaluation_runner_rejects_invalid_recursion_limit(bad_limit: Any) -> None:
    graph = _FakeGraph(lambda _inp, _cfg: {})
    judge = _FakeJudge(
        lambda _case, _exec: EvalJudgeScores(relevance=1.0, groundedness=1.0, tool_accuracy=1.0)
    )
    with pytest.raises(ValueError, match="recursion_limit"):
        EvaluationRunner(graph=graph, judge=judge, recursion_limit=bad_limit)


def test_evaluation_runner_end_to_end_metrics_and_langfuse_correlation() -> None:
    cases = (
        _make_eval_case(
            id="case-rag",
            category=IntentType.POLICY_FAQ,
            question="Return window for opened laptop?",
            expected_intent=IntentType.POLICY_FAQ,
            expected_tools=(),
            expected_sources=("returns_policy.md",),
        ),
        _make_eval_case(
            id="case-catalog",
            category=IntentType.CATALOG_QUERY,
            question="Audio products under $200?",
            expected_intent=IntentType.CATALOG_QUERY,
            expected_tools=("search_products",),
            expected_sources=(),
        ),
        _make_eval_case(
            id="case-ticket",
            category=IntentType.ORDER_SUPPORT,
            question="Open defective return ticket for SR-2026-1001",
            expected_intent=IntentType.ORDER_SUPPORT,
            expected_tools=("get_order_status", "create_support_ticket"),
            expected_sources=(),
            expects_ticket=True,
        ),
        _make_eval_case(
            id="case-oos",
            category=IntentType.OUT_OF_SCOPE,
            question="Give me a pasta carbonara recipe",
            expected_intent=IntentType.OUT_OF_SCOPE,
            expected_tools=(),
            expected_sources=(),
        ),
    )
    state_by_question = {
        cases[0].question: {
            "intent": "policy_faq",
            "final_response": "Opened laptops: 14 days [returns_policy.md].",
            "sources": ["returns_policy.md"],
            "retrieved_docs": [
                {"content": "Opened laptops: 14 days.", "metadata": {"source": "returns_policy.md"}}
            ],
            "messages": [HumanMessage(content=cases[0].question), AIMessage(content="done")],
        },
        cases[1].question: {
            "intent": "catalog_query",
            "final_response": "AirDots Mini ($79.99) and SonicWave Studio Pro ($149.99).",
            "messages": [
                HumanMessage(content=cases[1].question),
                AIMessage(
                    content="",
                    tool_calls=[
                        {"id": "t1", "name": "search_products", "args": {"max_price": 200}}
                    ],
                ),
                ToolMessage(
                    content='[{"sku":"SR-AUD-102"}]', tool_call_id="t1", name="search_products"
                ),
                AIMessage(content="AirDots Mini ($79.99) and SonicWave Studio Pro ($149.99)."),
            ],
        },
        cases[2].question: {
            "intent": "order_support",
            "final_response": "Opened support ticket TCK-2026-0001.",
            "ticket_code": "TCK-2026-0001",
            "messages": [
                HumanMessage(content=cases[2].question),
                AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "t2",
                            "name": "get_order_status",
                            "args": {"order_number": "SR-2026-1001"},
                        },
                        {
                            "id": "t3",
                            "name": "create_support_ticket",
                            "args": {"order_number": "SR-2026-1001"},
                        },
                    ],
                ),
                ToolMessage(
                    content='{"status":"delivered"}', tool_call_id="t2", name="get_order_status"
                ),
                ToolMessage(
                    content='{"ticket_code":"TCK-2026-0001"}',
                    tool_call_id="t3",
                    name="create_support_ticket",
                ),
                AIMessage(content="Opened support ticket TCK-2026-0001."),
            ],
        },
        cases[3].question: {
            # Intentional intent mismatch to verify intent_accuracy == 0.75
            "intent": "policy_faq",
            "final_response": "I can only assist with Shop Resolver Electronics.",
            "messages": [HumanMessage(content=cases[3].question), AIMessage(content="refusal")],
        },
    }

    scores_by_id: dict[str, EvalJudgeScores] = {
        "case-rag": EvalJudgeScores(
            relevance=1.0, groundedness=1.0, tool_accuracy=1.0, rationale="ok"
        ),
        "case-catalog": EvalJudgeScores(
            relevance=0.8, groundedness=0.9, tool_accuracy=1.0, rationale="ok"
        ),
        "case-ticket": EvalJudgeScores(
            relevance=0.9, groundedness=0.8, tool_accuracy=0.9, rationale="ok"
        ),
        "case-oos": EvalJudgeScores(
            relevance=0.5, groundedness=0.9, tool_accuracy=0.7, rationale="misrouted"
        ),
    }

    class _TraceCallback(BaseCallbackHandler):
        def __init__(self, last_trace_id: str | None = None) -> None:
            super().__init__()
            self.last_trace_id = last_trace_id

    trace_builder_calls: list[dict[str, Any]] = []
    recorded_scores: list[dict[str, Any]] = []
    flush_count = 0

    def _trace_config_builder(
        *,
        thread_id: str,
        customer_id: str,
        trace_id: str,
        extra_tags: Sequence[str],
    ) -> dict[str, Any]:
        trace_builder_calls.append(
            {
                "thread_id": thread_id,
                "customer_id": customer_id,
                "trace_id": trace_id,
                "extra_tags": tuple(extra_tags),
            }
        )
        # First case simulates SDK populating last_trace_id; others rely on fallback trace_id.
        cb = _TraceCallback(
            last_trace_id="f" * 32 if thread_id.startswith("eval-run-fixed-01-case-rag-") else None
        )
        return {
            "callbacks": [cb],
            "metadata": {"langfuse_tags": [LANGFUSE_APP_TAG, *extra_tags]},
        }

    def _score_recorder(
        *,
        trace_id: str,
        name: str,
        value: float,
        comment: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> bool:
        recorded_scores.append(
            {
                "trace_id": trace_id,
                "name": name,
                "value": value,
                "comment": comment,
                "metadata": metadata,
            }
        )
        return True

    def _flush() -> None:
        nonlocal flush_count
        flush_count += 1

    graph = _FakeGraph(lambda inp, _cfg: state_by_question[inp["messages"][0].content])
    judge = _FakeJudge(lambda case, _exec: scores_by_id[case.id])

    runner = EvaluationRunner(
        graph=graph,
        judge=judge,
        enable_langfuse=True,
        trace_config_builder=_trace_config_builder,
        score_recorder=_score_recorder,
        flush_fn=_flush,
        langfuse_enabled_fn=lambda: True,
    )
    report = runner.run(cases, dataset_path="data/eval_dataset.json", run_id="run-fixed-01")

    assert report.run_id == "run-fixed-01"
    assert report.dataset_path == "data/eval_dataset.json"
    assert len(report.results) == 4
    assert flush_count == 1

    # Verify exact aggregate math
    assert report.summary.total_cases == 4
    assert report.summary.succeeded_cases == 4
    assert report.summary.failed_cases == 0
    assert report.summary.intent_accuracy == pytest.approx(0.75)
    assert report.summary.avg_relevance == pytest.approx((1.0 + 0.8 + 0.9 + 0.5) / 4.0)
    assert report.summary.avg_groundedness == pytest.approx((1.0 + 0.9 + 0.8 + 0.9) / 4.0)
    assert report.summary.avg_tool_accuracy == pytest.approx((1.0 + 1.0 + 0.9 + 0.7) / 4.0)
    expected_overall = (
        report.summary.avg_relevance
        + report.summary.avg_groundedness
        + report.summary.avg_tool_accuracy
    ) / 3.0
    assert report.summary.overall_score == pytest.approx(expected_overall)
    assert report.summary.avg_latency_ms >= 0.0
    assert report.summary.langfuse_scores_logged == 12

    # Verify trace correlation & tags
    assert len(trace_builder_calls) == 4
    thread_ids = [call["thread_id"] for call in trace_builder_calls]
    assert len(set(thread_ids)) == 4
    for call in trace_builder_calls:
        assert len(call["thread_id"]) <= 128
        assert re.search(r"-[0-9a-f]{12}$", call["thread_id"])
        assert call["extra_tags"] == ("eval", "eval-run:run-fixed-01")
        assert _HEX32_RE.match(call["trace_id"])

    assert report.results[0].trace_id == "f" * 32
    assert report.results[1].trace_id == trace_builder_calls[1]["trace_id"]
    assert report.results[2].ticket_code == "TCK-2026-0001"
    assert report.results[2].called_tools == ("get_order_status", "create_support_ticket")
    assert report.results[3].intent_matched is False
    assert all(res.langfuse_logged is True for res in report.results)

    assert len(recorded_scores) == 12
    rag_scores = [s for s in recorded_scores if s["metadata"]["case_id"] == "case-rag"]
    assert {s["name"] for s in rag_scores} == set(EVAL_SCORE_METRICS)
    assert all(s["trace_id"] == "f" * 32 for s in rag_scores)


@pytest.mark.parametrize(
    ("enable_langfuse", "is_configured"),
    [
        (False, True),
        (True, False),
    ],
)
def test_evaluation_runner_skips_langfuse_when_disabled_or_unconfigured(
    enable_langfuse: bool,
    is_configured: bool,
) -> None:
    def _fail_if_called(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError(f"Langfuse hook must not be called: {args} {kwargs}")

    flush_calls = 0

    def _flush() -> None:
        nonlocal flush_calls
        flush_calls += 1

    case = _make_eval_case()
    graph = _FakeGraph(
        lambda _inp, _cfg: {
            "intent": "policy_faq",
            "final_response": "14 days.",
            "messages": [HumanMessage(content=case.question), AIMessage(content="14 days.")],
        }
    )
    judge = _FakeJudge(
        lambda _c, _e: EvalJudgeScores(relevance=1.0, groundedness=1.0, tool_accuracy=1.0)
    )

    runner = EvaluationRunner(
        graph=graph,
        judge=judge,
        enable_langfuse=enable_langfuse,
        trace_config_builder=_fail_if_called,
        score_recorder=_fail_if_called,
        flush_fn=_flush,
        langfuse_enabled_fn=lambda: is_configured,
    )
    report = runner.run((case,), run_id="no-lf")

    assert report.summary.langfuse_scores_logged == 0
    assert report.results[0].trace_id is None
    assert report.results[0].langfuse_logged is False
    assert flush_calls == (1 if enable_langfuse else 0)
    # Graph config must not carry callbacks when Langfuse is inactive
    _, invoked_config = graph.invocations[0]
    assert invoked_config is not None
    assert "callbacks" not in invoked_config


def test_evaluation_runner_isolates_per_case_errors_without_leaking_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph_sentinel = "SENSITIVE-GRAPH-MARKER-000"
    judge_sentinel = "SENSITIVE-JUDGE-MARKER-000"

    cases = (
        _make_eval_case(id="case-graph-fail", question="Q1"),
        _make_eval_case(id="case-judge-fail", question="Q2"),
        _make_eval_case(id="case-ok", question="Q3"),
    )

    def _graph_handler(inp: dict[str, Any], _cfg: RunnableConfig | None) -> dict[str, Any]:
        q = inp["messages"][0].content
        if q == "Q1":
            raise RuntimeError(f"Upstream failure with credential={graph_sentinel}")
        return {
            "intent": "policy_faq",
            "final_response": "14 days.",
            "messages": [HumanMessage(content=q), AIMessage(content="14 days.")],
        }

    def _judge_handler(case: EvalCase, _exec: EvalTurnExecution) -> EvalJudgeScores:
        if case.id == "case-judge-fail":
            raise ValueError(f"Judge parse error credential={judge_sentinel}")
        return EvalJudgeScores(relevance=0.9, groundedness=0.8, tool_accuracy=1.0, rationale="ok")

    flush_calls = 0

    def _flush() -> None:
        nonlocal flush_calls
        flush_calls += 1

    runner = EvaluationRunner(
        graph=_FakeGraph(_graph_handler),
        judge=_FakeJudge(_judge_handler),
        enable_langfuse=True,
        flush_fn=_flush,
        langfuse_enabled_fn=lambda: False,
    )

    with caplog.at_level(logging.WARNING, logger=evaluation_module.logger.name):
        report = runner.run(cases, run_id="err-iso")

    assert flush_calls == 1
    assert report.summary.total_cases == 3
    assert report.summary.succeeded_cases == 1
    assert report.summary.failed_cases == 2
    assert report.summary.intent_accuracy == pytest.approx(2 / 3)
    assert report.summary.avg_relevance == pytest.approx(0.9)
    assert report.summary.avg_groundedness == pytest.approx(0.8)
    assert report.summary.avg_tool_accuracy == pytest.approx(1.0)
    assert report.summary.overall_score == pytest.approx(0.9)

    assert report.results[0].error == "RuntimeError"
    assert report.results[0].scores is None
    assert report.results[0].actual_intent is None
    assert report.results[0].intent_matched is False
    assert report.results[0].answer == ""
    assert report.results[1].error == "ValueError"
    assert report.results[1].scores is None
    assert report.results[1].actual_intent == "policy_faq"
    assert report.results[1].intent_matched is True
    assert report.results[1].answer == "14 days."
    assert report.results[1].langfuse_logged is False
    assert report.results[2].error is None
    assert report.results[2].scores is not None

    serialized = report.model_dump_json()
    assert graph_sentinel not in serialized
    assert judge_sentinel not in serialized
    assert graph_sentinel not in caplog.text
    assert judge_sentinel not in caplog.text


def test_evaluation_runner_preserves_turn_artifacts_when_judge_fails() -> None:
    ticket_case = _make_eval_case(
        id="case-ticket-judge-err",
        category=IntentType.ORDER_SUPPORT,
        question="Open a defective return ticket for SR-2026-1001",
        expected_intent=IntentType.ORDER_SUPPORT,
        expected_tools=("get_order_status", "create_support_ticket"),
        expected_sources=(),
        expects_ticket=True,
    )
    mismatch_case = _make_eval_case(
        id="case-mismatch-judge-err",
        category=IntentType.OUT_OF_SCOPE,
        question="Give me a recipe for pasta carbonara",
        expected_intent=IntentType.OUT_OF_SCOPE,
        expected_tools=(),
        expected_sources=(),
    )

    class _TraceCallback(BaseCallbackHandler):
        def __init__(self, last_trace_id: str) -> None:
            super().__init__()
            self.last_trace_id = last_trace_id

    score_calls: list[dict[str, Any]] = []

    def _trace_config_builder(
        *,
        thread_id: str,
        customer_id: str,
        trace_id: str,
        extra_tags: Sequence[str],
    ) -> dict[str, Any]:
        _ = (thread_id, customer_id, extra_tags)
        assigned = "e" * 32 if "case-ticket-judge-err" in thread_id else trace_id
        return {"callbacks": [_TraceCallback(last_trace_id=assigned)]}

    def _graph_handler(inp: dict[str, Any], _cfg: RunnableConfig | None) -> dict[str, Any]:
        q = inp["messages"][0].content
        if q == ticket_case.question:
            return {
                "intent": "order_support",
                "final_response": "Created support ticket TCK-2026-0099.",
                "ticket_code": "TCK-2026-0099",
                "sources": ["returns_policy.md"],
                "messages": [
                    HumanMessage(content=q),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "t-ord",
                                "name": "get_order_status",
                                "args": {"order_number": "SR-2026-1001"},
                            },
                            {
                                "id": "t-tck",
                                "name": "create_support_ticket",
                                "args": {"order_number": "SR-2026-1001"},
                            },
                        ],
                    ),
                    ToolMessage(
                        content='{"status":"delivered"}',
                        tool_call_id="t-ord",
                        name="get_order_status",
                    ),
                    ToolMessage(
                        content='{"ticket_code":"TCK-2026-0099"}',
                        tool_call_id="t-tck",
                        name="create_support_ticket",
                    ),
                    AIMessage(content="Created support ticket TCK-2026-0099."),
                ],
            }
        return {
            "intent": "policy_faq",
            "final_response": "Routed to policy_faq instead of out_of_scope.",
            "messages": [HumanMessage(content=q), AIMessage(content="wrong route")],
        }

    def _failing_judge(case: EvalCase, _exec: EvalTurnExecution) -> EvalJudgeScores:
        if case.id == ticket_case.id:
            raise RuntimeError("judge timeout")
        raise ValueError("invalid structured judge output")

    runner = EvaluationRunner(
        graph=_FakeGraph(_graph_handler),
        judge=_FakeJudge(_failing_judge),
        enable_langfuse=True,
        trace_config_builder=_trace_config_builder,
        score_recorder=lambda **kwargs: (score_calls.append(kwargs), True)[1],
        flush_fn=lambda: None,
        langfuse_enabled_fn=lambda: True,
    )

    report = runner.run((ticket_case, mismatch_case), run_id="judge-fail-artifacts")

    assert report.summary.total_cases == 2
    assert report.summary.succeeded_cases == 0
    assert report.summary.failed_cases == 2
    assert report.summary.intent_accuracy == pytest.approx(0.5)
    assert report.summary.langfuse_scores_logged == 0
    assert score_calls == []

    res_ticket = report.results[0]
    assert res_ticket.error == "RuntimeError"
    assert res_ticket.scores is None
    assert res_ticket.langfuse_logged is False
    assert res_ticket.actual_intent == "order_support"
    assert res_ticket.intent_matched is True
    assert res_ticket.called_tools == ("get_order_status", "create_support_ticket")
    assert res_ticket.ticket_code == "TCK-2026-0099"
    assert res_ticket.sources == ("returns_policy.md",)
    assert res_ticket.answer == "Created support ticket TCK-2026-0099."
    assert res_ticket.latency_ms >= 0.0
    assert res_ticket.trace_id == "e" * 32

    res_mismatch = report.results[1]
    assert res_mismatch.error == "ValueError"
    assert res_mismatch.scores is None
    assert res_mismatch.langfuse_logged is False
    assert res_mismatch.actual_intent == "policy_faq"
    assert res_mismatch.intent_matched is False
    assert res_mismatch.called_tools == ()
    assert res_mismatch.ticket_code is None
    assert res_mismatch.answer == "Routed to policy_faq instead of out_of_scope."
    assert res_mismatch.trace_id is not None

    rendered = format_eval_summary_table(report)
    assert "order_support" in rendered
    assert "policy_faq*" in rendered
    assert "ERR(RuntimeError)" in rendered
    assert "ERR(ValueError)" in rendered


def test_evaluation_runner_generates_unique_thread_ids_without_checkpointer_leakage() -> None:
    seen_turns: list[dict[str, Any]] = []

    def _echo_node(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        question_text = str(messages[-1].content) if messages else ""
        seen_turns.append(
            {
                "thread_id": state.get("thread_id"),
                "customer_id": state.get("customer_id"),
                "message_count": len(messages),
                "message_contents": [str(msg.content) for msg in messages],
            }
        )
        answer = f"Handled {state.get('customer_id')}: {question_text}"
        return {
            "intent": "policy_faq",
            "final_response": answer,
            "messages": [AIMessage(content=answer)],
        }

    workflow = StateGraph(AgentState)
    workflow.add_node("echo", _echo_node)
    workflow.add_edge(START, "echo")
    workflow.add_edge("echo", END)
    compiled_graph = workflow.compile(checkpointer=InMemorySaver())

    judge = _FakeJudge(
        lambda _c, _e: EvalJudgeScores(relevance=1.0, groundedness=1.0, tool_accuracy=1.0)
    )
    runner = EvaluationRunner(
        graph=compiled_graph,
        judge=judge,
        enable_langfuse=False,
    )

    # 1. Sanitizing collisions ("case/a" vs "case?a") and long shared-prefix IDs.
    shared_prefix = "p" * 120
    collision_cases = (
        _make_eval_case(id="case/a", customer_id="user-42", question="Question slash"),
        _make_eval_case(id="case?a", customer_id="cust-101", question="Question query"),
        _make_eval_case(
            id=f"{shared_prefix}-alpha",
            customer_id="user-42",
            question="Question long alpha",
        ),
        _make_eval_case(
            id=f"{shared_prefix}-beta",
            customer_id="cust-102",
            question="Question long beta",
        ),
    )
    report_normal_run = runner.run(collision_cases, run_id="run-collision-check")
    assert report_normal_run.summary.succeeded_cases == 4
    assert report_normal_run.summary.failed_cases == 0

    # 2. Long run_id (>= 123 chars) across distinct cases sharing the same checkpointer.
    long_run_id = "r" * 130
    long_run_cases = (
        _make_eval_case(id="case-1", customer_id="user-42", question="Long run Q1"),
        _make_eval_case(id="case-2", customer_id="cust-103", question="Long run Q2"),
    )
    report_long_run = runner.run(long_run_cases, run_id=long_run_id)
    assert report_long_run.summary.succeeded_cases == 2
    assert report_long_run.summary.failed_cases == 0

    assert len(seen_turns) == 6
    observed_thread_ids = [turn["thread_id"] for turn in seen_turns]
    assert len(set(observed_thread_ids)) == 6
    for turn in seen_turns:
        thread_id = turn["thread_id"]
        assert isinstance(thread_id, str)
        assert len(thread_id) <= 128
        assert re.fullmatch(r"[A-Za-z0-9._-]+-[0-9a-f]{12}", thread_id)
        # Shared InMemorySaver must not leak messages from any prior scenario.
        assert turn["message_count"] == 1
        assert len(turn["message_contents"]) == 1

    # Verify deterministic thread_id derivation for identical (run_id, case_id) pairs.
    expected_questions = [
        "Question slash",
        "Question query",
        "Question long alpha",
        "Question long beta",
        "Long run Q1",
        "Long run Q2",
    ]
    assert [turn["message_contents"][0] for turn in seen_turns] == expected_questions
    assert evaluation_module._build_eval_thread_id(
        "run-1", "case/a"
    ) == evaluation_module._build_eval_thread_id("run-1", "case/a")
    assert evaluation_module._build_eval_thread_id(
        "run-1", "case/a"
    ) != evaluation_module._build_eval_thread_id("run-1", "case?a")


@pytest.mark.parametrize(
    ("trace_config_mode", "expect_warning"),
    [
        ("raises", True),
        ("empty_dict", False),
        ("empty_callbacks", False),
    ],
)
def test_evaluation_runner_skips_scores_when_trace_setup_has_no_callbacks(
    caplog: pytest.LogCaptureFixture,
    trace_config_mode: str,
    expect_warning: bool,
) -> None:
    long_case = _make_eval_case(id="x" * 160, question="Return policy?")

    def _trace_builder(**kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        if trace_config_mode == "raises":
            raise RuntimeError("trace config error")
        if trace_config_mode == "empty_dict":
            return {}
        return {"callbacks": [], "metadata": {"langfuse_tags": ["eval"]}}

    score_attempts: list[str] = []

    def _score_recorder(*, name: str, **kwargs: Any) -> bool:
        _ = kwargs
        score_attempts.append(name)
        return True

    graph = _FakeGraph(
        lambda _inp, _cfg: {
            "intent": "policy_faq",
            "final_response": "14 days.",
            "messages": [HumanMessage(content="Return policy?"), AIMessage(content="14 days.")],
        }
    )
    judge = _FakeJudge(
        lambda _c, _e: EvalJudgeScores(relevance=1.0, groundedness=0.9, tool_accuracy=1.0)
    )
    runner = EvaluationRunner(
        graph=graph,
        judge=judge,
        enable_langfuse=True,
        trace_config_builder=_trace_builder,
        score_recorder=_score_recorder,
        flush_fn=lambda: None,
        langfuse_enabled_fn=lambda: True,
    )

    with caplog.at_level(logging.WARNING, logger=evaluation_module.logger.name):
        report = runner.run((long_case,), run_id="run-no-trace")

    assert report.summary.succeeded_cases == 1
    assert report.summary.failed_cases == 0
    assert report.summary.langfuse_scores_logged == 0
    assert report.results[0].error is None
    assert report.results[0].trace_id is None
    assert report.results[0].langfuse_logged is False
    assert score_attempts == []

    invoked_input, invoked_config = graph.invocations[0]
    assert len(invoked_input["thread_id"]) <= 128
    assert invoked_config is not None
    assert "callbacks" not in invoked_config

    if expect_warning:
        assert "Evaluation trace config setup failed (RuntimeError)" in caplog.text
    else:
        assert caplog.text == ""


def test_evaluation_runner_fails_open_on_partial_score_and_flush_errors(
    caplog: pytest.LogCaptureFixture,
) -> None:
    case = _make_eval_case(id="partial-score-case", question="Return policy?")

    class _ActiveCallback(BaseCallbackHandler):
        pass

    def _valid_trace_builder(**kwargs: Any) -> dict[str, Any]:
        _ = kwargs
        return {
            "callbacks": [_ActiveCallback()],
            "metadata": {"langfuse_tags": [LANGFUSE_APP_TAG, "eval"]},
        }

    score_attempts: list[str] = []

    def _partial_score_recorder(*, name: str, **kwargs: Any) -> bool:
        _ = kwargs
        score_attempts.append(name)
        if name == "groundedness":
            raise ConnectionError("transient score error")
        return name == "relevance"

    def _broken_flush() -> None:
        raise TimeoutError("flush timeout")

    graph = _FakeGraph(
        lambda _inp, _cfg: {
            "intent": "policy_faq",
            "final_response": "14 days.",
            "messages": [HumanMessage(content="Return policy?"), AIMessage(content="14 days.")],
        }
    )
    judge = _FakeJudge(
        lambda _c, _e: EvalJudgeScores(relevance=1.0, groundedness=0.9, tool_accuracy=1.0)
    )
    runner = EvaluationRunner(
        graph=graph,
        judge=judge,
        enable_langfuse=True,
        trace_config_builder=_valid_trace_builder,
        score_recorder=_partial_score_recorder,
        flush_fn=_broken_flush,
        langfuse_enabled_fn=lambda: True,
    )

    with caplog.at_level(logging.WARNING, logger=evaluation_module.logger.name):
        report = runner.run((case,), run_id="run-partial-scores")

    assert report.summary.succeeded_cases == 1
    assert report.summary.failed_cases == 0
    assert report.summary.langfuse_scores_logged == 1
    assert report.results[0].error is None
    assert report.results[0].trace_id is not None
    assert _HEX32_RE.match(report.results[0].trace_id)
    assert report.results[0].langfuse_logged is False
    assert score_attempts == list(EVAL_SCORE_METRICS)

    assert "Evaluation score logging failed (ConnectionError)" in caplog.text
    assert "Evaluation Langfuse flush failed (TimeoutError)" in caplog.text

    # Direct run_case() helper returns the same per-case EvalCaseResult contract.
    single_result = runner.run_case(case, run_id="direct-call")
    assert single_result.error is None
    assert single_result.scores is not None
    assert single_result.trace_id is not None


def test_evaluation_runner_handles_all_failed_and_empty_cases_without_zero_division() -> None:
    case = _make_eval_case(id="only-fail")
    runner = EvaluationRunner(
        graph=_FakeGraph(lambda _inp, _cfg: (_ for _ in ()).throw(RuntimeError("boom"))),
        judge=_FakeJudge(
            lambda _c, _e: EvalJudgeScores(relevance=1.0, groundedness=1.0, tool_accuracy=1.0)
        ),
        enable_langfuse=False,
    )

    all_failed_report = runner.run((case,), run_id="all-fail")
    assert all_failed_report.summary.total_cases == 1
    assert all_failed_report.summary.succeeded_cases == 0
    assert all_failed_report.summary.failed_cases == 1
    assert all_failed_report.summary.avg_relevance == 0.0
    assert all_failed_report.summary.overall_score == 0.0

    empty_report = runner.run((), run_id="empty")
    assert empty_report.summary.total_cases == 0
    assert empty_report.summary.intent_accuracy == 0.0
    assert empty_report.summary.avg_latency_ms == 0.0


def test_format_eval_summary_table_renders_cases_errors_and_empty_report() -> None:
    report = EvalRunReport(
        run_id="fmt-run-1",
        dataset_path="data/eval_dataset.json",
        results=(
            EvalCaseResult(
                case_id="case-ok",
                category="policy_faq",
                expected_intent="policy_faq",
                actual_intent="policy_faq",
                intent_matched=True,
                scores=EvalJudgeScores(relevance=0.95, groundedness=0.90, tool_accuracy=1.00),
                latency_ms=42.4,
            ),
            EvalCaseResult(
                case_id="case-mismatch",
                category="out_of_scope",
                expected_intent="out_of_scope",
                actual_intent="policy_faq",
                intent_matched=False,
                scores=EvalJudgeScores(relevance=0.50, groundedness=0.80, tool_accuracy=0.60),
                latency_ms=18.0,
            ),
            EvalCaseResult(
                case_id="case-err",
                category="order_support",
                expected_intent="order_support",
                actual_intent=None,
                intent_matched=False,
                scores=None,
                latency_ms=5.0,
                error="RuntimeError",
            ),
        ),
        summary=EvalSummary(
            total_cases=3,
            succeeded_cases=2,
            failed_cases=1,
            intent_accuracy=1 / 3,
            avg_relevance=0.725,
            avg_groundedness=0.85,
            avg_tool_accuracy=0.8,
            overall_score=(0.725 + 0.85 + 0.8) / 3.0,
            avg_latency_ms=21.8,
            langfuse_scores_logged=6,
        ),
    )

    table = format_eval_summary_table(report)
    assert "Evaluation Run: fmt-run-1" in table
    assert "case-ok" in table
    assert "policy_faq*" in table
    assert "ERR(RuntimeError)" in table
    assert "Aggregate Summary" in table
    assert "2/3 succeeded (1 failed)" in table
    assert "Langfuse Scores Logged: 6" in table

    empty_table = format_eval_summary_table(
        EvalRunReport(
            run_id="fmt-empty",
            dataset_path="data/eval_dataset.json",
            results=(),
            summary=EvalSummary(
                total_cases=0,
                succeeded_cases=0,
                failed_cases=0,
                intent_accuracy=0.0,
                avg_relevance=0.0,
                avg_groundedness=0.0,
                avg_tool_accuracy=0.0,
                overall_score=0.0,
                avg_latency_ms=0.0,
                langfuse_scores_logged=0,
            ),
        )
    )
    assert "(no cases executed)" in empty_table


# ---------------------------------------------------------------------------
# 5. CLI (scripts/run_eval.py)
# ---------------------------------------------------------------------------


def test_cli_main_end_to_end_filters_output_json_and_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    events: list[str] = []
    captured_case_ids: list[str] = []

    class _StubRunner:
        def __init__(self, *, graph: Any, judge: Any, enable_langfuse: bool) -> None:
            _ = (graph, judge)
            events.append(f"runner:langfuse={enable_langfuse}")

        def run(
            self,
            cases: Sequence[EvalCase],
            *,
            dataset_path: Path | str,
        ) -> EvalRunReport:
            captured_case_ids.extend(case.id for case in cases)
            return EvalRunReport(
                run_id="cli-run-1",
                dataset_path=str(dataset_path),
                results=tuple(
                    EvalCaseResult(
                        case_id=case.id,
                        category=case.category.value,
                        expected_intent=case.expected_intent.value,
                        actual_intent=case.expected_intent.value,
                        intent_matched=True,
                        scores=EvalJudgeScores(
                            relevance=0.95,
                            groundedness=0.95,
                            tool_accuracy=1.0,
                        ),
                        latency_ms=10.0,
                    )
                    for case in cases
                ),
                summary=EvalSummary(
                    total_cases=len(cases),
                    succeeded_cases=len(cases),
                    failed_cases=0,
                    intent_accuracy=1.0,
                    avg_relevance=0.95,
                    avg_groundedness=0.95,
                    avg_tool_accuracy=1.0,
                    overall_score=0.9667,
                    avg_latency_ms=10.0,
                    langfuse_scores_logged=len(cases) * 3,
                ),
            )

    monkeypatch.setattr(run_eval_script, "initialize_langfuse", lambda: events.append("init_lf"))
    monkeypatch.setattr(run_eval_script, "flush_langfuse", lambda: events.append("flush_lf"))
    monkeypatch.setattr(run_eval_script, "shutdown_langfuse", lambda: events.append("shutdown_lf"))
    monkeypatch.setattr(run_eval_script, "dispose_engine", lambda: events.append("dispose_db"))
    monkeypatch.setattr(run_eval_script, "_build_default_graph", lambda: object())
    monkeypatch.setattr(run_eval_script, "LLMJudge", lambda: object())
    monkeypatch.setattr(run_eval_script, "EvaluationRunner", _StubRunner)

    out_file = tmp_path / "nested" / "eval_report.json"
    exit_code = run_eval_script.main(
        [
            "--dataset",
            str(REPO_ROOT / DEFAULT_EVAL_DATASET_PATH),
            "--category",
            "order_support",
            "--case-id",
            "order-status-delivered",
            "--case-id",
            "ticket-defective-headphones",
            "--limit",
            "1",
            "--fail-under",
            "0.90",
            "--output-json",
            str(out_file),
        ]
    )

    assert exit_code == 0
    assert captured_case_ids == ["order-status-delivered"]
    assert events == ["init_lf", "runner:langfuse=True", "flush_lf", "shutdown_lf", "dispose_db"]

    stdout = capsys.readouterr().out
    assert "Evaluation Run: cli-run-1" in stdout
    assert "order-status-delivered" in stdout

    assert out_file.is_file()
    parsed = EvalRunReport.model_validate_json(out_file.read_text(encoding="utf-8"))
    assert parsed.run_id == "cli-run-1"
    assert len(parsed.results) == 1


def test_cli_main_no_langfuse_skips_langfuse_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[str] = []

    class _StubRunner:
        def __init__(self, *, graph: Any, judge: Any, enable_langfuse: bool) -> None:
            _ = (graph, judge)
            events.append(f"runner:langfuse={enable_langfuse}")

        def run(
            self,
            cases: Sequence[EvalCase],
            *,
            dataset_path: Path | str,
        ) -> EvalRunReport:
            return EvalRunReport(
                run_id="cli-no-lf",
                dataset_path=str(dataset_path),
                results=(),
                summary=EvalSummary(
                    total_cases=len(cases),
                    succeeded_cases=len(cases),
                    failed_cases=0,
                    intent_accuracy=1.0,
                    avg_relevance=1.0,
                    avg_groundedness=1.0,
                    avg_tool_accuracy=1.0,
                    overall_score=1.0,
                    avg_latency_ms=1.0,
                    langfuse_scores_logged=0,
                ),
            )

    monkeypatch.setattr(
        run_eval_script,
        "initialize_langfuse",
        lambda: (_ for _ in ()).throw(AssertionError("initialize_langfuse must not be called")),
    )
    monkeypatch.setattr(
        run_eval_script,
        "flush_langfuse",
        lambda: (_ for _ in ()).throw(AssertionError("flush_langfuse must not be called")),
    )
    monkeypatch.setattr(
        run_eval_script,
        "shutdown_langfuse",
        lambda: (_ for _ in ()).throw(AssertionError("shutdown_langfuse must not be called")),
    )
    monkeypatch.setattr(run_eval_script, "dispose_engine", lambda: events.append("dispose_db"))
    monkeypatch.setattr(run_eval_script, "_build_default_graph", lambda: object())
    monkeypatch.setattr(run_eval_script, "LLMJudge", lambda: object())
    monkeypatch.setattr(run_eval_script, "EvaluationRunner", _StubRunner)

    exit_code = run_eval_script.main(
        [
            "--dataset",
            str(REPO_ROOT / DEFAULT_EVAL_DATASET_PATH),
            "--limit",
            "1",
            "--no-langfuse",
        ]
    )

    assert exit_code == 0
    assert events == ["runner:langfuse=False", "dispose_db"]


@pytest.mark.parametrize(
    "argv",
    [
        ["--limit", "0"],
        ["--limit", "-3"],
        ["--fail-under", "-0.1"],
        ["--fail-under", "1.1"],
        ["--fail-under", str(math.nan)],
        ["--fail-under", str(math.inf)],
        ["--dataset", "/nonexistent/path/eval_dataset.json"],
        ["--case-id", "nonexistent-scenario-id"],
    ],
)
def test_cli_main_returns_1_on_invalid_args_or_empty_filter(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    if "--dataset" not in argv:
        argv = ["--dataset", str(REPO_ROOT / DEFAULT_EVAL_DATASET_PATH), *argv]

    exit_code = run_eval_script.main(argv)
    assert exit_code == 1
    assert capsys.readouterr().err.strip() != ""


@pytest.mark.parametrize(
    ("failed_cases", "overall_score", "fail_under", "graph_error"),
    [
        (0, 0.72, "0.80", None),
        (1, 0.95, None, None),
        (0, 1.0, None, DatabaseConfigurationError("DATABASE_URL missing")),
        (0, 1.0, None, RuntimeError("unexpected boom")),
    ],
)
def test_cli_main_returns_1_on_failures_and_still_cleans_up(
    monkeypatch: pytest.MonkeyPatch,
    failed_cases: int,
    overall_score: float,
    fail_under: str | None,
    graph_error: Exception | None,
) -> None:
    cleanup_events: list[str] = []

    class _StubRunner:
        def __init__(self, *, graph: Any, judge: Any, enable_langfuse: bool) -> None:
            _ = (graph, judge, enable_langfuse)

        def run(
            self,
            cases: Sequence[EvalCase],
            *,
            dataset_path: Path | str,
        ) -> EvalRunReport:
            return EvalRunReport(
                run_id="cli-fail-check",
                dataset_path=str(dataset_path),
                results=(),
                summary=EvalSummary(
                    total_cases=len(cases),
                    succeeded_cases=max(0, len(cases) - failed_cases),
                    failed_cases=failed_cases,
                    intent_accuracy=1.0,
                    avg_relevance=overall_score,
                    avg_groundedness=overall_score,
                    avg_tool_accuracy=overall_score,
                    overall_score=overall_score,
                    avg_latency_ms=5.0,
                    langfuse_scores_logged=0,
                ),
            )

    def _build_graph() -> Any:
        if graph_error is not None:
            raise graph_error
        return object()

    monkeypatch.setattr(run_eval_script, "initialize_langfuse", lambda: None)
    monkeypatch.setattr(
        run_eval_script, "flush_langfuse", lambda: cleanup_events.append("flush_lf")
    )
    monkeypatch.setattr(
        run_eval_script,
        "shutdown_langfuse",
        lambda: cleanup_events.append("shutdown_lf"),
    )
    monkeypatch.setattr(
        run_eval_script, "dispose_engine", lambda: cleanup_events.append("dispose_db")
    )
    monkeypatch.setattr(run_eval_script, "_build_default_graph", _build_graph)
    monkeypatch.setattr(run_eval_script, "LLMJudge", lambda: object())
    monkeypatch.setattr(run_eval_script, "EvaluationRunner", _StubRunner)

    argv = [
        "--dataset",
        str(REPO_ROOT / DEFAULT_EVAL_DATASET_PATH),
        "--limit",
        "1",
    ]
    if fail_under is not None:
        argv.extend(["--fail-under", fail_under])

    exit_code = run_eval_script.main(argv)

    assert exit_code == 1
    assert cleanup_events == ["flush_lf", "shutdown_lf", "dispose_db"]


def test_cli_main_nested_finally_disposes_engine_when_flush_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cleanup_events: list[str] = []

    def _raising_flush() -> None:
        cleanup_events.append("flush_lf")
        raise RuntimeError("flush failed")

    monkeypatch.setattr(run_eval_script, "initialize_langfuse", lambda: None)
    monkeypatch.setattr(run_eval_script, "flush_langfuse", _raising_flush)
    monkeypatch.setattr(
        run_eval_script,
        "shutdown_langfuse",
        lambda: cleanup_events.append("shutdown_lf"),
    )
    monkeypatch.setattr(
        run_eval_script,
        "dispose_engine",
        lambda: cleanup_events.append("dispose_db"),
    )
    monkeypatch.setattr(run_eval_script, "_build_default_graph", lambda: object())
    monkeypatch.setattr(run_eval_script, "LLMJudge", lambda: object())

    class _StubRunner:
        def __init__(self, *, graph: Any, judge: Any, enable_langfuse: bool) -> None:
            _ = (graph, judge, enable_langfuse)

        def run(
            self,
            cases: Sequence[EvalCase],
            *,
            dataset_path: Path | str,
        ) -> EvalRunReport:
            return EvalRunReport(
                run_id="cli-nested-finally",
                dataset_path=str(dataset_path),
                results=(),
                summary=EvalSummary(
                    total_cases=len(cases),
                    succeeded_cases=len(cases),
                    failed_cases=0,
                    intent_accuracy=1.0,
                    avg_relevance=1.0,
                    avg_groundedness=1.0,
                    avg_tool_accuracy=1.0,
                    overall_score=1.0,
                    avg_latency_ms=1.0,
                    langfuse_scores_logged=0,
                ),
            )

    monkeypatch.setattr(run_eval_script, "EvaluationRunner", _StubRunner)

    with pytest.raises(RuntimeError, match="flush failed"):
        run_eval_script.main(
            [
                "--dataset",
                str(REPO_ROOT / DEFAULT_EVAL_DATASET_PATH),
                "--limit",
                "1",
            ]
        )

    assert cleanup_events == ["flush_lf", "shutdown_lf", "dispose_db"]


def test_cli_main_returns_1_on_output_json_write_error(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    class _StubRunner:
        def __init__(self, *, graph: Any, judge: Any, enable_langfuse: bool) -> None:
            _ = (graph, judge, enable_langfuse)

        def run(
            self,
            cases: Sequence[EvalCase],
            *,
            dataset_path: Path | str,
        ) -> EvalRunReport:
            return EvalRunReport(
                run_id="cli-io-err",
                dataset_path=str(dataset_path),
                results=(),
                summary=EvalSummary(
                    total_cases=len(cases),
                    succeeded_cases=len(cases),
                    failed_cases=0,
                    intent_accuracy=1.0,
                    avg_relevance=1.0,
                    avg_groundedness=1.0,
                    avg_tool_accuracy=1.0,
                    overall_score=1.0,
                    avg_latency_ms=1.0,
                    langfuse_scores_logged=0,
                ),
            )

    monkeypatch.setattr(run_eval_script, "dispose_engine", lambda: None)
    monkeypatch.setattr(run_eval_script, "_build_default_graph", lambda: object())
    monkeypatch.setattr(run_eval_script, "LLMJudge", lambda: object())
    monkeypatch.setattr(run_eval_script, "EvaluationRunner", _StubRunner)

    # Passing an existing directory path as --output-json triggers OSError on write_text.
    exit_code = run_eval_script.main(
        [
            "--dataset",
            str(REPO_ROOT / DEFAULT_EVAL_DATASET_PATH),
            "--limit",
            "1",
            "--no-langfuse",
            "--output-json",
            str(tmp_path),
        ]
    )

    assert exit_code == 1
    assert "Failed to write evaluation report JSON" in capsys.readouterr().err


def test_cli_build_default_graph_wires_in_memory_saver_and_domain_services(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_kwargs: dict[str, Any] = {}
    sentinel_graph = object()

    def _fake_build_chat_graph(**kwargs: Any) -> Any:
        captured_kwargs.update(kwargs)
        return sentinel_graph

    monkeypatch.setattr(run_eval_script, "build_chat_graph", _fake_build_chat_graph)

    result = run_eval_script._build_default_graph()
    assert result is sentinel_graph
    assert isinstance(captured_kwargs["checkpointer"], run_eval_script.InMemorySaver)
    assert isinstance(captured_kwargs["rag_service"], run_eval_script.RAGService)
    assert isinstance(captured_kwargs["product_service"], run_eval_script.ProductService)
    assert isinstance(captured_kwargs["order_service"], run_eval_script.OrderService)
    assert isinstance(captured_kwargs["ticket_service"], run_eval_script.TicketService)


def test_cli_parser_documents_ticket_persistence_on_database_url() -> None:
    parser = run_eval_script.build_parser()
    description = parser.description or ""
    assert "eval-*" in description
    assert "support_tickets" in description
    assert "DATABASE_URL" in description
    assert "disposable" in description.lower() or "development" in description.lower()


# ---------------------------------------------------------------------------
# 6. AST Layer-Boundary Checks & Public Package Re-Exports
# ---------------------------------------------------------------------------


def _collect_resolved_imports(file_path: Path, package_parts: tuple[str, ...]) -> set[str]:
    """Collect absolute and resolved relative imports, including submodule aliases."""
    tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=str(file_path))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                if node.level > len(package_parts):
                    base_parts: tuple[str, ...] = ()
                else:
                    base_parts = package_parts[: len(package_parts) - node.level + 1]
                base = ".".join((*base_parts, node.module)) if node.module else ".".join(base_parts)
            else:
                base = node.module or ""

            if base:
                imported.add(base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                imported.add(f"{base}.{alias.name}" if base else alias.name)
    return imported


def _find_forbidden_imports(imported: set[str], forbidden_prefixes: tuple[str, ...]) -> list[str]:
    return sorted(
        module
        for module in imported
        if any(module == prefix or module.startswith(f"{prefix}.") for prefix in forbidden_prefixes)
    )


@pytest.mark.parametrize("filename", ["evaluation.py", "observability.py"])
def test_ai_modules_preserve_strict_layer_boundaries(filename: str) -> None:
    imported = _collect_resolved_imports(
        REPO_ROOT / "app" / "ai" / filename,
        package_parts=("app", "ai"),
    )
    forbidden = (
        "fastapi",
        "starlette",
        "psycopg",
        "psycopg_pool",
        "sqlalchemy",
        "app.db",
        "app.repositories",
        "app.services",
    )
    assert _find_forbidden_imports(imported, forbidden) == []


def test_run_eval_script_excludes_http_layer_imports() -> None:
    imported = _collect_resolved_imports(
        REPO_ROOT / "scripts" / "run_eval.py",
        package_parts=("scripts",),
    )
    forbidden = ("fastapi", "starlette", "app.api")
    assert _find_forbidden_imports(imported, forbidden) == []


def test_ai_package_reexports_observability_and_evaluation_symbols() -> None:
    expected_symbols = (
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
        "create_langfuse_trace_id",
        "extract_eval_turn_artifacts",
        "format_eval_summary_table",
        "load_eval_dataset",
        "record_langfuse_score",
    )
    for symbol in expected_symbols:
        assert symbol in ai_package.__all__, f"{symbol} missing from app.ai.__all__"
        assert hasattr(ai_package, symbol), f"{symbol} missing from app.ai"
