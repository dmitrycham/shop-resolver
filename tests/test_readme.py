import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from app.db.seed import build_seed_orders, build_seed_products
from app.main import app as fastapi_app
from app.repositories.ticket import format_ticket_code
from app.schemas.chat import (
    ChatResponse,
    ChatStreamEvent,
    ConversationMessage,
    StreamEventType,
)
from app.schemas.health import HealthResponse
from app.schemas.ticket import TicketResponse
from scripts.run_eval import build_parser as build_eval_parser

REPO_ROOT = Path(__file__).resolve().parent.parent
README_PATH = REPO_ROOT / "README.md"
ENV_EXAMPLE_PATH = REPO_ROOT / ".env.example"
EVAL_DATASET_PATH = REPO_ROOT / "data" / "eval_dataset.json"
KNOWLEDGE_BASE_DIR = REPO_ROOT / "data" / "knowledge_base"

FORBIDDEN_SECRET_PREFIXES = ("sk-", "pk-lf-", "sk-lf-", "AIza")
GITIGNORED_PATHS = ("docs/", ".pipeline/", "AGENTS.md")

_FENCE_LINE_RE = re.compile(r"^\s*(`{3,}|~{3,})(.*)$")
_MARKDOWN_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_INLINE_CODE_RE = re.compile(r"`[^`]*`")
_ENV_KEY_RE = re.compile(r"^([A-Z][A-Z0-9_]*)=")
_UNQUOTED_PAREN_NODE_RE = re.compile(r'\[[^"\[\]]*\([^"\[\]]*\)[^"\[\]]*\]')
_CONCRETE_TICKET_CODE_RE = re.compile(r"\bTCK-(\d+)\b")


def _read_readme() -> str:
    assert README_PATH.is_file(), f"Missing README file: {README_PATH}"
    content = README_PATH.read_text(encoding="utf-8")
    assert content.strip(), "README.md must not be empty"
    return content


def _extract_fenced_blocks(markdown: str) -> list[tuple[str, str]]:
    """Return (info_string, body) for every fenced code block and verify balanced fences."""
    blocks: list[tuple[str, str]] = []
    in_block = False
    fence_char = ""
    fence_len = 0
    info = ""
    lines: list[str] = []

    for line in markdown.splitlines():
        match = _FENCE_LINE_RE.match(line)
        if not in_block:
            if match:
                marker, rest = match.groups()
                in_block = True
                fence_char = marker[0]
                fence_len = len(marker)
                info = rest.strip()
                lines = []
        else:
            if (
                match
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_len
                and not match.group(2).strip()
            ):
                blocks.append((info, "\n".join(lines)))
                in_block = False
                fence_char = ""
                fence_len = 0
                info = ""
                lines = []
            else:
                lines.append(line)

    assert not in_block, f"Unclosed fenced code block detected (info={info!r})"
    return blocks


def _strip_fenced_blocks(markdown: str) -> str:
    """Remove all fenced code blocks so prose-only checks ignore code samples."""
    kept: list[str] = []
    in_block = False
    fence_char = ""
    fence_len = 0

    for line in markdown.splitlines():
        match = _FENCE_LINE_RE.match(line)
        if not in_block:
            if match:
                marker = match.group(1)
                in_block = True
                fence_char = marker[0]
                fence_len = len(marker)
            else:
                kept.append(line)
        else:
            if (
                match
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_len
                and not match.group(2).strip()
            ):
                in_block = False
                fence_char = ""
                fence_len = 0

    return "\n".join(kept)


def _parse_env_example_keys(env_path: Path = ENV_EXAMPLE_PATH) -> list[str]:
    assert env_path.is_file(), f"Missing environment template: {env_path}"
    keys: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENV_KEY_RE.match(line)
        if match:
            keys.append(match.group(1))
    assert keys, f"No environment variables parsed from {env_path}"
    return keys


def _extract_relative_markdown_targets(markdown: str) -> list[str]:
    """Extract relative link/image targets from Markdown prose outside code blocks/spans."""
    prose = _INLINE_CODE_RE.sub("", _strip_fenced_blocks(markdown))
    targets: list[str] = []
    for raw_target in _MARKDOWN_LINK_RE.findall(prose):
        target = raw_target.strip().strip("<>")
        if " " in target:
            # Strip optional Markdown link title: [label](path "title")
            target = target.split(" ", 1)[0]
        if not target or target.startswith(("http://", "https://", "mailto:", "#")):
            continue
        targets.append(target)
    return targets


def _find_secret_prefixes(
    text: str, prefixes: tuple[str, ...] = FORBIDDEN_SECRET_PREFIXES
) -> list[str]:
    found: list[str] = []
    for prefix in prefixes:
        pattern = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(prefix)}")
        if pattern.search(text):
            found.append(prefix)
    return found


def _find_mismatched_ticket_codes(text: str) -> list[tuple[str, str]]:
    """Return (found_code, expected_code) pairs for any concrete TCK-<digits> mismatching format."""
    mismatches: list[tuple[str, str]] = []
    for match in _CONCRETE_TICKET_CODE_RE.finditer(text):
        found = match.group(0)
        sequence_id = int(match.group(1))
        if sequence_id <= 0:
            mismatches.append((found, format_ticket_code(1)))
            continue
        expected = format_ticket_code(sequence_id)
        if found != expected:
            mismatches.append((found, expected))
    return mismatches


def _extract_section(markdown: str, heading_prefix: str) -> str:
    """Return a Markdown heading section up to the next heading of same or higher level."""
    lines = markdown.splitlines()
    target_lower = heading_prefix.lower()
    level = len(heading_prefix) - len(heading_prefix.lstrip("#"))
    start_idx: int | None = None
    in_block = False
    fence_char = ""
    fence_len = 0

    for idx, line in enumerate(lines):
        match = _FENCE_LINE_RE.match(line)
        if not in_block:
            if match:
                marker = match.group(1)
                in_block = True
                fence_char = marker[0]
                fence_len = len(marker)
                continue
        else:
            if (
                match
                and match.group(1)[0] == fence_char
                and len(match.group(1)) >= fence_len
                and not match.group(2).strip()
            ):
                in_block = False
                fence_char = ""
                fence_len = 0
            continue

        stripped = line.strip()
        if start_idx is None:
            if stripped.lower().startswith(target_lower):
                start_idx = idx
        elif stripped.startswith("#"):
            next_level = len(stripped) - len(stripped.lstrip("#"))
            if next_level <= level and stripped[next_level : next_level + 1] == " ":
                return "\n".join(lines[start_idx:idx])

    assert start_idx is not None, f"Could not find section starting with {heading_prefix!r}"
    return "\n".join(lines[start_idx:])


def _parse_sse_frames(sse_text: str) -> list[tuple[str, dict[str, Any]]]:
    """Parse SSE frames ('event:' + 'data:' pairs) from a sample stream block."""
    frames: list[tuple[str, dict[str, Any]]] = []
    event_name: str | None = None
    data_lines: list[str] = []

    for raw_line in [*sse_text.splitlines(), ""]:
        line = raw_line.strip()
        if not line:
            if event_name is not None or data_lines:
                assert event_name is not None, f"SSE frame missing 'event:' line: {data_lines!r}"
                assert data_lines, f"SSE frame for {event_name!r} missing 'data:' line"
                payload = json.loads("\n".join(data_lines))
                assert isinstance(payload, dict), (
                    f"SSE data payload must be JSON object: {payload!r}"
                )
                frames.append((event_name, payload))
                event_name = None
                data_lines = []
            continue
        if line.startswith("event:"):
            event_name = line.removeprefix("event:").strip()
        elif line.startswith("data:"):
            data_lines.append(line.removeprefix("data:").strip())

    return frames


def test_readme_exists_and_contains_required_sections() -> None:
    content = _read_readme()
    _extract_fenced_blocks(content)

    assert content.lstrip().startswith("# "), "README.md must start with a level-1 title heading"

    headings = [
        line.strip().lower()
        for line in _strip_fenced_blocks(content).splitlines()
        if line.strip().startswith("## ")
    ]
    required_section_keywords = (
        "problem statement",
        "architecture",
        "quickstart",
        "configuration",
        "api",
        "langfuse",
        "evaluation",
        "ci",
    )
    for keyword in required_section_keywords:
        assert any(keyword in heading for heading in headings), (
            f"Expected a level-2 heading mentioning {keyword!r}; found headings: {headings}"
        )


def test_readme_mermaid_diagram_structure_and_components() -> None:
    content = _read_readme()
    blocks = _extract_fenced_blocks(content)
    mermaid_blocks = [body for info, body in blocks if info.lower() == "mermaid"]
    assert mermaid_blocks, "README.md must include a fenced ```mermaid architecture diagram"

    diagram = mermaid_blocks[0]
    first_non_empty = next((line.strip() for line in diagram.splitlines() if line.strip()), "")
    assert first_non_empty.startswith(("flowchart TD", "graph TD")), (
        f"Mermaid diagram must start with 'flowchart TD' or 'graph TD', got: {first_non_empty!r}"
    )

    required_tokens = (
        "Client",
        "FastAPI",
        "ChatService",
        "StateGraph",
        "PostgresSaver",
        "classify_intent",
        "policy_faq",
        "order_support",
        "catalog_query",
        "out_of_scope",
        "PostgreSQL",
        "pgvector",
        "HNSW",
        "search_knowledge_base",
        "search_products",
        "get_order_status",
        "get_customer_orders",
        "create_support_ticket",
        "Langfuse",
    )
    for token in required_tokens:
        assert token in diagram, f"Mermaid architecture diagram is missing {token!r}"

    assert not _UNQUOTED_PAREN_NODE_RE.search(diagram), (
        "Mermaid node labels containing parentheses must be quoted to render cleanly on GitHub"
    )
    assert not re.search(r"<[a-zA-Z][^>]*>", diagram), (
        "Mermaid diagram must not contain raw HTML tags"
    )


def test_readme_quickstart_local_uv_and_ollama_commands() -> None:
    content = _read_readme()

    required_commands_and_notes = (
        "cp .env.example .env",
        "docker compose up -d --build",
        "docker compose exec app",
        "alembic upgrade head",
        "scripts/seed_db.py",
        "scripts/ingest_knowledge.py",
        "uv sync --locked",
        "docker compose up -d postgres",
        "uv run uvicorn app.main:app --reload",
        "scripts/ingest_knowledge.py --reindex",
        "host.docker.internal:11434/v1",
        "http://localhost:8000/",
        "http://localhost:8000/docs",
        "http://localhost:8000/health",
    )
    for snippet in required_commands_and_notes:
        assert snippet in content, f"README.md is missing quickstart/setup snippet: {snippet!r}"


def test_readme_docker_env_reload_for_reindex_and_langfuse() -> None:
    content = _read_readme()

    expected_reindex = (
        "docker compose up -d && "
        "docker compose exec app python scripts/ingest_knowledge.py --reindex"
    )
    assert expected_reindex in content, (
        "Docker Compose reindex command must recreate the app container via "
        "'docker compose up -d' before running '--reindex' so .env edits take effect"
    )

    bash_blocks = [body for info, body in _extract_fenced_blocks(content) if info.lower() == "bash"]
    for block in bash_blocks:
        for line in block.splitlines():
            stripped = line.strip()
            if (
                stripped.startswith("docker compose exec app")
                and "scripts/ingest_knowledge.py --reindex" in stripped
            ):
                pytest.fail(
                    "Found standalone 'docker compose exec app ... --reindex' without "
                    "preceding 'docker compose up -d' to reload .env"
                )

    langfuse_section = _extract_section(content, "### Langfuse Observability Walkthrough")
    assert "docker compose up -d" in langfuse_section, (
        "Langfuse walkthrough must instruct recreating the Docker Compose container with "
        "'docker compose up -d' so LANGFUSE_* .env changes take effect"
    )
    assert "docker compose restart" not in langfuse_section, (
        "Langfuse walkthrough must not instruct 'docker compose restart', which preserves "
        "stale env_file variables"
    )
    assert "uvicorn" in langfuse_section, (
        "Langfuse walkthrough should clarify restarting uvicorn when running locally with uv"
    )


def test_readme_api_routes_match_fastapi_app() -> None:
    content = _read_readme()
    openapi_paths = fastapi_app.openapi().get("paths", {})
    assert openapi_paths, "FastAPI OpenAPI schema must expose application routes"

    expected_routes: list[tuple[str, str]] = [("GET", "/")]
    for path, operations in openapi_paths.items():
        for method in operations:
            expected_routes.append((method.upper(), path))

    for method, path in expected_routes:
        route_label = f"`{method} {path}`"
        assert route_label in content, (
            f"README.md is missing documented FastAPI route {route_label}"
        )


def test_readme_sample_json_and_sse_payloads_match_schemas_and_ticket_code_format() -> None:
    content = _read_readme()

    mismatched_codes = _find_mismatched_ticket_codes(content)
    assert not mismatched_codes, (
        "README.md contains ticket codes that do not match format_ticket_code(): "
        f"{mismatched_codes}"
    )

    blocks = _extract_fenced_blocks(content)
    json_blocks = [body for info, body in blocks if info.lower() == "json"]
    assert json_blocks, "README.md must include JSON response examples"

    validated_health = 0
    validated_chat = 0
    validated_history = 0
    validated_tickets = 0

    for raw_json in json_blocks:
        parsed = json.loads(raw_json)
        if isinstance(parsed, dict) and {"status", "db"}.issubset(parsed):
            HealthResponse.model_validate(parsed)
            validated_health += 1
        elif isinstance(parsed, dict) and {"thread_id", "intent", "answer"}.issubset(parsed):
            chat_resp = ChatResponse.model_validate(parsed)
            if chat_resp.ticket_code is not None:
                assert not _find_mismatched_ticket_codes(chat_resp.ticket_code)
                assert chat_resp.ticket_code in chat_resp.answer, (
                    "Sample ChatResponse answer must reference ticket_code "
                    f"{chat_resp.ticket_code!r}"
                )
            validated_chat += 1
        elif isinstance(parsed, list) and parsed and {"role", "content"}.issubset(parsed[0]):
            for item in parsed:
                ConversationMessage.model_validate(item)
            validated_history += 1
        elif (
            isinstance(parsed, list)
            and parsed
            and {"ticket_code", "customer_id"}.issubset(parsed[0])
        ):
            for item in parsed:
                ticket = TicketResponse.model_validate(item)
                assert ticket.ticket_code == format_ticket_code(ticket.id), (
                    f"Sample ticket id={ticket.id} must use ticket_code "
                    f"{format_ticket_code(ticket.id)!r}, got {ticket.ticket_code!r}"
                )
            validated_tickets += 1

    assert validated_health >= 1, "Expected at least one HealthResponse JSON example in README.md"
    assert validated_chat >= 2, "Expected at least two ChatResponse JSON examples in README.md"
    assert validated_history >= 1, "Expected at least one thread history JSON example in README.md"
    assert validated_tickets >= 1, "Expected at least one TicketResponse JSON example in README.md"

    sse_blocks = [body for info, body in blocks if "event: token" in body and "data:" in body]
    assert sse_blocks, "README.md must include a sample SSE event stream block"

    parsed_frames = _parse_sse_frames(sse_blocks[0])
    assert parsed_frames, "Sample SSE stream block must contain at least one event frame"
    validated_events = [
        ChatStreamEvent.model_validate({"event": event_name, "data": payload})
        for event_name, payload in parsed_frames
    ]
    event_types = {ev.event for ev in validated_events}
    assert {StreamEventType.TOKEN, StreamEventType.META, StreamEventType.DONE}.issubset(
        event_types
    ), f"Sample SSE stream should include token, meta, and done events; got {event_types}"


def test_readme_seeded_data_summary_matches_seed_builders() -> None:
    content = _read_readme()
    products = build_seed_products()
    orders = build_seed_orders()

    assert f"{len(products)} " in content or f"**{len(products)} " in content, (
        f"README.md must accurately document {len(products)} seeded catalog products"
    )
    assert f"{len(orders)} " in content or f"**{len(orders)} " in content, (
        f"README.md must accurately document {len(orders)} seeded customer orders"
    )

    for category in sorted({product.category for product in products}):
        assert f"`{category}`" in content, (
            f"README.md must document seeded product category `{category}`"
        )

    for customer_id in sorted({order.customer_id for order in orders}):
        assert f"`{customer_id}`" in content, (
            f"README.md must document seeded customer `{customer_id}`"
        )

    order_map = {order.order_number: order for order in orders}
    assert "SR-2026-1001" in order_map
    assert order_map["SR-2026-1001"].customer_id == "user-42"


def test_readme_endpoints_sse_events_and_seeded_examples() -> None:
    content = _read_readme()

    required_api_tokens = (
        "GET /",
        "GET /health",
        '"status": "ok"',
        '"db": "connected"',
        "POST /api/v1/chat",
        "POST /api/v1/chat/stream",
        "GET /api/v1/threads/{thread_id}/history",
        "/api/v1/threads/",
        "GET /api/v1/tickets",
        "curl -N",
        "user-42",
        "SR-2026-1001",
    )
    for token in required_api_tokens:
        assert token in content, f"README.md API section is missing {token!r}"

    assert "/api/v1/health" not in content, (
        "README.md must not reference nonexistent endpoint '/api/v1/health'"
    )

    for sse_event in ("token", "replace", "meta", "done", "error"):
        assert f"`{sse_event}`" in content, f"README.md must document SSE event `{sse_event}`"


def test_readme_documents_ci_and_quality_commands() -> None:
    content = _read_readme()

    required_checks = (
        "uv run ruff check .",
        "uv run ruff format --check .",
        "uv run mypy app scripts",
        "uv run pytest",
        ".github/workflows/ci.yml",
        "gitleaks",
    )
    for snippet in required_checks:
        assert snippet in content, f"README.md is missing quality/CI reference: {snippet!r}"


def test_readme_documents_all_env_example_variables() -> None:
    content = _read_readme()
    env_keys = _parse_env_example_keys()

    missing = [key for key in env_keys if f"`{key}`" not in content]
    assert not missing, f"README.md is missing documentation for .env.example keys: {missing}"

    missing_table_rows = [
        key for key in env_keys if not re.search(rf"^\|\s*`{re.escape(key)}`\s*\|", content, re.M)
    ]
    assert not missing_table_rows, (
        f"README.md configuration table is missing rows for .env.example keys: {missing_table_rows}"
    )


def test_readme_eval_section_matches_golden_dataset_and_cli() -> None:
    content = _read_readme()
    assert EVAL_DATASET_PATH.is_file(), f"Missing golden dataset: {EVAL_DATASET_PATH}"

    dataset = json.loads(EVAL_DATASET_PATH.read_text(encoding="utf-8"))
    assert isinstance(dataset, list) and dataset, (
        "Golden evaluation dataset must be a non-empty list"
    )

    total_cases = len(dataset)
    category_counts = Counter(case["category"] for case in dataset)

    assert re.search(rf"\b{total_cases}\b", content), (
        f"README.md must document exact golden dataset scenario count ({total_cases})"
    )

    for category, count in category_counts.items():
        row_pattern = re.compile(rf"\|\s*`{re.escape(category)}`\s*\|\s*{count}\s*\|")
        assert row_pattern.search(content), (
            f"README.md evaluation table must document {category}={count} scenarios"
        )

    for metric in ("relevance", "groundedness", "tool_accuracy"):
        assert metric in content, f"README.md must document judge metric {metric!r}"

    parser = build_eval_parser()
    parser_flags = [
        opt
        for action in parser._actions
        for opt in action.option_strings
        if opt.startswith("--") and opt != "--help"
    ]
    assert parser_flags, "Expected CLI flags from scripts/run_eval.py argument parser"

    required_eval_cli = ("scripts/run_eval.py", *parser_flags)
    for flag in required_eval_cli:
        assert flag in content, f"README.md must document evaluation CLI flag/script {flag!r}"

    dataset_ids = {case["id"] for case in dataset}
    sample_blocks = [
        body
        for info, body in _extract_fenced_blocks(content)
        if info.lower() in {"text", ""} and "Evaluation Run:" in body
    ]
    assert sample_blocks, "README.md must include an illustrative evaluation summary output block"
    sample_case_ids = [
        line.split("|", 1)[0].strip()
        for line in sample_blocks[0].splitlines()
        if "|" in line and not line.strip().startswith(("ID", "-"))
    ]
    assert sample_case_ids, "Illustrative evaluation summary block must show sample case rows"
    unknown_ids = [case_id for case_id in sample_case_ids if case_id not in dataset_ids]
    assert not unknown_ids, (
        f"Illustrative evaluation table references unknown dataset case IDs: {unknown_ids}"
    )

    lower_content = content.lower()
    assert "illustrative" in lower_content, (
        "README.md must explicitly label any sample evaluation output table as illustrative"
    )
    assert "disposable" in lower_content or "eval-*" in content, (
        "README.md must warn that evaluation ticket scenarios write to the configured database"
    )


def test_readme_knowledge_base_count_matches_repository() -> None:
    content = _read_readme()
    kb_files = [
        p for p in KNOWLEDGE_BASE_DIR.iterdir() if p.is_file() and not p.name.startswith(".")
    ]
    assert kb_files, f"No knowledge base files found under {KNOWLEDGE_BASE_DIR}"
    assert f"{len(kb_files)} " in content or f"**{len(kb_files)} " in content, (
        f"README.md must accurately reflect the {len(kb_files)} knowledge base documents"
    )


def test_readme_relative_markdown_links_and_images_resolve() -> None:
    content = _read_readme()
    targets = _extract_relative_markdown_targets(content)
    assert targets, "README.md should contain at least one verified relative repository link"

    repo_root_resolved = REPO_ROOT.resolve()
    broken: list[str] = []
    disallowed: list[str] = []

    for target in targets:
        clean_path = target.split("#", 1)[0].split("?", 1)[0]
        if not clean_path:
            continue
        normalized_path = Path(clean_path).as_posix()
        if any(
            normalized_path == g.rstrip("/") or normalized_path.startswith(g)
            for g in GITIGNORED_PATHS
        ):
            disallowed.append(target)
        resolved = (REPO_ROOT / clean_path).resolve()
        if not resolved.is_relative_to(repo_root_resolved) or not resolved.exists():
            broken.append(target)

    assert not disallowed, f"README.md links must not reference gitignored paths: {disallowed}"
    assert not broken, f"README.md contains broken relative links/images: {broken}"


def test_readme_excludes_gitignored_paths_from_project_layout() -> None:
    content = _read_readme()
    blocks = _extract_fenced_blocks(content)
    layout_blocks = [
        body for info, body in blocks if info.lower() in {"text", ""} and "pyproject.toml" in body
    ]
    assert layout_blocks, "README.md must include a project layout directory tree block"

    layout_tree = layout_blocks[0]
    for ignored in GITIGNORED_PATHS:
        assert ignored not in layout_tree, (
            f"Project layout tree must not list gitignored path {ignored!r}"
        )


@pytest.mark.parametrize("prefix", FORBIDDEN_SECRET_PREFIXES)
def test_readme_contains_no_secret_prefixes(prefix: str) -> None:
    content = _read_readme()
    assert not _find_secret_prefixes(content, (prefix,)), (
        f"README.md must not contain realistic secret prefix {prefix!r}"
    )


def test_readme_helpers_catch_unclosed_fences_and_secret_prefixes() -> None:
    with pytest.raises(AssertionError, match="Unclosed fenced code block"):
        _extract_fenced_blocks("```mermaid\nflowchart TD\nA --> B\n")

    assert _find_secret_prefixes("OPENAI_API_KEY=sk-test123") == ["sk-"]
    assert _find_secret_prefixes("disk-backed task-runner") == []
    assert _extract_relative_markdown_targets(
        "See [ok](README.md#top) and ![missing](assets/nope.png) and [web](https://example.com)"
    ) == ["README.md#top", "assets/nope.png"]
    assert _find_mismatched_ticket_codes("Ticket TCK-000001 and TCK-0001 and TCK-10000") == [
        ("TCK-000001", "TCK-0001")
    ]
