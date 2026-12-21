import ast
import re
from collections.abc import Collection
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CI_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "ci.yml"

FORBIDDEN_SECRET_PREFIXES = ("sk-", "pk-lf-", "sk-lf-", "AIza")
_PINNED_SETUP_UV_RE = re.compile(r"^astral-sh/setup-uv@[0-9a-f]{40}$")

LAYER_BOUNDARY_RULES: dict[str, tuple[Path, bool, frozenset[str]]] = {
    "api_v1": (
        REPO_ROOT / "app" / "api" / "v1",
        True,
        frozenset(
            {
                "sqlalchemy",
                "psycopg",
                "psycopg_pool",
                "app.db",
                "app.repositories",
                "app.ai.llm",
                "langchain_openai",
                "langchain_google_genai",
            }
        ),
    ),
    "services": (
        REPO_ROOT / "app" / "services",
        False,
        frozenset({"fastapi", "starlette", "app.api"}),
    ),
    "repositories": (
        REPO_ROOT / "app" / "repositories",
        False,
        frozenset({"fastapi", "starlette", "app.api", "app.services", "app.ai"}),
    ),
    "schemas": (
        REPO_ROOT / "app" / "schemas",
        False,
        frozenset(
            {
                "fastapi",
                "starlette",
                "sqlalchemy",
                "psycopg",
                "psycopg_pool",
                "app.db",
                "app.repositories",
                "app.services",
                "app.ai",
            }
        ),
    ),
    "scripts": (
        REPO_ROOT / "scripts",
        False,
        frozenset({"fastapi", "starlette", "app.api"}),
    ),
}


def _load_ci_workflow() -> dict[str, Any]:
    assert CI_WORKFLOW_PATH.is_file(), f"Missing CI workflow file: {CI_WORKFLOW_PATH}"
    parsed = yaml.safe_load(CI_WORKFLOW_PATH.read_text(encoding="utf-8"))
    assert isinstance(parsed, dict), "CI workflow YAML must parse to a mapping"
    return parsed


def _get_workflow_triggers(workflow: dict[str, Any]) -> dict[str, Any]:
    # PyYAML 1.1 maps unquoted `on:` to boolean True.
    triggers = workflow.get("on") if "on" in workflow else workflow.get(True)
    assert isinstance(triggers, dict), "CI workflow must define `on:` triggers as a mapping"
    return triggers


def _path_to_module_name(file_path: Path, *, repo_root: Path = REPO_ROOT) -> tuple[str, bool]:
    rel = file_path.resolve().relative_to(repo_root.resolve())
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        return ".".join(parts[:-1]), True
    return ".".join(parts), False


def _resolve_relative_base(module_name: str, *, is_package: bool, level: int) -> str:
    package_parts = module_name.split(".") if is_package else module_name.split(".")[:-1]
    if level <= 1:
        return ".".join(package_parts)
    ascend = level - 1
    if ascend > len(package_parts):
        return ""
    return ".".join(package_parts[:-ascend])


def _collect_imported_modules(
    source: str,
    *,
    module_name: str,
    is_package: bool = False,
) -> set[str]:
    """Return all absolute module and submodule paths imported in Python source."""
    tree = ast.parse(source)
    imported: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.level > 0:
                base = _resolve_relative_base(
                    module_name,
                    is_package=is_package,
                    level=node.level,
                )
                if node.module:
                    resolved_base = f"{base}.{node.module}" if base else node.module
                else:
                    resolved_base = base
            else:
                resolved_base = node.module or ""

            if resolved_base:
                imported.add(resolved_base)
            for alias in node.names:
                if alias.name == "*":
                    continue
                candidate = f"{resolved_base}.{alias.name}" if resolved_base else alias.name
                imported.add(candidate)

    return imported


def _matches_forbidden_prefix(module_path: str, forbidden_prefixes: Collection[str]) -> bool:
    return any(
        module_path == prefix or module_path.startswith(f"{prefix}.")
        for prefix in forbidden_prefixes
    )


def _find_forbidden_imports_in_source(
    source: str,
    *,
    module_name: str,
    is_package: bool = False,
    forbidden_prefixes: Collection[str],
) -> list[str]:
    imported = _collect_imported_modules(
        source,
        module_name=module_name,
        is_package=is_package,
    )
    return sorted(mod for mod in imported if _matches_forbidden_prefix(mod, forbidden_prefixes))


def _find_forbidden_imports_in_file(
    file_path: Path,
    *,
    forbidden_prefixes: Collection[str],
) -> list[str]:
    module_name, is_package = _path_to_module_name(file_path)
    source = file_path.read_text(encoding="utf-8")
    return _find_forbidden_imports_in_source(
        source,
        module_name=module_name,
        is_package=is_package,
        forbidden_prefixes=forbidden_prefixes,
    )


# ---------------------------------------------------------------------------
# GitHub Actions CI Workflow Tests
# ---------------------------------------------------------------------------


def test_ci_workflow_triggers_permissions_and_concurrency() -> None:
    workflow = _load_ci_workflow()
    triggers = _get_workflow_triggers(workflow)

    push_trigger = triggers.get("push")
    assert isinstance(push_trigger, dict), "CI workflow must define `push` trigger mapping"
    branches = push_trigger.get("branches")
    assert isinstance(branches, list) and "main" in branches
    assert "pull_request" in triggers

    assert workflow.get("permissions") == {"contents": "read"}

    concurrency = workflow.get("concurrency")
    assert isinstance(concurrency, dict), "CI workflow must configure concurrency"
    assert isinstance(concurrency.get("group"), str) and concurrency["group"].strip()
    assert concurrency.get("cancel-in-progress") is True


def test_ci_workflow_check_job_structure_and_commands() -> None:
    workflow = _load_ci_workflow()
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict) and "check" in jobs

    check_job = jobs["check"]
    assert isinstance(check_job, dict)
    assert check_job.get("name") == "Lint, Typecheck & Test"
    assert check_job.get("runs-on") == "ubuntu-26.04"

    timeout = check_job.get("timeout-minutes")
    assert isinstance(timeout, int) and not isinstance(timeout, bool) and timeout == 15

    steps = check_job.get("steps")
    assert isinstance(steps, list) and steps

    checkout_steps = [
        s for s in steps if isinstance(s, dict) and s.get("uses") == "actions/checkout@v6"
    ]
    assert len(checkout_steps) == 1

    uv_steps = [
        s
        for s in steps
        if isinstance(s, dict)
        and isinstance(s.get("uses"), str)
        and s["uses"].startswith("astral-sh/setup-uv@")
    ]
    assert len(uv_steps) == 1
    assert _PINNED_SETUP_UV_RE.match(uv_steps[0]["uses"]), (
        f"setup-uv must be pinned to a 40-char commit SHA, got: {uv_steps[0]['uses']!r}"
    )
    assert uv_steps[0].get("with") == {"enable-cache": True}

    run_commands = [
        s["run"].strip() for s in steps if isinstance(s, dict) and isinstance(s.get("run"), str)
    ]
    expected_commands = [
        "uv sync --locked",
        "uv run --frozen ruff check .",
        "uv run --frozen ruff format --check .",
        "uv run --frozen mypy app scripts",
        "uv run --frozen pytest",
    ]
    for command in expected_commands:
        assert command in run_commands, f"Missing expected CI command: {command!r}"

    sync_idx = run_commands.index("uv sync --locked")
    for command in expected_commands[1:]:
        assert sync_idx < run_commands.index(command), (
            f"{command!r} must run after `uv sync --locked`"
        )


def test_ci_workflow_security_job_structure_and_least_privilege() -> None:
    workflow = _load_ci_workflow()
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict) and "security" in jobs

    security_job = jobs["security"]
    assert isinstance(security_job, dict)
    assert security_job.get("name") == "Security Scan"
    assert security_job.get("runs-on") == "ubuntu-26.04"

    timeout = security_job.get("timeout-minutes")
    assert isinstance(timeout, int) and not isinstance(timeout, bool) and timeout == 10

    assert security_job.get("permissions") == {
        "contents": "read",
        "pull-requests": "read",
    }

    steps = security_job.get("steps")
    assert isinstance(steps, list) and steps

    checkout_steps = [
        s for s in steps if isinstance(s, dict) and s.get("uses") == "actions/checkout@v6"
    ]
    assert len(checkout_steps) == 1
    assert checkout_steps[0].get("with") == {"fetch-depth": 0}

    gitleaks_steps = [
        s for s in steps if isinstance(s, dict) and s.get("uses") == "gitleaks/gitleaks-action@v3"
    ]
    assert len(gitleaks_steps) == 1
    env = gitleaks_steps[0].get("env")
    assert isinstance(env, dict)
    assert env.get("GITHUB_TOKEN") == "${{ secrets.GITHUB_TOKEN }}"
    assert env.get("GITLEAKS_ENABLE_COMMENTS") == "false"
    assert env.get("GITLEAKS_ENABLE_UPLOAD_ARTIFACT") == "false"


def test_ci_workflow_all_jobs_have_positive_timeouts_and_no_write_permissions() -> None:
    workflow = _load_ci_workflow()
    jobs = workflow.get("jobs")
    assert isinstance(jobs, dict) and set(jobs.keys()) == {"check", "security"}

    for job_name, job_cfg in jobs.items():
        assert isinstance(job_cfg, dict)
        timeout = job_cfg.get("timeout-minutes")
        assert isinstance(timeout, int) and not isinstance(timeout, bool) and timeout > 0, (
            f"Job {job_name!r} must set a positive integer timeout-minutes"
        )
        permissions = job_cfg.get("permissions")
        if permissions is not None:
            assert isinstance(permissions, dict)
            for scope, level in permissions.items():
                assert level == "read", (
                    f"Job {job_name!r} permission {scope!r} must be read-only, got {level!r}"
                )


def test_ci_workflow_has_no_secret_like_prefixes() -> None:
    raw_text = CI_WORKFLOW_PATH.read_text(encoding="utf-8")
    for prefix in FORBIDDEN_SECRET_PREFIXES:
        assert prefix not in raw_text, f"Forbidden secret-like prefix {prefix!r} found in ci.yml"


# ---------------------------------------------------------------------------
# Repository-Wide AST Layer-Boundary Enforcement
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("layer_name", sorted(LAYER_BOUNDARY_RULES))
def test_repository_layer_import_boundaries(layer_name: str) -> None:
    directory, exclude_init, forbidden_prefixes = LAYER_BOUNDARY_RULES[layer_name]
    assert directory.is_dir(), f"Expected layer directory does not exist: {directory}"

    py_files = sorted(
        path for path in directory.glob("*.py") if not (exclude_init and path.name == "__init__.py")
    )
    assert py_files, f"No Python modules found in {directory}"

    violations: dict[str, list[str]] = {}
    for py_file in py_files:
        found = _find_forbidden_imports_in_file(
            py_file,
            forbidden_prefixes=forbidden_prefixes,
        )
        if found:
            rel_path = str(py_file.relative_to(REPO_ROOT))
            violations[rel_path] = found

    assert not violations, f"Layer boundary violations in {layer_name}: {violations}"


@pytest.mark.parametrize(
    ("source", "module_name", "forbidden", "expected_violations"),
    [
        (
            "import sqlalchemy.orm as sa_orm\n",
            "app.api.v1.chat",
            frozenset({"sqlalchemy"}),
            ["sqlalchemy.orm"],
        ),
        (
            "from app.repositories import ticket as ticket_repo\n",
            "app.api.v1.tickets",
            frozenset({"app.repositories"}),
            ["app.repositories", "app.repositories.ticket"],
        ),
        (
            "from ...db import models as db_models\n",
            "app.api.v1.health",
            frozenset({"app.db"}),
            ["app.db", "app.db.models"],
        ),
        (
            "from .. import api as api_pkg\n",
            "app.services.chat",
            frozenset({"app.api"}),
            ["app.api"],
        ),
        (
            "def lazy() -> None:\n    from ..services.order import OrderService as OS\n",
            "app.repositories.order",
            frozenset({"app.services"}),
            ["app.services.order", "app.services.order.OrderService"],
        ),
        (
            "from ..ai import llm as llm_mod\n",
            "app.schemas.chat",
            frozenset({"app.ai"}),
            ["app.ai", "app.ai.llm"],
        ),
    ],
)
def test_ast_import_checker_catches_relative_aliased_and_lazy_forbidden_imports(
    source: str,
    module_name: str,
    forbidden: frozenset[str],
    expected_violations: list[str],
) -> None:
    violations = _find_forbidden_imports_in_source(
        source,
        module_name=module_name,
        forbidden_prefixes=forbidden,
    )
    assert violations == expected_violations


def test_ast_import_checker_ignores_non_matching_prefix_siblings() -> None:
    source = (
        "import app.api_utils\n"
        "from app.services_extra import helper\n"
        "from fastapi_like import fake\n"
    )
    violations = _find_forbidden_imports_in_source(
        source,
        module_name="app.services.example",
        forbidden_prefixes=frozenset({"app.api", "app.services", "fastapi"}),
    )
    assert violations == []
