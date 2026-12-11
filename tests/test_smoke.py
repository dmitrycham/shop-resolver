import importlib
import tomllib
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

APP_PACKAGES = [
    "app",
    "app.core",
    "app.api",
    "app.api.v1",
    "app.schemas",
    "app.db",
    "app.repositories",
    "app.services",
    "app.ai",
]

REQUIRED_SCAFFOLD_FILES = [
    "pyproject.toml",
    ".python-version",
    ".env.example",
    "AGENTS.md",
    ".gitignore",
    "scripts/.gitkeep",
    "data/knowledge_base/.gitkeep",
]

REQUIRED_ENV_KEYS = {
    "APP_ENV",
    "DATABASE_URL",
    "LLM_PROVIDER",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "EMBEDDING_DIM",
    "SIMILARITY_THRESHOLD",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_HOST",
}

FORBIDDEN_SECRET_PREFIXES = ("sk-", "pk-lf-", "sk-lf-", "AIza")

REQUIRED_GITIGNORE_ENTRIES = {
    ".agents/",
    ".pipeline/",
    ".venv/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    ".coverage",
    ".env",
}


@pytest.mark.parametrize("package_name", APP_PACKAGES)
def test_app_packages_importable(package_name: str) -> None:
    module = importlib.import_module(package_name)
    assert module.__name__ == package_name


@pytest.mark.parametrize("relative_path", REQUIRED_SCAFFOLD_FILES)
def test_required_scaffold_files_exist(relative_path: str) -> None:
    target = REPO_ROOT / relative_path
    assert target.is_file(), f"Missing required scaffold file: {relative_path}"


def test_gitignore_preserves_required_entries() -> None:
    lines = {
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    missing = REQUIRED_GITIGNORE_ENTRIES - lines
    assert not missing, f".gitignore is missing entries: {sorted(missing)}"


def test_env_example_documents_required_keys_without_real_secrets() -> None:
    entries: dict[str, str] = {}
    for raw_line in (REPO_ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        assert "=" in line, f"Malformed .env.example line: {line}"
        key, value = line.split("=", maxsplit=1)
        entries[key.strip()] = value.strip()

    missing_keys = REQUIRED_ENV_KEYS - entries.keys()
    assert not missing_keys, f".env.example is missing keys: {sorted(missing_keys)}"

    for key, value in entries.items():
        for prefix in FORBIDDEN_SECRET_PREFIXES:
            assert not value.startswith(prefix), (
                f".env.example key {key} appears to contain a secret-like prefix ({prefix})"
            )


def test_pyproject_toml_configuration() -> None:
    with (REPO_ROOT / "pyproject.toml").open("rb") as fh:
        data = tomllib.load(fh)

    assert data["project"]["name"] == "shop-resolver"
    assert data["project"]["requires-python"] == ">=3.12,<3.14"
    assert data["tool"]["uv"]["package"] is False
    assert data["tool"]["ruff"]["target-version"] == "py312"
    assert data["tool"]["mypy"]["strict"] is True
    assert data["tool"]["pytest"]["ini_options"]["testpaths"] == ["tests"]


def test_python_version_within_supported_range() -> None:
    version_text = (REPO_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    parts = [int(part) for part in version_text.split(".")]
    assert len(parts) >= 2
    major, minor = parts[0], parts[1]
    assert (major, minor) >= (3, 12)
    assert (major, minor) < (3, 14)


def test_agents_md_contains_core_guidelines() -> None:
    content = (REPO_ROOT / "AGENTS.md").read_text(encoding="utf-8")
    for expected in (
        "api/",
        "services/",
        "repositories/",
        "app.core.config.settings",
        "uv run ruff check .",
        "uv run ruff format --check .",
        "uv run mypy app",
        "uv run pytest",
        "alembic upgrade head",
    ):
        assert expected in content, f"AGENTS.md missing expected guideline reference: {expected}"
