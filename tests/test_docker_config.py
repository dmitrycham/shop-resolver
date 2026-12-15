import json
import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent

FORBIDDEN_SECRET_PREFIXES = ("sk-", "pk-lf-", "sk-lf-", "AIza")

REQUIRED_DOCKERIGNORE_ENTRIES = {
    ".git",
    ".venv",
    ".env",
    ".agents",
    ".pipeline",
    "AGENTS.md",
    "tests",
}


def _extract_service_block(compose_text: str, service_name: str) -> str:
    """Return the indented YAML block for a top-level compose service."""
    lines = compose_text.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if line == f"  {service_name}:":
            start_idx = idx + 1
            break
    assert start_idx is not None, f"Service '{service_name}' not found in docker-compose.yml"

    block_lines: list[str] = []
    for line in lines[start_idx:]:
        if line and not line.startswith("    "):
            break
        block_lines.append(line)
    return "\n".join(block_lines)


@pytest.mark.parametrize("filename", ["Dockerfile", ".dockerignore", "docker-compose.yml"])
def test_container_files_exist(filename: str) -> None:
    assert (REPO_ROOT / filename).is_file(), f"Missing container config file: {filename}"


def test_docker_compose_postgres_service_config() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    postgres_block = _extract_service_block(compose_text, "postgres")

    assert "image: pgvector/pgvector:pg16" in postgres_block
    assert "healthcheck:" in postgres_block
    assert "pg_isready" in postgres_block
    assert re.search(
        r'(?m)^\s*-\s*["\']?127\.0\.0\.1:\$\{POSTGRES_PORT:-5434\}:5432["\']?\s*$',
        postgres_block,
    )
    assert not re.search(
        r'(?m)^\s*-\s*["\']?(?:0\.0\.0\.0:)?(?:\$\{POSTGRES_PORT:-5434\}|5432|5434):5432["\']?\s*$',
        postgres_block,
    )
    assert "postgres_data:/var/lib/postgresql/data" in postgres_block
    assert re.search(r"(?m)^volumes:\s*\n\s+postgres_data:", compose_text)


def test_docker_compose_app_service_config() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    app_block = _extract_service_block(compose_text, "app")

    assert "build: ." in app_block
    assert "env_file:" in app_block
    assert "path: .env" in app_block
    assert "required: false" in app_block
    assert "depends_on:" in app_block
    assert "postgres:" in app_block
    assert "condition: service_healthy" in app_block
    assert "DATABASE_URL:" in app_block
    assert "@postgres:5432/" in app_block
    assert '"8000:8000"' in app_block or "8000:8000" in app_block


def test_docker_compose_has_no_secret_like_prefixes() -> None:
    compose_text = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")

    for prefix in FORBIDDEN_SECRET_PREFIXES:
        assert prefix not in compose_text


def _extract_final_stage(dockerfile_text: str) -> str:
    """Return the Dockerfile instructions belonging to the final runtime FROM stage."""
    from_matches = list(re.finditer(r"(?im)^[ \t]*FROM\s+", dockerfile_text))
    assert from_matches, "Dockerfile must define at least one FROM stage"
    return dockerfile_text[from_matches[-1].start() :]


def _get_effective_non_root_user_match(stage_text: str) -> re.Match[str]:
    """Return the final USER directive in the runtime stage and assert it is non-root."""
    user_matches = list(re.finditer(r"(?im)^[ \t]*USER\s+([^\s#]+)", stage_text))
    assert user_matches, "Dockerfile runtime stage must set a non-root USER"

    final_user_match = user_matches[-1]
    user_spec = final_user_match.group(1).strip()
    user_identity = user_spec.split(":", maxsplit=1)[0].strip()

    assert user_identity.lower() != "root", (
        f"Dockerfile effective runtime USER must not be root (found: {user_spec!r})"
    )
    assert not (user_identity.isdigit() and int(user_identity) == 0), (
        f"Dockerfile effective runtime USER must not use UID 0 (found: {user_spec!r})"
    )
    return final_user_match


def _normalize_copy_path(path_value: str, *, allow_trailing_slash: bool) -> str:
    normalized = path_value.strip()
    if normalized.startswith("./") and len(normalized) > 2:
        normalized = normalized[2:]
    if allow_trailing_slash:
        normalized = normalized.rstrip("/")
    return normalized


def _parse_copy_operands(raw_args: str) -> tuple[list[str], str] | None:
    """Parse Dockerfile COPY operands in either shell form or JSON-array exec form."""
    remaining = raw_args.strip()
    while remaining.startswith("--"):
        parts = remaining.split(maxsplit=1)
        if len(parts) < 2:
            return None
        remaining = parts[1].lstrip()

    if remaining.startswith("["):
        try:
            parsed = json.loads(remaining)
        except json.JSONDecodeError:
            return None
        if (
            not isinstance(parsed, list)
            or len(parsed) < 2
            or not all(isinstance(item, str) and item.strip() for item in parsed)
        ):
            return None
        return parsed[:-1], parsed[-1]

    tokens = remaining.split()
    if len(tokens) < 2:
        return None
    return tokens[:-1], tokens[-1]


def _find_copy_instruction_offset(
    stage_text: str,
    *,
    expected_source: str,
    expected_dest: str | None = None,
    allow_trailing_slash: bool = True,
) -> int | None:
    """Return the character offset of a COPY instruction matching source and optional dest."""
    norm_expected_source = _normalize_copy_path(
        expected_source,
        allow_trailing_slash=allow_trailing_slash,
    )
    norm_expected_dest = (
        _normalize_copy_path(expected_dest, allow_trailing_slash=allow_trailing_slash)
        if expected_dest is not None
        else None
    )

    for match in re.finditer(r"(?im)^[ \t]*COPY[ \t]+(.+?)[ \t]*$", stage_text):
        parsed = _parse_copy_operands(match.group(1))
        if parsed is None:
            continue
        sources, dest = parsed
        norm_sources = [
            _normalize_copy_path(src, allow_trailing_slash=allow_trailing_slash) for src in sources
        ]
        if norm_expected_source not in norm_sources:
            continue
        if norm_expected_dest is not None:
            norm_dest = _normalize_copy_path(dest, allow_trailing_slash=allow_trailing_slash)
            if norm_dest != norm_expected_dest:
                continue
        return match.start()

    return None


def test_dockerfile_uses_supported_python_non_root_user_and_uvicorn() -> None:
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    runtime_stage = _extract_final_stage(dockerfile_text)

    assert "FROM python:3.13-slim" in dockerfile_text
    assert "uv sync --frozen --no-dev" in dockerfile_text
    _get_effective_non_root_user_match(runtime_stage)
    assert "EXPOSE 8000" in runtime_stage
    assert "uvicorn" in runtime_stage
    assert "app.main:app" in runtime_stage


def test_dockerfile_copies_alembic_files_before_non_root_user() -> None:
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    runtime_stage = _extract_final_stage(dockerfile_text)

    alembic_ini_offset = _find_copy_instruction_offset(
        runtime_stage,
        expected_source="alembic.ini",
        allow_trailing_slash=False,
    )
    alembic_dir_offset = _find_copy_instruction_offset(
        runtime_stage,
        expected_source="alembic",
    )
    user_match = _get_effective_non_root_user_match(runtime_stage)

    assert alembic_ini_offset is not None, "Dockerfile must copy alembic.ini"
    assert alembic_dir_offset is not None, "Dockerfile must copy alembic/ directory"
    assert alembic_ini_offset < user_match.start()
    assert alembic_dir_offset < user_match.start()


def test_dockerfile_copies_knowledge_base_and_scripts_before_non_root_user() -> None:
    dockerfile_text = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    runtime_stage = _extract_final_stage(dockerfile_text)

    kb_offset = _find_copy_instruction_offset(
        runtime_stage,
        expected_source="data/knowledge_base",
        expected_dest="./data/knowledge_base",
    )
    scripts_offset = _find_copy_instruction_offset(
        runtime_stage,
        expected_source="scripts",
        expected_dest="./scripts",
    )
    user_match = _get_effective_non_root_user_match(runtime_stage)

    assert kb_offset is not None, "Dockerfile must copy data/knowledge_base"
    assert scripts_offset is not None, "Dockerfile must copy scripts/"
    assert kb_offset < user_match.start()
    assert scripts_offset < user_match.start()


@pytest.mark.parametrize(
    "bad_dockerfile",
    [
        "FROM python:3.13-slim\nUSER 0:0\n",
        "FROM python:3.13-slim\nUSER 0\n",
        "FROM python:3.13-slim\nUSER root\n",
        "FROM python:3.13-slim\nUSER appuser\nUSER root\n",
        "FROM python:3.13-slim\nUSER appuser\nUSER 0:0\n",
        "FROM python:3.13-slim\nUSER appuser\n  USER 0:0\n",
        "FROM python:3.13-slim\nUSER appuser\n\tUSER root\n",
        'FROM python:3.13-slim\nUSER appuser\nFROM python:3.13-slim\nCMD ["true"]\n',
        'FROM python:3.13-slim\nUSER appuser\n  FROM python:3.13-slim\nCMD ["true"]\n',
        'FROM python:3.13-slim\nUSER appuser\n\tFROM python:3.13-slim\nCMD ["true"]\n',
    ],
)
def test_effective_non_root_user_check_rejects_root_uid_zero_and_reverted_user(
    bad_dockerfile: str,
) -> None:
    runtime_stage = _extract_final_stage(bad_dockerfile)
    with pytest.raises(AssertionError):
        _get_effective_non_root_user_match(runtime_stage)


@pytest.mark.parametrize(
    "valid_dockerfile",
    [
        (
            "FROM python:3.13-slim\n"
            "COPY alembic.ini ./\n"
            "COPY alembic ./alembic\n"
            "COPY data/knowledge_base ./data/knowledge_base\n"
            "COPY scripts ./scripts\n"
            "USER appuser\n"
        ),
        (
            "  FROM python:3.13-slim\n"
            '  COPY ["alembic.ini", "./"]\n'
            '  COPY ["alembic/", "./alembic/"]\n'
            '  COPY ["data/knowledge_base", "./data/knowledge_base"]\n'
            '  COPY --chown=appuser:appuser ["scripts", "./scripts"]\n'
            "  USER appuser\n"
        ),
    ],
)
def test_dockerfile_copy_and_user_helpers_accept_shell_and_json_array_forms(
    valid_dockerfile: str,
) -> None:
    runtime_stage = _extract_final_stage(valid_dockerfile)
    user_match = _get_effective_non_root_user_match(runtime_stage)

    alembic_ini = _find_copy_instruction_offset(
        runtime_stage,
        expected_source="alembic.ini",
        allow_trailing_slash=False,
    )
    alembic_dir = _find_copy_instruction_offset(runtime_stage, expected_source="alembic")
    kb = _find_copy_instruction_offset(
        runtime_stage,
        expected_source="data/knowledge_base",
        expected_dest="./data/knowledge_base",
    )
    scripts = _find_copy_instruction_offset(
        runtime_stage,
        expected_source="scripts",
        expected_dest="./scripts",
    )

    assert alembic_ini is not None and alembic_ini < user_match.start()
    assert alembic_dir is not None and alembic_dir < user_match.start()
    assert kb is not None and kb < user_match.start()
    assert scripts is not None and scripts < user_match.start()


def test_dockerfile_copy_helper_rejects_mismatched_dest_and_malformed_json() -> None:
    stage = (
        "FROM python:3.13-slim\n"
        'COPY ["data/knowledge_base", "./wrong_dir"]\n'
        'COPY ["scripts", "./scripts"\n'
        "COPY data/knowledge_base\n"
        "USER appuser\n"
    )
    assert (
        _find_copy_instruction_offset(
            stage,
            expected_source="data/knowledge_base",
            expected_dest="./data/knowledge_base",
        )
        is None
    )
    assert (
        _find_copy_instruction_offset(
            stage,
            expected_source="scripts",
            expected_dest="./scripts",
        )
        is None
    )


def test_dockerignore_excludes_sensitive_and_dev_paths() -> None:
    entries = {
        line.strip()
        for line in (REPO_ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    missing = REQUIRED_DOCKERIGNORE_ENTRIES - entries
    assert not missing, f".dockerignore is missing entries: {sorted(missing)}"
