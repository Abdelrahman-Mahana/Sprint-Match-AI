"""Tests verifying Vercel Functions deployment readiness for SprintMatch AI."""

from __future__ import annotations

import ast
import importlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import create_engine, text
from sqlalchemy.pool import NullPool

from app import discovery, routes_git
from app.agent import CheckpointStore, libpq_url
from app.core import Settings, get_settings
from app.database import create_db_engine, normalize_sqlalchemy_url

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_vercel_json_and_ignore_configuration() -> None:
    vercel_json_path = REPO_ROOT / "vercel.json"
    assert vercel_json_path.exists(), "vercel.json must exist at repository root"

    cfg = json.loads(vercel_json_path.read_text(encoding="utf-8"))
    assert cfg.get("$schema") == "https://openapi.vercel.sh/vercel.json"
    functions = cfg.get("functions", {})
    assert "index.py" in functions
    fn_cfg = functions["index.py"]
    assert isinstance(fn_cfg["maxDuration"], int)
    assert 1 <= fn_cfg["maxDuration"] <= 300

    exclude_files = fn_cfg["excludeFiles"]
    for heavy in ("tests/**", "scripts/**", ".local/**", ".venv/**", "*.pdf", "alembic/**"):
        assert heavy in exclude_files
    assert "app/static" not in exclude_files
    assert "schema_mapping.json" not in exclude_files

    ignore_path = REPO_ROOT / ".vercelignore"
    assert ignore_path.exists(), ".vercelignore must exist at repository root"
    ignore_lines = {line.strip() for line in ignore_path.read_text(encoding="utf-8").splitlines() if line.strip()}
    for required in (
        ".local/",
        ".venv/",
        "tests/",
        "*.pdf",
        ".pytest_cache/",
        ".mypy_cache/",
        ".ruff_cache/",
        ".env",
        ".env.*",
        "*.db",
        "__pycache__/",
    ):
        assert required in ignore_lines


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            "postgres://u:p@ep-cool.neon.tech/neondb?sslmode=require&channel_binding=require",
            "postgresql+psycopg://u:p@ep-cool.neon.tech/neondb?sslmode=require&channel_binding=require",
        ),
        (
            "postgresql://u:p@db.supabase.co:5432/postgres?sslmode=require",
            "postgresql+psycopg://u:p@db.supabase.co:5432/postgres?sslmode=require",
        ),
        (
            "postgresql+psycopg://u:p@localhost:5432/sprintmatch",
            "postgresql+psycopg://u:p@localhost:5432/sprintmatch",
        ),
        (
            "sqlite:///tmp/local.db",
            "sqlite:///tmp/local.db",
        ),
    ],
)
def test_normalize_sqlalchemy_url(raw: str, expected: str) -> None:
    assert normalize_sqlalchemy_url(raw) == expected


def test_create_db_engine_vercel_pool_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict[str, Any] = {}

    def fake_create_engine(url: str, **kwargs: Any) -> Any:
        captured["url"] = url
        captured["kwargs"] = kwargs
        return object()

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setattr("app.database.create_engine", fake_create_engine)

    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=SecretStr("postgres://u:p@host.neon.tech/db?sslmode=require"),
    )
    create_db_engine(settings)

    assert captured["url"] == "postgresql+psycopg://u:p@host.neon.tech/db?sslmode=require"
    assert captured["kwargs"]["poolclass"] is NullPool
    assert "pool_size" not in captured["kwargs"]
    assert "max_overflow" not in captured["kwargs"]
    assert captured["kwargs"]["connect_args"]["prepare_threshold"] is None

    # Non-Vercel Supabase transaction pooler (:6543 / pooler.supabase.com) also disables prepared statements
    captured.clear()
    monkeypatch.delenv("VERCEL", raising=False)
    pooler_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=SecretStr("postgresql://u:p@aws-2-us-east-1.pooler.supabase.com:6543/postgres?sslmode=require"),
    )
    create_db_engine(pooler_settings)
    assert captured["kwargs"]["pool_size"] == pooler_settings.database_pool_size
    assert captured["kwargs"]["pool_pre_ping"] is True
    assert captured["kwargs"]["connect_args"]["prepare_threshold"] is None

    # Direct non-pooler Postgres outside Vercel keeps default psycopg prepare_threshold
    captured.clear()
    direct_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=SecretStr("postgresql://u:p@localhost:5432/sprintmatch"),
    )
    create_db_engine(direct_settings)
    assert "prepare_threshold" not in captured["kwargs"]["connect_args"]


def test_routes_git_strips_html_comments_from_previews() -> None:
    raw_bot_comment = (
        "<!-- walkthrough_start -->\n"
        "<!-- This is an auto-generated comment: summarize by coderabbit.ai -->\n"
        "<strong>Walkthrough</strong> summary ready for review.\n"
        "<details><summary>Share</summary><ul><li>Twitter</li></ul></details>\n"
        "<!-- walkthrough_end -->"
    )
    assert routes_git._clean_comment_text(raw_bot_comment) == "Walkthrough summary ready for review."
    sanitized = routes_git._sanitize_comment_entry({"id": "c1", "body": raw_bot_comment})
    assert sanitized["body"] == "Walkthrough summary ready for review."
    assert "<!--" not in sanitized["body"]
    assert "<details>" not in sanitized["body"]
    assert "<strong>" not in sanitized["body"]


def test_settings_accepts_postgres_url_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_URL", "postgres://user:pass@ep-demo.neon.tech/neondb?sslmode=require")

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.database_url.get_secret_value() == (
        "postgres://user:pass@ep-demo.neon.tech/neondb?sslmode=require"
    )

    # Explicit DATABASE_URL takes precedence over POSTGRES_URL
    monkeypatch.setenv("DATABASE_URL", "postgresql://primary:pw@host/db")
    settings_primary = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings_primary.database_url.get_secret_value() == "postgresql://primary:pw@host/db"


def test_checkpoint_store_url_normalization_and_vercel_default(monkeypatch: pytest.MonkeyPatch) -> None:
    assert libpq_url("postgres://u:p@host/db?sslmode=require") == "postgresql://u:p@host/db?sslmode=require"
    assert (
        libpq_url("postgresql+psycopg://u:p@host/db?sslmode=require")
        == "postgresql://u:p@host/db?sslmode=require"
    )

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("CHECKPOINTER", raising=False)
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url=SecretStr("postgres://u:p@host/db?sslmode=require"),
    )
    store = CheckpointStore(settings)
    assert store.backend == "memory"
    assert store._url == "postgresql://u:p@host/db?sslmode=require"
    assert store.sync_saver() is not None

    # Explicit CHECKPOINTER=postgres is honored even on Vercel
    monkeypatch.setenv("CHECKPOINTER", "postgres")
    store_pg = CheckpointStore(settings)
    assert store_pg.backend == "postgres"


def test_routes_git_readonly_and_vercel_tmp_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vercel_state = tmp_path / "vercel_git_state.json"
    monkeypatch.setattr(routes_git, "_VERCEL_STATE_FILE", vercel_state)
    monkeypatch.setattr(routes_git, "_STATE_FILE", routes_git._DEFAULT_LOCAL_STATE_FILE)

    monkeypatch.setenv("VERCEL", "1")
    assert routes_git._resolve_state_file() == vercel_state

    # Simulate read-only target path raising OSError -> falls back to _VERCEL_STATE_FILE
    monkeypatch.delenv("VERCEL", raising=False)
    readonly_target = tmp_path / "readonly" / "git_hub_state.json"
    monkeypatch.setattr(routes_git, "_STATE_FILE", readonly_target)

    original_write_text = Path.write_text

    def fail_on_readonly(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        if self.parent == readonly_target.parent:
            raise OSError("Read-only file system")
        return original_write_text(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_on_readonly)

    state = routes_git._default_state()
    state["demo_enabled"] = False
    routes_git._save_state(state)

    assert vercel_state.exists()
    saved = json.loads(vercel_state.read_text(encoding="utf-8"))
    assert saved["demo_enabled"] is False


def test_discovery_readonly_save_and_vercel_load_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    vercel_mapping = tmp_path / "tmp_schema_mapping.json"
    repo_mapping = tmp_path / "repo_schema_mapping.json"
    monkeypatch.setattr(discovery, "_VERCEL_MAPPING_FILE", vercel_mapping)

    # Save repo baseline first
    baseline = discovery.SchemaMapping(notes="repo-baseline")
    discovery.save_mapping(baseline, repo_mapping)
    assert repo_mapping.exists()

    # On Vercel with no /tmp mapping yet, load_mapping falls back to repo_mapping
    monkeypatch.setenv("VERCEL", "1")
    loaded = discovery.load_mapping(repo_mapping)
    assert loaded is not None
    assert loaded.notes == "repo-baseline"

    # Simulate read-only target path in save_mapping -> falls back to _VERCEL_MAPPING_FILE
    original_write_text = Path.write_text

    def fail_on_repo(self: Path, data: str, *args: Any, **kwargs: Any) -> int:
        if self == repo_mapping:
            raise OSError("Read-only file system")
        return original_write_text(self, data, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", fail_on_repo)
    updated = discovery.SchemaMapping(notes="tmp-override")
    written_path = discovery.save_mapping(updated, repo_mapping)
    assert written_path == vercel_mapping
    assert vercel_mapping.exists()

    # On Vercel, load_mapping prefers /tmp/schema_mapping.json over repo file
    loaded_vercel = discovery.load_mapping(repo_mapping)
    assert loaded_vercel is not None
    assert loaded_vercel.notes == "tmp-override"


def test_vercel_entrypoint_exports_fastapi_app(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    index_path = REPO_ROOT / "index.py"
    assert index_path.exists(), "index.py entrypoint must exist at repository root"

    # Verify static AST exposes top-level `app = ...` for Vercel's FastAPI detector
    tree = ast.parse(index_path.read_text(encoding="utf-8"))
    top_level_assigns = [
        target.id
        for node in tree.body
        if isinstance(node, ast.Assign)
        for target in node.targets
        if isinstance(target, ast.Name)
    ]
    assert "app" in top_level_assigns

    # Seed a minimal SQLite DB so create_app() succeeds without external Postgres
    db_file = tmp_path / "vercel_boot.db"
    eng = create_engine(f"sqlite:///{db_file}")
    with eng.begin() as conn:
        conn.execute(text("CREATE TABLE employees (id INTEGER PRIMARY KEY, full_name TEXT, email TEXT)"))
        conn.execute(text("INSERT INTO employees (id, full_name, email) VALUES (1, 'Alice', 'a@example.com')"))
    eng.dispose()

    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("DATABASE_URL", f"sqlite:///{db_file}")
    monkeypatch.setenv("LLM_PROVIDER", "none")
    monkeypatch.setenv("CHECKPOINTER", "memory")
    monkeypatch.setenv("SCHEMA_MAPPING_PATH", str(tmp_path / "schema_mapping.json"))
    get_settings.cache_clear()
    sys.modules.pop("index", None)
    try:
        mod = importlib.import_module("index")
        assert isinstance(mod.app, FastAPI)
        with TestClient(mod.app) as client:
            root_resp = client.get("/")
            assert root_resp.status_code == 200
            ready_resp = client.get("/ready")
            assert ready_resp.status_code == 200
            assert ready_resp.json()["status"] == "ready"
    finally:
        sys.modules.pop("index", None)
        get_settings.cache_clear()
