"""Comprehensive tests for GitHub & GitLab Delivery Intelligence Backend (`app/routes_git.py`).

Covers:
1. Repository identifier parsing, token masking, and SSRF protection on `base_url`.
2. GitHub REST v3 & GitLab REST v4 live client parsing, issue creation, and comment posting via `httpx.MockTransport`.
3. DB-synced workspace baseline across all 6 delivery states, handle mappings, KPI calculations, and developer matrix.
4. Full HTTP endpoint lifecycle (`/api/v1/git/*`): dashboard filters, test, connect, patch, sync, push-issue, comment, delete, demo/reset.
5. Agent assignment -> reassignment -> unassignment hooks (workspace + live writable `auto_create_issue_on_assign`) and `get_git_intelligence_snapshot`.
"""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text

from app import routes_git
from app.adaptive import resolve
from app.core import ApiKeyConfig, InputValidationError, Settings, hash_api_key
from app.domain import Role
from app.engine import AppContainer
from app.main import create_app


def _create_sqlite_workforce_db(tmp_path: Path, name: str = "git_test.db", emp_count: int = 8) -> tuple[Any, str]:
    db_file = tmp_path / name
    url = f"sqlite:///{db_file.as_posix()}"
    engine = create_engine(url)
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE TABLE departments (
                    id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE employees (
                    id INTEGER PRIMARY KEY,
                    employee_code TEXT NOT NULL,
                    full_name TEXT NOT NULL,
                    email TEXT NOT NULL,
                    job_title TEXT NOT NULL,
                    department_id INTEGER,
                    status TEXT NOT NULL DEFAULT 'ACTIVE'
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE project_task (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    task_code TEXT NOT NULL,
                    name TEXT NOT NULL,
                    description TEXT,
                    employee_id INTEGER,
                    planned_hours REAL DEFAULT 12.0,
                    priority TEXT DEFAULT 'HIGH',
                    stage TEXT DEFAULT 'IN_PROGRESS',
                    planned_date_begin TEXT,
                    date_deadline TEXT
                )
                """
            )
        )
        conn.execute(text("INSERT INTO departments (id, name) VALUES (1, 'Platform Engineering'), (2, 'Mobile & ERP')"))

        sample_people = [
            ("EMP-001", "Ahmed Hassan", "ahmed.hassan@sprintmatch.io", "Principal Backend Engineer", 1),
            ("EMP-002", "Sara El-Sayed", "sara.elsayed@sprintmatch.io", "Staff Distributed Systems Engineer", 1),
            ("EMP-003", "Yasser Mahmoud", "yasser.mahmoud@sprintmatch.io", "Tech Lead", 1),
            ("EMP-004", "Mariam Nabil", "mariam.nabil@sprintmatch.io", "Senior Frontend Engineer", 2),
            ("EMP-005", "Omar Farouk", "omar.farouk@sprintmatch.io", "Mobile Architecture Lead", 2),
            ("EMP-006", "Nourhan Tarek", "nourhan.tarek@sprintmatch.io", "DevOps & Reliability Engineer", 1),
            ("EMP-007", "Karim Adel", "karim.adel@sprintmatch.io", "Data & AI Engineer", 1),
            ("EMP-008", "Heba Mostafa", "heba.mostafa@sprintmatch.io", "QA Automation Lead", 2),
            ("EMP-009", "Tamer Shawky", "tamer.shawky@sprintmatch.io", "ERP Integration Engineer", 2),
            ("EMP-010", "Dina Zaki", "dina.zaki@sprintmatch.io", "Security Engineer", 1),
        ]
        for idx in range(emp_count):
            code, full_name, email, title, dept_id = sample_people[idx % len(sample_people)]
            if idx >= len(sample_people):
                code = f"EMP-{idx + 1:03d}"
                full_name = f"{full_name} {idx + 1}"
                email = f"dev{idx + 1}@sprintmatch.io"
            conn.execute(
                text(
                    "INSERT INTO employees (id, employee_code, full_name, email, job_title, department_id, status) "
                    "VALUES (:id, :code, :name, :email, :title, :dept, 'ACTIVE')"
                ),
                {
                    "id": idx + 1,
                    "code": code,
                    "name": full_name,
                    "email": email,
                    "title": title,
                    "dept": dept_id,
                },
            )

        sample_tasks = [
            ("SM-201", "Implement OAuth2 PKCE token exchange gateway", 1, 14.0, "HIGH"),
            ("SM-202", "Optimize PostgreSQL slot overlap indexing", 2, 16.0, "URGENT"),
            ("SM-203", "Build GitLab webhook signature validator", 3, 10.0, "HIGH"),
            ("SM-204", "Design executive delivery pulse telemetry UI", 4, 12.0, "MEDIUM"),
            ("SM-205", "Sync offline attendance queue for iOS & Android", 5, 16.0, "HIGH"),
            ("SM-206", "Harden multi-tenant audit log retention worker", 6, 8.0, "MEDIUM"),
            ("SM-207", "Add LangGraph tool execution latency histograms", 7, 12.0, "HIGH"),
        ]
        now_dt = datetime.now(UTC)
        for tidx, (tcode, tname, emp_id, hours, prio) in enumerate(sample_tasks):
            if emp_id > emp_count:
                emp_id = 1
            dl = (now_dt + timedelta(days=4 + tidx)).isoformat()
            conn.execute(
                text(
                    "INSERT INTO project_task (task_code, name, description, employee_id, planned_hours, priority, stage, date_deadline) "
                    "VALUES (:code, :name, :desc, :emp_id, :hrs, :prio, 'IN_PROGRESS', :dl)"
                ),
                {
                    "code": tcode,
                    "name": tname,
                    "desc": f"Engineering specification for {tcode}: {tname}",
                    "emp_id": emp_id,
                    "hrs": hours,
                    "prio": prio,
                    "dl": dl,
                },
            )
    return engine, url


def _build_test_app_and_container(engine: Any, url: str, tmp_path: Path) -> tuple[TestClient, AppContainer]:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        environment="test",
        database_url=url,
        llm_provider="none",
        log_json=False,
        checkpointer="memory",
        schema_mapping_path=str(tmp_path / f"mapping_{uuid.uuid4().hex[:6]}.json"),
        api_keys=[
            ApiKeyConfig(
                name="test-mgr",
                role=Role.MANAGER,
                company_code="NDS",
                key_sha256=hash_api_key("mgr-secret"),
            ),
            ApiKeyConfig(
                name="test-viewer",
                role=Role.VIEWER,
                company_code="NDS",
                key_sha256=hash_api_key("viewer-secret"),
            ),
        ],
        rate_limit_per_minute=1000,
    )
    resolved = resolve(engine, settings, db_url_masked=url)
    container = AppContainer(
        settings,
        resolved.factory,
        None,
        adapter_kind=resolved.kind,
        schema_mapping=resolved.mapping,
    )
    client = TestClient(create_app(settings, container))
    return client, container


@pytest.fixture(autouse=True)
def _isolated_git_state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    state_file = tmp_path / "isolated_git_hub_state.json"
    monkeypatch.setattr(routes_git, "_STATE_FILE", state_file)
    return state_file


# ===========================================================================
# 1. Security: SSRF Guard, Repo Parsing & Token Masking
# ===========================================================================


def test_repo_parsing_and_token_masking() -> None:
    assert routes_git.parse_repo_identifier("github", "octocat/Hello-World") == ("octocat/Hello-World", None)
    assert routes_git.parse_repo_identifier("github", "https://github.com/octocat/Hello-World.git") == (
        "octocat/Hello-World",
        None,
    )
    assert routes_git.parse_repo_identifier("gitlab", "group/subgroup/erp-core") == (
        "group/subgroup/erp-core",
        None,
    )
    assert routes_git.parse_repo_identifier(
        "gitlab", "https://gitlab.corp.example.com/platform/team/mobile-app/-/merge_requests"
    ) == ("platform/team/mobile-app", "https://gitlab.corp.example.com")

    with pytest.raises(InputValidationError):
        routes_git.parse_repo_identifier("github", "only-one-segment")
    with pytest.raises(InputValidationError):
        routes_git.parse_repo_identifier("github", "owner/sub/too-many-for-github")

    raw_gh = "ghp_SuperSecretTokenValue9876543210ABCD"
    masked_gh = routes_git.mask_git_token(raw_gh)
    assert masked_gh is not None
    assert raw_gh not in masked_gh
    assert masked_gh.startswith("ghp_")
    assert masked_gh.endswith("ABCD")

    raw_gl = "glpat-UltraSecretGitLabPatTokenXYZ9"
    masked_gl = routes_git.mask_git_token(raw_gl)
    assert masked_gl is not None
    assert raw_gl not in masked_gl
    assert masked_gl.endswith("XYZ9")


@pytest.mark.parametrize(
    "blocked_url",
    [
        "http://api.github.com",
        "https://127.0.0.1/api/v4",
        "https://localhost:8443/api/v4",
        "https://169.254.169.254/latest/meta-data",
        "https://10.0.0.15/api/v4",
        "https://192.168.1.20/api/v3",
        "https://172.16.5.4/api/v4",
        "https://[::1]/api/v4",
        "https://metadata.google.internal/computeMetadata/v1",
        "https://user:pass@gitlab.com/api/v4",
    ],
)
def test_ssrf_guard_blocks_private_loopback_metadata_and_http(blocked_url: str) -> None:
    with pytest.raises(InputValidationError):
        routes_git.validate_and_normalize_base_url("gitlab", blocked_url, resolve_dns=False)


def test_ssrf_guard_allows_standard_and_enterprise_https_hosts() -> None:
    assert routes_git.validate_and_normalize_base_url("github", None) == "https://api.github.com"
    assert routes_git.validate_and_normalize_base_url("gitlab", None) == "https://gitlab.com/api/v4"
    assert (
        routes_git.validate_and_normalize_base_url("gitlab", "https://gitlab.enterprise.example.com")
        == "https://gitlab.enterprise.example.com/api/v4"
    )
    assert (
        routes_git.validate_and_normalize_base_url("github", "https://ghe.enterprise.example.com")
        == "https://ghe.enterprise.example.com/api/v3"
    )


# ===========================================================================
# 2. Real GitHub REST v3 & GitLab REST v4 Client via httpx.MockTransport
# ===========================================================================


def _github_mock_transport(captured_posts: list[tuple[str, Any]]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET" and path == "/repos/acme/sprint-api":
            return httpx.Response(
                200,
                json={
                    "full_name": "acme/sprint-api",
                    "html_url": "https://github.com/acme/sprint-api",
                    "default_branch": "main",
                    "visibility": "private",
                    "private": True,
                    "has_issues": True,
                    "open_issues_count": 3,
                    "permissions": {"push": True, "admin": False},
                },
            )
        if request.method == "GET" and path == "/user":
            return httpx.Response(200, json={"login": "yasser.mahmoud", "name": "Yasser Mahmoud"})
        if request.method == "GET" and path == "/repos/acme/sprint-api/pulls":
            return httpx.Response(
                200,
                json=[
                    {
                        "number": 42,
                        "title": "[SM-201] Implement OAuth2 PKCE token exchange gateway",
                        "body": "Implements PKCE challenge verification for SM-201",
                        "state": "closed",
                        "merged_at": "2026-12-30T10:15:00Z",
                        "draft": False,
                        "html_url": "https://github.com/acme/sprint-api/pull/42",
                        "head": {"ref": "feat/sm-201-oauth2-pkce"},
                        "user": {"login": "ahmed.hassan", "name": "Ahmed Hassan"},
                        "merged_by": {"login": "yasser.mahmoud", "name": "Yasser Mahmoud"},
                        "requested_reviewers": [{"login": "sara.elsayed"}],
                        "labels": [{"name": "approved"}],
                        "comments": 1,
                        "review_comments": 0,
                        "commits": 4,
                        "created_at": "2026-12-29T14:00:00Z",
                        "updated_at": "2026-12-30T10:15:00Z",
                    },
                    {
                        "number": 45,
                        "title": "[SM-202] Optimize PostgreSQL slot overlap indexing",
                        "body": "GIN index migration for SM-202",
                        "state": "open",
                        "merged_at": None,
                        "draft": False,
                        "html_url": "https://github.com/acme/sprint-api/pull/45",
                        "head": {"ref": "feat/sm-202-pg-slot-idx"},
                        "user": {"login": "sara.elsayed", "name": "Sara El-Sayed"},
                        "requested_reviewers": [{"login": "yasser.mahmoud"}],
                        "labels": [{"name": "changes-requested"}],
                        "comments": 1,
                        "review_comments": 0,
                        "commits": 2,
                        "created_at": "2026-12-30T08:00:00Z",
                        "updated_at": "2026-12-30T11:20:00Z",
                    },
                ],
            )
        if request.method == "GET" and path == "/repos/acme/sprint-api/issues":
            return httpx.Response(
                200,
                json=[
                    # Item with pull_request key MUST be filtered out of pure issues!
                    {
                        "number": 45,
                        "title": "[SM-202] Optimize PostgreSQL slot overlap indexing",
                        "state": "open",
                        "pull_request": {"url": "https://api.github.com/repos/acme/sprint-api/pulls/45"},
                    },
                    {
                        "number": 51,
                        "title": "[SM-206] Harden multi-tenant audit log retention worker",
                        "body": "Track SM-206 retention policy",
                        "state": "open",
                        "html_url": "https://github.com/acme/sprint-api/issues/51",
                        "user": {"login": "yasser.mahmoud"},
                        "assignee": {"login": "nourhan.tarek", "name": "Nourhan Tarek"},
                        "comments": 0,
                        "created_at": "2026-12-30T09:00:00Z",
                        "updated_at": "2026-12-30T09:30:00Z",
                    },
                ],
            )
        if request.method == "GET" and path == "/repos/acme/sprint-api/commits":
            return httpx.Response(
                200,
                json=[
                    {
                        "sha": "a1b2c3d4e5f60718",
                        "html_url": "https://github.com/acme/sprint-api/commit/a1b2c3d4e5f60718",
                        "commit": {
                            "message": "feat(SM-207): add histogram buckets for LangGraph nodes",
                            "author": {
                                "name": "Karim Adel",
                                "email": "karim.adel@sprintmatch.io",
                                "date": "2026-12-30T11:45:00Z",
                            },
                        },
                        "author": {"login": "karim.adel"},
                    }
                ],
            )
        if request.method == "GET" and path == "/repos/acme/sprint-api/issues/comments":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 9001,
                        "issue_url": "https://api.github.com/repos/acme/sprint-api/issues/42",
                        "html_url": "https://github.com/acme/sprint-api/pull/42#issuecomment-9001",
                        "body": "Security audit passed on PKCE verifier. Merging now!",
                        "user": {"login": "yasser.mahmoud", "name": "Yasser Mahmoud"},
                        "created_at": "2026-12-30T10:10:00Z",
                    },
                    {
                        "id": 9002,
                        "issue_url": "https://api.github.com/repos/acme/sprint-api/issues/45",
                        "html_url": "https://github.com/acme/sprint-api/pull/45#issuecomment-9002",
                        "body": "Please use CONCURRENTLY on index creation to avoid lock contention.",
                        "user": {"login": "yasser.mahmoud", "name": "Yasser Mahmoud"},
                        "created_at": "2026-12-30T11:18:00Z",
                    },
                ],
            )
        if request.method == "POST" and path == "/repos/acme/sprint-api/issues":
            payload = json.loads(request.content.decode("utf-8"))
            captured_posts.append((path, payload))
            return httpx.Response(
                201,
                json={
                    "number": 88,
                    "html_url": "https://github.com/acme/sprint-api/issues/88",
                    "title": payload["title"],
                },
            )
        if request.method == "POST" and path.startswith("/repos/acme/sprint-api/issues/") and path.endswith("/comments"):
            payload = json.loads(request.content.decode("utf-8"))
            captured_posts.append((path, payload))
            return httpx.Response(
                201,
                json={
                    "id": 9955,
                    "body": payload["body"],
                    "user": {"login": "yasser.mahmoud", "name": "Yasser Mahmoud"},
                    "created_at": "2026-12-30T12:00:00Z",
                    "html_url": "https://github.com/acme/sprint-api/pull/45#issuecomment-9955",
                },
            )
        return httpx.Response(404, json={"message": f"Unhandled mock route {request.method} {path}"})

    return httpx.MockTransport(handler)


def _gitlab_mock_transport(captured_posts: list[tuple[str, Any]]) -> httpx.MockTransport:
    enc_proj = "acme-group%2Ferp%2Fmobile-client"

    def handler(request: httpx.Request) -> httpx.Response:
        raw_path = request.url.raw_path.decode("ascii").split("?", 1)[0]
        if request.method == "GET" and raw_path == f"/api/v4/projects/{enc_proj}":
            return httpx.Response(
                200,
                json={
                    "path_with_namespace": "acme-group/erp/mobile-client",
                    "web_url": "https://gitlab.com/acme-group/erp/mobile-client",
                    "default_branch": "develop",
                    "visibility": "internal",
                    "issues_enabled": True,
                    "open_issues_count": 2,
                },
            )
        if request.method == "GET" and raw_path == "/api/v4/user":
            return httpx.Response(200, json={"username": "omar.farouk", "name": "Omar Farouk"})
        if request.method == "GET" and raw_path == f"/api/v4/projects/{enc_proj}/merge_requests":
            return httpx.Response(
                200,
                json=[
                    {
                        "iid": 17,
                        "title": "[SM-205] Sync offline attendance queue for iOS & Android",
                        "description": "Resolves SM-205",
                        "state": "merged",
                        "merged_at": "2026-12-30T09:45:00Z",
                        "source_branch": "feat/sm-205-offline-attendance",
                        "web_url": "https://gitlab.com/acme-group/erp/mobile-client/-/merge_requests/17",
                        "author": {"username": "omar.farouk", "name": "Omar Farouk"},
                        "merge_user": {"username": "mariam.nabil", "name": "Mariam Nabil"},
                        "reviewers": [{"username": "mariam.nabil", "name": "Mariam Nabil"}],
                        "user_notes_count": 1,
                        "created_at": "2026-12-29T12:00:00Z",
                        "updated_at": "2026-12-30T09:45:00Z",
                    }
                ],
            )
        if request.method == "GET" and raw_path == f"/api/v4/projects/{enc_proj}/merge_requests/17/notes":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": 701,
                        "system": False,
                        "body": "Tested SQLite offline queue replay on iOS 18 simulator — works cleanly!",
                        "author": {"username": "mariam.nabil", "name": "Mariam Nabil"},
                        "created_at": "2026-12-30T09:30:00Z",
                    }
                ],
            )
        if request.method == "GET" and raw_path == f"/api/v4/projects/{enc_proj}/issues":
            return httpx.Response(
                200,
                json=[
                    {
                        "iid": 31,
                        "title": "[SM-204] Design executive delivery pulse telemetry UI",
                        "description": "UI issue for SM-204",
                        "state": "opened",
                        "web_url": "https://gitlab.com/acme-group/erp/mobile-client/-/issues/31",
                        "author": {"username": "omar.farouk"},
                        "assignee": {"username": "mariam.nabil", "name": "Mariam Nabil"},
                        "user_notes_count": 0,
                        "created_at": "2026-12-30T07:00:00Z",
                        "updated_at": "2026-12-30T08:00:00Z",
                    }
                ],
            )
        if request.method == "GET" and raw_path == f"/api/v4/projects/{enc_proj}/repository/commits":
            return httpx.Response(
                200,
                json=[
                    {
                        "id": "f0e1d2c3b4a59687",
                        "short_id": "f0e1d2c3",
                        "title": "feat(SM-203): verify X-Gitlab-Token constant-time comparison",
                        "author_name": "Yasser Mahmoud",
                        "author_email": "yasser.mahmoud@sprintmatch.io",
                        "created_at": "2026-12-30T11:00:00Z",
                        "web_url": "https://gitlab.com/acme-group/erp/mobile-client/-/commit/f0e1d2c3b4a59687",
                    }
                ],
            )
        if request.method == "POST" and raw_path == f"/api/v4/projects/{enc_proj}/issues":
            payload = json.loads(request.content.decode("utf-8"))
            captured_posts.append((raw_path, payload))
            return httpx.Response(
                201,
                json={
                    "iid": 64,
                    "web_url": "https://gitlab.com/acme-group/erp/mobile-client/-/issues/64",
                    "title": payload["title"],
                },
            )
        if request.method == "POST" and raw_path == f"/api/v4/projects/{enc_proj}/merge_requests/17/notes":
            payload = json.loads(request.content.decode("utf-8"))
            captured_posts.append((raw_path, payload))
            return httpx.Response(
                201,
                json={
                    "id": 812,
                    "body": payload["body"],
                    "author": {"username": "omar.farouk", "name": "Omar Farouk"},
                    "created_at": "2026-12-30T12:10:00Z",
                },
            )
        return httpx.Response(404, json={"message": f"Unhandled GitLab mock {request.method} {raw_path}"})

    return httpx.MockTransport(handler)


def test_github_and_gitlab_live_connectors_with_mock_transport() -> None:
    gh_posts: list[tuple[str, Any]] = []
    gh_transport = _github_mock_transport(gh_posts)
    secret_gh_token = "ghp_LiveMockSecretToken1234567890"

    diag_gh = routes_git.test_live_repository(
        provider="github",
        repo="https://github.com/acme/sprint-api.git",
        token=secret_gh_token,
        transport=gh_transport,
    )
    assert diag_gh["ok"] is True
    assert diag_gh["repo"] == "acme/sprint-api"
    assert diag_gh["authenticated_as"] == "yasser.mahmoud"
    assert diag_gh["can_write_issues"] is True
    assert diag_gh["open_prs_or_mrs"] == 2
    assert diag_gh["open_issues"] == 1  # 3 total - 2 open PRs = 1 pure issue
    assert secret_gh_token not in json.dumps(diag_gh)

    gh_conn = {
        "id": "git-github-test1",
        "provider": "github",
        "repo": "acme/sprint-api",
        "base_url": "https://api.github.com",
        "token": secret_gh_token,
    }
    gh_snap = routes_git.fetch_live_repository_snapshot(gh_conn, transport=gh_transport)
    assert len(gh_snap["prs"]) == 2
    assert len(gh_snap["issues"]) == 1  # PR #45 filtered out of pure issues
    assert gh_snap["issues"][0]["number"] == 51
    pr_42 = next(p for p in gh_snap["prs"] if p["number"] == 42)
    assert pr_42["state"] == "merged"
    assert pr_42["merged_by_handle"] == "yasser.mahmoud"
    assert len(pr_42["comments"]) == 1
    pr_45 = next(p for p in gh_snap["prs"] if p["number"] == 45)
    assert pr_45["review_state"] == "CHANGES_REQUESTED"

    iss_num, iss_url = routes_git.create_live_issue(
        gh_conn, title="[SM-300] New API Endpoint", body="Details", transport=gh_transport
    )
    assert iss_num == 88 and iss_url.endswith("/issues/88")
    cm_res = routes_git.post_live_comment(
        gh_conn, body="LGTM after index fix", pr_number=45, transport=gh_transport
    )
    assert cm_res["body"] == "LGTM after index fix"
    assert len(gh_posts) == 2

    # GitLab subgroup URL-encoded REST v4 verification
    gl_posts: list[tuple[str, Any]] = []
    gl_transport = _gitlab_mock_transport(gl_posts)
    secret_gl_token = "glpat-SecretSubgroupToken99887766"

    diag_gl = routes_git.test_live_repository(
        provider="gitlab",
        repo="acme-group/erp/mobile-client",
        token=secret_gl_token,
        transport=gl_transport,
    )
    assert diag_gl["ok"] is True
    assert diag_gl["default_branch"] == "develop"
    assert diag_gl["authenticated_as"] == "omar.farouk"
    assert diag_gl["can_write_issues"] is True

    gl_conn = {
        "id": "git-gitlab-test1",
        "provider": "gitlab",
        "repo": "acme-group/erp/mobile-client",
        "base_url": "https://gitlab.com/api/v4",
        "token": secret_gl_token,
    }
    gl_snap = routes_git.fetch_live_repository_snapshot(gl_conn, transport=gl_transport)
    assert len(gl_snap["prs"]) == 1
    assert gl_snap["prs"][0]["state"] == "merged"
    assert gl_snap["prs"][0]["merged_by_name"] == "Mariam Nabil"
    assert len(gl_snap["prs"][0]["comments"]) == 1
    gl_iss_num, gl_iss_url = routes_git.create_live_issue(
        gl_conn, title="[SM-301] Mobile Sync", body="Spec", transport=gl_transport
    )
    assert gl_iss_num == 64 and "/-/issues/64" in gl_iss_url
    gl_note = routes_git.post_live_comment(
        gl_conn, body="Verified on Android 15", pr_number=17, transport=gl_transport
    )
    assert "Verified on Android 15" in gl_note["body"]
    assert len(gl_posts) == 2


# ===========================================================================
# 3. DB-Synced Workspace Baseline, Endpoints,DB Switch & Role Auth
# ===========================================================================


def test_dashboard_workspace_baseline_and_dynamic_db_switch(tmp_path: Path) -> None:
    engine1, url1 = _create_sqlite_workforce_db(tmp_path, "db_alpha.db", emp_count=8)
    engine2, url2 = _create_sqlite_workforce_db(tmp_path, "db_beta.db", emp_count=5)
    try:
        with engine2.begin() as conn:
            conn.execute(text("UPDATE employees SET full_name = 'Ziad El-Masry', email = 'ziad@beta.io' WHERE id = 1"))

        client, container = _build_test_app_and_container(engine1, url1, tmp_path)
        viewer_headers = {"X-API-Key": "viewer-secret"}
        mgr_headers = {"X-API-Key": "mgr-secret"}

        # Viewer can GET /dashboard, cannot POST /sync
        res = client.get("/api/v1/git/dashboard", headers=viewer_headers)
        assert res.status_code == 200, res.text
        data = res.json()

        for required_key in (
            "connections",
            "kpis",
            "items",
            "activity_feed",
            "developer_matrix",
            "handle_mappings",
            "employees",
        ):
            assert required_key in data

        assert len(data["connections"]) == 2
        assert {c["provider"] for c in data["connections"]} == {"github", "gitlab"}
        states_present = {it["delivery_state"] for it in data["items"]}
        assert states_present == {
            "MERGED",
            "SUBMITTED",
            "CHANGES_REQUESTED",
            "IN_PROGRESS",
            "NOT_SUBMITTED",
            "OVERDUE",
        }
        assert len(data["employees"]) == 8
        assert any(e["full_name"] == "Ahmed Hassan" for e in data["employees"])
        assert data["kpis"]["total_tracked"] == len(data["items"])
        assert data["kpis"]["merged_count"] >= 1
        assert data["kpis"]["overdue_count"] >= 1

        # Viewer rejected on write endpoints (403)
        assert client.post("/api/v1/git/sync", headers=viewer_headers).status_code == 403

        # Filter by provider & delivery_state
        gh_only = client.get(
            "/api/v1/git/dashboard",
            params={"provider": "github", "delivery_state": "MERGED"},
            headers=viewer_headers,
        ).json()
        assert all(it["provider"] == "github" and it["delivery_state"] == "MERGED" for it in gh_only["items"])

        # Save handle mapping override
        target_emp_id = data["employees"][0]["employee_id"]
        map_res = client.put(
            "/api/v1/git/mappings",
            headers=mgr_headers,
            json={"mappings": {"@Ahmed-GH-Pro": target_emp_id}},
        )
        assert map_res.status_code == 200
        assert map_res.json()["mappings"] == {"ahmed-gh-pro": target_emp_id}

        # Push issue on an item without an issue_number & post comment
        unissued = next((it for it in data["items"] if not it["issue_number"]), data["items"][0])
        push_res = client.post(f"/api/v1/git/items/{unissued['id']}/push-issue", headers=mgr_headers)
        assert push_res.status_code == 200
        assert push_res.json()["ok"] is True
        assert push_res.json()["issue_number"] > 0

        cm_res = client.post(
            f"/api/v1/git/items/{unissued['id']}/comment",
            headers=mgr_headers,
            json={"body": "Please ensure integration tests cover timeout retries."},
        )
        assert cm_res.status_code == 200
        assert cm_res.json()["ok"] is True
        assert any(
            "timeout retries" in c["body"] for c in cm_res.json()["item"]["comments"]
        )

        # Simulate switching connected database on container -> demo baseline dynamically reflects new DB workforce
        resolved2 = resolve(engine2, container.settings, db_url_masked=url2)
        container.uow_factory = resolved2.factory
        container.adapter_kind = resolved2.kind
        container.schema_mapping = resolved2.mapping

        switched = client.get("/api/v1/git/dashboard", headers=viewer_headers).json()
        assert len(switched["employees"]) == 5
        assert any(e["full_name"] == "Ziad El-Masry" for e in switched["employees"])
        assert any(it["assignee_name"] == "Ziad El-Masry" for it in switched["items"])
    finally:
        engine1.dispose()
        engine2.dispose()


# ===========================================================================
# 4. Live Connect, Token Redaction, Auto-Issue on Assign -> Reassign -> Unassign
# ===========================================================================


def test_live_connect_and_assign_reassign_unassign_hooks_with_auto_issue(tmp_path: Path) -> None:
    engine, url = _create_sqlite_workforce_db(tmp_path, "hooks.db", emp_count=6)
    gh_posts: list[tuple[str, Any]] = []
    gh_transport = _github_mock_transport(gh_posts)
    raw_pat = "ghp_TopSecretEnterprisePatToken77778888"

    try:
        client, container = _build_test_app_and_container(engine, url, tmp_path)
        mgr_headers = {"X-API-Key": "mgr-secret"}

        with patch.object(routes_git, "_build_httpx_client", side_effect=lambda t=None: httpx.Client(transport=gh_transport)):
            # 1. Connect live GitHub repo with replace_demo=True and auto_create_issue_on_assign=True
            conn_res = client.post(
                "/api/v1/git/connections",
                headers=mgr_headers,
                json={
                    "provider": "github",
                    "repo": "https://github.com/acme/sprint-api",
                    "token": raw_pat,
                    "auto_create_issue_on_assign": True,
                    "replace_demo": True,
                },
            )
            assert conn_res.status_code == 201, conn_res.text
            conn_payload = conn_res.json()
            assert raw_pat not in json.dumps(conn_payload)
            assert conn_payload["connection"]["has_token"] is True
            assert conn_payload["connection"]["masked_token"].startswith("ghp_")
            conn_id = conn_payload["connection"]["id"]

            dash = client.get("/api/v1/git/dashboard", headers=mgr_headers).json()
            assert raw_pat not in json.dumps(dash)
            assert all(not c["is_demo"] for c in dash["connections"])
            # PR #42 matched SM-201 (MERGED), PR #45 matched SM-202 (CHANGES_REQUESTED), commit matched SM-207 (IN_PROGRESS)
            by_code = {it["task_code"]: it for it in dash["items"] if it.get("task_code")}
            assert by_code["SM-201"]["delivery_state"] == "MERGED"
            assert by_code["SM-201"]["assignee_name"] == "Ahmed Hassan"
            assert by_code["SM-201"]["merged_by_name"] == "Yasser Mahmoud"
            assert by_code["SM-202"]["delivery_state"] == "CHANGES_REQUESTED"
            assert by_code["SM-207"]["delivery_state"] == "IN_PROGRESS"

            # 2. Assign new task via POST /api/v1/tasks/assign -> triggers record_agent_assignment & auto-creates live GitHub issue!
            emps = client.get("/api/v1/employees", headers=mgr_headers).json()["items"]
            emp_ahmed = next(e for e in emps if e["full_name"] == "Ahmed Hassan")
            emp_sara = next(e for e in emps if e["full_name"] == "Sara El-Sayed")

            assign_res = client.post(
                "/api/v1/tasks/assign",
                headers=mgr_headers,
                json={
                    "employee_id": emp_ahmed["id"],
                    "task_code": "SM-900",
                    "title": "Build Zero-Downtime Webhook Dispatcher",
                    "description": "Deliver idempotent webhook delivery with exponential backoff.",
                    "estimated_hours": 8.0,
                    "priority": "HIGH",
                    "complexity": "MEDIUM",
                },
            )
            assert assign_res.status_code == 200, assign_res.text
            assign_json = assign_res.json()
            assert assign_json["git_tracking"] is not None
            assert assign_json["git_tracking"]["issue_number"] == 88
            assert assign_json["git_tracking"]["mode"] == "live_issue_created"
            assert any(p[0] == "/repos/acme/sprint-api/issues" for p in gh_posts)

            # 3. Reassign SM-900 from Ahmed -> Sara -> posts reassignment comment on GitHub Issue #88!
            reassign_res = client.post(
                "/api/v1/tasks/assign",
                headers=mgr_headers,
                json={
                    "employee_id": emp_sara["id"],
                    "task_id": assign_json["assignment"]["task_id"],
                    "task_code": "SM-900",
                    "title": "Build Zero-Downtime Webhook Dispatcher",
                    "estimated_hours": 8.0,
                    "priority": "HIGH",
                    "complexity": "MEDIUM",
                },
            )
            assert reassign_res.status_code == 200, reassign_res.text
            reassign_json = reassign_res.json()
            assert reassign_json["git_tracking"]["mode"] == "live_reassigned"
            assert any(p[0] == "/repos/acme/sprint-api/issues/88/comments" for p in gh_posts)

            # 4. Verify `get_git_intelligence_snapshot` contract for LangGraph tools
            snap_all = routes_git.get_git_intelligence_snapshot(container, limit=10)
            assert {"connections", "kpis", "items", "developer_summary", "developer_matrix"} <= set(snap_all.keys())
            snap_sara = routes_git.get_git_intelligence_snapshot(
                container, employee_id=emp_sara["id"], limit=10
            )
            assert snap_sara["developer_summary"] is not None
            assert snap_sara["developer_summary"]["employee_name"] == "Sara El-Sayed"

            # 5. Unassign SM-900 -> triggers record_agent_unassignment cleanly
            unassign_res = client.post(
                "/api/v1/tasks/unassign",
                headers=mgr_headers,
                json={
                    "task_id": assign_json["assignment"]["task_id"],
                    "task_code": "SM-900",
                },
            )
            assert unassign_res.status_code == 200, unassign_res.text
            st_after = routes_git._load_state()
            assert st_after["agent_assignments"]["SM-900"]["unassigned"] is True

            # 6. Patch, Sync, Delete connection, and Reset demo workspace
            patch_res = client.patch(
                f"/api/v1/git/connections/{conn_id}",
                headers=mgr_headers,
                json={"auto_create_issue_on_assign": False},
            )
            assert patch_res.status_code == 200
            assert patch_res.json()["connection"]["auto_create_issue_on_assign"] is False

            sync_res = client.post("/api/v1/git/sync", headers=mgr_headers)
            assert sync_res.status_code == 200
            assert sync_res.json()["synced_connections"] == 1

            del_res = client.delete(f"/api/v1/git/connections/{conn_id}", headers=mgr_headers)
            assert del_res.status_code == 200 and del_res.json()["deleted"] is True

            reset_res = client.post("/api/v1/git/demo/reset", headers=mgr_headers)
            assert reset_res.status_code == 200
            assert len(reset_res.json()["connections"]) == 2
    finally:
        engine.dispose()


def test_developer_matrix_disjoint_buckets_and_demo_toggle_dismiss_reset(tmp_path: Path) -> None:
    engine, url = _create_sqlite_workforce_db(tmp_path, "matrix.db", emp_count=6)
    try:
        client, container = _build_test_app_and_container(engine, url, tmp_path)
        mgr_headers = {"X-API-Key": "mgr-secret"}

        dash = client.get("/api/v1/git/dashboard", headers=mgr_headers).json()
        for dev in dash["developer_matrix"]:
            bucket_sum = (
                dev["merged_count"]
                + dev["submitted_count"]
                + dev["in_progress_count"]
                + dev["not_submitted_count"]
                + dev["overdue_count"]
            )
            assert dev["assigned_count"] == bucket_sum

        # Toggle demo auto_create_issue_on_assign -> persists across GET /dashboard
        p_res = client.patch(
            f"/api/v1/git/connections/{routes_git._DEMO_GITHUB_ID}",
            headers=mgr_headers,
            json={"auto_create_issue_on_assign": False},
        )
        assert p_res.status_code == 200
        assert p_res.json()["connection"]["auto_create_issue_on_assign"] is False
        dash_after_patch = client.get("/api/v1/git/dashboard", headers=mgr_headers).json()
        gh_demo = next(c for c in dash_after_patch["connections"] if c["id"] == routes_git._DEMO_GITHUB_ID)
        assert gh_demo["auto_create_issue_on_assign"] is False

        # Dismiss one demo repo -> only GitLab demo remains; reset restores both
        d_res = client.delete(f"/api/v1/git/connections/{routes_git._DEMO_GITHUB_ID}", headers=mgr_headers)
        assert d_res.status_code == 200
        dash_after_del = client.get("/api/v1/git/dashboard", headers=mgr_headers).json()
        assert [c["id"] for c in dash_after_del["connections"]] == [routes_git._DEMO_GITLAB_ID]

        r_res = client.post("/api/v1/git/demo/reset", headers=mgr_headers)
        assert r_res.status_code == 200
        assert len(r_res.json()["connections"]) == 2

        # Real end-to-end LangGraph ToolNode verification against live app.routes_git.get_git_intelligence_snapshot
        from app.engine import RequestContext
        from app.schemas import EmployeeGitActivityOut, GitDeliveryOverviewOut
        from tests.helpers import agent_context, call, content, execute, tool_state

        with container.uow_factory() as uow:
            comp = uow.companies.get_by_code("NDS") or uow.companies.get_by_code("default")
            assert comp is not None
            first_emp = uow.employees.list_employees(comp.id, limit=1).items[0]
        ctx = RequestContext(company=comp, actor="pytest-mgr", role=Role.MANAGER, request_id="git-e2e")
        st = tool_state(container, ctx, task_code="SM-201")
        msgs, recs = execute(
            agent_context(container, ctx),
            st,
            call("get_git_delivery_overview", "real_ov", limit=10),
            call("get_employee_git_activity", "real_emp", employee_id=str(first_emp.id)),
        )
        assert [r["status"] for r in recs] == ["ok", "ok"]
        ov = GitDeliveryOverviewOut.model_validate(content(msgs[0]))
        assert ov.connected_repos == 2
        assert ov.total_tracked >= 6
        assert sorted(ov.providers) == ["github", "gitlab"]
        emp_act = EmployeeGitActivityOut.model_validate(content(msgs[1]))
        assert emp_act.employee_id == str(first_emp.id)
        assert emp_act.employee_name == first_emp.full_name
        assert emp_act.git_handle is not None
    finally:
        engine.dispose()
