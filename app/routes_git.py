"""GitHub & GitLab Delivery Intelligence Backend.

Provides live REST v3/v4 repository sync, SSRF-guarded connections, token masking,
DB-aware workspace baseline generation, developer accountability metrics, handle mapping,
agent assignment/reassignment/unassignment hooks, and read-only intelligence snapshots.
"""

from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import logging
import os
import re
import socket
import threading
import time
import urllib.parse
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException, Query, status
from pydantic import BaseModel, ConfigDict, Field

from app.core import InputValidationError, NotFoundError
from app.domain import EmploymentStatus
from app.engine import AppContainer
from app.routes import ContainerDep, Manager, ServicesDep, Viewer

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/git", tags=["git"])

_STATE_LOCK = threading.RLock()
_DEFAULT_LOCAL_STATE_FILE: Path = Path(__file__).resolve().parent.parent / ".local" / "git_hub_state.json"
_VERCEL_STATE_FILE: Path = Path("/tmp/sprintmatch_git_hub_state.json")  # noqa: S108
_STATE_FILE: Path = _VERCEL_STATE_FILE if os.environ.get("VERCEL") else _DEFAULT_LOCAL_STATE_FILE

_VALID_PROVIDERS = frozenset({"github", "gitlab"})
_VALID_DELIVERY_STATES = frozenset(
    {"MERGED", "SUBMITTED", "CHANGES_REQUESTED", "IN_PROGRESS", "NOT_SUBMITTED", "OVERDUE"}
)
_TASK_CODE_RE = re.compile(r"\b([A-Z][A-Z0-9]{1,11}-\d{1,6})\b")
_ISSUE_REF_RE = re.compile(r"(?:^|[\s(\[])#(\d{1,7})\b")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", flags=re.S)
_BLOCKED_HOSTNAMES = frozenset(
    {
        "localhost",
        "localhost.localdomain",
        "ip6-localhost",
        "ip6-loopback",
        "metadata",
        "metadata.google.internal",
        "instance-data",
        "0.0.0.0",  # noqa: S104
    }
)

_DEMO_GITHUB_ID = "demo-github-core-platform"
_DEMO_GITLAB_ID = "demo-gitlab-erp-mobile"


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    dt = dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    return dt.isoformat()


def _as_dict(val: Any) -> dict[str, Any]:
    return val if isinstance(val, dict) else {}


def _as_list(val: Any) -> list[Any]:
    return val if isinstance(val, list) else []


def _parse_iso(value: Any) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)
    raw = str(value).strip()
    if not raw:
        return None
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(raw)
        return dt.replace(tzinfo=UTC) if dt.tzinfo is None else dt.astimezone(UTC)
    except ValueError:
        return None


def _sort_epoch(value: Any) -> int:
    parsed = _parse_iso(value)
    return int(parsed.timestamp()) if parsed is not None else 0


def _clean_comment_text(text: Any) -> str:
    """Strip HTML comments (e.g. GitHub bot markers like <!-- walkthrough_start -->) from comment previews."""
    return _HTML_COMMENT_RE.sub("", str(text or "")).strip()


def _sanitize_comment_entry(comment: dict[str, Any]) -> dict[str, Any]:
    cleaned = _clean_comment_text(comment.get("body"))
    if cleaned == comment.get("body"):
        return comment
    return {**comment, "body": cleaned}


def mask_git_token(token: str | None) -> str | None:
    """Mask a Personal Access Token so raw credentials never appear in logs or responses."""
    if not token:
        return None
    cleaned = token.strip()
    if not cleaned:
        return None
    if len(cleaned) <= 8:
        return "••••••••"
    if cleaned.startswith(("ghp_", "github_pat_", "glpat-", "gho_", "ghs_")):
        prefix_end = cleaned.find("_") + 1 if "_" in cleaned[:12] else cleaned.find("-") + 1
        prefix = cleaned[: max(4, min(prefix_end, 11))]
        return f"{prefix}••••••••{cleaned[-4:]}"
    return f"{cleaned[:3]}••••••••{cleaned[-4:]}"


def _scrub_secret_text(text: str, token: str | None = None) -> str:
    if not text:
        return ""
    out = text
    if token and token.strip():
        out = out.replace(token.strip(), "[REDACTED]")
    out = re.sub(
        r"\b(?:gh[pousr]_[A-Za-z0-9_]{8,}|github_pat_[A-Za-z0-9_]{8,}|glpat-[A-Za-z0-9_\-]{8,})\b",
        "[REDACTED]",
        out,
    )
    out = re.sub(r"(?i)(Bearer|PRIVATE-TOKEN)\s+[^\s,;\"']+", r"\1 [REDACTED]", out)
    return out[:400]


# ===========================================================================
# SSRF Validation & Repository Normalization
# ===========================================================================


def _check_ip_public(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address, host_label: str) -> None:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        _check_ip_public(ip_obj.ipv4_mapped, host_label)
    if (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    ):
        raise InputValidationError(
            f"base_url host {host_label!r} resolves to a non-public or disallowed IP address"
        )


def _provider_display_name(provider: str) -> str:
    low = (provider or "").strip().lower()
    if low == "github":
        return "GitHub"
    if low == "gitlab":
        return "GitLab"
    return provider.strip().title() if provider else "Git"


_HUMAN_DELIVERY_STATE_LABELS: dict[str, str] = {
    "MERGED": "Merged",
    "SUBMITTED": "Submitted for review",
    "CHANGES_REQUESTED": "Changes requested",
    "IN_PROGRESS": "In progress",
    "NOT_SUBMITTED": "Not submitted",
    "OVERDUE": "Overdue",
}


def _humanize_delivery_state(state: str) -> str:
    key = (state or "").strip().upper()
    return _HUMAN_DELIVERY_STATE_LABELS.get(key, key.replace("_", " ").capitalize() or "Tracked")


def validate_and_normalize_base_url(
    provider: str,
    base_url: str | None,
    *,
    resolve_dns: bool = False,
) -> str:
    """Validate base_url against SSRF vectors (HTTPS-only, blocks loopback/private/link-local/metadata)."""
    prov = provider.strip().lower()
    if prov not in _VALID_PROVIDERS:
        raise InputValidationError(f"Unsupported Git provider {provider!r}; expected 'github' or 'gitlab'")

    if not base_url or not base_url.strip():
        return "https://api.github.com" if prov == "github" else "https://gitlab.com/api/v4"

    raw = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() != "https":
        raise InputValidationError("base_url must use HTTPS (http:// and other schemes are rejected)")
    if parsed.username or parsed.password:
        raise InputValidationError("base_url must not embed credentials")
    if parsed.query or parsed.fragment:
        raise InputValidationError("base_url must not contain query parameters or fragments")

    hostname = (parsed.hostname or "").strip().lower().rstrip(".")
    if not hostname:
        raise InputValidationError("base_url must include a valid hostname")
    if (
        hostname in _BLOCKED_HOSTNAMES
        or hostname.endswith(".localhost")
        or hostname.endswith(".local")
        or hostname.endswith(".internal")
    ):
        raise InputValidationError(f"base_url host {hostname!r} is disallowed for security reasons")

    with contextlib.suppress(ValueError):
        ip_literal = ipaddress.ip_address(hostname)
        _check_ip_public(ip_literal, hostname)

    if parsed.port is not None and (parsed.port < 1 or parsed.port > 65535):
        raise InputValidationError("base_url port is out of range")

    if resolve_dns and hostname not in {"api.github.com", "github.com", "gitlab.com"}:
        try:
            infos = socket.getaddrinfo(hostname, parsed.port or 443, type=socket.SOCK_STREAM)
        except socket.gaierror:
            infos = []
        for info in infos:
            sockaddr = info[4]
            if sockaddr and isinstance(sockaddr[0], str):
                with contextlib.suppress(ValueError):
                    _check_ip_public(ipaddress.ip_address(sockaddr[0]), hostname)

    netloc = parsed.netloc
    path = parsed.path.rstrip("/")
    if prov == "gitlab":
        if not path.endswith("/api/v4"):
            path = f"{path}/api/v4"
    elif prov == "github" and hostname != "api.github.com" and not path:
        # GitHub Enterprise Server standard REST prefix when bare host supplied
        path = "/api/v3"

    return f"https://{netloc}{path}"


def derive_web_root(provider: str, api_base_url: str) -> str:
    parsed = urllib.parse.urlparse(api_base_url)
    host = (parsed.hostname or "").lower()
    netloc = parsed.netloc
    path = parsed.path.rstrip("/")
    if provider == "github":
        if host == "api.github.com":
            return "https://github.com"
        if path.endswith("/api/v3"):
            path = path[: -len("/api/v3")]
        return f"https://{netloc}{path}".rstrip("/")
    if path.endswith("/api/v4"):
        path = path[: -len("/api/v4")]
    return f"https://{netloc}{path}".rstrip("/")


def parse_repo_identifier(provider: str, raw_repo: str) -> tuple[str, str | None]:
    """Parse 'owner/repo', 'group/subgroup/project', or full GitHub/GitLab HTTPS URL.

    Returns ``(normalized_repo_path, inferred_custom_web_origin_or_None)``.
    """
    prov = provider.strip().lower()
    if prov not in _VALID_PROVIDERS:
        raise InputValidationError(f"Unsupported Git provider {provider!r}; expected 'github' or 'gitlab'")

    val = (raw_repo or "").strip()
    if not val:
        raise InputValidationError("Repository path or URL is required")

    inferred_origin: str | None = None
    if "://" in val:
        parsed = urllib.parse.urlparse(val)
        if parsed.scheme.lower() not in {"https", "http"}:
            raise InputValidationError("Repository URL must use HTTPS")
        host = (parsed.hostname or "").strip().lower()
        if not host:
            raise InputValidationError("Invalid repository URL")
        if parsed.scheme.lower() == "https" and host not in {"github.com", "www.github.com", "gitlab.com", "www.gitlab.com"}:
            inferred_origin = f"https://{parsed.netloc}"
        path = urllib.parse.unquote(parsed.path or "")
        if "/-/" in path:
            path = path.split("/-/", 1)[0]
        for suffix in ("/pulls", "/issues", "/merge_requests", "/commits", "/tree", "/blob"):
            if path.endswith(suffix):
                path = path[: -len(suffix)]
        val = path

    val = val.strip().strip("/")
    if val.endswith(".git"):
        val = val[:-4].rstrip("/")

    segments = [seg.strip() for seg in val.split("/") if seg.strip()]
    if prov == "github" and len(segments) != 2:
        raise InputValidationError(
            "GitHub repository must be formatted as 'owner/repo' or 'https://github.com/owner/repo'"
        )
    if prov == "gitlab" and len(segments) < 2:
        raise InputValidationError(
            "GitLab project must be formatted as 'group/project' (or 'group/subgroup/project')"
        )

    seg_re = re.compile(r"^[A-Za-z0-9_.\-]+$")
    for seg in segments:
        if seg in {".", ".."} or not seg_re.match(seg):
            raise InputValidationError(f"Invalid repository path segment {seg!r}")

    return "/".join(segments), inferred_origin


# ===========================================================================
# Thread-Safe Persistent State (.local/git_hub_state.json)
# ===========================================================================


def _default_state() -> dict[str, Any]:
    return {
        "version": 1,
        "demo_enabled": True,
        "dismissed_demo_ids": [],
        "demo_settings": {},
        "connections": [],
        "cached_payloads": {},
        "handle_mappings": {},
        "agent_assignments": {},
        "local_issues": {},
        "local_comments": {},
        "local_events": [],
    }


def _resolve_state_file() -> Path:
    if _STATE_FILE == _DEFAULT_LOCAL_STATE_FILE and os.environ.get("VERCEL"):
        return _VERCEL_STATE_FILE
    return _STATE_FILE


def _load_state() -> dict[str, Any]:
    with _STATE_LOCK:
        path = _resolve_state_file()
        if not path.exists():
            return _default_state()
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                return _default_state()
            base = _default_state()
            for key, default_val in base.items():
                val = raw.get(key)
                if type(val) is type(default_val):
                    base[key] = val
            return base
        except Exception as exc:
            logger.warning("Could not read Git state file %s: %s", path, type(exc).__name__)
            return _default_state()


def _save_state(state: dict[str, Any]) -> None:
    with _STATE_LOCK:
        path = _resolve_state_file()
        payload = json.dumps(state, indent=2, ensure_ascii=False)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".json.tmp")
            tmp_path.write_text(payload, encoding="utf-8")
            tmp_path.replace(path)
        except OSError as exc:
            if path != _VERCEL_STATE_FILE:
                try:
                    _VERCEL_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
                    fallback_tmp = _VERCEL_STATE_FILE.with_suffix(".json.tmp")
                    fallback_tmp.write_text(payload, encoding="utf-8")
                    fallback_tmp.replace(_VERCEL_STATE_FILE)
                    logger.warning(
                        "Git state path %s is not writable (%s); saved to %s",
                        path,
                        type(exc).__name__,
                        _VERCEL_STATE_FILE,
                    )
                    return
                except OSError as fallback_exc:
                    logger.warning(
                        "Could not persist Git state to %s or %s: %s",
                        path,
                        _VERCEL_STATE_FILE,
                        type(fallback_exc).__name__,
                    )
                    return
            logger.warning("Could not persist Git state to %s: %s", path, type(exc).__name__)


def _public_connection(conn: dict[str, Any]) -> dict[str, Any]:
    token = conn.get("token")
    has_token = bool(token and str(token).strip())
    return {
        "id": str(conn["id"]),
        "provider": str(conn["provider"]),
        "repo": str(conn["repo"]),
        "base_url": str(conn.get("base_url") or ""),
        "web_url": str(conn.get("web_url") or ""),
        "default_branch": str(conn.get("default_branch") or "main"),
        "has_token": has_token,
        "masked_token": mask_git_token(str(token)) if has_token else None,
        "is_demo": bool(conn.get("is_demo", False)),
        "auto_create_issue_on_assign": bool(conn.get("auto_create_issue_on_assign", False)),
        "status": str(conn.get("status") or "connected"),
        "last_synced_at": conn.get("last_synced_at"),
        "error_message": conn.get("error_message"),
    }


# ===========================================================================
# Real GitHub REST v3 & GitLab REST v4 Client (httpx.Client, timeout=12s)
# ===========================================================================


def _build_httpx_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    return httpx.Client(timeout=12.0, follow_redirects=False, transport=transport)


def _github_headers(token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/vnd.github+json",
        "X-GitHub-Api-Version": "2022-11-28",
        "User-Agent": "SprintMatch-AI-GitHub-Connector/1.0",
    }
    if token and token.strip():
        headers["Authorization"] = f"Bearer {token.strip()}"
    return headers


def _gitlab_headers(token: str | None) -> dict[str, str]:
    headers = {
        "Accept": "application/json",
        "User-Agent": "SprintMatch-AI-GitLab-Connector/1.0",
    }
    if token and token.strip():
        tok = token.strip()
        headers["PRIVATE-TOKEN"] = tok
    return headers


def test_live_repository(
    *,
    provider: str,
    repo: str,
    token: str | None = None,
    base_url: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    prov = provider.strip().lower()
    repo_path, inferred_origin = parse_repo_identifier(prov, repo)
    effective_base = base_url if (base_url and base_url.strip()) else inferred_origin
    api_base = validate_and_normalize_base_url(
        prov, effective_base, resolve_dns=(transport is None)
    )
    web_root = derive_web_root(prov, api_base)

    t0 = time.perf_counter()
    try:
        with _build_httpx_client(transport) as client:
            if prov == "github":
                owner, name = repo_path.split("/", 1)
                headers = _github_headers(token)
                repo_res = client.get(f"{api_base}/repos/{owner}/{name}", headers=headers)
                latency_ms = round((time.perf_counter() - t0) * 1000, 1)
                if repo_res.status_code >= 400:
                    detail = _extract_http_error(repo_res, token)
                    return {
                        "ok": False,
                        "provider": "github",
                        "repo": repo_path,
                        "web_url": f"{web_root}/{repo_path}",
                        "default_branch": "main",
                        "visibility": "unknown",
                        "open_prs_or_mrs": 0,
                        "open_issues": 0,
                        "authenticated_as": None,
                        "can_write_issues": False,
                        "latency_ms": latency_ms,
                        "message": f"GitHub API returned HTTP {repo_res.status_code}: {detail}",
                    }
                repo_json = repo_res.json() if repo_res.content else {}
                auth_user: str | None = None
                if token and token.strip():
                    u_res = client.get(f"{api_base}/user", headers=headers)
                    if u_res.status_code == 200:
                        auth_user = str((u_res.json() or {}).get("login") or "") or None
                    elif u_res.status_code in {401, 403}:
                        return {
                            "ok": False,
                            "provider": "github",
                            "repo": repo_path,
                            "web_url": str(repo_json.get("html_url") or f"{web_root}/{repo_path}"),
                            "default_branch": str(repo_json.get("default_branch") or "main"),
                            "visibility": str(
                                repo_json.get("visibility")
                                or ("private" if repo_json.get("private") else "public")
                            ),
                            "open_prs_or_mrs": 0,
                            "open_issues": 0,
                            "authenticated_as": None,
                            "can_write_issues": False,
                            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                            "message": f"GitHub token authentication failed (HTTP {u_res.status_code}).",
                        }

                pulls_res = client.get(
                    f"{api_base}/repos/{owner}/{name}/pulls",
                    params={"state": "open", "per_page": 25},
                    headers=headers,
                )
                open_prs = len(pulls_res.json()) if pulls_res.status_code == 200 and isinstance(pulls_res.json(), list) else 0
                raw_open_issues = int(repo_json.get("open_issues_count") or 0)
                pure_open_issues = max(0, raw_open_issues - open_prs)
                perms = repo_json.get("permissions") if isinstance(repo_json.get("permissions"), dict) else {}
                can_write = bool(
                    token
                    and token.strip()
                    and bool(repo_json.get("has_issues", True))
                    and (
                        not perms
                        or perms.get("push")
                        or perms.get("admin")
                        or perms.get("maintain")
                        or perms.get("triage")
                    )
                )
                visibility = str(
                    repo_json.get("visibility")
                    or ("private" if repo_json.get("private") else "public")
                )
                return {
                    "ok": True,
                    "provider": "github",
                    "repo": str(repo_json.get("full_name") or repo_path),
                    "web_url": str(repo_json.get("html_url") or f"{web_root}/{repo_path}"),
                    "default_branch": str(repo_json.get("default_branch") or "main"),
                    "visibility": visibility,
                    "open_prs_or_mrs": open_prs,
                    "open_issues": pure_open_issues,
                    "authenticated_as": auth_user,
                    "can_write_issues": can_write,
                    "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "message": (
                        f"Connected to GitHub {repo_path} ({visibility}, branch {repo_json.get('default_branch') or 'main'})"
                        + (f" as @{auth_user}." if auth_user else " (unauthenticated read-only).")
                    ),
                }

            # GitLab REST v4
            enc = urllib.parse.quote(repo_path, safe="")
            headers = _gitlab_headers(token)
            proj_res = client.get(f"{api_base}/projects/{enc}", headers=headers)
            latency_ms = round((time.perf_counter() - t0) * 1000, 1)
            if proj_res.status_code >= 400:
                detail = _extract_http_error(proj_res, token)
                return {
                    "ok": False,
                    "provider": "gitlab",
                    "repo": repo_path,
                    "web_url": f"{web_root}/{repo_path}",
                    "default_branch": "main",
                    "visibility": "unknown",
                    "open_prs_or_mrs": 0,
                    "open_issues": 0,
                    "authenticated_as": None,
                    "can_write_issues": False,
                    "latency_ms": latency_ms,
                    "message": f"GitLab API returned HTTP {proj_res.status_code}: {detail}",
                }
            proj_json = proj_res.json() if proj_res.content else {}
            auth_user = None
            if token and token.strip():
                u_res = client.get(f"{api_base}/user", headers=headers)
                if u_res.status_code == 200:
                    auth_user = str((u_res.json() or {}).get("username") or "") or None
                elif u_res.status_code in {401, 403}:
                    return {
                        "ok": False,
                        "provider": "gitlab",
                        "repo": repo_path,
                        "web_url": str(proj_json.get("web_url") or f"{web_root}/{repo_path}"),
                        "default_branch": str(proj_json.get("default_branch") or "main"),
                        "visibility": str(proj_json.get("visibility") or "public"),
                        "open_prs_or_mrs": 0,
                        "open_issues": 0,
                        "authenticated_as": None,
                        "can_write_issues": False,
                        "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                        "message": f"GitLab token authentication failed (HTTP {u_res.status_code}).",
                    }

            mrs_res = client.get(
                f"{api_base}/projects/{enc}/merge_requests",
                params={"state": "opened", "scope": "all", "per_page": 25},
                headers=headers,
            )
            open_mrs = len(mrs_res.json()) if mrs_res.status_code == 200 and isinstance(mrs_res.json(), list) else 0
            open_issues_cnt = int(proj_json.get("open_issues_count") or 0)
            if open_issues_cnt == 0:
                iss_res = client.get(
                    f"{api_base}/projects/{enc}/issues",
                    params={"state": "opened", "scope": "all", "per_page": 25},
                    headers=headers,
                )
                if iss_res.status_code == 200 and isinstance(iss_res.json(), list):
                    open_issues_cnt = len(iss_res.json())

            can_write = bool(token and token.strip() and proj_json.get("issues_enabled", True))
            visibility = str(proj_json.get("visibility") or "public")
            return {
                "ok": True,
                "provider": "gitlab",
                "repo": str(proj_json.get("path_with_namespace") or repo_path),
                "web_url": str(proj_json.get("web_url") or f"{web_root}/{repo_path}"),
                "default_branch": str(proj_json.get("default_branch") or "main"),
                "visibility": visibility,
                "open_prs_or_mrs": open_mrs,
                "open_issues": open_issues_cnt,
                "authenticated_as": auth_user,
                "can_write_issues": can_write,
                "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": (
                    f"Connected to GitLab {repo_path} ({visibility}, branch {proj_json.get('default_branch') or 'main'})"
                    + (f" as @{auth_user}." if auth_user else " (unauthenticated read-only).")
                ),
            }
    except InputValidationError:
        raise
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "provider": prov,
            "repo": repo_path,
            "web_url": f"{web_root}/{repo_path}",
            "default_branch": "main",
            "visibility": "unknown",
            "open_prs_or_mrs": 0,
            "open_issues": 0,
            "authenticated_as": None,
            "can_write_issues": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000, 1),
            "message": _scrub_secret_text(
                f"Network error contacting {_provider_display_name(prov)}: {exc}", token
            ),
        }


def _extract_http_error(resp: httpx.Response, token: str | None) -> str:
    with contextlib.suppress(Exception):
        body = resp.json()
        if isinstance(body, dict):
            msg = body.get("message") or body.get("error_description") or body.get("error")
            if msg:
                return _scrub_secret_text(str(msg), token)
    return _scrub_secret_text(resp.text[:200] or resp.reason_phrase or "Request failed", token)


def fetch_live_repository_snapshot(
    conn: dict[str, Any],
    *,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Fetch PRs/MRs, pure issues, recent commits, and comments/notes from GitHub v3 or GitLab v4."""
    prov = str(conn["provider"]).strip().lower()
    repo_path, _ = parse_repo_identifier(prov, str(conn["repo"]))
    api_base = validate_and_normalize_base_url(
        prov, str(conn.get("base_url") or ""), resolve_dns=(transport is None)
    )
    web_root = derive_web_root(prov, api_base)
    token = str(conn["token"]) if conn.get("token") else None
    synced_at = _iso_utc(_now_utc()) or ""

    with _build_httpx_client(transport) as client:
        if prov == "github":
            owner, name = repo_path.split("/", 1)
            headers = _github_headers(token)
            repo_res = client.get(f"{api_base}/repos/{owner}/{name}", headers=headers)
            if repo_res.status_code >= 400:
                raise RuntimeError(
                    f"GitHub sync failed (HTTP {repo_res.status_code}): {_extract_http_error(repo_res, token)}"
                )
            repo_meta = repo_res.json() if repo_res.content else {}

            pulls_res = client.get(
                f"{api_base}/repos/{owner}/{name}/pulls",
                params={"state": "all", "sort": "updated", "direction": "desc", "per_page": 25},
                headers=headers,
            )
            raw_pulls = pulls_res.json() if pulls_res.status_code == 200 and isinstance(pulls_res.json(), list) else []

            issues_res = client.get(
                f"{api_base}/repos/{owner}/{name}/issues",
                params={"state": "all", "sort": "updated", "direction": "desc", "per_page": 25},
                headers=headers,
            )
            raw_issues_all = (
                issues_res.json() if issues_res.status_code == 200 and isinstance(issues_res.json(), list) else []
            )
            pure_issues = [it for it in raw_issues_all if isinstance(it, dict) and "pull_request" not in it]

            commits_res = client.get(
                f"{api_base}/repos/{owner}/{name}/commits",
                params={"per_page": 20},
                headers=headers,
            )
            raw_commits = (
                commits_res.json() if commits_res.status_code == 200 and isinstance(commits_res.json(), list) else []
            )

            comments_res = client.get(
                f"{api_base}/repos/{owner}/{name}/issues/comments",
                params={"sort": "updated", "direction": "desc", "per_page": 25},
                headers=headers,
            )
            raw_comments = (
                comments_res.json() if comments_res.status_code == 200 and isinstance(comments_res.json(), list) else []
            )

            comments_by_num: dict[int, list[dict[str, Any]]] = {}
            for cm in raw_comments:
                if not isinstance(cm, dict):
                    continue
                issue_url = str(cm.get("issue_url") or cm.get("html_url") or "")
                m_num = re.search(r"/(?:issues|pull)/(\d+)", issue_url)
                if not m_num:
                    continue
                num = int(m_num.group(1))
                user_obj = _as_dict(cm.get("user"))
                comments_by_num.setdefault(num, []).append(
                    {
                        "id": f"gh-cm-{cm.get('id') or uuid.uuid4().hex[:8]}",
                        "author_name": str(user_obj.get("name") or user_obj.get("login") or "GitHub User"),
                        "author_handle": str(user_obj.get("login") or "github"),
                        "body": _clean_comment_text(cm.get("body")),
                        "created_at": str(cm.get("created_at") or cm.get("updated_at") or synced_at),
                        "url": str(cm.get("html_url") or ""),
                    }
                )

            norm_prs: list[dict[str, Any]] = []
            for pr in raw_pulls:
                if not isinstance(pr, dict):
                    continue
                num = int(pr.get("number") or 0)
                if num <= 0:
                    continue
                u_obj = _as_dict(pr.get("user"))
                asg_obj = _as_dict(pr.get("assignee")) or u_obj
                merged_by_obj = _as_dict(pr.get("merged_by"))
                head_obj = _as_dict(pr.get("head"))
                req_revs = _as_list(pr.get("requested_reviewers"))
                labels = [
                    str(lb.get("name") or "").lower()
                    for lb in _as_list(pr.get("labels"))
                    if isinstance(lb, dict)
                ]
                merged_at = pr.get("merged_at")
                is_merged = bool(merged_at or pr.get("merged"))
                review_state = "MERGED" if is_merged else ("DRAFT" if pr.get("draft") else "REVIEW_REQUIRED")
                if not is_merged and any("change" in lb or "rework" in lb or "fix" in lb for lb in labels):
                    review_state = "CHANGES_REQUESTED"
                elif not is_merged and any("approved" in lb or "lgtm" in lb for lb in labels):
                    review_state = "APPROVED"

                if is_merged and not merged_by_obj:
                    merged_by_obj = u_obj

                pr_comments = sorted(
                    comments_by_num.get(num, []),
                    key=lambda c: str(c.get("created_at") or ""),
                )
                norm_prs.append(
                    {
                        "number": num,
                        "title": str(pr.get("title") or f"PR #{num}"),
                        "body": str(pr.get("body") or ""),
                        "state": "merged" if is_merged else str(pr.get("state") or "open"),
                        "draft": bool(pr.get("draft", False)),
                        "branch": str(head_obj.get("ref") or ""),
                        "url": str(pr.get("html_url") or f"{web_root}/{repo_path}/pull/{num}"),
                        "author_handle": str((asg_obj or u_obj).get("login") or ""),
                        "author_name": str((asg_obj or u_obj).get("name") or (asg_obj or u_obj).get("login") or ""),
                        "merged_at": str(merged_at) if merged_at else None,
                        "merged_by_handle": str(merged_by_obj.get("login") or "") if is_merged else None,
                        "merged_by_name": str(merged_by_obj.get("name") or merged_by_obj.get("login") or "")
                        if is_merged
                        else None,
                        "reviewers": [
                            str(rv.get("login") or "")
                            for rv in req_revs
                            if isinstance(rv, dict) and rv.get("login")
                        ],
                        "review_state": review_state,
                        "ci_status": "PASSING" if is_merged else "PENDING",
                        "comments_count": max(int(pr.get("comments") or 0) + int(pr.get("review_comments") or 0), len(pr_comments)),
                        "comments": pr_comments,
                        "commits_count": max(1, int(pr.get("commits") or 1)),
                        "created_at": str(pr.get("created_at") or synced_at),
                        "updated_at": str(pr.get("updated_at") or synced_at),
                    }
                )

            norm_issues: list[dict[str, Any]] = []
            for iss in pure_issues:
                num = int(iss.get("number") or 0)
                if num <= 0:
                    continue
                u_obj = _as_dict(iss.get("user"))
                asg_obj = _as_dict(iss.get("assignee"))
                iss_comments = sorted(
                    comments_by_num.get(num, []),
                    key=lambda c: str(c.get("created_at") or ""),
                )
                norm_issues.append(
                    {
                        "number": num,
                        "title": str(iss.get("title") or f"Issue #{num}"),
                        "body": str(iss.get("body") or ""),
                        "state": str(iss.get("state") or "open"),
                        "url": str(iss.get("html_url") or f"{web_root}/{repo_path}/issues/{num}"),
                        "assignee_handle": str(asg_obj.get("login") or u_obj.get("login") or ""),
                        "assignee_name": str(
                            asg_obj.get("name") or asg_obj.get("login") or u_obj.get("login") or ""
                        ),
                        "comments_count": max(int(iss.get("comments") or 0), len(iss_comments)),
                        "comments": iss_comments,
                        "created_at": str(iss.get("created_at") or synced_at),
                        "updated_at": str(iss.get("updated_at") or synced_at),
                    }
                )

            norm_commits: list[dict[str, Any]] = []
            for cm in raw_commits:
                if not isinstance(cm, dict):
                    continue
                sha = str(cm.get("sha") or "")
                c_inner = _as_dict(cm.get("commit"))
                c_author = _as_dict(c_inner.get("author"))
                gh_author = _as_dict(cm.get("author"))
                msg = str(c_inner.get("message") or "").splitlines()[0] if c_inner.get("message") else "Commit"
                norm_commits.append(
                    {
                        "sha": sha[:8],
                        "message": msg,
                        "author_name": str(c_author.get("name") or gh_author.get("login") or "Developer"),
                        "author_email": str(c_author.get("email") or ""),
                        "author_handle": str(gh_author.get("login") or ""),
                        "created_at": str(c_author.get("date") or synced_at),
                        "url": str(cm.get("html_url") or f"{web_root}/{repo_path}/commit/{sha}"),
                    }
                )

            return {
                "repo": str(repo_meta.get("full_name") or repo_path),
                "web_url": str(repo_meta.get("html_url") or f"{web_root}/{repo_path}"),
                "default_branch": str(repo_meta.get("default_branch") or "main"),
                "synced_at": synced_at,
                "prs": norm_prs,
                "issues": norm_issues,
                "commits": norm_commits,
            }

        # GitLab REST v4
        enc = urllib.parse.quote(repo_path, safe="")
        headers = _gitlab_headers(token)
        proj_res = client.get(f"{api_base}/projects/{enc}", headers=headers)
        if proj_res.status_code >= 400:
            raise RuntimeError(
                f"GitLab sync failed (HTTP {proj_res.status_code}): {_extract_http_error(proj_res, token)}"
            )
        proj_meta = proj_res.json() if proj_res.content else {}
        web_url = str(proj_meta.get("web_url") or f"{web_root}/{repo_path}")

        mrs_res = client.get(
            f"{api_base}/projects/{enc}/merge_requests",
            params={"scope": "all", "order_by": "updated_at", "sort": "desc", "per_page": 25},
            headers=headers,
        )
        raw_mrs = mrs_res.json() if mrs_res.status_code == 200 and isinstance(mrs_res.json(), list) else []

        issues_res = client.get(
            f"{api_base}/projects/{enc}/issues",
            params={"scope": "all", "order_by": "updated_at", "sort": "desc", "per_page": 25},
            headers=headers,
        )
        raw_issues = (
            issues_res.json() if issues_res.status_code == 200 and isinstance(issues_res.json(), list) else []
        )

        commits_res = client.get(
            f"{api_base}/projects/{enc}/repository/commits",
            params={"per_page": 20},
            headers=headers,
        )
        raw_commits = (
            commits_res.json() if commits_res.status_code == 200 and isinstance(commits_res.json(), list) else []
        )

        notes_by_mr: dict[int, list[dict[str, Any]]] = {}
        for mr in raw_mrs[:5]:
            if not isinstance(mr, dict):
                continue
            iid = int(mr.get("iid") or 0)
            if iid <= 0:
                continue
            n_res = client.get(
                f"{api_base}/projects/{enc}/merge_requests/{iid}/notes",
                params={"sort": "desc", "order_by": "updated_at", "per_page": 10},
                headers=headers,
            )
            if n_res.status_code != 200 or not isinstance(n_res.json(), list):
                continue
            mr_notes: list[dict[str, Any]] = []
            for note in n_res.json():
                if not isinstance(note, dict) or note.get("system"):
                    continue
                n_author = _as_dict(note.get("author"))
                mr_notes.append(
                    {
                        "id": f"gl-note-{note.get('id') or uuid.uuid4().hex[:8]}",
                        "author_name": str(n_author.get("name") or n_author.get("username") or "GitLab User"),
                        "author_handle": str(n_author.get("username") or "gitlab"),
                        "body": _clean_comment_text(note.get("body")),
                        "created_at": str(note.get("created_at") or synced_at),
                        "url": f"{mr.get('web_url') or f'{web_url}/-/merge_requests/{iid}'}#note_{note.get('id') or ''}",
                    }
                )
            notes_by_mr[iid] = sorted(mr_notes, key=lambda c: str(c.get("created_at") or ""))

        norm_mrs: list[dict[str, Any]] = []
        for mr in raw_mrs:
            if not isinstance(mr, dict):
                continue
            iid = int(mr.get("iid") or 0)
            if iid <= 0:
                continue
            author_obj = _as_dict(mr.get("author"))
            asg_obj = _as_dict(mr.get("assignee")) or author_obj
            merged_by_obj = _as_dict(mr.get("merge_user") or mr.get("merged_by"))
            reviewers = _as_list(mr.get("reviewers"))
            labels = [str(lb).lower() for lb in _as_list(mr.get("labels"))]

            state_raw = str(mr.get("state") or "opened").lower()
            is_merged = state_raw == "merged" or bool(mr.get("merged_at"))
            if is_merged and not merged_by_obj:
                merged_by_obj = author_obj

            detailed_status = str(mr.get("detailed_merge_status") or "").lower()
            review_state = "MERGED" if is_merged else ("DRAFT" if mr.get("draft") or mr.get("work_in_progress") else "REVIEW_REQUIRED")
            if not is_merged and (
                "requested_changes" in detailed_status
                or any("change" in lb or "rework" in lb for lb in labels)
            ):
                review_state = "CHANGES_REQUESTED"
            elif not is_merged and (mr.get("approved") or any("approved" in lb for lb in labels)):
                review_state = "APPROVED"

            mr_comments = notes_by_mr.get(iid, [])
            norm_mrs.append(
                {
                    "number": iid,
                    "title": str(mr.get("title") or f"MR !{iid}"),
                    "body": str(mr.get("description") or ""),
                    "state": "merged" if is_merged else ("open" if state_raw == "opened" else state_raw),
                    "draft": bool(mr.get("draft") or mr.get("work_in_progress")),
                    "branch": str(mr.get("source_branch") or ""),
                    "url": str(mr.get("web_url") or f"{web_url}/-/merge_requests/{iid}"),
                    "author_handle": str((asg_obj or author_obj).get("username") or ""),
                    "author_name": str(
                        (asg_obj or author_obj).get("name") or (asg_obj or author_obj).get("username") or ""
                    ),
                    "merged_at": str(mr.get("merged_at")) if mr.get("merged_at") else (synced_at if is_merged else None),
                    "merged_by_handle": str(merged_by_obj.get("username") or "") if is_merged else None,
                    "merged_by_name": str(merged_by_obj.get("name") or merged_by_obj.get("username") or "")
                    if is_merged
                    else None,
                    "reviewers": [
                        str(rv.get("name") or rv.get("username") or "")
                        for rv in reviewers
                        if isinstance(rv, dict) and (rv.get("name") or rv.get("username"))
                    ],
                    "review_state": review_state,
                    "ci_status": "PASSING" if is_merged else "RUNNING",
                    "comments_count": max(int(mr.get("user_notes_count") or 0), len(mr_comments)),
                    "comments": mr_comments,
                    "commits_count": 1,
                    "created_at": str(mr.get("created_at") or synced_at),
                    "updated_at": str(mr.get("updated_at") or synced_at),
                }
            )

        norm_gl_issues: list[dict[str, Any]] = []
        for iss in raw_issues:
            if not isinstance(iss, dict):
                continue
            iid = int(iss.get("iid") or 0)
            if iid <= 0:
                continue
            author_obj = _as_dict(iss.get("author"))
            asg_obj = _as_dict(iss.get("assignee"))
            state_raw = str(iss.get("state") or "opened").lower()
            norm_gl_issues.append(
                {
                    "number": iid,
                    "title": str(iss.get("title") or f"Issue #{iid}"),
                    "body": str(iss.get("description") or ""),
                    "state": "open" if state_raw == "opened" else state_raw,
                    "url": str(iss.get("web_url") or f"{web_url}/-/issues/{iid}"),
                    "assignee_handle": str(asg_obj.get("username") or author_obj.get("username") or ""),
                    "assignee_name": str(
                        asg_obj.get("name")
                        or asg_obj.get("username")
                        or author_obj.get("name")
                        or author_obj.get("username")
                        or ""
                    ),
                    "comments_count": int(iss.get("user_notes_count") or 0),
                    "comments": [],
                    "created_at": str(iss.get("created_at") or synced_at),
                    "updated_at": str(iss.get("updated_at") or synced_at),
                }
            )

        norm_gl_commits: list[dict[str, Any]] = []
        for cm in raw_commits:
            if not isinstance(cm, dict):
                continue
            sha = str(cm.get("id") or cm.get("short_id") or "")
            title = str(cm.get("title") or cm.get("message") or "Commit").splitlines()[0]
            norm_gl_commits.append(
                {
                    "sha": str(cm.get("short_id") or sha[:8]),
                    "message": title,
                    "author_name": str(cm.get("author_name") or "Developer"),
                    "author_email": str(cm.get("author_email") or ""),
                    "author_handle": "",
                    "created_at": str(cm.get("created_at") or cm.get("committed_date") or synced_at),
                    "url": str(cm.get("web_url") or f"{web_url}/-/commit/{sha}"),
                }
            )

        return {
            "repo": str(proj_meta.get("path_with_namespace") or repo_path),
            "web_url": web_url,
            "default_branch": str(proj_meta.get("default_branch") or "main"),
            "synced_at": synced_at,
            "prs": norm_mrs,
            "issues": norm_gl_issues,
            "commits": norm_gl_commits,
        }


def create_live_issue(
    conn: dict[str, Any],
    *,
    title: str,
    body: str,
    labels: list[str] | None = None,
    transport: httpx.BaseTransport | None = None,
) -> tuple[int, str]:
    prov = str(conn["provider"]).strip().lower()
    token = str(conn.get("token") or "").strip()
    if not token:
        raise InputValidationError("Repository connection has no Personal Access Token for write operations")
    repo_path, _ = parse_repo_identifier(prov, str(conn["repo"]))
    api_base = validate_and_normalize_base_url(
        prov, str(conn.get("base_url") or ""), resolve_dns=(transport is None)
    )
    web_root = derive_web_root(prov, api_base)

    with _build_httpx_client(transport) as client:
        if prov == "github":
            owner, name = repo_path.split("/", 1)
            payload: dict[str, Any] = {"title": title, "body": body}
            if labels:
                payload["labels"] = labels
            res = client.post(
                f"{api_base}/repos/{owner}/{name}/issues",
                headers=_github_headers(token),
                json=payload,
            )
            if res.status_code >= 400:
                raise RuntimeError(
                    f"GitHub issue creation failed (HTTP {res.status_code}): {_extract_http_error(res, token)}"
                )
            data = res.json() if res.content else {}
            num = int(data.get("number") or 1)
            url = str(data.get("html_url") or f"{web_root}/{repo_path}/issues/{num}")
            return num, url

        enc = urllib.parse.quote(repo_path, safe="")
        gl_payload: dict[str, Any] = {"title": title, "description": body}
        if labels:
            gl_payload["labels"] = ",".join(labels)
        res = client.post(
            f"{api_base}/projects/{enc}/issues",
            headers=_gitlab_headers(token),
            json=gl_payload,
        )
        if res.status_code >= 400:
            raise RuntimeError(
                f"GitLab issue creation failed (HTTP {res.status_code}): {_extract_http_error(res, token)}"
            )
        data = res.json() if res.content else {}
        iid = int(data.get("iid") or data.get("id") or 1)
        url = str(data.get("web_url") or f"{web_root}/{repo_path}/-/issues/{iid}")
        return iid, url


def post_live_comment(
    conn: dict[str, Any],
    *,
    body: str,
    pr_number: int | None = None,
    issue_number: int | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    prov = str(conn["provider"]).strip().lower()
    token = str(conn.get("token") or "").strip()
    if not token:
        raise InputValidationError("Repository connection has no Personal Access Token for posting comments")
    target_num = pr_number or issue_number
    if not target_num:
        raise InputValidationError("Target item has no linked PR/MR or Issue number to comment on")

    repo_path, _ = parse_repo_identifier(prov, str(conn["repo"]))
    api_base = validate_and_normalize_base_url(
        prov, str(conn.get("base_url") or ""), resolve_dns=(transport is None)
    )
    web_root = derive_web_root(prov, api_base)
    now_iso = _iso_utc(_now_utc()) or ""

    with _build_httpx_client(transport) as client:
        if prov == "github":
            owner, name = repo_path.split("/", 1)
            res = client.post(
                f"{api_base}/repos/{owner}/{name}/issues/{target_num}/comments",
                headers=_github_headers(token),
                json={"body": body},
            )
            if res.status_code >= 400:
                raise RuntimeError(
                    f"GitHub comment failed (HTTP {res.status_code}): {_extract_http_error(res, token)}"
                )
            data = res.json() if res.content else {}
            u_obj = _as_dict(data.get("user") if isinstance(data, dict) else None)
            return {
                "id": f"gh-cm-{(data.get('id') if isinstance(data, dict) else None) or uuid.uuid4().hex[:8]}",
                "author_name": str(u_obj.get("name") or u_obj.get("login") or "SprintMatch Manager"),
                "author_handle": str(u_obj.get("login") or "manager"),
                "body": str((data.get("body") if isinstance(data, dict) else None) or body),
                "created_at": str((data.get("created_at") if isinstance(data, dict) else None) or now_iso),
                "url": str(
                    (data.get("html_url") if isinstance(data, dict) else None)
                    or f"{web_root}/{repo_path}/issues/{target_num}"
                ),
            }

        enc = urllib.parse.quote(repo_path, safe="")
        target_kind = "merge_requests" if pr_number else "issues"
        res = client.post(
            f"{api_base}/projects/{enc}/{target_kind}/{target_num}/notes",
            headers=_gitlab_headers(token),
            json={"body": body},
        )
        if res.status_code >= 400:
            raise RuntimeError(
                f"GitLab note failed (HTTP {res.status_code}): {_extract_http_error(res, token)}"
            )
        data = res.json() if res.content else {}
        a_obj = _as_dict(data.get("author") if isinstance(data, dict) else None)
        note_id = (data.get("id") if isinstance(data, dict) else None) or ""
        subpath = "merge_requests" if pr_number else "issues"
        return {
            "id": f"gl-note-{note_id or uuid.uuid4().hex[:8]}",
            "author_name": str(a_obj.get("name") or a_obj.get("username") or "SprintMatch Manager"),
            "author_handle": str(a_obj.get("username") or "manager"),
            "body": str((data.get("body") if isinstance(data, dict) else None) or body),
            "created_at": str((data.get("created_at") if isinstance(data, dict) else None) or now_iso),
            "url": f"{web_root}/{repo_path}/-/{subpath}/{target_num}#note_{note_id}",
        }


# ===========================================================================
# DB Workforce & Task Loader + Matching Helpers
# ===========================================================================


def _suggest_handle(full_name: str, email: str | None, employee_code: str) -> str:
    if email and "@" in email:
        local = email.split("@", 1)[0].strip().lower()
        cleaned = re.sub(r"[^a-z0-9._\-]", "", local).strip("._-")
        if len(cleaned) >= 2:
            return cleaned
    tokens = [t for t in _NON_ALNUM_RE.split(full_name.lower()) if t and t not in {"eng", "dr", "mr", "ms"}]
    if len(tokens) >= 2:
        return f"{tokens[0]}.{tokens[-1]}"
    if len(tokens) == 1:
        return tokens[0]
    fallback = re.sub(r"[^a-z0-9\-]", "", employee_code.lower())
    return fallback or "developer"


def _slugify_branch(task_code: str, title: str) -> str:
    code_slug = re.sub(r"[^a-z0-9\-]+", "-", task_code.lower()).strip("-") or "task"
    words = [w for w in _NON_ALNUM_RE.split(title.lower()) if len(w) >= 2][:4]
    topic = "-".join(words) if words else "implementation"
    return f"feat/{code_slug}-{topic}"[:64].rstrip("-")


def _resolve_company_and_workspace(
    container: AppContainer,
    company_id: UUID | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Load active employees and assigned/open/recent tasks from the currently connected DB."""
    employees_out: list[dict[str, Any]] = []
    tasks_out: list[dict[str, Any]] = []

    try:
        with container.uow_factory() as uow:
            comp = None
            if company_id is not None:
                comp = uow.companies.get(company_id)
            if comp is None:
                default_code = (
                    container.settings.api_keys[0].company_code
                    if getattr(container.settings, "api_keys", None)
                    else "NDS"
                )
                comp = uow.companies.get_by_code(default_code) or uow.companies.get_by_code("default")
            if comp is None:
                return [], []

            emp_page = uow.employees.list_employees(
                comp.id, status=EmploymentStatus.ACTIVE, limit=200, offset=0
            )
            used_handles: set[str] = set()
            for emp in emp_page.items:
                base_h = _suggest_handle(emp.full_name, emp.email, emp.employee_code)
                handle = base_h
                suffix = 2
                while handle in used_handles:
                    handle = f"{base_h}{suffix}"
                    suffix += 1
                used_handles.add(handle)
                employees_out.append(
                    {
                        "employee_id": str(emp.id),
                        "employee_code": emp.employee_code,
                        "full_name": emp.full_name,
                        "job_title": emp.job_title or "Software Engineer",
                        "department_name": emp.department_name or "Engineering",
                        "team_name": emp.team_name,
                        "email": emp.email,
                        "suggested_handle": handle,
                    }
                )

            seen_codes: set[str] = set()
            # 1. Assigned tasks (adaptive or native)
            adaptive_fn = getattr(uow.tasks, "list_assigned_tasks_adaptive", None)
            if callable(adaptive_fn):
                with contextlib.suppress(Exception):
                    for row in adaptive_fn(comp.id, limit=60) or []:
                        t_code = str(row.get("task_code") or "").strip()
                        if not t_code or t_code in seen_codes:
                            continue
                        seen_codes.add(t_code)
                        tasks_out.append(
                            {
                                "task_id": str(row.get("task_id") or ""),
                                "task_code": t_code,
                                "title": str(row.get("title") or t_code),
                                "description": row.get("description"),
                                "status": str(row.get("task_status") or row.get("status") or "IN_PROGRESS").upper(),
                                "priority": str(row.get("priority") or "HIGH").upper(),
                                "estimated_hours": float(row.get("estimated_hours") or 12.0),
                                "deadline": _iso_utc(_parse_iso(row.get("deadline"))),
                                "employee_id": str(row["employee_id"]) if row.get("employee_id") else None,
                                "employee_name": row.get("employee_name"),
                            }
                        )
            else:
                session = getattr(uow, "session", None)
                if session is not None:
                    from sqlalchemy import text as sa_text

                    with contextlib.suppress(Exception):
                        rows = (
                            session.execute(
                                sa_text(
                                    """
                                    SELECT t.id AS task_id, t.task_code, t.title, t.description,
                                           t.status AS task_status, t.priority, t.estimated_hours,
                                           t.deadline, e.id AS employee_id, e.full_name AS employee_name
                                    FROM task_assignments a
                                    JOIN tasks t ON t.id = a.task_id
                                    JOIN employees e ON e.id = a.employee_id
                                    WHERE t.company_id = :cid AND a.assignment_status != 'CANCELLED'
                                    ORDER BY a.assigned_at DESC
                                    LIMIT 50
                                    """
                                ),
                                {"cid": comp.id},
                            )
                            .mappings()
                            .all()
                        )
                        for r in rows:
                            t_code = str(r["task_code"] or "").strip()
                            if not t_code or t_code in seen_codes:
                                continue
                            seen_codes.add(t_code)
                            tasks_out.append(
                                {
                                    "task_id": str(r["task_id"]),
                                    "task_code": t_code,
                                    "title": str(r["title"] or t_code),
                                    "description": r["description"],
                                    "status": str(r["task_status"] or "IN_PROGRESS").upper(),
                                    "priority": str(r["priority"] or "HIGH").upper(),
                                    "estimated_hours": float(r["estimated_hours"] or 12.0),
                                    "deadline": _iso_utc(_parse_iso(r["deadline"])),
                                    "employee_id": str(r["employee_id"]) if r["employee_id"] else None,
                                    "employee_name": r["employee_name"],
                                }
                            )

            # 2. Additional tasks from uow.tasks.list_tasks
            with contextlib.suppress(Exception):
                t_page = uow.tasks.list_tasks(comp.id, limit=60, offset=0)
                for t in t_page.items:
                    if not t.task_code or t.task_code in seen_codes:
                        continue
                    seen_codes.add(t.task_code)
                    tasks_out.append(
                        {
                            "task_id": str(t.id),
                            "task_code": t.task_code,
                            "title": t.title,
                            "description": t.description,
                            "status": t.status.value.upper(),
                            "priority": (t.priority.value.upper() if t.priority else "MEDIUM"),
                            "estimated_hours": float(t.estimated_hours or 12.0),
                            "deadline": _iso_utc(t.deadline),
                            "employee_id": None,
                            "employee_name": None,
                        }
                    )
    except Exception as exc:
        logger.warning("Workspace load for Git intelligence encountered error: %s", exc)

    return employees_out, tasks_out


class _EmployeeMatcher:
    def __init__(self, employees: list[dict[str, Any]], handle_mappings: dict[str, str]) -> None:
        self.by_id: dict[str, dict[str, Any]] = {str(e["employee_id"]): e for e in employees}
        self.handle_for_emp: dict[str, str] = {
            str(e["employee_id"]): str(e["suggested_handle"]) for e in employees
        }
        self.explicit_handle_to_emp: dict[str, dict[str, Any]] = {}
        for raw_handle, emp_id in (handle_mappings or {}).items():
            h = raw_handle.strip().lstrip("@").lower()
            emp = self.by_id.get(str(emp_id))
            if h and emp is not None:
                self.explicit_handle_to_emp[h] = emp
                self.handle_for_emp[str(emp["employee_id"])] = h

        self.email_to_emp: dict[str, dict[str, Any]] = {}
        self.local_to_emp: dict[str, dict[str, Any]] = {}
        self.norm_name_to_emp: dict[str, dict[str, Any]] = {}
        self.suggested_to_emp: dict[str, dict[str, Any]] = {}
        for e in employees:
            sh = str(e["suggested_handle"]).lower()
            self.suggested_to_emp[sh] = e
            self.suggested_to_emp[sh.replace(".", "")] = e
            if e.get("email"):
                em = str(e["email"]).strip().lower()
                self.email_to_emp[em] = e
                local = em.split("@", 1)[0]
                self.local_to_emp[local] = e
                self.local_to_emp[re.sub(r"[^a-z0-9]", "", local)] = e
            norm = " ".join(t for t in _NON_ALNUM_RE.split(str(e["full_name"]).lower()) if t)
            if norm:
                self.norm_name_to_emp[norm] = e
                self.norm_name_to_emp[norm.replace(" ", "")] = e

    def match(
        self,
        *,
        handle: str | None = None,
        name: str | None = None,
        email: str | None = None,
    ) -> dict[str, Any] | None:
        if handle:
            h = handle.strip().lstrip("@").lower()
            if h in self.explicit_handle_to_emp:
                return self.explicit_handle_to_emp[h]
            if h in self.suggested_to_emp:
                return self.suggested_to_emp[h]
            if h in self.local_to_emp:
                return self.local_to_emp[h]
            h_compact = re.sub(r"[^a-z0-9]", "", h)
            if h_compact in self.suggested_to_emp:
                return self.suggested_to_emp[h_compact]
            if h_compact in self.local_to_emp:
                return self.local_to_emp[h_compact]
            if h_compact in self.norm_name_to_emp:
                return self.norm_name_to_emp[h_compact]
        if email:
            em = email.strip().lower()
            if em in self.email_to_emp:
                return self.email_to_emp[em]
            loc = em.split("@", 1)[0]
            if loc in self.local_to_emp:
                return self.local_to_emp[loc]
        if name:
            norm = " ".join(t for t in _NON_ALNUM_RE.split(name.lower()) if t and t not in {"eng", "dr"})
            if norm in self.norm_name_to_emp:
                return self.norm_name_to_emp[norm]
            for emp_norm, emp in self.norm_name_to_emp.items():
                if " " in norm and " " in emp_norm:
                    t1 = set(norm.split())
                    t2 = set(emp_norm.split())
                    if len(t1 & t2) >= 2:
                        return emp
        return None

    def git_handle_of(self, emp: dict[str, Any] | None, fallback: str | None = None) -> str:
        if emp is not None:
            return self.handle_for_emp.get(str(emp["employee_id"]), str(emp["suggested_handle"]))
        if fallback and fallback.strip():
            return fallback.strip().lstrip("@")
        return "unassigned"


def _match_task_for_git_artifact(
    texts: list[str],
    tasks_by_code: dict[str, dict[str, Any]],
    all_tasks: list[dict[str, Any]],
) -> dict[str, Any] | None:
    combined = "\n".join(t for t in texts if t)
    upper_combined = combined.upper()
    for match in _TASK_CODE_RE.finditer(upper_combined):
        code = match.group(1)
        if code in tasks_by_code:
            return tasks_by_code[code]

    for num_match in _ISSUE_REF_RE.finditer(combined):
        num = num_match.group(1)
        for code, t in tasks_by_code.items():
            if code.endswith(f"-{num}") or code.endswith(f"0{num}"):
                return t

    art_tokens = {
        tok
        for tok in _NON_ALNUM_RE.split(combined.lower())
        if len(tok) >= 4 and tok not in {"feat", "fix", "chore", "task", "update", "implement", "add"}
    }
    if len(art_tokens) >= 2:
        best_score = 0.0
        best_task: dict[str, Any] | None = None
        for t in all_tasks:
            t_tokens = {
                tok
                for tok in _NON_ALNUM_RE.split(str(t.get("title") or "").lower())
                if len(tok) >= 4
            }
            if not t_tokens:
                continue
            overlap = len(art_tokens & t_tokens)
            if overlap >= 2:
                score = overlap / max(len(t_tokens), 1)
                if score > best_score:
                    best_score = score
                    best_task = t
        if best_task is not None and best_score >= 0.45:
            return best_task
    return None


# ===========================================================================
# Dynamic DB-Synced Workspace Baseline Builder
# ===========================================================================

_DEMO_REVIEW_TEMPLATES: tuple[str, ...] = (
    "Verified query plan and edge-case rollback behavior under concurrent load — LGTM, ready to merge.",
    "Clean separation of concerns and solid test coverage. Approved after checking tenant isolation.",
    "Please guard the retry backoff when upstream returns 429 and add a regression test before we merge.",
    "Initial service scaffolding and migration wiring pushed; opening draft PR once integration suite passes.",
    "Can we confirm error payload parity with `/api/v1` contract before cutting the release branch?",
    "Benchmark latency dropped from 180ms to 24ms on 10k rows. Merging into main.",
)

_FALLBACK_TASK_TEMPLATES: tuple[tuple[str, str, str, float], ...] = (
    ("SM-101", "Implement multi-tenant OAuth2 & API key rotation middleware", "HIGH", 14.0),
    ("SM-102", "Optimize PostgreSQL workforce capacity & slot indexing", "URGENT", 16.0),
    ("SM-103", "Refactor adaptive ERP schema discovery foreign-key resolver", "HIGH", 12.0),
    ("SM-104", "Add real-time SSE streaming telemetry for LangGraph nodes", "MEDIUM", 10.0),
    ("SM-105", "Harden partial-window leave & shift boundary validation", "HIGH", 8.0),
    ("SM-106", "Build executive delivery SLA export & audit trail endpoint", "URGENT", 16.0),
    ("SM-107", "Sync mobile attendance check-in offline queue processor", "MEDIUM", 12.0),
    ("SM-108", "Automate webhook signature verification & dead-letter replay", "HIGH", 10.0),
)


def _deterministic_int(seed_text: str, mod: int) -> int:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % max(1, mod)


def _build_demo_workspace(
    employees: list[dict[str, Any]],
    db_tasks: list[dict[str, Any]],
    matcher: _EmployeeMatcher,
    state: dict[str, Any],
    now: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate 2 deterministic, DB-synced demo repos covering all 6 delivery states."""
    sync_iso = _iso_utc(now - timedelta(minutes=4))
    demo_settings: dict[str, Any] = _as_dict(state.get("demo_settings"))
    dismissed: set[str] = {str(d) for d in _as_list(state.get("dismissed_demo_ids"))}
    all_demo_conns = [
        {
            "id": _DEMO_GITHUB_ID,
            "provider": "github",
            "repo": "sprintmatch-org/core-platform",
            "base_url": "https://api.github.com",
            "web_url": "https://github.com/sprintmatch-org/core-platform",
            "default_branch": "main",
            "has_token": False,
            "masked_token": None,
            "is_demo": True,
            "auto_create_issue_on_assign": bool(
                _as_dict(demo_settings.get(_DEMO_GITHUB_ID)).get("auto_create_issue_on_assign", True)
            ),
            "status": "workspace_sync",
            "last_synced_at": sync_iso,
            "error_message": None,
        },
        {
            "id": _DEMO_GITLAB_ID,
            "provider": "gitlab",
            "repo": "sprintmatch-org/erp-and-mobile",
            "base_url": "https://gitlab.com/api/v4",
            "web_url": "https://gitlab.com/sprintmatch-org/erp-and-mobile",
            "default_branch": "main",
            "has_token": False,
            "masked_token": None,
            "is_demo": True,
            "auto_create_issue_on_assign": bool(
                _as_dict(demo_settings.get(_DEMO_GITLAB_ID)).get("auto_create_issue_on_assign", True)
            ),
            "status": "workspace_sync",
            "last_synced_at": sync_iso,
            "error_message": None,
        },
    ]
    demo_connections = [c for c in all_demo_conns if c["id"] not in dismissed]

    if not employees or not demo_connections:
        return demo_connections, [], []

    agent_assignments: dict[str, Any] = state.get("agent_assignments") or {}
    local_issues: dict[str, Any] = state.get("local_issues") or {}
    local_comments: dict[str, list[dict[str, Any]]] = state.get("local_comments") or {}

    seed_tasks: list[dict[str, Any]] = []
    seen_codes: set[str] = set()

    # Include any agent-assigned tasks first so live Studio assignments appear immediately
    for a_rec in sorted(
        agent_assignments.values(),
        key=lambda x: str(x.get("assigned_at") or ""),
        reverse=True,
    ):
        if not isinstance(a_rec, dict) or a_rec.get("unassigned"):
            continue
        code = str(a_rec.get("task_code") or "").strip()
        if not code or code in seen_codes:
            continue
        seen_codes.add(code)
        seed_tasks.append(
            {
                "task_id": a_rec.get("task_id"),
                "task_code": code,
                "title": str(a_rec.get("title") or code),
                "description": a_rec.get("description"),
                "status": "AGENT_ASSIGNED",
                "priority": str(a_rec.get("priority") or "HIGH").upper(),
                "estimated_hours": float(a_rec.get("estimated_hours") or 12.0),
                "deadline": a_rec.get("deadline"),
                "employee_id": a_rec.get("employee_id"),
                "employee_name": a_rec.get("employee_name"),
                "is_agent_assigned": True,
                "assigned_at": a_rec.get("assigned_at"),
                "reassigned_from_name": a_rec.get("reassigned_from_employee_name"),
            }
        )

    emp_order: dict[str, int] = {str(e["employee_id"]): i for i, e in enumerate(employees)}
    seen_emp_ids: set[str] = set()
    for st in seed_tasks:
        st_eid = str(st.get("employee_id") or "")
        if st_eid:
            seen_emp_ids.add(st_eid)

    eligible_db_tasks: list[dict[str, Any]] = []
    for dbt in db_tasks:
        code = str(dbt.get("task_code") or "").strip()
        if not code or code in seen_codes:
            continue
        if code in agent_assignments and agent_assignments[code].get("unassigned"):
            continue
        eligible_db_tasks.append(dict(dbt))

    def _task_emp_id(task_row: dict[str, Any]) -> str | None:
        raw_eid = str(task_row.get("employee_id") or "").strip()
        if raw_eid and raw_eid in matcher.by_id:
            return raw_eid
        if task_row.get("employee_name"):
            m_emp = matcher.match(name=str(task_row["employee_name"]))
            if m_emp is not None:
                return str(m_emp["employee_id"])
        return None

    # Pass 1: select 1 task per distinct employee first, preferring earliest/senior employees (including index 0).
    distinct_candidates: list[tuple[int, int, str, dict[str, Any]]] = []
    for orig_idx, dbt in enumerate(eligible_db_tasks):
        eid = _task_emp_id(dbt)
        if eid is not None and eid not in seen_emp_ids:
            distinct_candidates.append((emp_order.get(eid, 10_000), orig_idx, eid, dbt))
    distinct_candidates.sort(key=lambda x: (x[0], x[1]))

    for _, _, eid, dbt in distinct_candidates:
        if len(seed_tasks) >= 12:
            break
        code = str(dbt.get("task_code") or "").strip()
        if code in seen_codes or eid in seen_emp_ids:
            continue
        seen_codes.add(code)
        seen_emp_ids.add(eid)
        seed_tasks.append(dbt)

    # Pass 2: fill any remaining slots up to 12 from remaining DB tasks.
    for dbt in eligible_db_tasks:
        if len(seed_tasks) >= 12:
            break
        code = str(dbt.get("task_code") or "").strip()
        if not code or code in seen_codes:
            continue
        seen_codes.add(code)
        seed_tasks.append(dbt)

    for fb_code, fb_title, fb_prio, fb_hours in _FALLBACK_TASK_TEMPLATES:
        if len(seed_tasks) >= 8:
            break
        if fb_code in seen_codes:
            continue
        seen_codes.add(fb_code)
        seed_tasks.append(
            {
                "task_id": None,
                "task_code": fb_code,
                "title": fb_title,
                "description": f"Deliver production implementation and automated verification for {fb_title}.",
                "status": "IN_PROGRESS",
                "priority": fb_prio,
                "estimated_hours": fb_hours,
                "deadline": None,
                "employee_id": None,
                "employee_name": None,
            }
        )

    state_cycle = [
        "MERGED",
        "SUBMITTED",
        "CHANGES_REQUESTED",
        "IN_PROGRESS",
        "NOT_SUBMITTED",
        "OVERDUE",
        "MERGED",
        "SUBMITTED",
        "IN_PROGRESS",
        "MERGED",
        "NOT_SUBMITTED",
        "OVERDUE",
    ]

    items: list[dict[str, Any]] = []
    feed: list[dict[str, Any]] = []

    for idx, t in enumerate(seed_tasks[:12]):
        t_code = str(t["task_code"])
        is_agent_live = bool(t.get("is_agent_assigned"))
        conn = demo_connections[idx % len(demo_connections)]
        prov = conn["provider"]
        repo_name = conn["repo"]
        web_url = conn["web_url"]
        pr_prefix = "PR #" if prov == "github" else "MR !"

        emp: dict[str, Any] | None = None
        if t.get("employee_id") and str(t["employee_id"]) in matcher.by_id:
            emp = matcher.by_id[str(t["employee_id"])]
        elif t.get("employee_name"):
            emp = matcher.match(name=str(t["employee_name"]))
        if emp is None:
            emp = employees[idx % len(employees)]

        lead_pool = min(len(employees), 6)
        emp_idx = emp_order.get(str(emp["employee_id"]), idx % len(employees))
        rev_idx = (idx - 1) % lead_pool if lead_pool > 1 else 0
        if len(employees) > 1 and rev_idx == emp_idx:
            rev_idx = (rev_idx + 1) % len(employees)
        merger_idx = (idx - 2) % lead_pool if lead_pool > 2 else ((rev_idx + 1) % len(employees))
        if len(employees) > 1 and merger_idx == emp_idx:
            merger_idx = (merger_idx + 1) % len(employees)
        if len(employees) > 2 and merger_idx == rev_idx:
            merger_idx = (merger_idx + 1) % len(employees)
        reviewer = employees[rev_idx]
        merger = employees[merger_idx]
        emp_handle = matcher.git_handle_of(emp)
        rev_handle = matcher.git_handle_of(reviewer)
        merger_handle = matcher.git_handle_of(merger)

        if is_agent_live:
            d_state = "NOT_SUBMITTED"
            parsed_dl = _parse_iso(t.get("deadline"))
            if parsed_dl is not None and parsed_dl < now:
                d_state = "OVERDUE"
        else:
            d_state = state_cycle[idx % len(state_cycle)]

        item_id = f"demo-{prov}-{re.sub(r'[^a-z0-9]+', '-', t_code.lower()).strip('-')}"
        branch = _slugify_branch(t_code, str(t["title"]))
        base_num = 110 + idx * 7 + _deterministic_int(t_code, 5)

        if d_state == "OVERDUE":
            deadline_iso = _iso_utc(now - timedelta(hours=18 + idx * 4))
        elif t.get("deadline"):
            deadline_iso = _iso_utc(_parse_iso(t["deadline"]) or (now + timedelta(days=3)))
        else:
            deadline_iso = _iso_utc(now + timedelta(days=2 + (idx % 5)))

        pr_number: int | None = None
        pr_title: str | None = None
        pr_url: str | None = None
        issue_number: int | None = 200 + idx * 3
        issue_url: str | None = (
            f"{web_url}/issues/{issue_number}" if prov == "github" else f"{web_url}/-/issues/{issue_number}"
        )

        # Allow testing `push-issue` on unsubmitted items without pre-created issue when idx == 4
        if d_state == "NOT_SUBMITTED" and not is_agent_live and idx == 4:
            issue_number = None
            issue_url = None

        if item_id in local_issues:
            li = local_issues[item_id]
            issue_number = int(li["issue_number"])
            issue_url = str(li["issue_url"])
        elif is_agent_live and conn["auto_create_issue_on_assign"]:
            a_rec = agent_assignments.get(t_code) or {}
            if a_rec.get("issue_number"):
                issue_number = int(a_rec["issue_number"])
                issue_url = str(a_rec["issue_url"])

        merged_by_name: str | None = None
        merged_by_handle: str | None = None
        merged_at: str | None = None
        reviewer_names: list[str] = []
        review_state = "NONE"
        ci_status = "NONE"
        commits_count = 0
        comments: list[dict[str, Any]] = []
        timeline: list[dict[str, Any]] = []

        updated_dt = now - timedelta(hours=1 + idx * 3, minutes=(idx * 11) % 50)
        if is_agent_live and t.get("assigned_at"):
            updated_dt = _parse_iso(t["assigned_at"]) or now

        created_dt = updated_dt - timedelta(hours=26)
        timeline.append(
            {
                "event_type": "ASSIGNED",
                "actor_name": "SprintMatch AI Agent" if is_agent_live else str(emp["full_name"]),
                "actor_handle": emp_handle,
                "summary": (
                    f"Task {t_code} reassigned from {t['reassigned_from_name']} to {emp['full_name']}"
                    if t.get("reassigned_from_name")
                    else f"Task {t_code} assigned to {emp['full_name']} (@{emp_handle})"
                ),
                "created_at": _iso_utc(created_dt if not is_agent_live else updated_dt),
            }
        )

        if issue_number is not None:
            timeline.append(
                {
                    "event_type": "ISSUE_CREATED",
                    "actor_name": "SprintMatch Git Hook" if is_agent_live else str(emp["full_name"]),
                    "actor_handle": emp_handle,
                    "summary": f"Tracking Issue #{issue_number} opened in {repo_name}",
                    "created_at": _iso_utc((created_dt + timedelta(minutes=15)) if not is_agent_live else updated_dt),
                }
            )

        if d_state in {"MERGED", "SUBMITTED", "CHANGES_REQUESTED"}:
            pr_number = base_num
            pr_title = f"[{t_code}] {t['title']}"
            pr_url = (
                f"{web_url}/pull/{pr_number}"
                if prov == "github"
                else f"{web_url}/-/merge_requests/{pr_number}"
            )
            reviewer_names = [str(reviewer["full_name"])]
            commits_count = 3 + (idx % 4)
            timeline.append(
                {
                    "event_type": "COMMIT_PUSHED",
                    "actor_name": str(emp["full_name"]),
                    "actor_handle": emp_handle,
                    "summary": f"Pushed {commits_count} commits to `{branch}`",
                    "created_at": _iso_utc(updated_dt - timedelta(hours=8)),
                }
            )
            timeline.append(
                {
                    "event_type": "PR_OPENED",
                    "actor_name": str(emp["full_name"]),
                    "actor_handle": emp_handle,
                    "summary": f"Opened {pr_prefix}{pr_number}: {pr_title}",
                    "created_at": _iso_utc(updated_dt - timedelta(hours=5)),
                }
            )

        if d_state == "MERGED":
            review_state = "APPROVED"
            ci_status = "PASSING"
            merged_by_name = str(merger["full_name"])
            merged_by_handle = merger_handle
            merged_at = _iso_utc(updated_dt)
            cm_body = _DEMO_REVIEW_TEMPLATES[idx % 2]
            cm_time = _iso_utc(updated_dt - timedelta(minutes=35)) or ""
            comments.append(
                {
                    "id": f"demo-cm-{idx}-1",
                    "author_name": str(reviewer["full_name"]),
                    "author_handle": rev_handle,
                    "body": cm_body,
                    "created_at": cm_time,
                    "url": pr_url or "",
                }
            )
            timeline.append(
                {
                    "event_type": "COMMENTED",
                    "actor_name": str(reviewer["full_name"]),
                    "actor_handle": rev_handle,
                    "summary": f"Approved {pr_prefix}{pr_number} with review note",
                    "created_at": cm_time,
                }
            )
            timeline.append(
                {
                    "event_type": "MERGED",
                    "actor_name": merged_by_name,
                    "actor_handle": merged_by_handle,
                    "summary": f"Merged {pr_prefix}{pr_number} into `{conn['default_branch']}`",
                    "created_at": merged_at,
                }
            )
            latest_action = {
                "action_type": "MERGED",
                "actor_name": merged_by_name,
                "actor_handle": merged_by_handle,
                "summary": f"Merged {pr_prefix}{pr_number} into {conn['default_branch']} by {merged_by_name}",
                "created_at": merged_at,
            }
            feed.append(
                {
                    "id": f"feed-merge-{item_id}",
                    "provider": prov,
                    "repo_name": repo_name,
                    "is_demo": True,
                    "event_type": "MERGED",
                    "actor_name": merged_by_name,
                    "actor_handle": merged_by_handle,
                    "actor_employee_id": str(merger["employee_id"]),
                    "summary": f"Merged {pr_prefix}{pr_number} ({t_code}) authored by {emp['full_name']}",
                    "comment_body": None,
                    "task_code": t_code,
                    "target_label": f"{pr_prefix}{pr_number}",
                    "target_url": pr_url,
                    "created_at": merged_at,
                }
            )
            feed.append(
                {
                    "id": f"feed-cm-{item_id}",
                    "provider": prov,
                    "repo_name": repo_name,
                    "is_demo": True,
                    "event_type": "COMMENT",
                    "actor_name": str(reviewer["full_name"]),
                    "actor_handle": rev_handle,
                    "actor_employee_id": str(reviewer["employee_id"]),
                    "summary": f"Reviewed and approved {pr_prefix}{pr_number} ({t_code})",
                    "comment_body": cm_body,
                    "task_code": t_code,
                    "target_label": f"{pr_prefix}{pr_number}",
                    "target_url": pr_url,
                    "created_at": cm_time,
                }
            )

        elif d_state == "SUBMITTED":
            review_state = "APPROVED" if idx % 3 == 0 else "REVIEW_REQUIRED"
            ci_status = "PASSING"
            cm_body = _DEMO_REVIEW_TEMPLATES[4]
            cm_time = _iso_utc(updated_dt - timedelta(minutes=20)) or ""
            comments.append(
                {
                    "id": f"demo-cm-{idx}-1",
                    "author_name": str(reviewer["full_name"]),
                    "author_handle": rev_handle,
                    "body": cm_body,
                    "created_at": cm_time,
                    "url": pr_url or "",
                }
            )
            latest_action = {
                "action_type": "PR_SUBMITTED",
                "actor_name": str(emp["full_name"]),
                "actor_handle": emp_handle,
                "summary": f"Submitted {pr_prefix}{pr_number} for review ({commits_count} commits, CI passing)",
                "created_at": _iso_utc(updated_dt),
            }
            feed.append(
                {
                    "id": f"feed-pr-{item_id}",
                    "provider": prov,
                    "repo_name": repo_name,
                    "is_demo": True,
                    "event_type": "PR_OPENED",
                    "actor_name": str(emp["full_name"]),
                    "actor_handle": emp_handle,
                    "actor_employee_id": str(emp["employee_id"]),
                    "summary": f"Submitted {pr_prefix}{pr_number} for {t_code}: {t['title']}",
                    "comment_body": cm_body,
                    "task_code": t_code,
                    "target_label": f"{pr_prefix}{pr_number}",
                    "target_url": pr_url,
                    "created_at": _iso_utc(updated_dt),
                }
            )

        elif d_state == "CHANGES_REQUESTED":
            review_state = "CHANGES_REQUESTED"
            ci_status = "FAILING"
            cm_body = _DEMO_REVIEW_TEMPLATES[2]
            cm_time = _iso_utc(updated_dt) or ""
            comments.append(
                {
                    "id": f"demo-cm-{idx}-1",
                    "author_name": str(reviewer["full_name"]),
                    "author_handle": rev_handle,
                    "body": cm_body,
                    "created_at": cm_time,
                    "url": pr_url or "",
                }
            )
            timeline.append(
                {
                    "event_type": "CHANGES_REQUESTED",
                    "actor_name": str(reviewer["full_name"]),
                    "actor_handle": rev_handle,
                    "summary": f"Requested changes on {pr_prefix}{pr_number}",
                    "created_at": cm_time,
                }
            )
            latest_action = {
                "action_type": "CHANGES_REQUESTED",
                "actor_name": str(reviewer["full_name"]),
                "actor_handle": rev_handle,
                "summary": f"Changes requested on {pr_prefix}{pr_number} by {reviewer['full_name']}",
                "created_at": cm_time,
            }
            feed.append(
                {
                    "id": f"feed-cr-{item_id}",
                    "provider": prov,
                    "repo_name": repo_name,
                    "is_demo": True,
                    "event_type": "COMMENT",
                    "actor_name": str(reviewer["full_name"]),
                    "actor_handle": rev_handle,
                    "actor_employee_id": str(reviewer["employee_id"]),
                    "summary": f"Requested changes on {pr_prefix}{pr_number} ({t_code})",
                    "comment_body": cm_body,
                    "task_code": t_code,
                    "target_label": f"{pr_prefix}{pr_number}",
                    "target_url": pr_url,
                    "created_at": cm_time,
                }
            )

        elif d_state == "IN_PROGRESS":
            review_state = "NO_PR_YET"
            ci_status = "RUNNING"
            commits_count = 2 + (idx % 3)
            commit_msg = f"feat({t_code.lower()}): wire repository logic and unit tests"
            timeline.append(
                {
                    "event_type": "COMMIT_PUSHED",
                    "actor_name": str(emp["full_name"]),
                    "actor_handle": emp_handle,
                    "summary": f"Committed `{commit_msg}` on `{branch}`",
                    "created_at": _iso_utc(updated_dt),
                }
            )
            latest_action = {
                "action_type": "COMMIT_PUSHED",
                "actor_name": str(emp["full_name"]),
                "actor_handle": emp_handle,
                "summary": f"{commits_count} commits pushed to {branch} — PR/MR not opened yet",
                "created_at": _iso_utc(updated_dt),
            }
            feed.append(
                {
                    "id": f"feed-commit-{item_id}",
                    "provider": prov,
                    "repo_name": repo_name,
                    "is_demo": True,
                    "event_type": "COMMIT",
                    "actor_name": str(emp["full_name"]),
                    "actor_handle": emp_handle,
                    "actor_employee_id": str(emp["employee_id"]),
                    "summary": f"Pushed {commits_count} commits to `{branch}` ({t_code})",
                    "comment_body": commit_msg,
                    "task_code": t_code,
                    "target_label": branch,
                    "target_url": f"{web_url}/tree/{branch}",
                    "created_at": _iso_utc(updated_dt),
                }
            )

        elif d_state == "OVERDUE":
            review_state = "AWAITING_SUBMISSION"
            ci_status = "NONE"
            latest_action = {
                "action_type": "OVERDUE_ALERT",
                "actor_name": str(emp["full_name"]),
                "actor_handle": emp_handle,
                "summary": f"Deadline passed with no PR/MR submitted for {t_code}",
                "created_at": _iso_utc(updated_dt),
            }
            feed.append(
                {
                    "id": f"feed-overdue-{item_id}",
                    "provider": prov,
                    "repo_name": repo_name,
                    "is_demo": True,
                    "event_type": "AGENT",
                    "actor_name": str(emp["full_name"]),
                    "actor_handle": emp_handle,
                    "actor_employee_id": str(emp["employee_id"]),
                    "summary": f"Overdue & not submitted: no commits or {pr_prefix.strip()} opened for {t_code}",
                    "comment_body": None,
                    "task_code": t_code,
                    "target_label": f"Issue #{issue_number}" if issue_number else t_code,
                    "target_url": issue_url,
                    "created_at": _iso_utc(updated_dt),
                }
            )

        else:  # NOT_SUBMITTED
            review_state = "AWAITING_SUBMISSION"
            ci_status = "NONE"
            summary_txt = (
                f"Assigned via SprintMatch AI to {emp['full_name']} — awaiting initial branch push"
                if is_agent_live
                else f"Assigned to {emp['full_name']} — no branch commits or PR/MR submitted yet"
            )
            latest_action = {
                "action_type": "AGENT_ASSIGNED" if is_agent_live else "AWAITING_BRANCH",
                "actor_name": "SprintMatch AI" if is_agent_live else str(emp["full_name"]),
                "actor_handle": emp_handle,
                "summary": summary_txt,
                "created_at": _iso_utc(updated_dt),
            }
            if is_agent_live:
                feed.append(
                    {
                        "id": f"feed-assign-{item_id}",
                        "provider": prov,
                        "repo_name": repo_name,
                        "is_demo": True,
                        "event_type": "AGENT",
                        "actor_name": str(emp["full_name"]),
                        "actor_handle": emp_handle,
                        "actor_employee_id": str(emp["employee_id"]),
                        "summary": (
                            f"Agent reassigned {t_code} to {emp['full_name']} (@{emp_handle})"
                            if t.get("reassigned_from_name")
                            else f"Agent assigned {t_code} to {emp['full_name']} (@{emp_handle})"
                        ),
                        "comment_body": (
                            f"Auto-tracked on `{branch}`"
                            + (f" · Issue #{issue_number}" if issue_number else "")
                        ),
                        "task_code": t_code,
                        "target_label": f"Issue #{issue_number}" if issue_number else t_code,
                        "target_url": issue_url,
                        "created_at": _iso_utc(updated_dt),
                    }
                )

        # Merge any locally posted comments for this item
        extra_comments = local_comments.get(item_id) or []
        for ec in extra_comments:
            clean_ec = _sanitize_comment_entry(ec)
            comments.append(clean_ec)
            timeline.append(
                {
                    "event_type": "COMMENTED",
                    "actor_name": str(clean_ec.get("author_name") or "Manager"),
                    "actor_handle": str(clean_ec.get("author_handle") or "manager"),
                    "summary": f"Posted comment: {str(clean_ec.get('body') or '')[:90]}",
                    "created_at": clean_ec.get("created_at"),
                }
            )

        latest_comment = _sanitize_comment_entry(comments[-1]) if comments else None
        items.append(
            {
                "id": item_id,
                "connection_id": conn["id"],
                "is_demo": True,
                "provider": prov,
                "repo_name": repo_name,
                "task_id": t.get("task_id"),
                "task_code": t_code,
                "title": str(t["title"]),
                "description": t.get("description"),
                "priority": str(t.get("priority") or "MEDIUM").upper(),
                "estimated_hours": float(t.get("estimated_hours") or 12.0),
                "deadline": deadline_iso,
                "branch": branch,
                "pr_number": pr_number,
                "pr_title": pr_title,
                "pr_url": pr_url,
                "issue_number": issue_number,
                "issue_url": issue_url,
                "delivery_state": d_state,
                "review_state": review_state,
                "ci_status": ci_status,
                "assignee_employee_id": str(emp["employee_id"]),
                "assignee_name": str(emp["full_name"]),
                "assignee_role": str(emp["job_title"]),
                "assignee_git_handle": emp_handle,
                "merged_by_name": merged_by_name,
                "merged_by_handle": merged_by_handle,
                "merged_at": merged_at,
                "reviewer_names": reviewer_names,
                "comments_count": len(comments),
                "latest_comment": latest_comment,
                "comments": comments,
                "commits_count": commits_count,
                "latest_action": latest_action,
                "timeline": timeline,
                "updated_at": _iso_utc(updated_dt),
            }
        )

    return demo_connections, items, feed


# ===========================================================================
# Live Repository Snapshot -> Unified Delivery Items & Feed
# ===========================================================================


def _build_live_items_and_feed(
    conn: dict[str, Any],
    snapshot: dict[str, Any],
    employees: list[dict[str, Any]],
    db_tasks: list[dict[str, Any]],
    matcher: _EmployeeMatcher,
    state: dict[str, Any],
    now: datetime,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    conn_id = str(conn["id"])
    prov = str(conn["provider"]).strip().lower()
    repo_name = str(snapshot.get("repo") or conn["repo"])
    pr_prefix = "PR #" if prov == "github" else "MR !"

    tasks_by_code = {str(t["task_code"]).upper(): t for t in db_tasks if t.get("task_code")}
    for code, a_rec in (state.get("agent_assignments") or {}).items():
        if isinstance(a_rec, dict) and not a_rec.get("unassigned"):
            tasks_by_code.setdefault(
                str(code).upper(),
                {
                    "task_id": a_rec.get("task_id"),
                    "task_code": code,
                    "title": a_rec.get("title") or code,
                    "description": a_rec.get("description"),
                    "priority": a_rec.get("priority") or "HIGH",
                    "estimated_hours": float(a_rec.get("estimated_hours") or 12.0),
                    "deadline": a_rec.get("deadline"),
                    "employee_id": a_rec.get("employee_id"),
                    "employee_name": a_rec.get("employee_name"),
                },
            )

    local_issues: dict[str, Any] = state.get("local_issues") or {}
    local_comments: dict[str, list[dict[str, Any]]] = state.get("local_comments") or {}

    items: list[dict[str, Any]] = []
    feed: list[dict[str, Any]] = []
    matched_task_codes: set[str] = set()

    prs = _as_list(snapshot.get("prs"))
    issues = _as_list(snapshot.get("issues"))
    commits = _as_list(snapshot.get("commits"))

    issue_by_code: dict[str, dict[str, Any]] = {}
    for iss in issues:
        if not isinstance(iss, dict):
            continue
        mt = _match_task_for_git_artifact(
            [str(iss.get("title") or ""), str(iss.get("body") or "")],
            tasks_by_code,
            db_tasks,
        )
        if mt and mt.get("task_code"):
            issue_by_code.setdefault(str(mt["task_code"]).upper(), iss)

    for pr in prs:
        if not isinstance(pr, dict):
            continue
        num = int(pr.get("number") or 0)
        matched_task = _match_task_for_git_artifact(
            [str(pr.get("title") or ""), str(pr.get("branch") or ""), str(pr.get("body") or "")],
            tasks_by_code,
            db_tasks,
        )
        t_code = str(matched_task["task_code"]) if matched_task else None
        if t_code:
            matched_task_codes.add(t_code.upper())

        emp = matcher.match(
            handle=str(pr.get("author_handle") or ""),
            name=str(pr.get("author_name") or ""),
        )
        if emp is None and matched_task and matched_task.get("employee_id"):
            emp = matcher.by_id.get(str(matched_task["employee_id"]))

        merger_emp = (
            matcher.match(
                handle=str(pr.get("merged_by_handle") or ""),
                name=str(pr.get("merged_by_name") or ""),
            )
            if pr.get("merged_at") or pr.get("state") == "merged"
            else None
        )

        is_merged = pr.get("state") == "merged" or bool(pr.get("merged_at"))
        rev_state = str(pr.get("review_state") or "REVIEW_REQUIRED").upper()
        if is_merged:
            d_state = "MERGED"
        elif rev_state == "CHANGES_REQUESTED":
            d_state = "CHANGES_REQUESTED"
        elif pr.get("state") == "closed":
            d_state = "IN_PROGRESS"
        else:
            d_state = "SUBMITTED"

        linked_issue = issue_by_code.get(t_code.upper()) if t_code else None
        item_id = f"live-{conn_id}-pr-{num}"
        if item_id in local_issues:
            iss_num: int | None = int(local_issues[item_id]["issue_number"])
            iss_url: str | None = str(local_issues[item_id]["issue_url"])
        elif linked_issue:
            iss_num = int(linked_issue["number"])
            iss_url = str(linked_issue["url"])
        else:
            iss_num = None
            iss_url = None

        comments = [
            _sanitize_comment_entry(c)
            for c in (list(pr.get("comments") or []) + list(local_comments.get(item_id) or []))
            if isinstance(c, dict)
        ]
        comments_cnt = max(int(pr.get("comments_count") or 0), len(comments))

        assignee_name = (
            str(emp["full_name"])
            if emp
            else str(pr.get("author_name") or pr.get("author_handle") or "External Contributor")
        )
        assignee_handle = matcher.git_handle_of(emp, str(pr.get("author_handle") or ""))
        merged_by_name = (
            (str(merger_emp["full_name"]) if merger_emp else str(pr.get("merged_by_name") or pr.get("merged_by_handle") or ""))
            if is_merged
            else None
        )
        merged_by_handle = (
            matcher.git_handle_of(merger_emp, str(pr.get("merged_by_handle") or ""))
            if is_merged
            else None
        )

        timeline: list[dict[str, Any]] = [
            {
                "event_type": "PR_OPENED",
                "actor_name": assignee_name,
                "actor_handle": assignee_handle,
                "summary": f"Opened {pr_prefix}{num}: {pr.get('title')}",
                "created_at": pr.get("created_at"),
            }
        ]
        for cm in comments[-5:]:
            timeline.append(
                {
                    "event_type": "COMMENTED",
                    "actor_name": str(cm.get("author_name") or cm.get("author_handle") or "Reviewer"),
                    "actor_handle": str(cm.get("author_handle") or ""),
                    "summary": str(cm.get("body") or "")[:120],
                    "created_at": cm.get("created_at"),
                }
            )
        if is_merged:
            timeline.append(
                {
                    "event_type": "MERGED",
                    "actor_name": merged_by_name or assignee_name,
                    "actor_handle": merged_by_handle or assignee_handle,
                    "summary": f"Merged {pr_prefix}{num}",
                    "created_at": pr.get("merged_at") or pr.get("updated_at"),
                }
            )

        latest_action = {
            "action_type": "MERGED" if is_merged else ("CHANGES_REQUESTED" if d_state == "CHANGES_REQUESTED" else "PR_SUBMITTED"),
            "actor_name": (merged_by_name or assignee_name) if is_merged else assignee_name,
            "actor_handle": (merged_by_handle or assignee_handle) if is_merged else assignee_handle,
            "summary": (
                f"Merged {pr_prefix}{num} by {merged_by_name or assignee_name}"
                if is_merged
                else f"{pr_prefix}{num} ({_humanize_delivery_state(d_state)})"
            ),
            "created_at": pr.get("merged_at") if is_merged else pr.get("updated_at"),
        }

        items.append(
            {
                "id": item_id,
                "connection_id": conn_id,
                "is_demo": False,
                "provider": prov,
                "repo_name": repo_name,
                "task_id": matched_task.get("task_id") if matched_task else None,
                "task_code": t_code,
                "title": str(matched_task["title"]) if matched_task else str(pr.get("title") or f"{pr_prefix}{num}"),
                "description": (matched_task.get("description") if matched_task else None) or pr.get("body"),
                "priority": str(matched_task.get("priority") or "MEDIUM").upper() if matched_task else "MEDIUM",
                "estimated_hours": float(matched_task.get("estimated_hours") or 8.0) if matched_task else 8.0,
                "deadline": matched_task.get("deadline") if matched_task else None,
                "branch": pr.get("branch") or None,
                "pr_number": num,
                "pr_title": str(pr.get("title") or ""),
                "pr_url": pr.get("url"),
                "issue_number": iss_num,
                "issue_url": iss_url,
                "delivery_state": d_state,
                "review_state": rev_state,
                "ci_status": str(pr.get("ci_status") or "PASSING"),
                "assignee_employee_id": str(emp["employee_id"]) if emp else None,
                "assignee_name": assignee_name,
                "assignee_role": str(emp["job_title"]) if emp else "Contributor",
                "assignee_git_handle": assignee_handle,
                "merged_by_name": merged_by_name,
                "merged_by_handle": merged_by_handle,
                "merged_at": pr.get("merged_at"),
                "reviewer_names": list(pr.get("reviewers") or []),
                "comments_count": comments_cnt,
                "latest_comment": comments[-1] if comments else None,
                "comments": comments,
                "commits_count": int(pr.get("commits_count") or 1),
                "latest_action": latest_action,
                "timeline": timeline,
                "updated_at": pr.get("updated_at"),
            }
        )

        feed.append(
            {
                "id": f"live-feed-pr-{conn_id}-{num}",
                "provider": prov,
                "repo_name": repo_name,
                "is_demo": False,
                "event_type": "MERGED" if is_merged else "PR_OPENED",
                "actor_name": (merged_by_name or assignee_name) if is_merged else assignee_name,
                "actor_handle": (merged_by_handle or assignee_handle) if is_merged else assignee_handle,
                "actor_employee_id": (
                    str(merger_emp["employee_id"])
                    if (is_merged and merger_emp)
                    else (str(emp["employee_id"]) if emp else None)
                ),
                "summary": (
                    f"Merged {pr_prefix}{num}: {pr.get('title')}"
                    if is_merged
                    else f"Submitted {pr_prefix}{num}: {pr.get('title')}"
                ),
                "comment_body": (_clean_comment_text(comments[-1].get("body")) or None) if comments else None,
                "task_code": t_code,
                "target_label": f"{pr_prefix}{num}",
                "target_url": pr.get("url"),
                "created_at": (pr.get("merged_at") if is_merged else pr.get("updated_at")) or _iso_utc(now),
            }
        )

        for cm in comments[-3:]:
            cm_emp = matcher.match(
                handle=str(cm.get("author_handle") or ""),
                name=str(cm.get("author_name") or ""),
            )
            feed.append(
                {
                    "id": f"live-feed-cm-{conn_id}-{cm.get('id')}",
                    "provider": prov,
                    "repo_name": repo_name,
                    "is_demo": False,
                    "event_type": "COMMENT",
                    "actor_name": str(cm_emp["full_name"]) if cm_emp else str(cm.get("author_name") or "Reviewer"),
                    "actor_handle": matcher.git_handle_of(cm_emp, str(cm.get("author_handle") or "")),
                    "actor_employee_id": str(cm_emp["employee_id"]) if cm_emp else None,
                    "summary": f"Commented on {pr_prefix}{num}",
                    "comment_body": _clean_comment_text(cm.get("body")),
                    "task_code": t_code,
                    "target_label": f"{pr_prefix}{num}",
                    "target_url": cm.get("url") or pr.get("url"),
                    "created_at": cm.get("created_at") or _iso_utc(now),
                }
            )

    # Index commits by matched task code so open tasks with commits become IN_PROGRESS
    commits_by_code: dict[str, list[dict[str, Any]]] = {}
    for cm in commits:
        if not isinstance(cm, dict):
            continue
        cm_emp = matcher.match(
            handle=str(cm.get("author_handle") or ""),
            name=str(cm.get("author_name") or ""),
            email=str(cm.get("author_email") or ""),
        )
        mt = _match_task_for_git_artifact([str(cm.get("message") or "")], tasks_by_code, db_tasks)
        t_code = str(mt["task_code"]) if mt else None
        if t_code:
            commits_by_code.setdefault(t_code.upper(), []).append(cm)
        feed.append(
            {
                "id": f"live-feed-commit-{conn_id}-{cm.get('sha')}",
                "provider": prov,
                "repo_name": repo_name,
                "is_demo": False,
                "event_type": "COMMIT",
                "actor_name": str(cm_emp["full_name"]) if cm_emp else str(cm.get("author_name") or "Developer"),
                "actor_handle": matcher.git_handle_of(cm_emp, str(cm.get("author_handle") or "")),
                "actor_employee_id": str(cm_emp["employee_id"]) if cm_emp else None,
                "summary": f"Commit `{cm.get('sha')}`: {str(cm.get('message') or '')[:100]}",
                "comment_body": None,
                "task_code": t_code,
                "target_label": str(cm.get("sha") or "commit"),
                "target_url": cm.get("url"),
                "created_at": cm.get("created_at") or _iso_utc(now),
            }
        )

    # Pure issues without a PR yet
    pr_matched_issue_nums = {it["issue_number"] for it in items if it.get("issue_number")}
    for iss in issues:
        if not isinstance(iss, dict):
            continue
        num = int(iss.get("number") or 0)
        if num in pr_matched_issue_nums:
            continue
        mt = _match_task_for_git_artifact(
            [str(iss.get("title") or ""), str(iss.get("body") or "")],
            tasks_by_code,
            db_tasks,
        )
        t_code = str(mt["task_code"]) if mt else None
        if t_code and t_code.upper() in matched_task_codes:
            continue
        if t_code:
            matched_task_codes.add(t_code.upper())

        emp = matcher.match(
            handle=str(iss.get("assignee_handle") or ""),
            name=str(iss.get("assignee_name") or ""),
        )
        if emp is None and mt and mt.get("employee_id"):
            emp = matcher.by_id.get(str(mt["employee_id"]))

        t_commits = commits_by_code.get(t_code.upper(), []) if t_code else []
        dl_dt = _parse_iso(mt.get("deadline")) if mt else None
        if str(iss.get("state") or "").lower() == "closed":
            d_state = "MERGED"
        elif t_commits:
            d_state = "IN_PROGRESS"
        elif dl_dt is not None and dl_dt < now:
            d_state = "OVERDUE"
        else:
            d_state = "NOT_SUBMITTED"

        item_id = f"live-{conn_id}-issue-{num}"
        comments = [
            _sanitize_comment_entry(c)
            for c in (list(iss.get("comments") or []) + list(local_comments.get(item_id) or []))
            if isinstance(c, dict)
        ]
        assignee_name = (
            str(emp["full_name"])
            if emp
            else str(iss.get("assignee_name") or iss.get("assignee_handle") or "Unassigned")
        )
        assignee_handle = matcher.git_handle_of(emp, str(iss.get("assignee_handle") or ""))

        items.append(
            {
                "id": item_id,
                "connection_id": conn_id,
                "is_demo": False,
                "provider": prov,
                "repo_name": repo_name,
                "task_id": mt.get("task_id") if mt else None,
                "task_code": t_code,
                "title": str(mt["title"]) if mt else str(iss.get("title") or f"Issue #{num}"),
                "description": (mt.get("description") if mt else None) or iss.get("body"),
                "priority": str(mt.get("priority") or "MEDIUM").upper() if mt else "MEDIUM",
                "estimated_hours": float(mt.get("estimated_hours") or 8.0) if mt else 8.0,
                "deadline": mt.get("deadline") if mt else None,
                "branch": _slugify_branch(t_code, str(mt["title"])) if (t_code and mt) else None,
                "pr_number": None,
                "pr_title": None,
                "pr_url": None,
                "issue_number": num,
                "issue_url": iss.get("url"),
                "delivery_state": d_state,
                "review_state": "AWAITING_SUBMISSION" if d_state in {"NOT_SUBMITTED", "OVERDUE"} else "IN_PROGRESS",
                "ci_status": "NONE",
                "assignee_employee_id": str(emp["employee_id"]) if emp else None,
                "assignee_name": assignee_name,
                "assignee_role": str(emp["job_title"]) if emp else "Contributor",
                "assignee_git_handle": assignee_handle,
                "merged_by_name": None,
                "merged_by_handle": None,
                "merged_at": None,
                "reviewer_names": [],
                "comments_count": max(int(iss.get("comments_count") or 0), len(comments)),
                "latest_comment": comments[-1] if comments else None,
                "comments": comments,
                "commits_count": len(t_commits),
                "latest_action": {
                    "action_type": "ISSUE_TRACKED",
                    "actor_name": assignee_name,
                    "actor_handle": assignee_handle,
                    "summary": (
                        f"{len(t_commits)} commit(s) pushed — awaiting PR/MR"
                        if t_commits
                        else f"Issue #{num} open — no PR/MR submitted yet"
                    ),
                    "created_at": iss.get("updated_at"),
                },
                "timeline": [
                    {
                        "event_type": "ISSUE_CREATED",
                        "actor_name": assignee_name,
                        "actor_handle": assignee_handle,
                        "summary": f"Issue #{num}: {iss.get('title')}",
                        "created_at": iss.get("created_at"),
                    }
                ],
                "updated_at": iss.get("updated_at"),
            }
        )

    # Also surface assigned DB/Agent tasks that have zero PR/MR or issue in the live repo yet -> NOT_SUBMITTED / OVERDUE
    for code_upper, task_row in list(tasks_by_code.items())[:15]:
        if code_upper in matched_task_codes:
            continue
        emp_id = task_row.get("employee_id")
        if not emp_id or str(emp_id) not in matcher.by_id:
            continue
        matched_task_codes.add(code_upper)
        emp = matcher.by_id[str(emp_id)]
        emp_handle = matcher.git_handle_of(emp)
        t_code = str(task_row["task_code"])
        t_commits = commits_by_code.get(code_upper, [])
        dl_dt = _parse_iso(task_row.get("deadline"))
        if t_commits:
            d_state = "IN_PROGRESS"
        elif dl_dt is not None and dl_dt < now:
            d_state = "OVERDUE"
        else:
            d_state = "NOT_SUBMITTED"

        item_id = f"live-{conn_id}-task-{re.sub(r'[^a-z0-9]+', '-', t_code.lower()).strip('-')}"
        a_rec = (state.get("agent_assignments") or {}).get(t_code) or {}
        li = local_issues.get(item_id) or (
            {"issue_number": a_rec["issue_number"], "issue_url": a_rec["issue_url"]}
            if a_rec.get("issue_number") and a_rec.get("connection_id") == conn_id
            else None
        )
        iss_num = int(li["issue_number"]) if li else None
        iss_url = str(li["issue_url"]) if li else None
        comments = [
            _sanitize_comment_entry(c)
            for c in (local_comments.get(item_id) or [])
            if isinstance(c, dict)
        ]

        items.append(
            {
                "id": item_id,
                "connection_id": conn_id,
                "is_demo": False,
                "provider": prov,
                "repo_name": repo_name,
                "task_id": task_row.get("task_id"),
                "task_code": t_code,
                "title": str(task_row["title"]),
                "description": task_row.get("description"),
                "priority": str(task_row.get("priority") or "HIGH").upper(),
                "estimated_hours": float(task_row.get("estimated_hours") or 12.0),
                "deadline": task_row.get("deadline"),
                "branch": _slugify_branch(t_code, str(task_row["title"])),
                "pr_number": None,
                "pr_title": None,
                "pr_url": None,
                "issue_number": iss_num,
                "issue_url": iss_url,
                "delivery_state": d_state,
                "review_state": "AWAITING_SUBMISSION",
                "ci_status": "NONE",
                "assignee_employee_id": str(emp["employee_id"]),
                "assignee_name": str(emp["full_name"]),
                "assignee_role": str(emp["job_title"]),
                "assignee_git_handle": emp_handle,
                "merged_by_name": None,
                "merged_by_handle": None,
                "merged_at": None,
                "reviewer_names": [],
                "comments_count": len(comments),
                "latest_comment": comments[-1] if comments else None,
                "comments": comments,
                "commits_count": len(t_commits),
                "latest_action": {
                    "action_type": "NOT_SUBMITTED" if d_state != "IN_PROGRESS" else "COMMIT_PUSHED",
                    "actor_name": str(emp["full_name"]),
                    "actor_handle": emp_handle,
                    "summary": (
                        f"{len(t_commits)} commit(s) pushed — no PR/MR opened yet"
                        if t_commits
                        else f"Assigned to {emp['full_name']} — no PR/MR submitted in {repo_name}"
                    ),
                    "created_at": _iso_utc(now),
                },
                "timeline": [
                    {
                        "event_type": "ASSIGNED",
                        "actor_name": str(emp["full_name"]),
                        "actor_handle": emp_handle,
                        "summary": f"Assigned task {t_code} tracked against {repo_name}",
                        "created_at": a_rec.get("assigned_at") or _iso_utc(now),
                    }
                ],
                "updated_at": a_rec.get("assigned_at") or _iso_utc(now),
            }
        )

    return items, feed


# ===========================================================================
# Dashboard Aggregation, KPIs & Developer Accountability Matrix
# ===========================================================================


def _compute_kpis(items: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(items)
    merged = sum(1 for i in items if i["delivery_state"] == "MERGED")
    submitted = sum(1 for i in items if i["delivery_state"] == "SUBMITTED")
    changes_req = sum(1 for i in items if i["delivery_state"] == "CHANGES_REQUESTED")
    in_prog = sum(1 for i in items if i["delivery_state"] == "IN_PROGRESS")
    not_sub = sum(1 for i in items if i["delivery_state"] == "NOT_SUBMITTED")
    overdue = sum(1 for i in items if i["delivery_state"] == "OVERDUE")
    total_comments = sum(int(i.get("comments_count") or 0) for i in items)
    total_commits = sum(int(i.get("commits_count") or 0) for i in items)
    completion = round((merged / total) * 100.0, 1) if total > 0 else 0.0
    return {
        "total_tracked": total,
        "merged_count": merged,
        "submitted_count": submitted,
        "changes_requested_count": changes_req,
        "in_progress_count": in_prog,
        "not_submitted_count": not_sub,
        "overdue_count": overdue,
        "total_comments": total_comments,
        "total_commits": total_commits,
        "completion_rate_percent": completion,
    }


def _build_developer_matrix(
    employees: list[dict[str, Any]],
    items: list[dict[str, Any]],
    feed: list[dict[str, Any]],
    matcher: _EmployeeMatcher,
) -> list[dict[str, Any]]:
    stats_by_emp: dict[str, dict[str, Any]] = {}
    for emp in employees:
        eid = str(emp["employee_id"])
        stats_by_emp[eid] = {
            "employee_id": eid,
            "employee_name": str(emp["full_name"]),
            "job_title": str(emp["job_title"]),
            "department_name": str(emp["department_name"]),
            "git_handle": matcher.git_handle_of(emp),
            "assigned_count": 0,
            "submitted_count": 0,
            "merged_count": 0,
            "in_progress_count": 0,
            "not_submitted_count": 0,
            "overdue_count": 0,
            "comments_count": 0,
            "reviews_count": 0,
            "commits_count": 0,
            "delivery_score": 0.0,
            "last_active_at": None,
            "latest_action_summary": None,
        }

    name_to_eid = {str(e["full_name"]).strip().lower(): str(e["employee_id"]) for e in employees}

    for it in items:
        eid = str(it.get("assignee_employee_id") or "")
        if eid in stats_by_emp:
            row = stats_by_emp[eid]
            row["assigned_count"] += 1
            st = it["delivery_state"]
            if st == "MERGED":
                row["merged_count"] += 1
            elif st in {"SUBMITTED", "CHANGES_REQUESTED"}:
                row["submitted_count"] += 1
            elif st == "IN_PROGRESS":
                row["in_progress_count"] += 1
            elif st == "NOT_SUBMITTED":
                row["not_submitted_count"] += 1
            elif st == "OVERDUE":
                row["overdue_count"] += 1

            row["commits_count"] += int(it.get("commits_count") or 0)
            upd = str(it.get("updated_at") or "")
            if upd and (row["last_active_at"] is None or upd > str(row["last_active_at"])):
                row["last_active_at"] = upd
                la = it.get("latest_action") or {}
                row["latest_action_summary"] = la.get("summary") if isinstance(la, dict) else None

        for rev_name in it.get("reviewer_names") or []:
            rev_eid = name_to_eid.get(str(rev_name).strip().lower())
            if rev_eid and rev_eid in stats_by_emp:
                stats_by_emp[rev_eid]["reviews_count"] += 1

        for cm in it.get("comments") or []:
            cm_emp = matcher.match(
                handle=str(cm.get("author_handle") or ""),
                name=str(cm.get("author_name") or ""),
            )
            if cm_emp is not None and str(cm_emp["employee_id"]) in stats_by_emp:
                stats_by_emp[str(cm_emp["employee_id"])]["comments_count"] += 1

    for ev in feed:
        aeid = str(ev.get("actor_employee_id") or "")
        if aeid in stats_by_emp:
            row = stats_by_emp[aeid]
            ts = str(ev.get("created_at") or "")
            if ts and (row["last_active_at"] is None or ts > str(row["last_active_at"])):
                row["last_active_at"] = ts
                row["latest_action_summary"] = ev.get("summary")

    matrix: list[dict[str, Any]] = []
    for row in stats_by_emp.values():
        assigned = row["assigned_count"]
        if assigned > 0:
            earned = (
                row["merged_count"] * 1.0
                + row["submitted_count"] * 0.72
                + row["in_progress_count"] * 0.42
            )
            base_score = (earned / assigned) * 100.0
            review_bonus = min(10.0, (row["reviews_count"] + row["comments_count"]) * 2.5)
            overdue_penalty = row["overdue_count"] * 14.0
            score = max(0.0, min(100.0, round(base_score + review_bonus - overdue_penalty, 1)))
        elif row["reviews_count"] > 0 or row["comments_count"] > 0 or row["commits_count"] > 0:
            score = min(92.0, round(65.0 + (row["reviews_count"] + row["comments_count"]) * 5.0, 1))
        else:
            score = 0.0
        row["delivery_score"] = score
        if row["latest_action_summary"] is None:
            row["latest_action_summary"] = "No tracked Git activity in current sprint window"
        matrix.append(row)

    matrix.sort(
        key=lambda r: (
            -(r["assigned_count"] > 0 or r["reviews_count"] > 0 or r["comments_count"] > 0),
            -r["merged_count"],
            -r["submitted_count"],
            -r["overdue_count"],
            -r["delivery_score"],
            r["employee_name"],
        )
    )
    return matrix


def _assemble_git_workspace(
    container: AppContainer,
    *,
    company_id: UUID | None = None,
) -> dict[str, Any]:
    now = _now_utc()
    state = _load_state()
    employees, db_tasks = _resolve_company_and_workspace(container, company_id=company_id)
    handle_mappings: dict[str, str] = {
        str(k).strip().lower(): str(v) for k, v in (state.get("handle_mappings") or {}).items() if k and v
    }
    matcher = _EmployeeMatcher(employees, handle_mappings)

    live_conns: list[dict[str, Any]] = list(state.get("connections") or [])
    demo_enabled = bool(state.get("demo_enabled", True))
    cached_payloads: dict[str, Any] = state.get("cached_payloads") or {}

    all_connections: list[dict[str, Any]] = []
    all_items: list[dict[str, Any]] = []
    all_feed: list[dict[str, Any]] = []

    for conn in live_conns:
        all_connections.append(_public_connection(conn))
        snap = cached_payloads.get(str(conn["id"]))
        if isinstance(snap, dict):
            c_items, c_feed = _build_live_items_and_feed(
                conn, snap, employees, db_tasks, matcher, state, now
            )
            all_items.extend(c_items)
            all_feed.extend(c_feed)

    if demo_enabled:
        demo_conns, d_items, d_feed = _build_demo_workspace(employees, db_tasks, matcher, state, now)
        all_connections.extend(demo_conns)
        all_items.extend(d_items)
        all_feed.extend(d_feed)

    for loc_ev in state.get("local_events") or []:
        if isinstance(loc_ev, dict):
            if loc_ev.get("comment_body") is not None:
                cleaned_cb = _clean_comment_text(loc_ev.get("comment_body"))
                all_feed.append({**loc_ev, "comment_body": cleaned_cb or None})
            else:
                all_feed.append(loc_ev)

    state_priority = {
        "OVERDUE": 0,
        "CHANGES_REQUESTED": 1,
        "SUBMITTED": 2,
        "IN_PROGRESS": 3,
        "NOT_SUBMITTED": 4,
        "MERGED": 5,
    }
    all_items.sort(
        key=lambda i: (
            state_priority.get(str(i.get("delivery_state")), 9),
            -_sort_epoch(i.get("updated_at")),
        )
    )

    seen_feed_ids: set[str] = set()
    dedup_feed: list[dict[str, Any]] = []
    for ev in sorted(
        all_feed,
        key=lambda e: str(e.get("created_at") or ""),
        reverse=True,
    ):
        fid = str(ev.get("id") or "")
        if fid and fid in seen_feed_ids:
            continue
        if fid:
            seen_feed_ids.add(fid)
        dedup_feed.append(ev)

    dev_matrix = _build_developer_matrix(employees, all_items, dedup_feed, matcher)
    employees_public = [
        {
            "employee_id": e["employee_id"],
            "full_name": e["full_name"],
            "job_title": e["job_title"],
            "email": e["email"],
            "suggested_handle": e["suggested_handle"],
        }
        for e in employees
    ]

    return {
        "connections": all_connections,
        "items": all_items,
        "activity_feed": dedup_feed[:60],
        "developer_matrix": dev_matrix,
        "handle_mappings": handle_mappings,
        "employees": employees_public,
    }


# ===========================================================================
# Agent Snapshot & Task Assignment Lifecycle Hooks
# ===========================================================================


def get_git_intelligence_snapshot(
    container: Any,
    *,
    company_id: UUID | None = None,
    employee_id: UUID | str | None = None,
    provider: str | None = None,
    delivery_state: str | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Read-only Git delivery snapshot exported for LangGraph agent tools (`app/tools.py`)."""
    workspace = _assemble_git_workspace(container, company_id=company_id)
    prov_filter = provider.strip().lower() if provider and provider.strip() else None
    if prov_filter == "all":
        prov_filter = None
    state_filter = delivery_state.strip().upper() if delivery_state and delivery_state.strip() else None
    if state_filter == "ALL":
        state_filter = None
    emp_filter = str(employee_id).strip() if employee_id is not None else None

    connections = workspace["connections"]
    if prov_filter:
        connections = [c for c in connections if c["provider"] == prov_filter]

    filtered_items = workspace["items"]
    if prov_filter:
        filtered_items = [i for i in filtered_items if i["provider"] == prov_filter]
    if state_filter:
        filtered_items = [i for i in filtered_items if i["delivery_state"] == state_filter]
    if emp_filter:
        filtered_items = [
            i
            for i in filtered_items
            if str(i.get("assignee_employee_id") or "") == emp_filter
        ]

    kpis = _compute_kpis(filtered_items)
    dev_summary: dict[str, Any] | None = None
    if emp_filter:
        for row in workspace["developer_matrix"]:
            if str(row.get("employee_id")) == emp_filter:
                dev_summary = {**row, "recent_items": filtered_items[: max(1, min(limit, 15))]}
                break

    clamped = max(1, min(int(limit), 50))
    return {
        "connections": connections,
        "kpis": kpis,
        "items": filtered_items[:clamped],
        "developer_summary": dev_summary,
        "developer_matrix": workspace["developer_matrix"],
    }


def record_agent_assignment(
    container: Any,
    *,
    task_id: UUID | str | None,
    task_code: str,
    title: str,
    description: str | None = None,
    employee_id: UUID | str,
    employee_name: str,
    priority: str = "MEDIUM",
    complexity: str = "MEDIUM",
    estimated_hours: float = 8.0,
    deadline: datetime | str | None = None,
    reassigned_from_employee_id: UUID | str | None = None,
    reassigned_from_employee_name: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> dict[str, Any]:
    """Record a task assignment/reassignment in Git Delivery Hub and optionally auto-create/comment live issue."""
    now = _now_utc()
    now_iso = _iso_utc(now) or ""
    deadline_iso = (
        _iso_utc(deadline)
        if isinstance(deadline, datetime)
        else (_iso_utc(_parse_iso(deadline)) if deadline else None)
    )
    branch = _slugify_branch(task_code, title)

    with _STATE_LOCK:
        state = _load_state()
        assignments = state.setdefault("agent_assignments", {})
        existing = assignments.get(task_code) if isinstance(assignments.get(task_code), dict) else {}

        issue_number: int | None = existing.get("issue_number")
        issue_url: str | None = existing.get("issue_url")
        tracked_conn_id: str | None = existing.get("connection_id")
        tracked_provider: str = str(existing.get("provider") or "github")
        tracked_repo: str = str(existing.get("repo_name") or "sprintmatch-org/core-platform")
        mode = "workspace"

        live_writable = next(
            (
                c
                for c in (state.get("connections") or [])
                if c.get("auto_create_issue_on_assign") and c.get("token")
            ),
            None,
        )

        if live_writable is not None:
            tracked_conn_id = str(live_writable["id"])
            tracked_provider = str(live_writable["provider"])
            tracked_repo = str(live_writable["repo"])
            issue_body = (
                f"### SprintMatch AI Task Allocation\n"
                f"- **Task Code**: `{task_code}`\n"
                f"- **Assigned Developer**: {employee_name}\n"
                f"- **Priority / Complexity**: `{priority.upper()}` / `{complexity.upper()}`\n"
                f"- **Estimated Effort**: `{estimated_hours:.1f}h`\n"
                f"- **Suggested Branch**: `{branch}`\n"
                + (f"- **Deadline**: `{deadline_iso}`\n" if deadline_iso else "")
                + (f"\n{description.strip()}\n" if description and description.strip() else "")
            )
            try:
                if issue_number and existing.get("connection_id") == tracked_conn_id and reassigned_from_employee_name:
                    post_live_comment(
                        live_writable,
                        body=(
                            f"🔄 **SprintMatch AI Reassignment**: Task `{task_code}` reassigned "
                            f"from **{reassigned_from_employee_name}** to **{employee_name}** (`{branch}`)."
                        ),
                        issue_number=int(issue_number),
                        transport=transport,
                    )
                    mode = "live_reassigned"
                elif not issue_number or existing.get("connection_id") != tracked_conn_id:
                    created_num, created_url = create_live_issue(
                        live_writable,
                        title=f"[{task_code}] {title}",
                        body=issue_body,
                        transport=transport,
                    )
                    issue_number = created_num
                    issue_url = created_url
                    mode = "live_issue_created"
            except Exception as exc:
                logger.warning("Live Git auto-issue hook failed for %s: %s", task_code, exc)
                mode = "workspace_fallback"
        else:
            if not issue_number:
                issue_number = 300 + (_deterministic_int(task_code, 600))
                issue_url = f"https://github.com/sprintmatch-org/core-platform/issues/{issue_number}"

        record = {
            "task_id": str(task_id) if task_id is not None else None,
            "task_code": task_code,
            "title": title,
            "description": description,
            "employee_id": str(employee_id),
            "employee_name": employee_name,
            "priority": priority.upper(),
            "complexity": complexity.upper(),
            "estimated_hours": float(estimated_hours),
            "deadline": deadline_iso,
            "branch": branch,
            "connection_id": tracked_conn_id,
            "provider": tracked_provider,
            "repo_name": tracked_repo,
            "issue_number": issue_number,
            "issue_url": issue_url,
            "reassigned_from_employee_id": str(reassigned_from_employee_id)
            if reassigned_from_employee_id
            else None,
            "reassigned_from_employee_name": reassigned_from_employee_name,
            "assigned_at": now_iso,
            "unassigned": False,
            "mode": mode,
        }
        assignments[task_code] = record

        events = state.setdefault("local_events", [])
        events.insert(
            0,
            {
                "id": f"ev-assign-{uuid.uuid4().hex[:10]}",
                "provider": tracked_provider,
                "repo_name": tracked_repo,
                "is_demo": live_writable is None,
                "event_type": "AGENT",
                "actor_name": employee_name,
                "actor_handle": _suggest_handle(employee_name, None, task_code),
                "actor_employee_id": str(employee_id),
                "summary": (
                    f"Reassigned {task_code} from {reassigned_from_employee_name} to {employee_name}"
                    if reassigned_from_employee_name
                    else f"Assigned {task_code} to {employee_name} · tracking branch `{branch}`"
                ),
                "comment_body": f"Issue #{issue_number}" if issue_number else None,
                "task_code": task_code,
                "target_label": f"Issue #{issue_number}" if issue_number else task_code,
                "target_url": issue_url,
                "created_at": now_iso,
            },
        )
        del events[40:]
        _save_state(state)

    return {
        "tracked": True,
        "provider": tracked_provider,
        "repo_name": tracked_repo,
        "task_code": task_code,
        "branch": branch,
        "issue_number": issue_number,
        "issue_url": issue_url,
        "delivery_state": "NOT_SUBMITTED",
        "mode": mode,
    }


def record_agent_unassignment(
    container: Any,
    *,
    task_id: UUID | str | None = None,
    task_code: str | None = None,
) -> dict[str, Any]:
    """Mark an agent-tracked assignment as unassigned in Git Delivery Hub."""
    now_iso = _iso_utc(_now_utc()) or ""
    removed_codes: list[str] = []

    with _STATE_LOCK:
        state = _load_state()
        assignments: dict[str, Any] = state.setdefault("agent_assignments", {})
        target_id = str(task_id) if task_id is not None else None
        for code, rec in list(assignments.items()):
            if not isinstance(rec, dict):
                continue
            match_code = bool(task_code and code.upper() == task_code.strip().upper())
            match_id = bool(target_id and str(rec.get("task_id") or "") == target_id)
            if match_code or match_id:
                rec["unassigned"] = True
                rec["unassigned_at"] = now_iso
                removed_codes.append(code)

        if removed_codes:
            events = state.setdefault("local_events", [])
            for code in removed_codes:
                events.insert(
                    0,
                    {
                        "id": f"ev-unassign-{uuid.uuid4().hex[:10]}",
                        "provider": "github",
                        "repo_name": "sprintmatch-org/core-platform",
                        "is_demo": not bool(state.get("connections")),
                        "event_type": "AGENT",
                        "actor_name": "SprintMatch AI",
                        "actor_handle": "sprintmatch-bot",
                        "actor_employee_id": None,
                        "summary": f"Unassigned {code} — removed from active developer delivery queue",
                        "comment_body": None,
                        "task_code": code,
                        "target_label": code,
                        "target_url": None,
                        "created_at": now_iso,
                    },
                )
            del events[40:]
            _save_state(state)

    return {"unassigned": bool(removed_codes), "task_codes": removed_codes}


# ===========================================================================
# Request Models & HTTP Endpoints (/api/v1/git/*)
# ===========================================================================


class GitConnectionTestRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    provider: Literal["github", "gitlab"]
    repo: str = Field(min_length=1, max_length=300)
    token: str | None = Field(default=None, max_length=500)
    base_url: str | None = Field(default=None, max_length=300)


class GitConnectionCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    provider: Literal["github", "gitlab"]
    repo: str = Field(min_length=1, max_length=300)
    token: str | None = Field(default=None, max_length=500)
    base_url: str | None = Field(default=None, max_length=300)
    auto_create_issue_on_assign: bool = True
    replace_demo: bool = False


class GitConnectionPatchRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    auto_create_issue_on_assign: bool | None = None
    token: str | None = Field(default=None, max_length=500)
    base_url: str | None = Field(default=None, max_length=300)


class GitHandleMappingsRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    mappings: dict[str, str | None] = Field(default_factory=dict)


class GitCommentCreateRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    body: str = Field(min_length=1, max_length=4000)
    author_name: str | None = Field(default=None, max_length=160)


class GitPushIssueRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")
    title: str | None = Field(default=None, max_length=300)
    body: str | None = Field(default=None, max_length=8000)


@router.get("/dashboard")
def get_git_dashboard(
    ctx: Viewer,
    container: ContainerDep,
    provider: Annotated[str | None, Query(max_length=32)] = None,
    repo_id: Annotated[str | None, Query(max_length=120)] = None,
    delivery_state: Annotated[str | None, Query(max_length=40)] = None,
    employee_id: Annotated[str | None, Query(max_length=80)] = None,
    search: Annotated[str | None, Query(max_length=200)] = None,
) -> dict[str, Any]:
    workspace = _assemble_git_workspace(container, company_id=ctx.company.id)

    prov_f = provider.strip().lower() if provider and provider.strip() else None
    if prov_f == "all":
        prov_f = None
    repo_f = repo_id.strip() if repo_id and repo_id.strip() and repo_id.strip().lower() != "all" else None
    state_f = delivery_state.strip().upper() if delivery_state and delivery_state.strip() else None
    if state_f == "ALL":
        state_f = None
    emp_f = employee_id.strip() if employee_id and employee_id.strip() and employee_id.strip().lower() != "all" else None
    q = search.strip().lower() if search and search.strip() else None

    items = workspace["items"]
    feed = workspace["activity_feed"]
    dev_matrix = workspace["developer_matrix"]

    if prov_f:
        items = [i for i in items if i["provider"] == prov_f]
        feed = [e for e in feed if e["provider"] == prov_f]
    if repo_f:
        items = [i for i in items if i["connection_id"] == repo_f]
    if emp_f:
        items = [i for i in items if str(i.get("assignee_employee_id") or "") == emp_f]
        feed = [e for e in feed if str(e.get("actor_employee_id") or "") == emp_f]
    if q:
        items = [
            i
            for i in items
            if q in str(i.get("task_code") or "").lower()
            or q in str(i.get("title") or "").lower()
            or q in str(i.get("pr_title") or "").lower()
            or q in str(i.get("branch") or "").lower()
            or q in str(i.get("assignee_name") or "").lower()
            or q in str(i.get("assignee_git_handle") or "").lower()
            or q in str(i.get("repo_name") or "").lower()
            or any(q in str(cm.get("body") or "").lower() for cm in (i.get("comments") or []))
        ]
        feed = [
            e
            for e in feed
            if q in str(e.get("summary") or "").lower()
            or q in str(e.get("actor_name") or "").lower()
            or q in str(e.get("task_code") or "").lower()
            or q in str(e.get("comment_body") or "").lower()
        ]
        dev_matrix = [
            d
            for d in dev_matrix
            if q in str(d.get("employee_name") or "").lower()
            or q in str(d.get("git_handle") or "").lower()
            or q in str(d.get("job_title") or "").lower()
            or q in str(d.get("department_name") or "").lower()
        ]

    # Compute KPIs across the provider/repo/search context before status-chip filtering so KPI pills remain informative
    kpis = _compute_kpis(items)

    if state_f:
        if state_f in {"SUBMITTED_ALL", "SUBMITTED_OPEN"}:
            items = [i for i in items if i["delivery_state"] in {"SUBMITTED", "CHANGES_REQUESTED"}]
        elif state_f in {"UNSUBMITTED_ALL", "NOT_SUBMITTED_ANY"}:
            items = [i for i in items if i["delivery_state"] in {"NOT_SUBMITTED", "OVERDUE"}]
        else:
            items = [i for i in items if i["delivery_state"] == state_f]

    return {
        "connections": workspace["connections"],
        "kpis": kpis,
        "items": items,
        "activity_feed": feed,
        "developer_matrix": dev_matrix,
        "handle_mappings": workspace["handle_mappings"],
        "employees": workspace["employees"],
    }


@router.post("/connections/test")
def test_git_connection_endpoint(
    body: GitConnectionTestRequest,
    _: Manager,
) -> dict[str, Any]:
    return test_live_repository(
        provider=body.provider,
        repo=body.repo,
        token=body.token,
        base_url=body.base_url,
    )


@router.post("/connections", status_code=status.HTTP_201_CREATED)
def connect_git_repository(
    body: GitConnectionCreateRequest,
    ctx: Manager,
    container: ContainerDep,
    _: ServicesDep,
) -> dict[str, Any]:
    prov = body.provider.strip().lower()
    repo_path, inferred_origin = parse_repo_identifier(prov, body.repo)
    effective_base = body.base_url if (body.base_url and body.base_url.strip()) else inferred_origin
    api_base = validate_and_normalize_base_url(prov, effective_base, resolve_dns=True)
    web_root = derive_web_root(prov, api_base)

    conn_record: dict[str, Any] = {
        "id": f"git-{prov}-{uuid.uuid4().hex[:10]}",
        "provider": prov,
        "repo": repo_path,
        "base_url": api_base,
        "web_url": f"{web_root}/{repo_path}",
        "default_branch": "main",
        "token": body.token.strip() if body.token and body.token.strip() else None,
        "is_demo": False,
        "auto_create_issue_on_assign": body.auto_create_issue_on_assign,
        "status": "connected",
        "last_synced_at": None,
        "error_message": None,
    }

    try:
        snapshot = fetch_live_repository_snapshot(conn_record)
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=_scrub_secret_text(str(exc), body.token),
        ) from exc

    conn_record["repo"] = str(snapshot.get("repo") or repo_path)
    conn_record["web_url"] = str(snapshot.get("web_url") or conn_record["web_url"])
    conn_record["default_branch"] = str(snapshot.get("default_branch") or "main")
    conn_record["last_synced_at"] = snapshot.get("synced_at")

    with _STATE_LOCK:
        state = _load_state()
        existing_conns: list[dict[str, Any]] = state.setdefault("connections", [])
        replaced = False
        for idx, ex in enumerate(existing_conns):
            if (
                str(ex.get("provider")).lower() == prov
                and str(ex.get("repo")).lower() == conn_record["repo"].lower()
            ):
                conn_record["id"] = str(ex["id"])
                if conn_record["token"] is None and ex.get("token"):
                    conn_record["token"] = ex["token"]
                existing_conns[idx] = conn_record
                replaced = True
                break
        if not replaced:
            existing_conns.append(conn_record)

        state.setdefault("cached_payloads", {})[conn_record["id"]] = snapshot
        if body.replace_demo:
            state["demo_enabled"] = False
        _save_state(state)

    ws = _assemble_git_workspace(container, company_id=ctx.company.id)
    synced_count = sum(1 for it in ws["items"] if it["connection_id"] == conn_record["id"])
    return {
        "connection": _public_connection(conn_record),
        "synced_items": synced_count,
        "message": (
            f"Connected {_provider_display_name(prov)} repository {conn_record['repo']} "
            f"({synced_count} tracked delivery items)."
        ),
    }


@router.patch("/connections/{connection_id}")
def update_git_connection(
    connection_id: str,
    body: GitConnectionPatchRequest,
    _: Manager,
) -> dict[str, Any]:
    with _STATE_LOCK:
        state = _load_state()
        if connection_id in {_DEMO_GITHUB_ID, _DEMO_GITLAB_ID}:
            demo_settings = state.setdefault("demo_settings", {})
            cfg = _as_dict(demo_settings.get(connection_id))
            if body.auto_create_issue_on_assign is not None:
                cfg["auto_create_issue_on_assign"] = body.auto_create_issue_on_assign
            demo_settings[connection_id] = cfg
            _save_state(state)
            return {
                "connection": {
                    "id": connection_id,
                    "provider": "github" if connection_id == _DEMO_GITHUB_ID else "gitlab",
                    "repo": (
                        "sprintmatch-org/core-platform"
                        if connection_id == _DEMO_GITHUB_ID
                        else "sprintmatch-org/erp-and-mobile"
                    ),
                    "base_url": (
                        "https://api.github.com"
                        if connection_id == _DEMO_GITHUB_ID
                        else "https://gitlab.com/api/v4"
                    ),
                    "web_url": (
                        "https://github.com/sprintmatch-org/core-platform"
                        if connection_id == _DEMO_GITHUB_ID
                        else "https://gitlab.com/sprintmatch-org/erp-and-mobile"
                    ),
                    "default_branch": "main",
                    "has_token": False,
                    "masked_token": None,
                    "is_demo": True,
                    "auto_create_issue_on_assign": bool(cfg.get("auto_create_issue_on_assign", True)),
                    "status": "workspace_sync",
                    "last_synced_at": _iso_utc(_now_utc()),
                    "error_message": None,
                }
            }

        target = next(
            (c for c in (state.get("connections") or []) if str(c.get("id")) == connection_id),
            None,
        )
        if target is None:
            raise NotFoundError(f"Git connection {connection_id!r} not found")

        if body.auto_create_issue_on_assign is not None:
            target["auto_create_issue_on_assign"] = body.auto_create_issue_on_assign
        if body.base_url is not None and body.base_url.strip():
            target["base_url"] = validate_and_normalize_base_url(
                str(target["provider"]), body.base_url, resolve_dns=True
            )
        if body.token is not None:
            cleaned = body.token.strip()
            target["token"] = cleaned if cleaned else None

        _save_state(state)
        return {"connection": _public_connection(target)}


@router.delete("/connections/{connection_id}")
def delete_git_connection(
    connection_id: str,
    _: Manager,
) -> dict[str, Any]:
    with _STATE_LOCK:
        state = _load_state()
        if connection_id in {_DEMO_GITHUB_ID, _DEMO_GITLAB_ID}:
            dismissed: list[str] = list(state.get("dismissed_demo_ids") or [])
            if connection_id not in dismissed:
                dismissed.append(connection_id)
            state["dismissed_demo_ids"] = dismissed
            if {_DEMO_GITHUB_ID, _DEMO_GITLAB_ID}.issubset(set(dismissed)):
                state["demo_enabled"] = False
            _save_state(state)
            return {"deleted": True, "connection_id": connection_id}

        conns: list[dict[str, Any]] = state.get("connections") or []
        remaining = [c for c in conns if str(c.get("id")) != connection_id]
        if len(remaining) == len(conns):
            raise NotFoundError(f"Git connection {connection_id!r} not found")
        state["connections"] = remaining
        (state.get("cached_payloads") or {}).pop(connection_id, None)
        _save_state(state)
    return {"deleted": True, "connection_id": connection_id}


@router.post("/demo/reset")
def reset_git_demo_workspace(
    ctx: Manager,
    container: ContainerDep,
) -> dict[str, Any]:
    with _STATE_LOCK:
        state = _load_state()
        state["demo_enabled"] = True
        state["dismissed_demo_ids"] = []
        _save_state(state)
    ws = _assemble_git_workspace(container, company_id=ctx.company.id)
    return {
        "ok": True,
        "demo_enabled": True,
        "connections": ws["connections"],
        "total_items": len(ws["items"]),
        "message": "Workspace demo repositories restored and synced with active database.",
    }


@router.post("/sync")
def sync_git_repositories(
    ctx: Manager,
    container: ContainerDep,
) -> dict[str, Any]:
    now_iso = _iso_utc(_now_utc()) or ""
    with _STATE_LOCK:
        state = _load_state()
        live_conns: list[dict[str, Any]] = list(state.get("connections") or [])

    synced = 0
    for conn in live_conns:
        try:
            snap = fetch_live_repository_snapshot(conn)
            conn["last_synced_at"] = snap.get("synced_at") or now_iso
            conn["status"] = "connected"
            conn["error_message"] = None
            with _STATE_LOCK:
                st = _load_state()
                for c in st.get("connections") or []:
                    if str(c.get("id")) == str(conn["id"]):
                        c.update(
                            {
                                "last_synced_at": conn["last_synced_at"],
                                "status": "connected",
                                "error_message": None,
                                "default_branch": snap.get("default_branch") or c.get("default_branch"),
                            }
                        )
                st.setdefault("cached_payloads", {})[str(conn["id"])] = snap
                _save_state(st)
            synced += 1
        except Exception as exc:
            err_clean = _scrub_secret_text(str(exc), conn.get("token"))
            with _STATE_LOCK:
                st = _load_state()
                for c in st.get("connections") or []:
                    if str(c.get("id")) == str(conn["id"]):
                        c["status"] = "error"
                        c["error_message"] = err_clean
                _save_state(st)

    ws = _assemble_git_workspace(container, company_id=ctx.company.id)
    return {
        "synced_connections": synced if live_conns else len(ws["connections"]),
        "total_items": len(ws["items"]),
        "last_synced_at": now_iso,
    }


@router.put("/mappings")
def save_git_handle_mappings(
    body: GitHandleMappingsRequest,
    _: Manager,
) -> dict[str, Any]:
    cleaned: dict[str, str] = {}
    for raw_handle, emp_id in (body.mappings or {}).items():
        h = str(raw_handle).strip().lstrip("@").lower()
        if not h:
            continue
        if emp_id is not None and str(emp_id).strip():
            cleaned[h] = str(emp_id).strip()

    with _STATE_LOCK:
        state = _load_state()
        state["handle_mappings"] = cleaned
        _save_state(state)

    return {"saved": len(cleaned), "mappings": cleaned}


@router.post("/items/{item_id}/push-issue")
def push_git_item_issue(
    item_id: str,
    ctx: Manager,
    container: ContainerDep,
    body: GitPushIssueRequest | None = None,
) -> dict[str, Any]:
    ws = _assemble_git_workspace(container, company_id=ctx.company.id)
    target = next((it for it in ws["items"] if str(it["id"]) == item_id), None)
    if target is None:
        raise NotFoundError(f"Delivery item {item_id!r} not found")

    if target.get("issue_number"):
        return {
            "ok": True,
            "item": target,
            "issue_number": int(target["issue_number"]),
            "issue_url": str(target.get("issue_url") or ""),
            "mode": "existing",
            "message": f"Issue #{target['issue_number']} is already linked to this delivery item.",
        }

    req_title = (
        body.title.strip()
        if (body and body.title and body.title.strip())
        else (f"[{target['task_code']}] {target['title']}" if target.get("task_code") else str(target["title"]))
    )
    req_body = (
        body.body.strip()
        if (body and body.body and body.body.strip())
        else (
            f"Tracked from SprintMatch AI Delivery Hub.\n\n"
            f"- **Task**: `{target.get('task_code') or 'N/A'}` — {target['title']}\n"
            f"- **Assignee**: {target.get('assignee_name') or 'Unassigned'} (@{target.get('assignee_git_handle') or 'dev'})\n"
            f"- **Branch**: `{target.get('branch') or 'main'}`\n"
            + (f"\n{target['description']}" if target.get("description") else "")
        )
    )

    state = _load_state()
    live_conn = next(
        (c for c in (state.get("connections") or []) if str(c.get("id")) == str(target["connection_id"])),
        None,
    )

    mode = "workspace"
    if live_conn is not None and live_conn.get("token"):
        try:
            iss_num, iss_url = create_live_issue(live_conn, title=req_title, body=req_body)
            mode = "live"
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=_scrub_secret_text(str(exc), live_conn.get("token")),
            ) from exc
    else:
        iss_num = 400 + _deterministic_int(item_id + str(_now_utc().timestamp()), 500)
        web_base = (
            "https://github.com/sprintmatch-org/core-platform/issues"
            if target["provider"] == "github"
            else "https://gitlab.com/sprintmatch-org/erp-and-mobile/-/issues"
        )
        iss_url = f"{web_base}/{iss_num}"

    now_iso = _iso_utc(_now_utc()) or ""
    with _STATE_LOCK:
        st = _load_state()
        st.setdefault("local_issues", {})[item_id] = {
            "issue_number": iss_num,
            "issue_url": iss_url,
            "created_at": now_iso,
        }
        t_code = target.get("task_code")
        if t_code and t_code in (st.get("agent_assignments") or {}):
            st["agent_assignments"][t_code]["issue_number"] = iss_num
            st["agent_assignments"][t_code]["issue_url"] = iss_url

        events = st.setdefault("local_events", [])
        events.insert(
            0,
            {
                "id": f"ev-issue-{uuid.uuid4().hex[:10]}",
                "provider": target["provider"],
                "repo_name": target["repo_name"],
                "is_demo": bool(target.get("is_demo", True)),
                "event_type": "AGENT",
                "actor_name": ctx.actor,
                "actor_handle": "sprintmatch-mgr",
                "actor_employee_id": target.get("assignee_employee_id"),
                "summary": f"Pushed Issue #{iss_num} to {target['repo_name']} ({req_title})",
                "comment_body": None,
                "task_code": target.get("task_code"),
                "target_label": f"Issue #{iss_num}",
                "target_url": iss_url,
                "created_at": now_iso,
            },
        )
        del events[40:]
        _save_state(st)

    updated_ws = _assemble_git_workspace(container, company_id=ctx.company.id)
    updated_item = next((it for it in updated_ws["items"] if str(it["id"]) == item_id), target)
    return {
        "ok": True,
        "item": updated_item,
        "issue_number": iss_num,
        "issue_url": iss_url,
        "mode": mode,
        "message": f"Created Issue #{iss_num} in {target['repo_name']} ({mode} mode).",
    }


@router.post("/items/{item_id}/comment")
def post_git_item_comment(
    item_id: str,
    body: GitCommentCreateRequest,
    ctx: Manager,
    container: ContainerDep,
) -> dict[str, Any]:
    text_body = body.body.strip()
    if not text_body:
        raise InputValidationError("Comment body cannot be empty")

    ws = _assemble_git_workspace(container, company_id=ctx.company.id)
    target = next((it for it in ws["items"] if str(it["id"]) == item_id), None)
    if target is None:
        raise NotFoundError(f"Delivery item {item_id!r} not found")

    state = _load_state()
    live_conn = next(
        (c for c in (state.get("connections") or []) if str(c.get("id")) == str(target["connection_id"])),
        None,
    )

    mode = "workspace"
    if (
        live_conn is not None
        and live_conn.get("token")
        and (target.get("pr_number") or target.get("issue_number"))
    ):
        try:
            comment_obj = post_live_comment(
                live_conn,
                body=text_body,
                pr_number=int(target["pr_number"]) if target.get("pr_number") else None,
                issue_number=int(target["issue_number"]) if target.get("issue_number") else None,
            )
            mode = "live"
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=_scrub_secret_text(str(exc), live_conn.get("token")),
            ) from exc
    else:
        author = (body.author_name or "").strip() or ctx.actor or "Engineering Manager"
        comment_obj = {
            "id": f"local-cm-{uuid.uuid4().hex[:10]}",
            "author_name": author,
            "author_handle": _suggest_handle(author, None, "manager"),
            "body": text_body,
            "created_at": _iso_utc(_now_utc()) or "",
            "url": target.get("pr_url") or target.get("issue_url") or "",
        }

    with _STATE_LOCK:
        st = _load_state()
        st.setdefault("local_comments", {}).setdefault(item_id, []).append(comment_obj)
        events = st.setdefault("local_events", [])
        pr_label = (
            f"{'PR #' if target['provider'] == 'github' else 'MR !'}{target['pr_number']}"
            if target.get("pr_number")
            else (f"Issue #{target['issue_number']}" if target.get("issue_number") else (target.get("task_code") or item_id))
        )
        events.insert(
            0,
            {
                "id": f"ev-cm-{comment_obj['id']}",
                "provider": target["provider"],
                "repo_name": target["repo_name"],
                "is_demo": bool(target.get("is_demo", True)),
                "event_type": "COMMENT",
                "actor_name": comment_obj["author_name"],
                "actor_handle": comment_obj["author_handle"],
                "actor_employee_id": target.get("assignee_employee_id"),
                "summary": f"Commented on {pr_label} ({target.get('task_code') or target['title']})",
                "comment_body": _clean_comment_text(text_body) or None,
                "task_code": target.get("task_code"),
                "target_label": pr_label,
                "target_url": comment_obj.get("url") or None,
                "created_at": comment_obj["created_at"],
            },
        )
        del events[40:]
        _save_state(st)

    updated_ws = _assemble_git_workspace(container, company_id=ctx.company.id)
    updated_item = next((it for it in updated_ws["items"] if str(it["id"]) == item_id), target)
    return {
        "ok": True,
        "comment": comment_obj,
        "item": updated_item,
        "mode": mode,
    }
