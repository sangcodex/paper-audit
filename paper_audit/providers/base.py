"""Shared HTTP transport protocols, response validators, and provider DTOs.

Provider adapters in ``paper_audit.providers`` depend exclusively on
``paper_audit.base`` and this contract module; they never import each other.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
import re
from typing import Protocol, runtime_checkable
from urllib.parse import urlsplit, urlunsplit

import httpx

from paper_audit.base import (
    PaperAuditError,
    ProviderChallengeError,
    RateLimitExceededError,
)

_SENSITIVE_QUERY_RE = re.compile(
    r"(?i)((?:api[_-]?key|access[_-]?token|token|key|password)=)[^&]+"
)
_ARXIV_ID_RE = re.compile(
    r"(?:arxiv\.org/(?:abs|pdf|e-print)/|arxiv:|^)"
    r"(\d{4}\.\d{4,5}|[a-z-]+/\d{7})(?:v\d+)?(?:\.pdf)?",
    re.IGNORECASE,
)
_ORCID_RE = re.compile(r"(\d{4}-\d{4}-\d{4}-\d{3}[\dX])", re.IGNORECASE)
_CHALLENGE_HTML_MARKERS = (
    "making sure you're not a bot",
    "making sure you&#39;re not a bot",
    "/.within.website/x/xess/",
    "cf-turnstile",
    "challenge-platform",
    "g-recaptcha",
    "hcaptcha",
    "verify you are human",
)


@runtime_checkable
class HttpClientProtocol(Protocol):
    """Minimal async HTTP client surface implemented by ``httpx.AsyncClient``."""

    async def get(
        self,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> httpx.Response: ...

    def stream(
        self,
        method: str,
        url: str,
        *,
        params: Mapping[str, str] | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> AbstractAsyncContextManager[httpx.Response]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ArxivEntry:
    """Normalized entry from the arXiv Atom query feed.

    Example::

        entry = ArxivEntry(
            arxiv_id="2403.19926",
            versioned_id="2403.19926v2",
            title="Video-Based Human Pose Regression via Decoupled Space-Time Aggregation",
            summary="Project page: https://github.com/zgspose/DSTA.",
        )
        assert entry.arxiv_id == "2403.19926"
    """

    arxiv_id: str
    versioned_id: str
    title: str
    summary: str
    comment: str | None = None
    journal_ref: str | None = None
    doi: str | None = None
    authors: tuple[str, ...] = ()
    published_year: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class EprintPayload:
    """Bounded e-print source archive payload downloaded from arXiv."""

    arxiv_id: str
    raw_bytes: bytes
    truncated: bool
    content_type: str


@dataclass(frozen=True, slots=True, kw_only=True)
class HfPaperArtifacts:
    """Repository and model links listed on HuggingFace Hub Papers API."""

    arxiv_id: str
    title: str | None = None
    github_repo: str | None = None
    github_stars: int | None = None
    project_page: str | None = None
    linked_models: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class HfModelRecord:
    """Model repository metadata and file listing from HuggingFace Hub."""

    model_id: str
    author: str | None = None
    downloads: int = 0
    likes: int = 0
    tags: tuple[str, ...] = ()
    files: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class GitHubRepoInfo:
    """Core repository metadata fetched from GitHub REST API."""

    full_name: str
    html_url: str
    description: str | None
    stars: int
    default_branch: str
    homepage: str | None
    owner_login: str


@dataclass(frozen=True, slots=True, kw_only=True)
class GitHubReleaseAsset:
    """Downloadable release asset attached to a GitHub release."""

    tag_name: str
    name: str
    download_url: str
    size_bytes: int


@dataclass(frozen=True, slots=True, kw_only=True)
class GitHubCommitAuthor:
    """Commit author name, email, and optional GitHub login."""

    name: str
    email: str
    login: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class OrcidPublicProfile:
    """Publicly visible researcher email addresses and URLs from ORCID."""

    orcid: str
    display_name: str | None = None
    emails: tuple[str, ...] = ()
    urls: tuple[str, ...] = ()


def sanitize_url(raw_url: str) -> str:
    """Strip credentials and secret query parameters from a URL string."""
    parts = urlsplit(raw_url)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    clean_query = _SENSITIVE_QUERY_RE.sub(r"\1REDACTED", parts.query)
    return urlunsplit((parts.scheme, host, parts.path, clean_query, ""))


async def safe_get(
    client: HttpClientProtocol,
    url: str,
    *,
    provider: str,
    params: Mapping[str, str] | None = None,
    headers: Mapping[str, str] | None = None,
    max_attempts: int = 2,
) -> httpx.Response:
    """Perform an async GET with bounded transport retry and sanitized errors."""
    safe_target = sanitize_url(url)
    for attempt in range(1, max(max_attempts, 1) + 1):
        try:
            return await client.get(url, params=params, headers=headers)
        except httpx.TimeoutException as exc:
            if attempt >= max_attempts:
                raise PaperAuditError(
                    f"{provider} request timed out ({type(exc).__name__}) for {safe_target}"
                ) from exc
        except httpx.HTTPError as exc:
            if attempt >= max_attempts:
                raise PaperAuditError(
                    f"{provider} transport error ({type(exc).__name__}) for {safe_target}"
                ) from exc
        await asyncio.sleep(0.35 * attempt)
    raise PaperAuditError(f"{provider} request failed for {safe_target}")


@asynccontextmanager
async def safe_stream(
    client: HttpClientProtocol,
    url: str,
    *,
    provider: str,
    headers: Mapping[str, str] | None = None,
) -> AsyncIterator[httpx.Response]:
    """Open an async streaming GET converting transport errors into PaperAuditError."""
    safe_target = sanitize_url(url)
    try:
        async with client.stream("GET", url, headers=headers) as response:
            yield response
    except httpx.HTTPError as exc:
        raise PaperAuditError(
            f"{provider} stream error ({type(exc).__name__}) for {safe_target}"
        ) from exc


def check_response(
    response: httpx.Response,
    *,
    provider: str,
    expected_mimes: Sequence[str] = ("application/json",),
) -> None:
    """Validate HTTP status and MIME type, raising sanitized domain exceptions."""
    status = response.status_code
    content_type = response.headers.get("content-type", "").lower()
    safe_url = sanitize_url(str(response.request.url))

    if status == 202:
        snippet = response.text[:1024].lower()
        if "text/html" in content_type or any(m in snippet for m in _CHALLENGE_HTML_MARKERS):
            raise ProviderChallengeError(
                f"{provider} gated access behind an anti-bot PoW challenge "
                f"(HTTP 202) at {safe_url}"
            )
        raise PaperAuditError(
            f"{provider} returned unexpected HTTP 202 without payload at {safe_url}"
        )

    if status == 403:
        body_preview = response.text[:1024]
        lower_preview = body_preview.lower()
        if (
            "challengerequirederror" in lower_preview
            or "challengeurl" in lower_preview
            or any(m in lower_preview for m in _CHALLENGE_HTML_MARKERS)
        ):
            raise ProviderChallengeError(
                f"{provider} requires interactive challenge verification "
                f"(HTTP 403) at {safe_url}"
            )
        if (
            response.headers.get("x-ratelimit-remaining") == "0"
            or "rate limit" in lower_preview
        ):
            raise RateLimitExceededError(
                f"{provider} rate limit exhausted (HTTP 403) at {safe_url}"
            )
        raise PaperAuditError(f"{provider} returned HTTP 403 Forbidden at {safe_url}")

    if status == 429:
        raise RateLimitExceededError(
            f"{provider} rate limit exceeded (HTTP 429) at {safe_url}"
        )

    if status >= 400:
        raise PaperAuditError(
            f"{provider} returned HTTP {status} for {safe_url}"
        )

    if expected_mimes and not any(m.lower() in content_type for m in expected_mimes):
        lower_preview = response.text[:1024].lower()
        if any(m in lower_preview for m in _CHALLENGE_HTML_MARKERS):
            raise ProviderChallengeError(
                f"{provider} returned HTML anti-bot challenge instead of "
                f"{tuple(expected_mimes)} at {safe_url}"
            )
        raise PaperAuditError(
            f"{provider} returned unexpected content-type {content_type!r} "
            f"(expected one of {tuple(expected_mimes)}) at {safe_url}"
        )


def as_dict(value: object) -> Mapping[str, object]:
    if isinstance(value, Mapping):
        return value
    return {}


def as_list(value: object) -> Sequence[object]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return value
    return ()


def as_str(value: object) -> str | None:
    if isinstance(value, str):
        cleaned = value.strip()
        return cleaned if cleaned else None
    return None


def as_int(value: object, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return default
    return default


def normalize_doi(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    for prefix in (
        "https://doi.org/",
        "http://doi.org/",
        "https://dx.doi.org/",
        "http://dx.doi.org/",
        "doi:",
        "DOI:",
    ):
        if cleaned.lower().startswith(prefix.lower()):
            cleaned = cleaned[len(prefix) :].strip()
            break
    cleaned = cleaned.strip().rstrip(".")
    return cleaned.lower() if cleaned and "/" in cleaned else None


def normalize_arxiv_id(raw: str | None, *, keep_version: bool = False) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip()
    if keep_version:
        ver_match = re.search(
            r"(?:arxiv\.org/(?:abs|pdf|e-print)/|arxiv:|^)"
            r"((\d{4}\.\d{4,5}|[a-z-]+/\d{7})(?:v\d+)?)",
            cleaned,
            re.IGNORECASE,
        )
        return ver_match.group(1) if ver_match else None
    match = _ARXIV_ID_RE.search(cleaned)
    return match.group(1) if match else None


def normalize_openalex_id(raw: str | None) -> str | None:
    if not raw:
        return None
    cleaned = raw.strip().rstrip("/")
    if "/" in cleaned:
        cleaned = cleaned.rsplit("/", 1)[-1]
    if re.fullmatch(r"[AWSCIPTF]\d+", cleaned, re.IGNORECASE):
        return cleaned.upper()
    return None


def normalize_orcid(raw: str | None) -> str | None:
    if not raw:
        return None
    match = _ORCID_RE.search(raw)
    return match.group(1).upper() if match else None


def parse_github_owner_repo(raw_url: str | None) -> tuple[str, str] | None:
    if not raw_url:
        return None
    cleaned = raw_url.strip().rstrip(".,;:)]}>'\"")
    if re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", cleaned):
        owner, repo = cleaned.split("/", 1)
        if repo.endswith(".git"):
            repo = repo[:-4]
        return owner, repo
    match = re.search(
        r"github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)",
        cleaned,
        re.IGNORECASE,
    )
    if not match:
        return None
    owner, repo = match.group(1), match.group(2)
    if repo.endswith(".git"):
        repo = repo[:-4]
    if owner.lower() in {"orgs", "topics", "search", "settings", "sponsors"}:
        return None
    return owner, repo
