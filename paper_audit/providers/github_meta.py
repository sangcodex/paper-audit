"""GitHub REST API adapter for repository verification, releases, and commits.

Supports optional ``GITHUB_TOKEN`` injection to raise rate limits from 60/hr to
5,000/hr and degrades cleanly via ``RateLimitExceededError`` when anonymous
quota is exhausted.
"""

from __future__ import annotations

import base64
from urllib.parse import quote

from paper_audit.providers.base import (
    GitHubCommitAuthor,
    GitHubReleaseAsset,
    GitHubRepoInfo,
    HttpClientProtocol,
    as_dict,
    as_int,
    as_list,
    as_str,
    check_response,
    safe_get,
)


def _parse_repo_info(payload: Mapping[str, object]) -> GitHubRepoInfo | None:
    full_name = as_str(payload.get("full_name"))
    html_url = as_str(payload.get("html_url"))
    if not full_name or not html_url:
        return None
    owner_login = as_str(as_dict(payload.get("owner")).get("login")) or (
        full_name.split("/", 1)[0]
    )
    return GitHubRepoInfo(
        full_name=full_name,
        html_url=html_url,
        description=as_str(payload.get("description")),
        stars=as_int(payload.get("stargazers_count")),
        default_branch=as_str(payload.get("default_branch")) or "main",
        homepage=as_str(payload.get("homepage")),
        owner_login=owner_login,
    )


class GitHubRepoClient:
    """Async client for GitHub repository metadata, releases, READMEs, and commits.

    Example::

        import asyncio
        import httpx

        async def main() -> None:
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "full_name": "zgspose/DSTA",
                        "html_url": "https://github.com/zgspose/DSTA",
                        "stargazers_count": 132,
                        "default_branch": "main",
                        "owner": {"login": "zgspose"},
                    },
                )
            )
            async with httpx.AsyncClient(transport=transport) as http:
                client = GitHubRepoClient(client=http, base_url="https://api.github.com")
                info = await client.get_repo_info("zgspose", "DSTA")
                assert info is not None and info.stars == 132

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        client: HttpClientProtocol,
        base_url: str,
        token: str | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._token = token

    def _headers(self) -> dict[str, str]:
        headers = {
            "User-Agent": "paper-audit/0.1",
            "Accept": "application/vnd.github+json",
        }
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def get_repo_info(self, owner: str, repo: str) -> GitHubRepoInfo | None:
        response = await safe_get(
            self._client,
            f"{self._base_url}/repos/{quote(owner, safe='')}/{quote(repo, safe='')}",
            provider="GitHub API",
            headers=self._headers(),
        )
        if response.status_code == 404:
            return None
        check_response(response, provider="GitHub API")
        return _parse_repo_info(as_dict(response.json()))

    async def list_releases(
        self,
        owner: str,
        repo: str,
        *,
        per_page: int = 10,
    ) -> tuple[GitHubReleaseAsset, ...]:
        response = await safe_get(
            self._client,
            f"{self._base_url}/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/releases",
            provider="GitHub API",
            params={"per_page": str(min(max(per_page, 1), 30))},
            headers=self._headers(),
        )
        if response.status_code == 404:
            return ()
        check_response(response, provider="GitHub API")
        assets: list[GitHubReleaseAsset] = []
        for rel in as_list(response.json()):
            rd = as_dict(rel)
            tag = as_str(rd.get("tag_name")) or "release"
            for asset in as_list(rd.get("assets")):
                ad = as_dict(asset)
                name = as_str(ad.get("name"))
                dl_url = as_str(ad.get("browser_download_url"))
                if name and dl_url:
                    assets.append(
                        GitHubReleaseAsset(
                            tag_name=tag,
                            name=name,
                            download_url=dl_url,
                            size_bytes=as_int(ad.get("size")),
                        )
                    )
        return tuple(assets)

    async def get_readme_text(self, owner: str, repo: str) -> str | None:
        response = await safe_get(
            self._client,
            f"{self._base_url}/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/readme",
            provider="GitHub API",
            headers=self._headers(),
        )
        if response.status_code == 404:
            return None
        check_response(response, provider="GitHub API")
        body = as_dict(response.json())
        encoded = as_str(body.get("content"))
        if not encoded:
            return None
        try:
            return base64.b64decode(encoded).decode("utf-8", errors="replace")
        except (ValueError, TypeError):
            return None

    async def get_file_text(self, owner: str, repo: str, path: str) -> str | None:
        clean_path = "/".join(
            quote(seg, safe="") for seg in path.strip("/").split("/") if seg
        )
        if not clean_path:
            return None
        response = await safe_get(
            self._client,
            f"{self._base_url}/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/contents/{clean_path}",
            provider="GitHub API",
            headers=self._headers(),
        )
        if response.status_code == 404:
            return None
        check_response(response, provider="GitHub API")
        body = as_dict(response.json())
        encoded = as_str(body.get("content"))
        if not encoded:
            return None
        try:
            return base64.b64decode(encoded).decode("utf-8", errors="replace")
        except (ValueError, TypeError):
            return None

    async def list_recent_commits(
        self,
        owner: str,
        repo: str,
        *,
        per_page: int = 15,
    ) -> tuple[GitHubCommitAuthor, ...]:
        response = await safe_get(
            self._client,
            f"{self._base_url}/repos/{quote(owner, safe='')}/{quote(repo, safe='')}/commits",
            provider="GitHub API",
            params={"per_page": str(min(max(per_page, 1), 30))},
            headers=self._headers(),
        )
        if response.status_code in {404, 409}:
            return ()
        check_response(response, provider="GitHub API")
        seen: set[tuple[str, str, str | None]] = set()
        authors: list[GitHubCommitAuthor] = []
        for item in as_list(response.json()):
            cd = as_dict(item)
            commit_author = as_dict(as_dict(cd.get("commit")).get("author"))
            name = as_str(commit_author.get("name"))
            email = as_str(commit_author.get("email"))
            login = as_str(as_dict(cd.get("author")).get("login"))
            if not name or not email:
                continue
            key = (name, email.lower(), login)
            if key not in seen:
                seen.add(key)
                authors.append(
                    GitHubCommitAuthor(name=name, email=email, login=login)
                )
        return tuple(authors)

    async def search_repositories(
        self,
        query: str,
        *,
        per_page: int = 5,
    ) -> tuple[GitHubRepoInfo, ...]:
        if not query.strip():
            return ()
        response = await safe_get(
            self._client,
            f"{self._base_url}/search/repositories",
            provider="GitHub Search API",
            params={"q": query.strip(), "per_page": str(min(max(per_page, 1), 15))},
            headers=self._headers(),
        )
        check_response(response, provider="GitHub Search API")
        items = as_list(as_dict(response.json()).get("items"))
        return tuple(
            parsed
            for item in items
            if (parsed := _parse_repo_info(as_dict(item))) is not None
        )
