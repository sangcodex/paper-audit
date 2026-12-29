"""HuggingFace Hub Papers and Models REST API adapter.

HuggingFace Hub replaced the retired ``paperswithcode.com/api/v1/`` JSON API.
Model discovery uses ``/api/models?filter=arxiv:<id>`` (not ``?search=`` which
matches only repository names and misses paper tags).
"""

from __future__ import annotations

import asyncio
from urllib.parse import quote

from paper_audit.providers.base import (
    HfModelRecord,
    HfPaperArtifacts,
    HttpClientProtocol,
    as_dict,
    as_int,
    as_list,
    as_str,
    check_response,
    normalize_arxiv_id,
    safe_get,
)


class HuggingFaceClient:
    """Async client for HuggingFace Hub paper-to-code and model discovery.

    Example::

        import asyncio
        import httpx

        async def main() -> None:
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "id": "2403.19926",
                        "githubRepo": "https://github.com/zgspose/dsta",
                        "githubStars": 132,
                    },
                )
            )
            async with httpx.AsyncClient(transport=transport) as http:
                client = HuggingFaceClient(client=http, base_url="https://huggingface.co")
                paper = await client.get_paper_artifacts("2403.19926")
                assert paper is not None and paper.github_stars == 132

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
        self._model_semaphore = asyncio.Semaphore(4)

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": "paper-audit/0.1", "Accept": "application/json"}
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        return headers

    async def get_paper_artifacts(self, arxiv_id: str) -> HfPaperArtifacts | None:
        clean_id = normalize_arxiv_id(arxiv_id)
        if not clean_id:
            return None
        response = await safe_get(
            self._client,
            f"{self._base_url}/api/papers/{quote(clean_id, safe='')}",
            provider="HuggingFace Papers API",
            headers=self._headers(),
        )
        if response.status_code == 404:
            return None
        check_response(response, provider="HuggingFace Papers API")
        body = as_dict(response.json())
        linked: list[str] = []
        for item in as_list(body.get("linkedModels")):
            if isinstance(item, str) and item.strip():
                linked.append(item.strip())
            else:
                mid = as_str(as_dict(item).get("id"))
                if mid:
                    linked.append(mid)
        stars_raw = body.get("githubStars")
        stars = as_int(stars_raw) if stars_raw is not None else None
        return HfPaperArtifacts(
            arxiv_id=clean_id,
            title=as_str(body.get("title")),
            github_repo=as_str(body.get("githubRepo")),
            github_stars=stars,
            project_page=as_str(body.get("projectPage")),
            linked_models=tuple(linked),
        )

    async def get_model_record(self, model_id: str) -> HfModelRecord | None:
        clean_mid = model_id.strip().strip("/")
        if not clean_mid:
            return None
        encoded = "/".join(quote(part, safe="") for part in clean_mid.split("/"))
        async with self._model_semaphore:
            response = await safe_get(
                self._client,
                f"{self._base_url}/api/models/{encoded}",
                provider="HuggingFace Models API",
                headers=self._headers(),
            )
        if response.status_code in {401, 403, 404}:
            return None
        check_response(response, provider="HuggingFace Models API")
        body = as_dict(response.json())
        files = tuple(
            fname
            for sib in as_list(body.get("siblings"))
            if (fname := as_str(as_dict(sib).get("rfilename"))) is not None
        )
        tags = tuple(
            tag for item in as_list(body.get("tags")) if (tag := as_str(item)) is not None
        )
        resolved_id = as_str(body.get("id")) or clean_mid
        author = as_str(body.get("author")) or (
            resolved_id.split("/", 1)[0] if "/" in resolved_id else None
        )
        return HfModelRecord(
            model_id=resolved_id,
            author=author,
            downloads=as_int(body.get("downloads")),
            likes=as_int(body.get("likes")),
            tags=tags,
            files=files,
        )

    async def list_arxiv_models(
        self,
        arxiv_id: str,
        *,
        limit: int = 8,
    ) -> tuple[HfModelRecord, ...]:
        clean_id = normalize_arxiv_id(arxiv_id)
        if not clean_id:
            return ()
        response = await safe_get(
            self._client,
            f"{self._base_url}/api/models",
            provider="HuggingFace Models API",
            params={"filter": f"arxiv:{clean_id}", "limit": str(min(max(limit, 1), 25))},
            headers=self._headers(),
        )
        if response.status_code == 404:
            return ()
        check_response(response, provider="HuggingFace Models API")
        raw_list = as_list(response.json())
        model_ids: list[str] = []
        for item in raw_list[:limit]:
            mid = as_str(as_dict(item).get("id"))
            if mid and mid not in model_ids:
                model_ids.append(mid)
        if not model_ids:
            return ()
        detailed = await asyncio.gather(
            *(self.get_model_record(mid) for mid in model_ids)
        )
        return tuple(rec for rec in detailed if rec is not None)
