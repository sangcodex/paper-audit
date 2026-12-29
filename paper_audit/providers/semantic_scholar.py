"""Semantic Scholar Graph and Recommendations REST API adapter.

Designed strictly as an optional enrichment source: anonymous requests share a
globally throttled pool and frequently raise ``RateLimitExceededError`` (HTTP
429). Furthermore, ``/recommendations/v1/papers/forpaper/<id>`` requires a
40-character native S2 ``paperId`` rather than an ``ARXIV:...`` prefix.
"""

from __future__ import annotations

import re
from urllib.parse import quote

from paper_audit.base import WorkAuthorEntry, WorkLocation, WorkRecord
from paper_audit.providers.base import (
    HttpClientProtocol,
    as_dict,
    as_int,
    as_list,
    as_str,
    check_response,
    normalize_arxiv_id,
    normalize_doi,
    safe_get,
)

_S2_HEX_ID_RE = re.compile(r"^[0-9a-f]{40}$", re.IGNORECASE)
_PAPER_FIELDS = (
    "paperId,title,year,venue,publicationVenue,publicationTypes,"
    "externalIds,openAccessPdf,citationCount,authors"
)


def _parse_s2_paper(payload: Mapping[str, object]) -> WorkRecord | None:
    title = as_str(payload.get("title"))
    if not title:
        return None
    paper_id = as_str(payload.get("paperId"))
    ext = as_dict(payload.get("externalIds"))
    doi = normalize_doi(as_str(ext.get("DOI")))
    arxiv_id = normalize_arxiv_id(as_str(ext.get("ArXiv")))
    dblp_key = as_str(ext.get("DBLP"))

    pub_venue = as_dict(payload.get("publicationVenue"))
    venue_name = as_str(pub_venue.get("name")) or as_str(payload.get("venue"))
    venue_type = as_str(pub_venue.get("type"))
    issn = as_str(pub_venue.get("issn"))
    oa_pdf = as_str(as_dict(payload.get("openAccessPdf")).get("url"))

    pub_types = [
        pt for item in as_list(payload.get("publicationTypes")) if (pt := as_str(item))
    ]
    work_type = venue_type or (pub_types[0].lower() if pub_types else None)

    locations = (
        (
            WorkLocation(
                source_name=venue_name,
                source_type=venue_type,
                issn_l=issn,
                landing_page_url=as_str(pub_venue.get("url")),
                pdf_url=oa_pdf,
            ),
        )
        if (venue_name or oa_pdf)
        else ()
    )

    raw_authors = as_list(payload.get("authors"))
    authors: list[WorkAuthorEntry] = []
    for idx, auth in enumerate(raw_authors):
        name = as_str(as_dict(auth).get("name"))
        if not name:
            continue
        pos = (
            "first"
            if idx == 0
            else ("last" if idx == len(raw_authors) - 1 else "middle")
        )
        authors.append(WorkAuthorEntry(name=name, position=pos))

    year = as_int(payload.get("year"), default=0) or None
    return WorkRecord(
        title=title,
        doi=doi,
        arxiv_id=arxiv_id,
        dblp_key=dblp_key,
        s2_paper_id=paper_id,
        publication_year=year,
        work_type=work_type,
        venue_name=venue_name,
        cited_by_count=as_int(payload.get("citationCount")),
        authors=tuple(authors),
        locations=locations,
    )


class SemanticScholarClient:
    """Optional async client for Semantic Scholar metadata and recommendations.

    Example::

        import asyncio
        import httpx

        async def main() -> None:
            pid = "d9f406ecaba4f21f2e6afd192950d50f38a914e9"
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"paperId": pid, "title": "DSTA", "year": 2024},
                )
            )
            async with httpx.AsyncClient(transport=transport) as http:
                client = SemanticScholarClient(
                    client=http,
                    base_url="https://api.semanticscholar.org",
                )
                work = await client.get_paper("DOI:10.1109/cvpr52733.2024.00103")
                assert work is not None and work.s2_paper_id == pid

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        client: HttpClientProtocol,
        base_url: str,
        api_key: str | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key

    def _headers(self) -> dict[str, str]:
        headers = {"User-Agent": "paper-audit/0.1", "Accept": "application/json"}
        if self._api_key:
            headers["x-api-key"] = self._api_key
        return headers

    async def get_paper(self, paper_identifier: str) -> WorkRecord | None:
        cleaned = paper_identifier.strip()
        if not cleaned:
            raise ValueError("paper_identifier must not be empty")
        response = await safe_get(
            self._client,
            f"{self._base_url}/graph/v1/paper/{quote(cleaned, safe=':')}",
            provider="Semantic Scholar",
            params={"fields": _PAPER_FIELDS},
            headers=self._headers(),
            max_attempts=1,
        )
        if response.status_code == 404:
            return None
        check_response(response, provider="Semantic Scholar")
        return _parse_s2_paper(as_dict(response.json()))

    async def get_recommendations(
        self,
        paper_identifier: str,
        *,
        limit: int = 10,
    ) -> tuple[WorkRecord, ...]:
        native_id = paper_identifier.strip()
        if not _S2_HEX_ID_RE.fullmatch(native_id):
            resolved = await self.get_paper(native_id)
            if resolved is None or not resolved.s2_paper_id:
                return ()
            native_id = resolved.s2_paper_id

        response = await safe_get(
            self._client,
            f"{self._base_url}/recommendations/v1/papers/forpaper/{native_id}",
            provider="Semantic Scholar Recommendations",
            params={
                "limit": str(min(max(limit, 1), 50)),
                "fields": _PAPER_FIELDS,
            },
            headers=self._headers(),
            max_attempts=1,
        )
        if response.status_code == 404:
            return ()
        check_response(response, provider="Semantic Scholar Recommendations")
        items = as_list(as_dict(response.json()).get("recommendedPapers"))
        return tuple(
            parsed
            for item in items
            if (parsed := _parse_s2_paper(as_dict(item))) is not None
        )
