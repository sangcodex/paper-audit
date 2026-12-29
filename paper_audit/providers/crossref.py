"""Crossref REST API client with polite-pool headers and concurrency semaphore.

Crossref enforces ``x-concurrency-limit: 3`` on its public polite pool and does
not index DataCite ``10.48550/*`` arXiv DOIs (which short-circuit to ``None``).
"""

from __future__ import annotations

import asyncio
from urllib.parse import quote

from paper_audit.base import WorkAuthorEntry, WorkLocation, WorkRecord
from paper_audit.providers.base import (
    HttpClientProtocol,
    as_dict,
    as_int,
    as_list,
    as_str,
    check_response,
    normalize_doi,
    normalize_orcid,
    safe_get,
)


def _extract_year(message: Mapping[str, object]) -> int | None:
    for field_name in ("published-print", "published-online", "issued", "created"):
        parts = as_list(as_dict(message.get(field_name)).get("date-parts"))
        if parts:
            first_row = as_list(parts[0])
            if first_row:
                year = as_int(first_row[0], default=0)
                if year >= 1900:
                    return year
    return None


class CrossrefClient:
    """Concurrency-bounded async client for Crossref DOI publication metadata.

    Example::

        import asyncio
        import httpx

        async def main() -> None:
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "message": {
                            "DOI": "10.1109/cvpr52733.2024.00103",
                            "type": "proceedings-article",
                            "title": ["Video-Based Human Pose Regression"],
                            "container-title": ["2024 IEEE/CVF Conference on CVPR"],
                        }
                    },
                )
            )
            async with httpx.AsyncClient(transport=transport) as http:
                client = CrossrefClient(
                    client=http,
                    base_url="https://api.crossref.org",
                    contact_email="audit@example.edu",
                    max_concurrency=3,
                )
                work = await client.get_work_by_doi("10.1109/cvpr52733.2024.00103")
                assert work is not None and work.work_type == "proceedings-article"

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        client: HttpClientProtocol,
        base_url: str,
        contact_email: str,
        max_concurrency: int = 3,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if "@" not in contact_email:
            raise ValueError("contact_email must be a valid email address")
        if max_concurrency < 1 or max_concurrency > 3:
            raise ValueError("max_concurrency must be between 1 and 3 for Crossref")
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._contact_email = contact_email
        self._semaphore = asyncio.Semaphore(max_concurrency)

    async def get_work_by_doi(self, doi: str) -> WorkRecord | None:
        clean_doi = normalize_doi(doi)
        if not clean_doi or clean_doi.startswith("10.48550/"):
            return None

        headers = {
            "User-Agent": f"paper-audit/0.1 (mailto:{self._contact_email})",
            "Accept": "application/json",
        }
        encoded = quote(clean_doi, safe="")
        async with self._semaphore:
            response = await safe_get(
                self._client,
                f"{self._base_url}/works/{encoded}",
                provider="Crossref",
                headers=headers,
            )
        if response.status_code == 404:
            return None
        check_response(response, provider="Crossref")

        msg = as_dict(as_dict(response.json()).get("message"))
        titles = [t for item in as_list(msg.get("title")) if (t := as_str(item))]
        containers = [
            c for item in as_list(msg.get("container-title")) if (c := as_str(item))
        ]
        event_name = as_str(as_dict(msg.get("event")).get("name"))
        work_type = as_str(msg.get("type"))
        issns = [s for item in as_list(msg.get("ISSN")) if (s := as_str(item))]
        issn_l = issns[0] if issns else None
        landing_url = as_str(msg.get("URL"))

        locations: list[WorkLocation] = []
        primary_venue = containers[0] if containers else event_name
        if primary_venue or landing_url:
            locations.append(
                WorkLocation(
                    source_name=primary_venue,
                    raw_type=work_type,
                    issn_l=issn_l,
                    landing_page_url=landing_url,
                )
            )
        if event_name and event_name != primary_venue:
            locations.append(
                WorkLocation(
                    source_name=event_name,
                    raw_type=work_type,
                    issn_l=issn_l,
                    landing_page_url=landing_url,
                )
            )
        for inst_item in as_list(msg.get("institution")):
            inst_name = as_str(as_dict(inst_item).get("name"))
            if inst_name:
                locations.append(
                    WorkLocation(
                        source_name=inst_name,
                        source_type="institution",
                        raw_type=work_type,
                        landing_page_url=landing_url,
                    )
                )

        authors: list[WorkAuthorEntry] = []
        raw_authors = as_list(msg.get("author"))
        for idx, auth_item in enumerate(raw_authors):
            ad = as_dict(auth_item)
            given = as_str(ad.get("given")) or ""
            family = as_str(ad.get("family")) or ""
            full_name = " ".join(part for part in (given, family) if part) or (
                as_str(ad.get("name")) or "Unknown"
            )
            seq = as_str(ad.get("sequence"))
            if seq == "first" or idx == 0:
                pos = "first"
            elif idx == len(raw_authors) - 1:
                pos = "last"
            else:
                pos = "middle"
            affs = tuple(
                aff_name
                for aff in as_list(ad.get("affiliation"))
                if (aff_name := as_str(as_dict(aff).get("name"))) is not None
            )
            authors.append(
                WorkAuthorEntry(
                    name=full_name,
                    position=pos,
                    orcid=normalize_orcid(as_str(ad.get("ORCID"))),
                    institutions=affs,
                )
            )

        return WorkRecord(
            title=titles[0] if titles else clean_doi,
            doi=clean_doi,
            publication_year=_extract_year(msg),
            work_type=work_type,
            venue_name=primary_venue,
            volume=as_str(msg.get("volume")),
            issue=as_str(msg.get("issue")),
            cited_by_count=as_int(msg.get("is-referenced-by-count")),
            authors=tuple(authors),
            locations=tuple(locations),
        )
