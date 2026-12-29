"""DataCite REST API adapter for arXiv ``10.48550/*`` and repository DOIs.

arXiv preprints and university institutional thesis repositories register DOIs
through DataCite rather than Crossref. This client resolves ``types`` metadata
such as ``Preprint`` and ``Dissertation``.
"""

from __future__ import annotations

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


class DataCiteClient:
    """Async client for DataCite DOI publication type lookup.

    Example::

        import asyncio
        import httpx

        async def main() -> None:
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={
                        "data": {
                            "attributes": {
                                "doi": "10.48550/arxiv.2403.19926",
                                "publisher": "arXiv",
                                "publicationYear": 2024,
                                "titles": [{"title": "Video-Based Human Pose Regression"}],
                                "types": {"bibtex": "misc", "resourceTypeGeneral": "Preprint"},
                            }
                        }
                    },
                )
            )
            async with httpx.AsyncClient(transport=transport) as http:
                client = DataCiteClient(client=http, base_url="https://api.datacite.org")
                work = await client.get_work_by_doi("10.48550/arXiv.2403.19926")
                assert work is not None and work.work_type == "preprint"

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        client: HttpClientProtocol,
        base_url: str,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        self._client = client
        self._base_url = base_url.rstrip("/")

    async def get_work_by_doi(self, doi: str) -> WorkRecord | None:
        clean_doi = normalize_doi(doi)
        if not clean_doi:
            return None

        response = await safe_get(
            self._client,
            f"{self._base_url}/dois/{quote(clean_doi, safe='')}",
            provider="DataCite",
            headers={"Accept": "application/vnd.api+json, application/json"},
        )
        if response.status_code == 404:
            return None
        check_response(
            response,
            provider="DataCite",
            expected_mimes=("application/vnd.api+json", "application/json"),
        )

        attrs = as_dict(as_dict(as_dict(response.json()).get("data")).get("attributes"))
        titles = [
            t
            for item in as_list(attrs.get("titles"))
            if (t := as_str(as_dict(item).get("title"))) is not None
        ]
        types_map = as_dict(attrs.get("types"))
        general_type = as_str(types_map.get("resourceTypeGeneral"))
        specific_type = as_str(types_map.get("resourceType"))
        bibtex_type = as_str(types_map.get("bibtex"))
        resolved_type = (general_type or specific_type or "").lower() or None

        arxiv_id: str | None = None
        if clean_doi.startswith("10.48550/arxiv."):
            arxiv_id = normalize_arxiv_id(clean_doi.split("10.48550/arxiv.", 1)[-1])

        publisher = as_str(attrs.get("publisher"))
        landing_url = as_str(attrs.get("url"))

        creators = as_list(attrs.get("creators"))
        authors: list[WorkAuthorEntry] = []
        for idx, creator in enumerate(creators):
            cd = as_dict(creator)
            given = as_str(cd.get("givenName")) or ""
            family = as_str(cd.get("familyName")) or ""
            name = (
                " ".join(p for p in (given, family) if p)
                or as_str(cd.get("name"))
                or "Unknown"
            )
            pos = (
                "first"
                if idx == 0
                else ("last" if idx == len(creators) - 1 else "middle")
            )
            authors.append(WorkAuthorEntry(name=name, position=pos))

        pub_year = as_int(attrs.get("publicationYear"), default=0) or None
        locations = (
            (
                WorkLocation(
                    source_name=publisher,
                    raw_type=specific_type or general_type,
                    landing_page_url=landing_url,
                ),
            )
            if (publisher or landing_url)
            else ()
        )

        return WorkRecord(
            title=titles[0] if titles else clean_doi,
            doi=clean_doi,
            arxiv_id=arxiv_id,
            publication_year=pub_year,
            work_type=resolved_type,
            bibtex_type=bibtex_type,
            venue_name=publisher,
            authors=tuple(authors),
            locations=locations,
        )
