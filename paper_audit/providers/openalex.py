"""OpenAlex REST API adapter with 2026 credit-aware batching.

OpenAlex charges 10 credits for ``?search=`` queries, 1 credit for ``?filter=``
lists (including pipe-batched ``openalex:W1|W2|...`` up to 50 works), and 0
credits for singleton ``/authors/A...`` or ``/works/W...`` lookups.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from urllib.parse import quote

from paper_audit.base import (
    AuthorCandidate,
    PaperAuditError,
    WorkAuthorEntry,
    WorkLocation,
    WorkRecord,
)
from paper_audit.providers.base import (
    HttpClientProtocol,
    as_dict,
    as_int,
    as_list,
    as_str,
    check_response,
    normalize_arxiv_id,
    normalize_doi,
    normalize_openalex_id,
    normalize_orcid,
    safe_get,
)

_BATCH_CHUNK_SIZE = 50


def _reconstruct_abstract(inverted_index: object) -> str | None:
    mapping = as_dict(inverted_index)
    if not mapping:
        return None
    positioned: list[tuple[int, str]] = []
    for token, indices in mapping.items():
        if not isinstance(token, str):
            continue
        for pos in as_list(indices):
            if isinstance(pos, int):
                positioned.append((pos, token))
    if not positioned:
        return None
    positioned.sort(key=lambda item: item[0])
    return " ".join(word for _, word in positioned)


def _parse_author_candidate(payload: Mapping[str, object]) -> AuthorCandidate:
    oa_id = normalize_openalex_id(as_str(payload.get("id"))) or ""
    display_name = as_str(payload.get("display_name")) or "Unknown Author"
    orcid = normalize_orcid(as_str(payload.get("orcid")))

    institutions: list[str] = []
    seen_inst: set[str] = set()
    for inst_obj in as_list(payload.get("last_known_institutions")):
        name = as_str(as_dict(inst_obj).get("display_name"))
        if name and name.lower() not in seen_inst:
            seen_inst.add(name.lower())
            institutions.append(name)
    for aff_obj in as_list(payload.get("affiliations")):
        inst = as_dict(as_dict(aff_obj).get("institution"))
        name = as_str(inst.get("display_name"))
        if name and name.lower() not in seen_inst:
            seen_inst.add(name.lower())
            institutions.append(name)

    topics: list[str] = []
    seen_topics: set[str] = set()
    for topic_obj in as_list(payload.get("topics"))[:10]:
        td = as_dict(topic_obj)
        for candidate_name in (
            as_str(td.get("display_name")),
            as_str(as_dict(td.get("subfield")).get("display_name")),
            as_str(as_dict(td.get("field")).get("display_name")),
        ):
            if candidate_name and candidate_name.lower() not in seen_topics:
                seen_topics.add(candidate_name.lower())
                topics.append(candidate_name)
    for concept_obj in as_list(payload.get("x_concepts"))[:6]:
        cname = as_str(as_dict(concept_obj).get("display_name"))
        if cname and cname.lower() not in seen_topics:
            seen_topics.add(cname.lower())
            topics.append(cname)

    return AuthorCandidate(
        openalex_id=oa_id,
        display_name=display_name,
        orcid=orcid,
        institutions=tuple(institutions),
        top_topics=tuple(topics[:12]),
        works_count=as_int(payload.get("works_count")),
        cited_by_count=as_int(payload.get("cited_by_count")),
    )


def _parse_location(loc_obj: Mapping[str, object]) -> tuple[WorkLocation, ...]:
    source = as_dict(loc_obj.get("source"))
    source_id = normalize_openalex_id(as_str(source.get("id")))
    display_name = as_str(source.get("display_name"))
    raw_source_name = as_str(loc_obj.get("raw_source_name"))
    source_type = as_str(source.get("type"))
    raw_type = as_str(loc_obj.get("raw_type"))
    issn_l = as_str(source.get("issn_l"))
    landing_url = as_str(loc_obj.get("landing_page_url"))
    pdf_url = as_str(loc_obj.get("pdf_url"))

    primary_name = raw_source_name or display_name
    records = [
        WorkLocation(
            source_id=source_id,
            source_name=primary_name,
            source_type=source_type,
            raw_type=raw_type,
            issn_l=issn_l,
            landing_page_url=landing_url,
            pdf_url=pdf_url,
        )
    ]
    if raw_source_name and display_name and raw_source_name.lower() != display_name.lower():
        records.append(
            WorkLocation(
                source_id=source_id,
                source_name=display_name,
                source_type=source_type,
                raw_type=raw_type,
                issn_l=issn_l,
                landing_page_url=landing_url,
                pdf_url=pdf_url,
            )
        )
    return tuple(records)


def _parse_work(payload: Mapping[str, object]) -> WorkRecord:
    oa_id = normalize_openalex_id(as_str(payload.get("id")))
    ids_map = as_dict(payload.get("ids"))
    doi = normalize_doi(as_str(payload.get("doi")) or as_str(ids_map.get("doi")))
    arxiv_id = normalize_arxiv_id(as_str(ids_map.get("arxiv")))

    primary_loc_dict = as_dict(payload.get("primary_location"))
    locations: list[WorkLocation] = []
    if primary_loc_dict:
        locations.extend(_parse_location(primary_loc_dict))
    for loc_item in as_list(payload.get("locations")):
        ld = as_dict(loc_item)
        if ld:
            for parsed_loc in _parse_location(ld):
                if parsed_loc not in locations:
                    locations.append(parsed_loc)

    if arxiv_id is None:
        for loc in locations:
            arxiv_id = normalize_arxiv_id(loc.landing_page_url) or normalize_arxiv_id(
                loc.pdf_url
            )
            if arxiv_id:
                break

    if doi and doi.startswith("10.48550/arxiv.") and arxiv_id is None:
        arxiv_id = normalize_arxiv_id(doi.split("10.48550/arxiv.", 1)[-1])

    primary_src = as_dict(primary_loc_dict.get("source"))
    venue_name = as_str(primary_loc_dict.get("raw_source_name")) or as_str(
        primary_src.get("display_name")
    )
    biblio = as_dict(payload.get("biblio"))

    authors: list[WorkAuthorEntry] = []
    for auth_item in as_list(payload.get("authorships")):
        ad = as_dict(auth_item)
        author_obj = as_dict(ad.get("author"))
        name = (
            as_str(ad.get("raw_author_name"))
            or as_str(author_obj.get("display_name"))
            or "Unknown"
        )
        inst_names = tuple(
            inst_name
            for inst in as_list(ad.get("institutions"))
            if (inst_name := as_str(as_dict(inst).get("display_name"))) is not None
        )
        authors.append(
            WorkAuthorEntry(
                name=name,
                position=as_str(ad.get("author_position")) or "middle",
                is_corresponding=bool(ad.get("is_corresponding", False)),
                openalex_author_id=normalize_openalex_id(as_str(author_obj.get("id"))),
                orcid=normalize_orcid(
                    as_str(author_obj.get("orcid")) or as_str(ad.get("raw_orcid"))
                ),
                institutions=inst_names,
            )
        )

    ref_ids = tuple(
        wid
        for item in as_list(payload.get("referenced_works"))
        if (wid := normalize_openalex_id(as_str(item))) is not None
    )
    rel_ids = tuple(
        wid
        for item in as_list(payload.get("related_works"))
        if (wid := normalize_openalex_id(as_str(item))) is not None
    )
    pub_year_raw = payload.get("publication_year")
    pub_year = as_int(pub_year_raw, default=0) or None

    return WorkRecord(
        title=as_str(payload.get("title"))
        or as_str(payload.get("display_name"))
        or "Untitled Work",
        openalex_id=oa_id,
        doi=doi,
        arxiv_id=arxiv_id,
        publication_year=pub_year,
        work_type=as_str(payload.get("type")),
        venue_name=venue_name,
        volume=as_str(biblio.get("volume")),
        issue=as_str(biblio.get("issue")),
        abstract_text=_reconstruct_abstract(payload.get("abstract_inverted_index")),
        cited_by_count=as_int(payload.get("cited_by_count")),
        authors=tuple(authors),
        locations=tuple(locations),
        referenced_work_ids=ref_ids,
        related_work_ids=rel_ids,
        cited_by_api_url=as_str(payload.get("cited_by_api_url")),
    )


class OpenAlexClient:
    """Credit-aware async client for OpenAlex authors, works, and citation graphs.

    Example::

        import asyncio
        import httpx

        async def main() -> None:
            transport = httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    json={"id": "https://openalex.org/A5102009341", "display_name": "Wenwu Yang"},
                )
            )
            async with httpx.AsyncClient(transport=transport) as http:
                client = OpenAlexClient(
                    client=http,
                    base_url="https://api.openalex.org",
                    contact_email="audit@example.edu",
                )
                author = await client.get_author("A5102009341")
                assert author.openalex_id == "A5102009341"

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        client: HttpClientProtocol,
        base_url: str,
        contact_email: str,
        api_key: str | None = None,
    ) -> None:
        if not base_url:
            raise ValueError("base_url is required")
        if "@" not in contact_email:
            raise ValueError("contact_email must be a valid email address")
        self._client = client
        self._base_url = base_url.rstrip("/")
        self._contact_email = contact_email
        self._api_key = api_key

    def _headers(self) -> dict[str, str]:
        return {
            "User-Agent": f"paper-audit/0.1 (mailto:{self._contact_email})",
            "Accept": "application/json",
        }

    def _params(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        merged: dict[str, str] = {"mailto": self._contact_email}
        if self._api_key:
            merged["api_key"] = self._api_key
        if extra:
            merged.update(extra)
        return merged

    async def search_authors(
        self,
        query: str,
        *,
        per_page: int = 15,
    ) -> tuple[AuthorCandidate, ...]:
        if not query.strip():
            raise ValueError("query must not be empty")
        response = await safe_get(
            self._client,
            f"{self._base_url}/authors",
            provider="OpenAlex",
            params=self._params(
                {"search": query.strip(), "per-page": str(min(max(per_page, 1), 50))}
            ),
            headers=self._headers(),
        )
        check_response(response, provider="OpenAlex")
        body = as_dict(response.json())
        return tuple(
            _parse_author_candidate(as_dict(item))
            for item in as_list(body.get("results"))
            if as_dict(item)
        )

    async def get_author(self, author_id: str) -> AuthorCandidate:
        short_id = normalize_openalex_id(author_id)
        if not short_id or not short_id.startswith("A"):
            raise ValueError(f"Invalid OpenAlex author ID: {author_id!r}")
        response = await safe_get(
            self._client,
            f"{self._base_url}/authors/{short_id}",
            provider="OpenAlex",
            params=self._params(),
            headers=self._headers(),
        )
        check_response(response, provider="OpenAlex")
        return _parse_author_candidate(as_dict(response.json()))

    async def list_author_works(
        self,
        author_id: str,
        *,
        max_works: int = 200,
    ) -> tuple[WorkRecord, ...]:
        short_id = normalize_openalex_id(author_id)
        if not short_id or not short_id.startswith("A"):
            raise ValueError(f"Invalid OpenAlex author ID: {author_id!r}")
        collected: list[WorkRecord] = []
        page = 1
        per_page = min(max(max_works, 1), 200)
        while len(collected) < max_works:
            response = await safe_get(
                self._client,
                f"{self._base_url}/works",
                provider="OpenAlex",
                params=self._params(
                    {
                        "filter": f"author.id:{short_id}",
                        "per-page": str(per_page),
                        "page": str(page),
                        "sort": "publication_year:desc",
                    }
                ),
                headers=self._headers(),
            )
            check_response(response, provider="OpenAlex")
            body = as_dict(response.json())
            results = as_list(body.get("results"))
            if not results:
                break
            for item in results:
                wd = as_dict(item)
                if wd:
                    collected.append(_parse_work(wd))
                    if len(collected) >= max_works:
                        break
            if len(results) < per_page:
                break
            page += 1
        return tuple(collected)

    async def get_work(self, identifier: str) -> WorkRecord | None:
        cleaned = identifier.strip()
        if not cleaned:
            raise ValueError("identifier must not be empty")
        oa_id = normalize_openalex_id(cleaned)
        if oa_id and oa_id.startswith("W"):
            path = f"/works/{oa_id}"
        else:
            doi = normalize_doi(cleaned)
            if doi:
                path = f"/works/https://doi.org/{quote(doi, safe='/')}"
            else:
                raise ValueError(
                    f"Unsupported OpenAlex singleton identifier: {identifier!r}"
                )
        response = await safe_get(
            self._client,
            f"{self._base_url}{path}",
            provider="OpenAlex",
            params=self._params(),
            headers=self._headers(),
        )
        if response.status_code == 404:
            return None
        check_response(response, provider="OpenAlex")
        return _parse_work(as_dict(response.json()))

    async def find_work_by_arxiv(
        self,
        arxiv_id: str,
        *,
        fallback_title: str | None = None,
    ) -> WorkRecord | None:
        clean_arxiv = normalize_arxiv_id(arxiv_id)
        if not clean_arxiv:
            raise ValueError(f"Invalid arXiv identifier: {arxiv_id!r}")

        response = await safe_get(
            self._client,
            f"{self._base_url}/works",
            provider="OpenAlex",
            params=self._params(
                {
                    "filter": (
                        f"locations.landing_page_url:http://arxiv.org/abs/{clean_arxiv}|"
                        f"https://arxiv.org/abs/{clean_arxiv}"
                    ),
                    "per-page": "5",
                }
            ),
            headers=self._headers(),
        )
        if response.status_code == 200:
            results = as_list(as_dict(response.json()).get("results"))
            for item in results:
                parsed = _parse_work(as_dict(item))
                if parsed.arxiv_id == clean_arxiv:
                    return parsed

        by_datacite_doi = await self.get_work(f"10.48550/arxiv.{clean_arxiv}")
        if by_datacite_doi is not None:
            return by_datacite_doi

        if fallback_title and fallback_title.strip():
            safe_title = fallback_title.replace(",", " ").replace(":", " ").strip()
            title_resp = await safe_get(
                self._client,
                f"{self._base_url}/works",
                provider="OpenAlex",
                params=self._params(
                    {"filter": f"title.search:{safe_title}", "per-page": "5"}
                ),
                headers=self._headers(),
            )
            if title_resp.status_code == 200:
                norm_target = "".join(
                    ch.lower() for ch in fallback_title if ch.isalnum()
                )
                for item in as_list(as_dict(title_resp.json()).get("results")):
                    parsed = _parse_work(as_dict(item))
                    norm_cand = "".join(
                        ch.lower() for ch in parsed.title if ch.isalnum()
                    )
                    if parsed.arxiv_id == clean_arxiv or (
                        norm_target and norm_cand == norm_target
                    ):
                        return parsed
        return None

    async def get_works_batch(
        self,
        work_ids: Sequence[str],
    ) -> tuple[WorkRecord, ...]:
        unique_ids: list[str] = []
        seen: set[str] = set()
        for raw_id in work_ids:
            short = normalize_openalex_id(raw_id)
            if short and short.startswith("W") and short not in seen:
                seen.add(short)
                unique_ids.append(short)
        if not unique_ids:
            return ()

        collected: list[WorkRecord] = []
        for start in range(0, len(unique_ids), _BATCH_CHUNK_SIZE):
            chunk = unique_ids[start : start + _BATCH_CHUNK_SIZE]
            response = await safe_get(
                self._client,
                f"{self._base_url}/works",
                provider="OpenAlex",
                params=self._params(
                    {
                        "filter": f"openalex:{'|'.join(chunk)}",
                        "per-page": str(len(chunk)),
                    }
                ),
                headers=self._headers(),
            )
            check_response(response, provider="OpenAlex")
            body = as_dict(response.json())
            for item in as_list(body.get("results")):
                wd = as_dict(item)
                if wd:
                    collected.append(_parse_work(wd))
        return tuple(collected)

    async def list_citing_works(
        self,
        work_id: str,
        *,
        limit: int = 20,
    ) -> tuple[WorkRecord, ...]:
        short_id = normalize_openalex_id(work_id)
        if not short_id or not short_id.startswith("W"):
            raise PaperAuditError(f"Invalid OpenAlex work ID for citation lookup: {work_id!r}")
        response = await safe_get(
            self._client,
            f"{self._base_url}/works",
            provider="OpenAlex",
            params=self._params(
                {
                    "filter": f"cites:{short_id}",
                    "sort": "cited_by_count:desc",
                    "per-page": str(min(max(limit, 1), 200)),
                }
            ),
            headers=self._headers(),
        )
        check_response(response, provider="OpenAlex")
        body = as_dict(response.json())
        return tuple(
            _parse_work(as_dict(item))
            for item in as_list(body.get("results"))[:limit]
            if as_dict(item)
        )
