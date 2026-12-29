"""Unit and boundary tests for scholarly and artifact provider clients."""

from __future__ import annotations

import asyncio
import time

import httpx
import pytest

from paper_audit.base import (
    PaperAuditError,
    ProviderChallengeError,
    RateLimitExceededError,
)
from paper_audit.providers import (
    ArxivAtomClient,
    CrossrefClient,
    DataCiteClient,
    GitHubRepoClient,
    HuggingFaceClient,
    OpenAlexClient,
    OrcidPublicClient,
    SemanticScholarClient,
)
from paper_audit.providers.base import check_response, safe_get


async def test_safe_get_retries_transient_error_and_wraps_timeout() -> None:
    calls = 0

    def flaky_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise httpx.ConnectError("transient proxy reset", request=request)
        return httpx.Response(200, json={"ok": True})

    async with httpx.AsyncClient(transport=httpx.MockTransport(flaky_handler)) as http:
        resp = await safe_get(http, "https://api.openalex.org/works", provider="OpenAlex")
        assert resp.status_code == 200
        assert calls == 2

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("stalled", request=request)

    async with httpx.AsyncClient(transport=httpx.MockTransport(timeout_handler)) as http2:
        with pytest.raises(PaperAuditError, match="timed out"):
            await safe_get(
                http2,
                "https://export.arxiv.org/api/query?api_key=secret99",
                provider="arXiv",
                max_attempts=1,
            )


async def test_openalex_batch_pipe_filter_and_work_parsing() -> None:
    seen_filters: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_filters.append(request.url.params.get("filter", ""))
        return httpx.Response(
            200,
            json={
                "results": [
                    {
                        "id": "https://openalex.org/W4402753719",
                        "doi": "https://doi.org/10.1109/cvpr52733.2024.00103",
                        "title": "Video-Based Human Pose Regression via Decoupled Space-Time Aggregation",
                        "publication_year": 2024,
                        "type": "conference-paper",
                        "cited_by_count": 39,
                        "ids": {
                            "openalex": "https://openalex.org/W4402753719",
                            "arxiv": "https://arxiv.org/abs/2403.19926",
                        },
                        "abstract_inverted_index": {
                            "Project": [0],
                            "page:": [1],
                            "https://github.com/zgspose/DSTA.": [2],
                        },
                        "primary_location": {
                            "raw_source_name": "2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
                            "raw_type": "proceedings-article",
                            "source": {
                                "id": "https://openalex.org/S4210176548",
                                "display_name": "IEEE Computer Society Conference on Computer Vision and Pattern Recognition/Proceedings",
                                "type": "conference",
                                "issn_l": "1063-6919",
                            },
                        },
                        "authorships": [
                            {
                                "author_position": "first",
                                "is_corresponding": False,
                                "raw_author_name": "Jijie He",
                                "author": {"id": "https://openalex.org/A5101327242"},
                                "institutions": [{"display_name": "Zhejiang Gongshang University"}],
                            },
                            {
                                "author_position": "last",
                                "is_corresponding": True,
                                "raw_author_name": "Wenwu Yang",
                                "author": {
                                    "id": "https://openalex.org/A5102009341",
                                    "orcid": "https://orcid.org/0000-0002-9840-1974",
                                },
                                "institutions": [{"display_name": "Zhejiang Gongshang University"}],
                            },
                        ],
                    }
                ]
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OpenAlexClient(
            client=http,
            base_url="https://api.openalex.org",
            contact_email="audit@example.edu",
        )
        works = await client.get_works_batch(
            ["https://openalex.org/W4402753719", "W4400190199", "W4402753719"]
        )

    assert seen_filters == ["openalex:W4402753719|W4400190199"]
    assert len(works) == 1
    work = works[0]
    assert work.openalex_id == "W4402753719"
    assert work.doi == "10.1109/cvpr52733.2024.00103"
    assert work.arxiv_id == "2403.19926"
    assert work.abstract_text == "Project page: https://github.com/zgspose/DSTA."
    assert work.authors[1].is_corresponding is True
    assert work.authors[1].orcid == "0000-0002-9840-1974"


async def test_crossref_semaphore_bounds_concurrency_and_skips_arxiv_doi() -> None:
    in_flight = 0
    peak_in_flight = 0

    async def handler(request: httpx.Request) -> httpx.Response:
        nonlocal in_flight, peak_in_flight
        in_flight += 1
        peak_in_flight = max(peak_in_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        return httpx.Response(
            200,
            json={
                "message": {
                    "DOI": "10.1109/cvpr52733.2024.00103",
                    "type": "proceedings-article",
                    "title": ["DSTA"],
                    "container-title": ["2024 IEEE/CVF CVPR"],
                    "published-print": {"date-parts": [[2024, 6, 16]]},
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = CrossrefClient(
            client=http,
            base_url="https://api.crossref.org",
            contact_email="audit@example.edu",
            max_concurrency=2,
        )
        # 10.48550/* short-circuits without hitting Crossref
        assert await client.get_work_by_doi("10.48550/arXiv.2403.19926") is None

        results = await asyncio.gather(
            *(client.get_work_by_doi(f"10.1109/cvpr.2024.{idx}") for idx in range(6))
        )

    assert len(results) == 6
    assert peak_in_flight <= 2


async def test_datacite_resolves_arxiv_preprint_and_dissertation() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if "2403.19926" in str(request.url):
            return httpx.Response(
                200,
                json={
                    "data": {
                        "attributes": {
                            "publisher": "arXiv",
                            "publicationYear": 2024,
                            "titles": [{"title": "DSTA"}],
                            "types": {"bibtex": "misc", "resourceTypeGeneral": "Preprint"},
                        }
                    }
                },
            )
        return httpx.Response(
            200,
            json={
                "data": {
                    "attributes": {
                        "publisher": "ETH Zurich",
                        "publicationYear": 2023,
                        "titles": [{"title": "Doctoral Thesis Sample"}],
                        "types": {
                            "bibtex": "phdthesis",
                            "resourceTypeGeneral": "Dissertation",
                        },
                    }
                }
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = DataCiteClient(client=http, base_url="https://api.datacite.org")
        preprint = await client.get_work_by_doi("10.48550/arXiv.2403.19926")
        thesis = await client.get_work_by_doi("10.3929/ethz-b-000123")

    assert preprint is not None
    assert preprint.work_type == "preprint"
    assert preprint.arxiv_id == "2403.19926"
    assert thesis is not None
    assert thesis.work_type == "dissertation"
    assert thesis.bibtex_type == "phdthesis"


def test_anti_bot_challenges_raise_provider_challenge_error_and_redact_keys() -> None:
    dblp_req = httpx.Request(
        "GET", "https://dblp.org/search/author/api?q=Wenwu+Yang&api_key=super_secret_123"
    )
    dblp_resp = httpx.Response(
        202,
        text=(
            "<!doctype html><html><head><title>Making sure you&#39;re not a bot!</title>"
            '<link rel="stylesheet" href="/.within.website/x/xess/xess.min.css"></head></html>'
        ),
        headers={"content-type": "text/html; charset=utf-8"},
        request=dblp_req,
    )
    with pytest.raises(ProviderChallengeError) as dblp_exc:
        check_response(dblp_resp, provider="DBLP")
    assert "super_secret_123" not in str(dblp_exc.value)
    assert "REDACTED" in str(dblp_exc.value)

    or_req = httpx.Request("GET", "https://api2.openreview.net/notes?id=ks5nebun8V")
    or_resp = httpx.Response(
        403,
        json={
            "name": "ChallengeRequiredError",
            "message": "Challenge verification required",
            "details": {"challengeUrl": "https://openreview.net/challenge"},
        },
        request=or_req,
    )
    with pytest.raises(ProviderChallengeError):
        check_response(or_resp, provider="OpenReview")


async def test_arxiv_throttling_and_eprint_byte_cap_truncation() -> None:
    atom_xml = """<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
      <entry>
        <id>http://arxiv.org/abs/2010.12992v1</id>
        <published>2020-10-25T00:00:00Z</published>
        <title>Max-plus modeling of traffic</title>
        <summary>Sample summary.</summary>
        <author><name>Alice Example</name></author>
        <arxiv:comment>PhD thesis</arxiv:comment>
      </entry>
    </feed>"""

    def handler(request: httpx.Request) -> httpx.Response:
        if "e-print" in str(request.url):
            return httpx.Response(
                200,
                content=b"X" * 8192,
                headers={"content-type": "application/gzip", "content-length": "8192"},
            )
        return httpx.Response(
            200,
            text=atom_xml,
            headers={"content-type": "application/atom+xml"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = ArxivAtomClient(
            client=http,
            api_base_url="https://export.arxiv.org/api/query",
            eprint_base_url="https://arxiv.org/e-print",
            pdf_base_url="https://arxiv.org/pdf",
            min_interval_s=0.05,
            max_eprint_bytes=2048,
            max_pdf_bytes=2048,
        )
        t0 = time.monotonic()
        entry1 = await client.get_entry("2010.12992")
        entry2 = await client.get_entry("2010.12992")
        elapsed = time.monotonic() - t0
        truncated_payload = await client.fetch_eprint_archive("2406.09414")

    assert entry1 is not None and entry1.comment == "PhD thesis"
    assert entry2 is not None
    assert elapsed >= 0.045
    assert truncated_payload is not None
    assert truncated_payload.truncated is True
    assert truncated_payload.raw_bytes == b""


async def test_huggingface_uses_arxiv_tag_filter_not_search() -> None:
    captured_params: list[dict[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/models?" in url:
            captured_params.append(dict(request.url.params))
            return httpx.Response(
                200,
                json=[{"id": "depth-anything/Depth-Anything-V2-Small"}],
            )
        if "/api/models/depth-anything/Depth-Anything-V2-Small" in url:
            return httpx.Response(
                200,
                json={
                    "id": "depth-anything/Depth-Anything-V2-Small",
                    "author": "depth-anything",
                    "downloads": 50000,
                    "likes": 120,
                    "tags": ["arxiv:2406.09414"],
                    "siblings": [
                        {"rfilename": "README.md"},
                        {"rfilename": "depth_anything_v2_vits.pth"},
                    ],
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        hf = HuggingFaceClient(client=http, base_url="https://huggingface.co")
        models = await hf.list_arxiv_models("2406.09414")

    assert captured_params and captured_params[0].get("filter") == "arxiv:2406.09414"
    assert "search" not in captured_params[0]
    assert len(models) == 1
    assert "depth_anything_v2_vits.pth" in models[0].files


async def test_semantic_scholar_resolves_hex_id_and_handles_429_plus_github_orcid() -> None:
    native_hex = "d9f406ecaba4f21f2e6afd192950d50f38a914e9"
    rec_paths: list[str] = []

    def s2_handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if "ARXIV:9999.99999" in path:
            return httpx.Response(429, json={"message": "Too Many Requests", "code": "429"})
        if "/graph/v1/paper/" in path:
            return httpx.Response(
                200,
                json={"paperId": native_hex, "title": "DSTA", "year": 2024},
            )
        rec_paths.append(path)
        return httpx.Response(
            200,
            json={
                "recommendedPapers": [
                    {"paperId": "a" * 40, "title": "PoseFormerV2", "year": 2023}
                ]
            },
        )

    def gh_orcid_handler(request: httpx.Request) -> httpx.Response:
        if "orcid.org" in str(request.url):
            return httpx.Response(
                200,
                json={"emails": {"email": [{"email": "wwyang@zjgsu.edu.cn"}]}},
                headers={"content-type": "application/orcid+json"},
            )
        return httpx.Response(
            403,
            text='{"message":"API rate limit exceeded"}',
            headers={"x-ratelimit-remaining": "0"},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(s2_handler)) as http:
        s2 = SemanticScholarClient(
            client=http, base_url="https://api.semanticscholar.org"
        )
        recs = await s2.get_recommendations("ARXIV:2403.19926")
        assert len(recs) == 1
        assert rec_paths == [f"/recommendations/v1/papers/forpaper/{native_hex}"]
        with pytest.raises(RateLimitExceededError):
            await s2.get_paper("ARXIV:9999.99999")

    async with httpx.AsyncClient(transport=httpx.MockTransport(gh_orcid_handler)) as http2:
        orcid = OrcidPublicClient(
            client=http2, base_url="https://pub.orcid.org/v3.0"
        )
        prof = await orcid.get_public_contacts("https://orcid.org/0000-0002-9840-1974")
        assert prof is not None and prof.emails == ("wwyang@zjgsu.edu.cn",)

        gh = GitHubRepoClient(client=http2, base_url="https://api.github.com")
        with pytest.raises(RateLimitExceededError):
            await gh.get_repo_info("zgspose", "DSTA")
