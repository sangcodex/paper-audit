"""Unit and boundary tests for 5-way homonym disambiguation and scholar graph."""

from __future__ import annotations

import base64
from pathlib import Path

import httpx
import pytest

from paper_audit.base import AmbiguousAuthorError
from paper_audit.discovery import ScholarDiscoveryService
from paper_audit.gate import VenueThesisGate
from paper_audit.providers import (
    GitHubRepoClient,
    HuggingFaceClient,
    OpenAlexClient,
    SemanticScholarClient,
)

_VENUES_JSON = Path(__file__).resolve().parent.parent / "config" / "venues.json"

# Mirrors real 2026-12 OpenAlex /authors?search=Wenwu+Yang response where KIT
# chemistry scholar ranks #1 by citations and Zhejiang Gongshang University ranks #4.
_WENWU_YANG_AUTHORS = [
    {
        "id": "https://openalex.org/A5102009342",
        "display_name": "Wenwu Yang",
        "orcid": "https://orcid.org/0000-0003-2856-1005",
        "works_count": 54,
        "cited_by_count": 1187,
        "last_known_institutions": [{"display_name": "Karlsruhe Institute of Technology"}],
        "topics": [{"display_name": "Scanning Probe Lithography"}],
    },
    {
        "id": "https://openalex.org/A5089169794",
        "display_name": "Wenwu Yang",
        "orcid": "https://orcid.org/0000-0002-1671-7431",
        "works_count": 48,
        "cited_by_count": 562,
        "last_known_institutions": [{"display_name": "Southwest Forestry University"}],
        "topics": [{"display_name": "Forest Microbiome"}],
    },
    {
        "id": "https://openalex.org/A5076667464",
        "display_name": "Wenwu Yang",
        "orcid": "https://orcid.org/0000-0001-7281-153X",
        "works_count": 31,
        "cited_by_count": 492,
        "last_known_institutions": [{"display_name": "South China Agricultural University"}],
        "topics": [{"display_name": "Agricultural Machinery"}],
    },
    {
        "id": "https://openalex.org/A5102009341",
        "display_name": "Wenwu Yang",
        "orcid": "https://orcid.org/0000-0002-9840-1974",
        "works_count": 30,
        "cited_by_count": 335,
        "last_known_institutions": [{"display_name": "Zhejiang Gongshang University"}],
        "topics": [{"display_name": "2D Shape Morphing"}, {"display_name": "Computer Graphics"}],
    },
    {
        "id": "https://openalex.org/A5089109826",
        "display_name": "Wenwu Yang",
        "orcid": "https://orcid.org/0000-0002-5245-6857",
        "works_count": 20,
        "cited_by_count": 449,
        "last_known_institutions": [{"display_name": "China Tobacco Yunnan Industrial Co., Ltd."}],
        "topics": [{"display_name": "Electroreduction of CO2"}],
    },
]

_A5102009341_WORKS = [
    {
        "id": "https://openalex.org/W4402753719",
        "doi": "https://doi.org/10.1109/cvpr52733.2024.00103",
        "title": "Video-Based Human Pose Regression via Decoupled Space-Time Aggregation",
        "publication_year": 2024,
        "type": "conference-paper",
        "cited_by_count": 39,
        "ids": {"arxiv": "https://arxiv.org/abs/2403.19926"},
        "abstract_inverted_index": {
            "Project": [0],
            "page:": [1],
            "https://github.com/zgspose/DSTA.": [2],
        },
        "primary_location": {
            "raw_source_name": "2024 IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)",
            "source": {
                "id": "https://openalex.org/S4210176548",
                "display_name": "IEEE/CVF Conference on Computer Vision and Pattern Recognition",
                "type": "conference",
            },
        },
        "referenced_works": ["https://openalex.org/W3100000001"],
        "related_works": ["https://openalex.org/W3200000002"],
    },
    {
        "id": "https://openalex.org/W4400190199",
        "doi": "https://doi.org/10.1016/j.patcog.2024.110711",
        "title": "Multi-threshold deep metric learning for facial expression recognition",
        "publication_year": 2024,
        "type": "article",
        "cited_by_count": 5,
        "primary_location": {
            "raw_source_name": "Pattern Recognition",
            "source": {
                "id": "https://openalex.org/S414566",
                "display_name": "Pattern Recognition",
                "type": "journal",
            },
        },
    },
]


def _mock_handler(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "/authors?" in url:
        return httpx.Response(200, json={"results": _WENWU_YANG_AUTHORS})
    if "/works?" in url:
        filt = request.url.params.get("filter", "")
        if "author.id:A5102009341" in filt:
            return httpx.Response(200, json={"results": _A5102009341_WORKS})
        if "author.id:" in filt:
            return httpx.Response(
                200,
                json={"results": [{"id": "https://openalex.org/W1", "title": "Chemistry Film"}]},
            )
        if "openalex:W3100000001" in filt:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W3100000001",
                            "title": "Residual Log-Likelihood Estimation for Human Pose Regression",
                            "publication_year": 2021,
                            "type": "conference-paper",
                            "cited_by_count": 280,
                            "primary_location": {
                                "source": {
                                    "id": "https://openalex.org/S4306419272",
                                    "display_name": "IEEE/CVF International Conference on Computer Vision",
                                    "type": "conference",
                                }
                            },
                        }
                    ]
                },
            )
        if "openalex:W3200000002" in filt:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W3200000002",
                            "title": "Related dissertation that must be filtered out",
                            "publication_year": 2022,
                            "type": "dissertation",
                            "cited_by_count": 10,
                        }
                    ]
                },
            )
        if "cites:W4402753719" in filt:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "id": "https://openalex.org/W4500000003",
                            "title": "Next-Gen Temporal Pose Transformer",
                            "publication_year": 2025,
                            "type": "conference-paper",
                            "cited_by_count": 12,
                            "primary_location": {
                                "source": {
                                    "id": "https://openalex.org/S4210176548",
                                    "display_name": "CVPR",
                                    "type": "conference",
                                }
                            },
                        }
                    ]
                },
            )
    if "/api/papers/2403.19926" in url:
        return httpx.Response(
            200,
            json={
                "id": "2403.19926",
                "githubRepo": "https://github.com/zgspose/dsta",
                "githubStars": 132,
            },
        )
    if "/api/models" in url:
        return httpx.Response(200, json=[])
    if "/repos/zgspose/DSTA/releases" in url:
        return httpx.Response(200, json=[])
    if "/repos/zgspose/DSTA/readme" in url:
        md = "Weights: https://drive.google.com/drive/folders/10O1JWFOyMSf5X2glQdMXf2v26CyCrRel?usp=sharing"
        return httpx.Response(
            200,
            json={"content": base64.b64encode(md.encode()).decode()},
        )
    if "/repos/zgspose/DSTA" in url:
        return httpx.Response(
            200,
            json={
                "full_name": "zgspose/DSTA",
                "html_url": "https://github.com/zgspose/DSTA",
                "stargazers_count": 132,
                "default_branch": "main",
                "owner": {"login": "zgspose"},
            },
        )
    if "semanticscholar.org" in url:
        return httpx.Response(429, json={"message": "Too Many Requests", "code": "429"})
    return httpx.Response(404)


async def test_wenwu_yang_homonym_disambiguation_and_dossier_ranking() -> None:
    gate = VenueThesisGate.from_json(_VENUES_JSON)

    async with httpx.AsyncClient(transport=httpx.MockTransport(_mock_handler)) as http:
        service = ScholarDiscoveryService(
            openalex=OpenAlexClient(
                client=http,
                base_url="https://api.openalex.org",
                contact_email="audit@example.edu",
            ),
            gate=gate,
            huggingface=HuggingFaceClient(client=http, base_url="https://huggingface.co"),
            github=GitHubRepoClient(client=http, base_url="https://api.github.com"),
            semantic_scholar=SemanticScholarClient(
                client=http, base_url="https://api.semanticscholar.org"
            ),
        )

        # 1. Without hints -> MUST raise AmbiguousAuthorError with all 5 homonyms
        with pytest.raises(AmbiguousAuthorError) as exc_info:
            await service.build_scholar_dossier(author_query="Wenwu Yang")
        assert len(exc_info.value.candidates) == 5

        # 2. With institution hint -> locks A5102009341 (never A5102009342 KIT!)
        dossier_inst = await service.build_scholar_dossier(
            author_query="Wenwu Yang",
            institution_hint="Zhejiang Gongshang University",
        )
        assert dossier_inst.author.openalex_id == "A5102009341"
        assert len(dossier_inst.accepted_top_venue_works) == 1
        top_work = dossier_inst.accepted_top_venue_works[0]
        assert top_work.gate.canonical_venue == "CVPR"
        assert top_work.artifacts.official_repo_url == "https://github.com/zgspose/DSTA"
        assert len(top_work.artifacts.checkpoints) == 1
        assert top_work.readiness_score == 95.0
        # S2 429 degraded gracefully without failing the dossier
        assert any("semantic_scholar_degraded" in w for w in dossier_inst.provider_warnings)
        # Dissertations excluded from related_neighbors; upstream ICCV & downstream CVPR retained
        assert len(dossier_inst.upstream_foundations) == 1
        assert dossier_inst.upstream_foundations[0].gate.canonical_venue == "ICCV"
        assert len(dossier_inst.downstream_followups) == 1
        assert dossier_inst.related_neighbors == ()

        # 3. With topic hint ("pose regression") -> inspects top works & locks A5102009341!
        dossier_topic = await service.build_scholar_dossier(
            author_query="Wenwu Yang",
            topic_hint="pose regression",
            enrich_artifacts=False,
        )
        assert dossier_topic.author.openalex_id == "A5102009341"

        # 4. With ORCID hint -> locks A5102009341 immediately
        dossier_orcid = await service.build_scholar_dossier(
            author_query="Wenwu Yang",
            orcid_hint="0000-0002-9840-1974",
            enrich_artifacts=False,
        )
        assert dossier_orcid.author.openalex_id == "A5102009341"
