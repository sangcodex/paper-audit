"""Unit and boundary tests for official repository and checkpoint discovery."""

from __future__ import annotations

import base64

import httpx

from paper_audit.artifacts import ArtifactDiscoverer, extract_readme_checkpoints
from paper_audit.base import WorkAuthorEntry, WorkRecord
from paper_audit.providers import GitHubRepoClient, HuggingFaceClient


def _b64(text: str) -> str:
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def test_extract_readme_checkpoints_parses_google_drive_and_baidu_code() -> None:
    # \u63d0\u53d6\u7801\uff1a = "extraction code:" in Chinese
    readme = (
        "## Model Zoo\n"
        "- Pretrained PoseTrack2017 weights on [Google Drive]"
        "(https://drive.google.com/drive/folders/10O1JWFOyMSf5X2glQdMXf2v26CyCrRel?usp=sharing).\n"
        "- Mirror on [Baidu Pan](https://pan.baidu.com/s/1AbCdEfGhIjKlMn) "
        "(\u63d0\u53d6\u7801\uff1ak9x2).\n"
        "- Zenodo archive: https://zenodo.org/records/12345678\n"
    )
    ckpts, _ = extract_readme_checkpoints(readme, official_owner="zgspose")
    by_host = {c.host: c for c in ckpts}

    assert "google_drive" in by_host
    assert by_host["google_drive"].authority == "official_checkpoint"
    assert by_host["google_drive"].requires_manual_download is True

    assert "baidu_pan" in by_host
    assert by_host["baidu_pan"].requires_manual_download is True
    assert by_host["baidu_pan"].access_note is not None
    assert "k9x2" in by_host["baidu_pan"].access_note

    assert "zenodo" in by_host
    assert by_host["zenodo"].requires_manual_download is False


async def test_artifact_discoverer_separates_official_and_community_hf_models() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/papers/2406.09414" in url:
            return httpx.Response(
                200,
                json={
                    "id": "2406.09414",
                    "githubRepo": "https://github.com/DepthAnything/Depth-Anything-V2",
                    "githubStars": 9440,
                },
            )
        if "/api/models?" in url:
            return httpx.Response(
                200,
                json=[
                    {"id": "depth-anything/Depth-Anything-V2-Small"},
                    {"id": "apple/coreml-depth-anything-v2-small"},
                    {"id": "77ukhtar/depth-anything-v2-metric-onnx"},
                ],
            )
        if "/api/models/depth-anything/Depth-Anything-V2-Small" in url:
            return httpx.Response(
                200,
                json={
                    "id": "depth-anything/Depth-Anything-V2-Small",
                    "author": "depth-anything",
                    "siblings": [{"rfilename": "depth_anything_v2_vits.pth"}],
                },
            )
        if "/api/models/apple/coreml-depth-anything-v2-small" in url:
            return httpx.Response(
                200,
                json={
                    "id": "apple/coreml-depth-anything-v2-small",
                    "author": "apple",
                    "siblings": [{"rfilename": "DepthAnythingV2SmallF16.mlpackage.bin"}],
                },
            )
        if "/api/models/77ukhtar/depth-anything-v2-metric-onnx" in url:
            return httpx.Response(
                200,
                json={
                    "id": "77ukhtar/depth-anything-v2-metric-onnx",
                    "author": "77ukhtar",
                    "siblings": [{"rfilename": "model.onnx"}],
                },
            )
        if "/repos/DepthAnything/Depth-Anything-V2/releases" in url:
            return httpx.Response(200, json=[])
        if "/repos/DepthAnything/Depth-Anything-V2/readme" in url:
            return httpx.Response(
                200,
                json={"content": _b64("# Official Depth Anything V2 (NeurIPS 2024)\n")},
            )
        if "/repos/DepthAnything/Depth-Anything-V2" in url:
            return httpx.Response(
                200,
                json={
                    "full_name": "DepthAnything/Depth-Anything-V2",
                    "html_url": "https://github.com/DepthAnything/Depth-Anything-V2",
                    "description": "Official repository for Depth Anything V2",
                    "stargazers_count": 9440,
                    "default_branch": "main",
                    "owner": {"login": "DepthAnything"},
                },
            )
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        discoverer = ArtifactDiscoverer(
            huggingface=HuggingFaceClient(client=http, base_url="https://huggingface.co"),
            github=GitHubRepoClient(client=http, base_url="https://api.github.com"),
        )
        work = WorkRecord(
            title="Depth Anything V2",
            arxiv_id="2406.09414",
            authors=(WorkAuthorEntry(name="Lihe Yang", position="first"),),
        )
        bundle = await discoverer.discover(work)

    assert bundle.official_repo_url == "https://github.com/DepthAnything/Depth-Anything-V2"
    assert bundle.repo_authority == "official_hf_verified"
    assert bundle.repo_stars == 9440

    official_ckpts = [c for c in bundle.checkpoints if c.authority == "official_checkpoint"]
    community_ckpts = [c for c in bundle.checkpoints if c.authority == "community_derived"]
    assert [c.filename for c in official_ckpts] == ["depth_anything_v2_vits.pth"]
    assert len(community_ckpts) == 2


async def test_artifact_discoverer_rejects_unofficial_reimplementation_repos() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if "/api/papers/2401.11111" in url:
            return httpx.Response(
                200,
                json={
                    "id": "2401.11111",
                    "githubRepo": "https://github.com/randomfan/awesome-paper-pytorch",
                    "githubStars": 45,
                },
            )
        if "/api/models?" in url:
            return httpx.Response(200, json=[])
        if "/repos/randomfan/awesome-paper-pytorch/readme" in url:
            return httpx.Response(
                200,
                json={
                    "content": _b64(
                        "# Awesome Paper PyTorch\nAn unofficial PyTorch re-implementation of 2401.11111.\n"
                    )
                },
            )
        if "/repos/randomfan/awesome-paper-pytorch" in url:
            return httpx.Response(
                200,
                json={
                    "full_name": "randomfan/awesome-paper-pytorch",
                    "html_url": "https://github.com/randomfan/awesome-paper-pytorch",
                    "description": "Unofficial PyTorch implementation",
                    "stargazers_count": 45,
                    "default_branch": "main",
                    "owner": {"login": "randomfan"},
                },
            )
        if "/search/repositories" in url:
            return httpx.Response(200, json={"items": []})
        return httpx.Response(404)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        discoverer = ArtifactDiscoverer(
            huggingface=HuggingFaceClient(client=http, base_url="https://huggingface.co"),
            github=GitHubRepoClient(client=http, base_url="https://api.github.com"),
        )
        bundle = await discoverer.discover(
            WorkRecord(title="Awesome Top Venue Paper", arxiv_id="2401.11111")
        )

    assert bundle.official_repo_url is None
    assert bundle.repo_authority == "not_found"
    assert bundle.unofficial_repo_urls == (
        "https://github.com/randomfan/awesome-paper-pytorch",
    )
