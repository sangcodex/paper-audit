"""Official code repository verification and multi-channel checkpoint discovery.

Combines author-declared repository URLs in paper abstracts/TeX, HuggingFace Hub
``/api/papers/<arxiv_id>``, and GitHub search while filtering out unofficial
third-party re-implementations. Discovers pretrained weights across HuggingFace
``?filter=arxiv:<id>``, GitHub Releases, and README/MODEL_ZOO cloud links,
separating ``official_checkpoint`` from ``community_derived`` conversions.
"""

from __future__ import annotations

from collections.abc import Sequence
import re

from paper_audit.base import (
    ArtifactBundle,
    CheckpointFile,
    PaperAuditError,
    ProviderChallengeError,
    RateLimitExceededError,
    WorkRecord,
)
from paper_audit.providers.base import (
    GitHubRepoInfo,
    HfModelRecord,
    normalize_arxiv_id,
    parse_github_owner_repo,
)
from paper_audit.providers.github_meta import GitHubRepoClient
from paper_audit.providers.huggingface import HuggingFaceClient

_GITHUB_URL_RE = re.compile(
    r"https?://github\.com/([A-Za-z0-9_.-]+)/([A-Za-z0-9_.-]+)",
    re.IGNORECASE,
)
_URL_RE = re.compile(r"https?://[^\s<>()\[\]\"'`]+")
_UNOFFICIAL_DISCLAIMER_RE = re.compile(
    r"(?i)\b("
    r"unofficial|"
    r"re-?implementation\s+of|"
    r"reproduction\s+of|"
    r"third[- ]party\s+implementation|"
    r"community\s+implementation|"
    r"toy\s+implementation"
    r")\b"
)
_WEIGHT_FILE_RE = re.compile(
    r"(?i)\.(?:safetensors|pth|pt|ckpt|bin|onnx|gguf|pb|tflite|weights)(?:$|[?#])"
)
_MODEL_ZOO_DOC_RE = re.compile(
    r"(?i)(?:^|\(|\[|\s)((?:docs/|checkpoints/|models/)?[A-Za-z0-9_-]*model[_-]?zoo[A-Za-z0-9_.-]*\.md)\b"
)
# Baidu Pan 4-char extraction code (\u63d0\u53d6\u7801 = extraction code, \u5bc6\u7801 = password, \uff1a = full-width colon)
_BAIDU_CODE_RE = re.compile(
    r"(?i)(?:\u63d0\u53d6\u7801|\u5bc6\u7801|extraction\s+code|passcode|code|pwd)\s*[:\uff1a=]?\s*([A-Za-z0-9]{4})\b"
)

_IGNORED_TEMPLATE_REPOS = frozenset(
    {
        "cvpr-org/author-kit",
        "iclr/iclr-template",
        "neurips/neurips-template",
        "acl-org/acl-style-files",
        "pytorch/pytorch",
        "tensorflow/tensorflow",
        "huggingface/transformers",
    }
)


def _canonical_repo_url(owner: str, repo: str) -> str:
    clean_repo = repo[:-4] if repo.lower().endswith(".git") else repo
    return f"https://github.com/{owner}/{clean_repo}"


def _norm_owner(raw: str) -> str:
    return re.sub(r"[^a-z0-9]", "", raw.lower())


def is_unofficial_repo_text(
    *,
    repo_name: str,
    description: str | None = None,
    readme_head: str | None = None,
) -> bool:
    """Return True if repo metadata carries third-party/unofficial disclaimers."""
    if "unofficial" in repo_name.lower():
        return True
    if description and _UNOFFICIAL_DISCLAIMER_RE.search(description):
        return True
    if readme_head:
        top_lines = "\n".join(readme_head.splitlines()[:40])
        if _UNOFFICIAL_DISCLAIMER_RE.search(top_lines):
            return True
    return False


def extract_readme_checkpoints(
    markdown_text: str,
    *,
    official_owner: str | None = None,
) -> tuple[list[CheckpointFile], set[str]]:
    """Extract weight and cloud-storage checkpoint links from official README text."""
    checkpoints: list[CheckpointFile] = []
    referenced_hf_models: set[str] = set()
    seen_urls: set[str] = set()

    for match in _URL_RE.finditer(markdown_text):
        raw_url = match.group(0).rstrip(".,;:)]}>'\"")
        lower_url = raw_url.lower()
        if raw_url in seen_urls:
            continue

        # 1. HuggingFace model repo or file link referenced inside official README
        hf_match = re.search(
            r"huggingface\.co/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)(?:/(?:resolve|blob)/[^/]+/([^\s?#]+))?",
            raw_url,
            re.IGNORECASE,
        )
        if hf_match:
            slug = hf_match.group(1)
            first_seg = slug.split("/", 1)[0].lower()
            if first_seg not in {"papers", "datasets", "spaces", "docs", "blog"}:
                referenced_hf_models.add(slug.lower())
                file_part = hf_match.group(2)
                if file_part and _WEIGHT_FILE_RE.search(file_part):
                    seen_urls.add(raw_url)
                    checkpoints.append(
                        CheckpointFile(
                            url=raw_url,
                            filename=file_part.rsplit("/", 1)[-1],
                            host="huggingface",
                            authority="official_checkpoint",
                            requires_manual_download=False,
                        )
                    )
                continue

        # 2. Google Drive file or folder link
        if "drive.google.com/" in lower_url:
            seen_urls.add(raw_url)
            is_folder = "/folders/" in lower_url
            checkpoints.append(
                CheckpointFile(
                    url=raw_url,
                    filename="google_drive_folder" if is_folder else "google_drive_checkpoint",
                    host="google_drive",
                    authority="official_checkpoint",
                    requires_manual_download=True,
                    access_note="Google Drive checkpoint storage declared in official README",
                )
            )
            continue

        # 3. Baidu Pan link + adjacent 4-char extraction code
        if "pan.baidu.com/s/" in lower_url:
            seen_urls.add(raw_url)
            window = markdown_text[match.end() : match.end() + 80]
            code_m = _BAIDU_CODE_RE.search(window)
            if code_m is None and "pwd=" in lower_url:
                pwd_m = re.search(r"[?&]pwd=([A-Za-z0-9]{4})\b", raw_url)
                code_str = pwd_m.group(1) if pwd_m else None
            else:
                code_str = code_m.group(1) if code_m else None
            note = (
                f"Baidu Pan manual download required (code: {code_str})"
                if code_str
                else "Baidu Pan manual download required"
            )
            checkpoints.append(
                CheckpointFile(
                    url=raw_url,
                    filename="baidu_pan_share",
                    host="baidu_pan",
                    authority="official_checkpoint",
                    requires_manual_download=True,
                    access_note=note,
                )
            )
            continue

        # 4. Zenodo / Figshare / OneDrive / Dropbox / direct binary checkpoint links
        if any(
            host_tok in lower_url
            for host_tok in ("zenodo.org/records/", "zenodo.org/record/", "figshare.com/")
        ):
            seen_urls.add(raw_url)
            host_label = "zenodo" if "zenodo.org" in lower_url else "figshare"
            checkpoints.append(
                CheckpointFile(
                    url=raw_url,
                    filename=raw_url.rstrip("/").rsplit("/", 1)[-1],
                    host=host_label,
                    authority="official_checkpoint",
                    requires_manual_download=False,
                )
            )
            continue

        if any(
            cloud_tok in lower_url
            for cloud_tok in ("1drv.ms/", "sharepoint.com/", "dropbox.com/")
        ):
            seen_urls.add(raw_url)
            checkpoints.append(
                CheckpointFile(
                    url=raw_url,
                    filename="cloud_shared_checkpoint",
                    host="cloud_drive",
                    authority="official_checkpoint",
                    requires_manual_download=True,
                    access_note="Shared cloud drive link declared in official README",
                )
            )
            continue

        if _WEIGHT_FILE_RE.search(lower_url):
            # Ignore third-party framework base model links if unrelated
            if official_owner and "github.com/" in lower_url:
                parsed = parse_github_owner_repo(raw_url)
                if parsed and _norm_owner(parsed[0]) != _norm_owner(official_owner):
                    continue
            seen_urls.add(raw_url)
            fname = raw_url.split("?", 1)[0].rsplit("/", 1)[-1]
            checkpoints.append(
                CheckpointFile(
                    url=raw_url,
                    filename=fname,
                    host="direct_url",
                    authority="official_checkpoint",
                    requires_manual_download=False,
                )
            )

    return checkpoints, referenced_hf_models


class ArtifactDiscoverer:
    """Discover and verify official repositories and pretrained checkpoints.

    Example::

        import asyncio
        from paper_audit.artifacts import ArtifactDiscoverer
        from paper_audit.base import WorkRecord

        async def main() -> None:
            discoverer = ArtifactDiscoverer()
            work = WorkRecord(
                title="Video-Based Human Pose Regression",
                arxiv_id="2403.19926",
                abstract_text="Project page: https://github.com/zgspose/DSTA.",
            )
            bundle = await discoverer.discover(work)
            assert bundle.official_repo_url == "https://github.com/zgspose/DSTA"
            assert bundle.repo_authority == "official_author_declared"

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        huggingface: HuggingFaceClient | None = None,
        github: GitHubRepoClient | None = None,
    ) -> None:
        self._huggingface = huggingface
        self._github = github

    @staticmethod
    def extract_declared_github_urls(texts: Sequence[str | None]) -> tuple[str, ...]:
        found: list[str] = []
        seen_lower: set[str] = set()
        for text in texts:
            if not text:
                continue
            for match in _GITHUB_URL_RE.finditer(text):
                owner = match.group(1)
                repo = match.group(2).rstrip(".,;:)]}>'\"")
                if repo.lower().endswith(".git"):
                    repo = repo[:-4]
                slug_lower = f"{owner.lower()}/{repo.lower()}"
                if slug_lower in _IGNORED_TEMPLATE_REPOS or slug_lower in seen_lower:
                    continue
                if owner.lower() in {"orgs", "topics", "search", "settings"}:
                    continue
                seen_lower.add(slug_lower)
                found.append(_canonical_repo_url(owner, repo))
        return tuple(found)

    async def discover(
        self,
        work: WorkRecord,
        *,
        extra_text: str | None = None,
    ) -> ArtifactBundle:
        clean_arxiv = normalize_arxiv_id(work.arxiv_id)
        declared_urls = self.extract_declared_github_urls(
            (work.abstract_text, work.arxiv_comment, extra_text)
        )
        official_url: str | None = declared_urls[0] if declared_urls else None
        authority = "official_author_declared" if official_url else "not_found"
        repo_stars: int | None = None
        unofficial_urls: list[str] = []

        hf_models: tuple[HfModelRecord, ...] = ()
        if clean_arxiv and self._huggingface is not None:
            try:
                hf_paper = await self._huggingface.get_paper_artifacts(clean_arxiv)
                if hf_paper is not None and hf_paper.github_repo:
                    parsed_hf = parse_github_owner_repo(hf_paper.github_repo)
                    if parsed_hf is not None:
                        hf_canon = _canonical_repo_url(*parsed_hf)
                        if official_url is None:
                            official_url = hf_canon
                            authority = "official_hf_verified"
                            repo_stars = hf_paper.github_stars
                        elif official_url.lower() == hf_canon.lower():
                            repo_stars = hf_paper.github_stars
                hf_models = await self._huggingface.list_arxiv_models(clean_arxiv)
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError):
                pass

        # Verify candidate repository on GitHub and inspect README + Releases
        readme_text: str | None = None
        official_owner: str | None = None
        release_checkpoints: list[CheckpointFile] = []

        if official_url and self._github is not None:
            parsed = parse_github_owner_repo(official_url)
            if parsed is not None:
                owner, repo_name = parsed
                official_owner = owner
                try:
                    info = await self._github.get_repo_info(owner, repo_name)
                    readme_text = await self._github.get_readme_text(owner, repo_name)
                    if info is not None:
                        official_url = info.html_url
                        official_owner = info.owner_login
                        repo_stars = info.stars
                        if authority != "official_author_declared" and is_unofficial_repo_text(
                            repo_name=info.full_name,
                            description=info.description,
                            readme_head=readme_text,
                        ):
                            unofficial_urls.append(info.html_url)
                            official_url = None
                            authority = "not_found"
                            repo_stars = None
                            readme_text = None
                except (PaperAuditError, ProviderChallengeError, RateLimitExceededError):
                    pass

        # Fallback: GitHub Search by exact paper title when still not found
        if official_url is None and self._github is not None and len(work.title) >= 12:
            try:
                hits = await self._github.search_repositories(
                    f'"{work.title}"', per_page=5
                )
                official_url, authority, repo_stars, readme_text, official_owner = (
                    await self._select_from_search_hits(
                        work=work,
                        clean_arxiv=clean_arxiv,
                        hits=hits,
                        unofficial_urls=unofficial_urls,
                    )
                )
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError):
                pass

        if official_url and official_owner is None:
            parsed = parse_github_owner_repo(official_url)
            if parsed is not None:
                official_owner = parsed[0]

        # Extract checkpoints from Releases + README + secondary MODEL_ZOO.md
        readme_ckpts: list[CheckpointFile] = []
        readme_hf_models: set[str] = set()
        if official_url and self._github is not None:
            parsed = parse_github_owner_repo(official_url)
            if parsed is not None:
                owner, repo_name = parsed
                try:
                    assets = await self._github.list_releases(owner, repo_name)
                    for asset in assets:
                        if _WEIGHT_FILE_RE.search(asset.name):
                            release_checkpoints.append(
                                CheckpointFile(
                                    url=asset.download_url,
                                    filename=asset.name,
                                    host="github_release",
                                    authority="official_checkpoint",
                                    requires_manual_download=False,
                                )
                            )
                    if readme_text:
                        c1, h1 = extract_readme_checkpoints(
                            readme_text, official_owner=official_owner
                        )
                        readme_ckpts.extend(c1)
                        readme_hf_models.update(h1)
                        for zoo_m in _MODEL_ZOO_DOC_RE.finditer(readme_text):
                            zoo_path = zoo_m.group(1)
                            zoo_md = await self._github.get_file_text(
                                owner, repo_name, zoo_path
                            )
                            if zoo_md:
                                c2, h2 = extract_readme_checkpoints(
                                    zoo_md, official_owner=official_owner
                                )
                                readme_ckpts.extend(c2)
                                readme_hf_models.update(h2)
                except (PaperAuditError, ProviderChallengeError, RateLimitExceededError):
                    pass

        # Classify HuggingFace models (official_checkpoint vs community_derived)
        hf_checkpoints: list[CheckpointFile] = []
        author_family_tokens = {
            _norm_owner(a.name.split()[-1])
            for a in work.authors
            if a.name.split()
        }
        for model in hf_models:
            ns = model.model_id.split("/", 1)[0] if "/" in model.model_id else (model.author or "")
            is_official_hf = (
                model.model_id.lower() in readme_hf_models
                or (
                    official_owner is not None
                    and _norm_owner(ns) == _norm_owner(official_owner)
                )
                or (_norm_owner(ns) in author_family_tokens and bool(_norm_owner(ns)))
            )
            ckpt_authority = (
                "official_checkpoint" if is_official_hf else "community_derived"
            )
            weight_files = [f for f in model.files if _WEIGHT_FILE_RE.search(f)]
            for fname in weight_files:
                hf_checkpoints.append(
                    CheckpointFile(
                        url=f"https://huggingface.co/{model.model_id}/resolve/main/{fname}",
                        filename=fname,
                        host="huggingface",
                        authority=ckpt_authority,
                        requires_manual_download=False,
                    )
                )

        all_checkpoints: list[CheckpointFile] = []
        seen_ckpt_urls: set[str] = set()
        for ckpt in (*hf_checkpoints, *release_checkpoints, *readme_ckpts):
            if ckpt.url not in seen_ckpt_urls:
                seen_ckpt_urls.add(ckpt.url)
                all_checkpoints.append(ckpt)

        return ArtifactBundle(
            official_repo_url=official_url,
            repo_authority=authority,
            repo_stars=repo_stars,
            unofficial_repo_urls=tuple(dict.fromkeys(unofficial_urls)),
            checkpoints=tuple(all_checkpoints),
        )

    async def _select_from_search_hits(
        self,
        *,
        work: WorkRecord,
        clean_arxiv: str | None,
        hits: Sequence[GitHubRepoInfo],
        unofficial_urls: list[str],
    ) -> tuple[str | None, str, int | None, str | None, str | None]:
        if self._github is None:
            return None, "not_found", None, None, None
        author_tokens = {
            _norm_owner(tok)
            for a in work.authors
            for tok in a.name.split()
            if len(tok) >= 3
        }
        for hit in hits:
            owner, repo_name = hit.full_name.split("/", 1)
            rm = await self._github.get_readme_text(owner, repo_name)
            if is_unofficial_repo_text(
                repo_name=hit.full_name,
                description=hit.description,
                readme_head=rm,
            ):
                unofficial_urls.append(hit.html_url)
                continue
            cites_paper = bool(
                rm
                and (
                    (clean_arxiv and clean_arxiv in rm)
                    or (work.doi and work.doi.lower() in rm.lower())
                    or (work.title.lower() in rm.lower())
                )
            )
            owner_matches = _norm_owner(owner) in author_tokens
            if cites_paper and (owner_matches or clean_arxiv is not None):
                return (
                    hit.html_url,
                    "official_github_verified",
                    hit.stars,
                    rm,
                    hit.owner_login,
                )
            unofficial_urls.append(hit.html_url)
        return None, "not_found", None, None, None
