"""External scholarly, repository, and artifact API clients."""

from __future__ import annotations

from paper_audit.providers.arxiv_atom import ArxivAtomClient
from paper_audit.providers.base import (
    ArxivEntry,
    EprintPayload,
    GitHubCommitAuthor,
    GitHubReleaseAsset,
    GitHubRepoInfo,
    HfModelRecord,
    HfPaperArtifacts,
    HttpClientProtocol,
    OrcidPublicProfile,
)
from paper_audit.providers.crossref import CrossrefClient
from paper_audit.providers.datacite import DataCiteClient
from paper_audit.providers.github_meta import GitHubRepoClient
from paper_audit.providers.huggingface import HuggingFaceClient
from paper_audit.providers.openalex import OpenAlexClient
from paper_audit.providers.orcid import OrcidPublicClient
from paper_audit.providers.semantic_scholar import SemanticScholarClient

__all__ = [
    "ArxivAtomClient",
    "ArxivEntry",
    "CrossrefClient",
    "DataCiteClient",
    "EprintPayload",
    "GitHubCommitAuthor",
    "GitHubReleaseAsset",
    "GitHubRepoClient",
    "GitHubRepoInfo",
    "HfModelRecord",
    "HfPaperArtifacts",
    "HttpClientProtocol",
    "HuggingFaceClient",
    "OpenAlexClient",
    "OrcidPublicClient",
    "OrcidPublicProfile",
    "SemanticScholarClient",
]
