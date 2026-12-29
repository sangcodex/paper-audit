"""CLI entrypoint for First + Corresponding Author contact extraction."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

import httpx

from paper_audit.base import ConfigurationError, PaperAuditError
from paper_audit.contacts import ContactExtractor
from paper_audit.providers import (
    ArxivAtomClient,
    CrossrefClient,
    GitHubRepoClient,
    OpenAlexClient,
    OrcidPublicClient,
)
from paper_audit.settings import AuditSettings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Extract verified First Author (including co-first) and Corresponding "
            "Author emails from TeX e-prints, PDFs, ORCID, and verified-name commits "
            "without ever guessing or fabricating missing emails."
        )
    )
    parser.add_argument("--arxiv", help="arXiv identifier or URL (e.g. '2403.19926').")
    parser.add_argument("--doi", help="DOI string or URL.")
    parser.add_argument("--pdf", type=Path, help="Local PDF file path.")
    parser.add_argument(
        "--repo",
        help="Optional official GitHub repository URL for verified-name commit audit.",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output file path.")
    return parser


async def _run(args: argparse.Namespace) -> int:
    if not any((args.arxiv, args.doi, args.pdf)):
        print(
            "Error: supply at least one of --arxiv, --doi, or --pdf.",
            file=sys.stderr,
        )
        return 1

    if args.pdf is not None and not args.pdf.is_file():
        print(f"Error: PDF file not found: {args.pdf}", file=sys.stderr)
        return 1

    needs_network = bool(args.arxiv or args.doi or args.repo)
    try:
        settings = AuditSettings.from_env(require_proxy=needs_network)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    if not needs_network and args.pdf is not None:
        extractor = ContactExtractor()
        try:
            ledger = await extractor.extract_contacts(pdf_path=args.pdf)
        except Exception as exc:
            print(f"Contact extraction failed: {exc}", file=sys.stderr)
            return 1
    else:
        async with httpx.AsyncClient(
            proxy=settings.proxy_url,
            timeout=settings.request_timeout_s,
            follow_redirects=True,
        ) as http:
            extractor = ContactExtractor(
                openalex=OpenAlexClient(
                    client=http,
                    base_url=settings.openalex_base_url,
                    contact_email=settings.contact_email,
                    api_key=settings.openalex_api_key,
                ),
                arxiv=ArxivAtomClient(
                    client=http,
                    api_base_url=settings.arxiv_api_base_url,
                    eprint_base_url=settings.arxiv_eprint_base_url,
                    pdf_base_url=settings.arxiv_pdf_base_url,
                    min_interval_s=settings.arxiv_min_interval_s,
                    max_eprint_bytes=settings.max_eprint_bytes,
                    max_pdf_bytes=settings.max_pdf_bytes,
                ),
                crossref=CrossrefClient(
                    client=http,
                    base_url=settings.crossref_base_url,
                    contact_email=settings.contact_email,
                    max_concurrency=settings.crossref_max_concurrency,
                ),
                github=GitHubRepoClient(
                    client=http,
                    base_url=settings.github_api_base_url,
                    token=settings.github_token,
                ),
                orcid=OrcidPublicClient(
                    client=http,
                    base_url=settings.orcid_public_base_url,
                ),
            )
            try:
                ledger = await extractor.extract_contacts(
                    arxiv_id=args.arxiv,
                    doi=args.doi,
                    pdf_path=args.pdf,
                    repo_url=args.repo,
                )
            except PaperAuditError as exc:
                print(f"Contact extraction failed: {exc}", file=sys.stderr)
                return 1

    serialized = json.dumps(asdict(ledger), indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)
    return 0


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
