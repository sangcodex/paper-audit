"""CLI entrypoint for Gate A (thesis rejection) and Gate B (top-venue verification)."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

import httpx

from paper_audit.base import (
    ConfigurationError,
    GateVerdict,
    PaperAuditError,
    ProviderChallengeError,
    RateLimitExceededError,
    WorkAuthorEntry,
    WorkLocation,
    WorkRecord,
)
from paper_audit.gate import VenueThesisGate, merge_work_records
from paper_audit.providers import (
    ArxivAtomClient,
    CrossrefClient,
    DataCiteClient,
    OpenAlexClient,
)
from paper_audit.providers.base import normalize_arxiv_id, normalize_doi
from paper_audit.settings import AuditSettings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Verify a candidate paper or local PDF against Gate A (strict Bachelor/"
            "Master/PhD thesis rejection) and Gate B (top-venue main-track admission)."
        )
    )
    parser.add_argument("--arxiv", help="arXiv identifier or URL (e.g. '2403.19926').")
    parser.add_argument("--doi", help="DOI string or URL.")
    parser.add_argument("--openalex", help="OpenAlex work ID (e.g. 'W4402753719').")
    parser.add_argument("--url", help="Candidate landing page or repository URL.")
    parser.add_argument("--pdf", type=Path, help="Local PDF file to inspect pages 1-3.")
    parser.add_argument(
        "--allow-workshops",
        action="store_true",
        default=False,
        help="Explicitly admit workshop/companion tracks instead of rejecting them.",
    )
    parser.add_argument(
        "--allow-findings",
        action="store_true",
        default=False,
        help="Explicitly admit ACL/EMNLP/NAACL Findings tracks.",
    )
    parser.add_argument("--output", type=Path, help="Optional JSON output file path.")
    return parser


async def _resolve_online_work(
    *,
    settings: AuditSettings,
    arxiv_raw: str | None,
    doi_raw: str | None,
    openalex_raw: str | None,
    url_raw: str | None,
) -> tuple[WorkRecord, list[str]]:
    warnings: list[str] = []
    clean_arxiv = normalize_arxiv_id(arxiv_raw or url_raw)
    clean_doi = normalize_doi(doi_raw)
    assembled: WorkRecord | None = None

    def _accumulate(candidate: WorkRecord | None) -> None:
        nonlocal assembled
        if candidate is None:
            return
        assembled = (
            merge_work_records(assembled, candidate)
            if assembled is not None
            else candidate
        )

    async with httpx.AsyncClient(
        proxy=settings.proxy_url,
        timeout=settings.request_timeout_s,
        follow_redirects=True,
    ) as http:
        openalex = OpenAlexClient(
            client=http,
            base_url=settings.openalex_base_url,
            contact_email=settings.contact_email,
            api_key=settings.openalex_api_key,
        )
        crossref = CrossrefClient(
            client=http,
            base_url=settings.crossref_base_url,
            contact_email=settings.contact_email,
            max_concurrency=settings.crossref_max_concurrency,
        )
        datacite = DataCiteClient(
            client=http,
            base_url=settings.datacite_base_url,
        )
        arxiv_client = ArxivAtomClient(
            client=http,
            api_base_url=settings.arxiv_api_base_url,
            eprint_base_url=settings.arxiv_eprint_base_url,
            pdf_base_url=settings.arxiv_pdf_base_url,
            min_interval_s=settings.arxiv_min_interval_s,
            max_eprint_bytes=settings.max_eprint_bytes,
            max_pdf_bytes=settings.max_pdf_bytes,
        )

        arxiv_title: str | None = None
        if clean_arxiv:
            try:
                entry = await arxiv_client.get_entry(clean_arxiv)
                if entry is not None:
                    arxiv_title = entry.title
                    clean_doi = clean_doi or entry.doi
                    _accumulate(
                        WorkRecord(
                            title=entry.title,
                            arxiv_id=entry.arxiv_id,
                            doi=entry.doi,
                            publication_year=entry.published_year,
                            arxiv_comment=entry.comment,
                            abstract_text=entry.summary,
                            venue_name=entry.journal_ref,
                            authors=tuple(
                                WorkAuthorEntry(
                                    name=nm,
                                    position="first" if idx == 0 else "middle",
                                )
                                for idx, nm in enumerate(entry.authors)
                            ),
                        )
                    )
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                warnings.append(f"arxiv:{exc}")

        if openalex_raw:
            try:
                _accumulate(await openalex.get_work(openalex_raw))
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                warnings.append(f"openalex:{exc}")

        if clean_doi:
            try:
                _accumulate(await openalex.get_work(clean_doi))
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                warnings.append(f"openalex_doi:{exc}")

            if clean_doi.startswith("10.48550/"):
                try:
                    _accumulate(await datacite.get_work_by_doi(clean_doi))
                except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                    warnings.append(f"datacite:{exc}")
            else:
                try:
                    cr_work = await crossref.get_work_by_doi(clean_doi)
                    if cr_work is not None:
                        _accumulate(cr_work)
                    else:
                        _accumulate(await datacite.get_work_by_doi(clean_doi))
                except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                    warnings.append(f"crossref:{exc}")

        if clean_arxiv:
            try:
                oa_by_arxiv = await openalex.find_work_by_arxiv(
                    clean_arxiv,
                    fallback_title=arxiv_title,
                )
                if oa_by_arxiv is not None:
                    # Prefer published OpenAlex metadata over raw arXiv preprint fields
                    assembled = (
                        merge_work_records(oa_by_arxiv, assembled)
                        if assembled is not None
                        else oa_by_arxiv
                    )
                    if oa_by_arxiv.doi and not oa_by_arxiv.doi.startswith("10.48550/"):
                        cr_pub = await crossref.get_work_by_doi(oa_by_arxiv.doi)
                        _accumulate(cr_pub)
            except (PaperAuditError, ProviderChallengeError, RateLimitExceededError) as exc:
                warnings.append(f"openalex_arxiv:{exc}")

    if assembled is None:
        locs = (WorkLocation(landing_page_url=url_raw),) if url_raw else ()
        assembled = WorkRecord(
            title=clean_doi or clean_arxiv or url_raw or "Candidate Document",
            doi=clean_doi,
            arxiv_id=clean_arxiv,
            locations=locs,
        )
    return assembled, warnings


async def _run(args: argparse.Namespace) -> int:
    if not any((args.arxiv, args.doi, args.openalex, args.url, args.pdf)):
        print(
            "Error: supply at least one of --arxiv, --doi, --openalex, --url, or --pdf.",
            file=sys.stderr,
        )
        return 1

    needs_network = bool(args.arxiv or args.doi or args.openalex)
    try:
        settings = AuditSettings.from_env(require_proxy=needs_network)
        gate = VenueThesisGate.from_json(
            settings.venues_path,
            allow_workshops=bool(args.allow_workshops),
            allow_findings=bool(args.allow_findings),
        )
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

    pdf_pages: tuple[str, ...] = ()
    if args.pdf is not None:
        if not args.pdf.is_file():
            print(f"Error: PDF file not found: {args.pdf}", file=sys.stderr)
            return 1
        try:
            pdf_pages = gate.extract_pdf_first_pages(args.pdf, max_pages=3)
        except Exception as exc:
            print(f"Error reading PDF {args.pdf}: {exc}", file=sys.stderr)
            return 1

    warnings: list[str] = []
    if needs_network:
        try:
            work, warnings = await _resolve_online_work(
                settings=settings,
                arxiv_raw=args.arxiv,
                doi_raw=args.doi,
                openalex_raw=args.openalex,
                url_raw=args.url,
            )
        except PaperAuditError as exc:
            print(f"Gate resolution failed: {exc}", file=sys.stderr)
            return 1
    else:
        locs = (WorkLocation(landing_page_url=args.url),) if args.url else ()
        title = args.pdf.name if args.pdf else (args.url or "Local Candidate")
        work = WorkRecord(title=title, locations=locs)

    decision = gate.evaluate(
        work,
        pdf_pages_text=pdf_pages,
        raw_url=args.url,
        allow_workshops=bool(args.allow_workshops),
        allow_findings=bool(args.allow_findings),
    )

    payload = {
        "decision": asdict(decision),
        "work": asdict(work),
        "warnings": warnings,
    }
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)

    if decision.verdict is GateVerdict.ACCEPT_TOP_VENUE:
        return 0
    if decision.verdict is GateVerdict.REJECT_THESIS:
        return 3
    return 4


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
