"""CLI entrypoint for scholar disambiguation, venue audit, and related-paper graph."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

import httpx

from paper_audit.base import (
    AmbiguousAuthorError,
    ConfigurationError,
    EvaluatedWork,
    PaperAuditError,
    ScholarDossier,
)
from paper_audit.discovery import ScholarDiscoveryService
from paper_audit.gate import VenueThesisGate
from paper_audit.providers import (
    ArxivAtomClient,
    CrossrefClient,
    DataCiteClient,
    GitHubRepoClient,
    HuggingFaceClient,
    OpenAlexClient,
    SemanticScholarClient,
)
from paper_audit.settings import AuditSettings


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Disambiguate a scholar, audit all works against the top-venue and "
            "thesis gate, expand related works, and discover official code/checkpoints."
        )
    )
    parser.add_argument("--author", help="Scholar display name query (e.g. 'Wenwu Yang').")
    parser.add_argument(
        "--author-id",
        help="Explicit OpenAlex author ID (e.g. 'A5102009341') after disambiguation.",
    )
    parser.add_argument("--institution", help="Affiliation hint for homonym disambiguation.")
    parser.add_argument("--topic", help="Research topic hint for homonym disambiguation.")
    parser.add_argument("--orcid", help="ORCID hint for deterministic scholar lock.")
    parser.add_argument(
        "--related-limit",
        type=int,
        default=10,
        help="Maximum works per related axis (upstream, downstream, neighbors).",
    )
    parser.add_argument(
        "--enrich-artifacts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Discover official GitHub repositories and checkpoints for top works.",
    )
    parser.add_argument(
        "--artifact-limit",
        type=int,
        default=5,
        help="Maximum accepted top-venue works to enrich with code/checkpoint metadata.",
    )
    parser.add_argument("--output", type=Path, help="Path to write JSON dossier output.")
    parser.add_argument(
        "--markdown-output",
        type=Path,
        help="Optional path to write a human-readable Markdown summary.",
    )
    return parser


def _render_work_table(items: tuple[EvaluatedWork, ...]) -> list[str]:
    if not items:
        return ["_None_"]
    lines = [
        "| Year | Venue / Verdict | Title | Official Repo | Checkpoints | Readiness |",
        "|---|---|---|---|---|---|",
    ]
    for ev in items:
        year = str(ev.work.publication_year or "-")
        venue = ev.gate.canonical_venue or ev.gate.verdict.value
        title = ev.work.title.replace("|", "\\|")
        repo = ev.artifacts.official_repo_url or "-"
        official_ckpts = sum(
            1 for c in ev.artifacts.checkpoints if c.authority == "official_checkpoint"
        )
        lines.append(
            f"| {year} | {venue} | {title} | {repo} | {official_ckpts} | {ev.readiness_score:.1f} |"
        )
    return lines


def _render_markdown(dossier: ScholarDossier) -> str:
    inst = ", ".join(dossier.author.institutions) or "Unspecified"
    lines = [
        f"# Scholar Dossier: {dossier.author.display_name} (`{dossier.author.openalex_id}`)",
        "",
        f"- **ORCID**: `{dossier.author.orcid or 'not_listed'}`",
        f"- **Institutions**: {inst}",
        f"- **Total Indexed Works Audited**: {len(dossier.authored_works)}",
        f"- **Accepted Top-Venue Main-Track Works**: {len(dossier.accepted_top_venue_works)}",
        f"- **Filtered Non-Top / Preprint / Thesis Works**: {len(dossier.rejected_works)}",
        "",
        "## Accepted Top-Venue Works (Ranked by Reproduction Readiness)",
        "",
        *_render_work_table(dossier.accepted_top_venue_works),
        "",
        "## Upstream Foundation Works",
        "",
        *_render_work_table(dossier.upstream_foundations),
        "",
        "## Downstream Follow-Up Works",
        "",
        *_render_work_table(dossier.downstream_followups),
        "",
        "## Related Neighbor Works",
        "",
        *_render_work_table(dossier.related_neighbors),
    ]
    if dossier.provider_warnings:
        lines.extend(["", "## Provider Warnings", ""])
        for warning in dossier.provider_warnings:
            lines.append(f"- {warning}")
    return "\n".join(lines) + "\n"


def _write_json(payload: MappingType, output_path: Path | None) -> None:
    serialized = json.dumps(payload, indent=2, ensure_ascii=False)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


MappingType = dict[str, object]


async def _run(args: argparse.Namespace) -> int:
    if not args.author and not args.author_id:
        print(
            "Error: either --author or --author-id must be supplied.",
            file=sys.stderr,
        )
        return 1

    try:
        settings = AuditSettings.from_env(require_proxy=True)
        gate = VenueThesisGate.from_json(settings.venues_path)
    except ConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 1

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
        service = ScholarDiscoveryService(
            openalex=openalex,
            gate=gate,
            huggingface=HuggingFaceClient(
                client=http,
                base_url=settings.huggingface_base_url,
                token=settings.hf_token,
            ),
            github=GitHubRepoClient(
                client=http,
                base_url=settings.github_api_base_url,
                token=settings.github_token,
            ),
            crossref=CrossrefClient(
                client=http,
                base_url=settings.crossref_base_url,
                contact_email=settings.contact_email,
                max_concurrency=settings.crossref_max_concurrency,
            ),
            datacite=DataCiteClient(
                client=http,
                base_url=settings.datacite_base_url,
            ),
            semantic_scholar=SemanticScholarClient(
                client=http,
                base_url=settings.semantic_scholar_base_url,
                api_key=settings.semantic_scholar_api_key,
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
        )
        try:
            dossier = await service.build_scholar_dossier(
                author_query=args.author,
                author_id=args.author_id,
                institution_hint=args.institution,
                topic_hint=args.topic,
                orcid_hint=args.orcid,
                related_limit=max(args.related_limit, 0),
                enrich_artifacts=bool(args.enrich_artifacts),
                artifact_limit=max(args.artifact_limit, 1),
            )
        except AmbiguousAuthorError as exc:
            ambiguous_payload: dict[str, object] = {
                "status": "ambiguous_author",
                "message": str(exc),
                "candidates": [asdict(c) for c in exc.candidates],
            }
            _write_json(ambiguous_payload, args.output)
            return 2
        except PaperAuditError as exc:
            print(f"Discovery failed: {exc}", file=sys.stderr)
            return 1

    payload = asdict(dossier)
    _write_json(payload, args.output)
    if args.markdown_output is not None:
        args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_output.write_text(_render_markdown(dossier), encoding="utf-8")
    return 0


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    raise SystemExit(asyncio.run(_run(args)))


if __name__ == "__main__":
    main()
