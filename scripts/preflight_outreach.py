"""CLI entry point for the 4-Step Skepticism Filter and HITL Outreach Packet builder."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import NoReturn

from paper_audit.base import (
    AuthorContact,
    ContactLedger,
    FindingEvidence,
    InnocentCheckItem,
    InnocentCheckStatus,
    OutreachPacket,
    OutreachPolicyError,
    PaperAuditError,
    SeverityTier,
)
from paper_audit.outreach import OutreachBuilder


class _CliArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        sys.stderr.write(f"error: {message}\n")
        raise SystemExit(1)


def _require_str(mapping: Mapping[str, object], key: str, *, default: str | None = None) -> str:
    val = mapping.get(key)
    if val is None:
        if default is not None:
            return default
        raise ValueError(f"Missing required string field '{key}'")
    if not isinstance(val, str):
        raise ValueError(f"Field '{key}' must be a string")
    return val


def _optional_str(mapping: Mapping[str, object], key: str) -> str | None:
    val = mapping.get(key)
    if val is None:
        return None
    if not isinstance(val, str):
        raise ValueError(f"Field '{key}' must be a string or null")
    return val


def _optional_float(mapping: Mapping[str, object], key: str) -> float | None:
    val = mapping.get(key)
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Field '{key}' must be a number or null")
    return float(val)


def _require_int(mapping: Mapping[str, object], key: str) -> int:
    val = mapping.get(key)
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"Field '{key}' must be an integer")
    return val


def _str_tuple(mapping: Mapping[str, object], key: str) -> tuple[str, ...]:
    val = mapping.get(key)
    if val is None:
        return ()
    if not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
        raise ValueError(f"Field '{key}' must be a list of strings")
    items: list[str] = []
    for entry in val:
        if not isinstance(entry, str):
            raise ValueError(f"All items in '{key}' must be strings")
        items.append(entry)
    return tuple(items)


def _parse_innocent_checks(raw: object) -> tuple[InnocentCheckItem, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError("Field 'innocent_checks' must be a list of check objects")
    checks: list[InnocentCheckItem] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise ValueError(f"innocent_checks[{idx}] must be a JSON object")
        typed_map = {str(k): v for k, v in entry.items()}
        status_str = _require_str(typed_map, "status")
        checks.append(
            InnocentCheckItem(
                check_id=_require_str(typed_map, "check_id"),
                description=_require_str(typed_map, "description"),
                status=InnocentCheckStatus(status_str),
                evidence=_require_str(typed_map, "evidence", default=""),
            )
        )
    return tuple(checks)


def _parse_finding_evidence(payload: Mapping[str, object]) -> FindingEvidence:
    raw_sev = _require_str(
        payload,
        "requested_severity",
        default=SeverityTier.UNVERIFIED_HYPOTHESIS.value,
    )
    return FindingEvidence(
        paper_title=_require_str(payload, "paper_title"),
        canonical_venue=_require_str(payload, "canonical_venue"),
        publication_year=_require_int(payload, "publication_year"),
        repo_url=_require_str(payload, "repo_url"),
        commit_sha=_require_str(payload, "commit_sha"),
        paper_anchor=_require_str(payload, "paper_anchor"),
        code_anchor=_require_str(payload, "code_anchor"),
        paper_metric=_optional_float(payload, "paper_metric"),
        fair_baseline_metric=_optional_float(payload, "fair_baseline_metric"),
        observed_metric=_optional_float(payload, "observed_metric"),
        metric_name=_require_str(payload, "metric_name", default="metric"),
        host_boundary_tag=_require_str(payload, "host_boundary_tag", default="linux_nvidia_cuda"),
        innocent_checks=_parse_innocent_checks(payload.get("innocent_checks")),
        counter_experiment_summary=_optional_str(payload, "counter_experiment_summary"),
        requested_severity=SeverityTier(raw_sev),
        legacy_flag_name=_optional_str(payload, "legacy_flag_name"),
        sender_name=_require_str(payload, "sender_name", default="Reproduction Study Team"),
        sender_affiliation=_require_str(
            payload,
            "sender_affiliation",
            default="Independent Research Group",
        ),
        sender_contact=_require_str(payload, "sender_contact", default=""),
    )


def _parse_author_contacts(raw: object, field_name: str) -> tuple[AuthorContact, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ValueError(f"Field '{field_name}' must be a list of AuthorContact objects")
    contacts: list[AuthorContact] = []
    for idx, entry in enumerate(raw):
        if not isinstance(entry, Mapping):
            raise ValueError(f"{field_name}[{idx}] must be a JSON object")
        typed_map = {str(k): v for k, v in entry.items()}
        contacts.append(
            AuthorContact(
                name=_require_str(typed_map, "name"),
                roles=_str_tuple(typed_map, "roles"),
                email=_optional_str(typed_map, "email"),
                provenance=_require_str(typed_map, "provenance"),
                missing_reason=_optional_str(typed_map, "missing_reason"),
                orcid=_optional_str(typed_map, "orcid"),
            )
        )
    return tuple(contacts)


def _parse_contact_ledger(payload: Mapping[str, object]) -> ContactLedger:
    return ContactLedger(
        paper_id=_require_str(payload, "paper_id", default="unknown_paper"),
        first_authors=_parse_author_contacts(payload.get("first_authors"), "first_authors"),
        corresponding_authors=_parse_author_contacts(
            payload.get("corresponding_authors"),
            "corresponding_authors",
        ),
        unassigned_paper_emails=_str_tuple(payload, "unassigned_paper_emails"),
        repo_maintainer_contacts=_str_tuple(payload, "repo_maintainer_contacts"),
        extraction_trace=_str_tuple(payload, "extraction_trace"),
    )


def _serialize_packet(
    packet: OutreachPacket,
    written_files: Mapping[str, Path],
) -> dict[str, object]:
    return {
        "adjudicated_severity": packet.adjudicated_severity.value,
        "claim_impact_ratio": packet.claim_impact_ratio,
        "downgrade_reasons": list(packet.downgrade_reasons),
        "hitl_required": packet.hitl_required,
        "surgical_pr_generated": packet.surgical_pr_markdown is not None,
        "written_files": {name: str(path) for name, path in written_files.items()},
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = _CliArgumentParser(
        prog="preflight_outreach.py",
        description="Validate reproduction findings via the 4-Step Skepticism Filter and generate HITL-locked outreach drafts.",
    )
    parser.add_argument(
        "--finding-json",
        type=Path,
        required=True,
        help="Path to JSON file encoding FindingEvidence.",
    )
    parser.add_argument(
        "--contacts-json",
        type=Path,
        default=None,
        help="Path to JSON file encoding ContactLedger (or embed 'contacts' inside --finding-json).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Target directory for local HITL pre-flight drafts.",
    )
    return parser


async def _run_cli(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        finding_obj: object = json.loads(args.finding_json.read_text(encoding="utf-8"))
        if not isinstance(finding_obj, Mapping):
            raise ValueError("--finding-json root must be a JSON object")
        finding_map = {str(k): v for k, v in finding_obj.items()}

        if args.contacts_json is not None:
            contacts_obj: object = json.loads(args.contacts_json.read_text(encoding="utf-8"))
        else:
            contacts_obj = finding_map.get("contacts")
            if contacts_obj is None:
                raise ValueError("--contacts-json is required when 'contacts' is not embedded in --finding-json")

        if not isinstance(contacts_obj, Mapping):
            raise ValueError("ContactLedger payload must be a JSON object")
        contacts_map = {str(k): v for k, v in contacts_obj.items()}

        evidence = _parse_finding_evidence(finding_map)
        contacts = _parse_contact_ledger(contacts_map)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        sys.stderr.write(json.dumps({"error": f"Invalid input payload: {exc}"}, indent=2) + "\n")
        return 1

    builder = OutreachBuilder()
    try:
        packet = builder.build_packet(evidence, contacts)
    except OutreachPolicyError as exc:
        sys.stderr.write(
            json.dumps(
                {
                    "error_type": "OutreachPolicyError",
                    "error": str(exc),
                },
                indent=2,
            )
            + "\n"
        )
        return 6
    except (PaperAuditError, ValueError) as exc:
        sys.stderr.write(json.dumps({"error": str(exc)}, indent=2) + "\n")
        return 1

    try:
        written = await builder.write_packet(packet, args.output_dir)
        manifest_path = args.output_dir / "outreach_packet.json"
        written_with_manifest = {**written, "packet_manifest": manifest_path}
        manifest_json = json.dumps(_serialize_packet(packet, written_with_manifest), indent=2)
        manifest_path.write_text(manifest_json + "\n", encoding="utf-8")
    except OSError as exc:
        sys.stderr.write(json.dumps({"error": f"Failed to write outreach drafts: {exc}"}) + "\n")
        return 1

    sys.stdout.write(manifest_json + "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_run_cli(argv))


if __name__ == "__main__":
    raise SystemExit(main())
