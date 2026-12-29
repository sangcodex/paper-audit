"""4-Step Reasonable Skepticism Filter and HITL Outreach Packet Builder.

Enforces epistemic hygiene, blocks defamatory language, validates dual
First + Corresponding Author recipient ledgers without hallucinated emails,
auto-downgrades incomplete or hardware-unaligned claims to
``SeverityTier.UNVERIFIED_HYPOTHESIS``, suppresses premature Pull Request
drafts, and renders local Human-in-the-Loop (HITL) pre-flight drafts.
"""

from __future__ import annotations

import asyncio
from collections.abc import Sequence
from pathlib import Path
import re

from paper_audit.base import (
    AuthorContact,
    ContactLedger,
    FindingEvidence,
    InnocentCheckItem,
    InnocentCheckStatus,
    OutreachPacket,
    OutreachPolicyError,
    SeverityTier,
)

_UNVERIFIED_EMAIL_MARKER = "[UNVERIFIED \u2014 NOT PUBLISHED IN PRIMARY SOURCES]"
_BANNED_ENGLISH_PATTERN = re.compile(
    r"(?:"
    r"\bfraud\b"
    r"|\bfraudulent\b"
    r"|\bfake\b"
    r"|\bfabricated\b"
    r"|\bfabrication\b"
    r"|\bcheating\b"
    r"|\bacademic\s+misconduct\b"
    r"|\bmalicious\s+tampering\b"
    r")",
    re.IGNORECASE,
)
_BANNED_UNICODE_PHRASES: tuple[tuple[str, str], ...] = (
    ("\u9020\u5047", "Chinese defamatory term for data fabrication"),
    ("\u5b66\u672f\u4e0d\u7aef", "Chinese defamatory term for academic misconduct"),
    ("\u6b3a\u8bc8", "Chinese defamatory term for fraud"),
    ("\u9524\u6b7b", "Chinese accusatory slang for proving misconduct"),
    ("\u6076\u610f\u7be1\u6539", "Chinese defamatory term for malicious tampering"),
)
_PLACEHOLDER_DOMAINS = frozenset(
    {
        "example.com",
        "example.org",
        "example.net",
        "example.edu",
        "i1.org",
        "i2.org",
        "university.edu",
        "univ.edu",
        "school.edu",
        "domain.com",
        "yourdomain.com",
        "email.com",
        "localhost",
        "localhost.invalid",
        "users.noreply.github.com",
    }
)
_PLACEHOLDER_LOCAL_PARTS = frozenset(
    {
        "firstauthor",
        "secondauthor",
        "thirdauthor",
        "correspondingauthor",
        "your_email",
        "youremail",
        "placeholder",
        "firstname.lastname",
    }
)
_FIRST_ROLE_TOKENS = frozenset({"first", "co-first", "co_first", "first_author"})
_CORRESPONDING_ROLE_TOKENS = frozenset(
    {"corresponding", "co-corresponding", "co_corresponding", "corresponding_author"}
)
_ASSERTED_DEFECT_TIERS = frozenset(
    {
        SeverityTier.MINOR_FLAW,
        SeverityTier.REPRODUCIBILITY_BLOCKER,
        SeverityTier.FATAL_DEFECT,
    }
)
_CPU_PROOF_KEYWORDS = ("cpu", "fp32", "static", "state_dict", "leakage", "temporal_dep")
_PROTOCOL_PROOF_KEYWORDS = (
    "protocol",
    "flag",
    "flip",
    "tta",
    "box",
    "config",
    "eval",
    "override",
    "requirements",
    "dependency",
)


def _scan_banned_terms(field_name: str, text: str | None) -> None:
    if not text:
        return
    eng_match = _BANNED_ENGLISH_PATTERN.search(text)
    if eng_match is not None:
        raise OutreachPolicyError(
            f"Banned defamatory or accusatory term '{eng_match.group(0)}' detected in {field_name}. "
            "Technical audits evaluate objective discrepancies only and never allege misconduct."
        )
    for phrase, label in _BANNED_UNICODE_PHRASES:
        if phrase in text:
            raise OutreachPolicyError(
                f"Banned accusatory phrase ({label}) detected in {field_name}. "
                "Technical audits evaluate objective discrepancies only and never allege misconduct."
            )


def _validate_email_address(email: str, *, context: str) -> str:
    cleaned = email.strip()
    if not cleaned:
        raise OutreachPolicyError(
            f"Empty string email in {context}; use None when no primary-source email exists."
        )
    if any(ch in cleaned for ch in ("[", "]", "<", ">", " ", "\t", "\n")):
        raise OutreachPolicyError(
            f"Rejected placeholder or bracketed email '{cleaned}' in {context}."
        )
    if cleaned.count("@") != 1:
        raise OutreachPolicyError(f"Malformed email address '{cleaned}' in {context}.")
    local_part, domain_part = cleaned.split("@", 1)
    local_lower = local_part.strip().lower()
    domain_lower = domain_part.strip().lower()
    if not local_lower or not domain_lower or "." not in domain_lower:
        raise OutreachPolicyError(f"Malformed email address '{cleaned}' in {context}.")
    if local_lower in _PLACEHOLDER_LOCAL_PARTS:
        raise OutreachPolicyError(
            f"Rejected template placeholder email local-part in '{cleaned}' ({context})."
        )
    if domain_lower in _PLACEHOLDER_DOMAINS or any(
        domain_lower.endswith(f".{bad}") for bad in _PLACEHOLDER_DOMAINS
    ):
        raise OutreachPolicyError(
            f"Rejected template/example email domain '{domain_lower}' in {context}."
        )
    return cleaned


def _validate_maintainer_contact(entry: str) -> str:
    cleaned = entry.strip()
    if "<" in cleaned and cleaned.endswith(">") and cleaned.index("<") > 0:
        display_part, bracket_part = cleaned.rsplit("<", 1)
        inner_email = bracket_part[:-1].strip()
        if display_part.strip():
            _validate_email_address(
                inner_email,
                context="ContactLedger.repo_maintainer_contacts",
            )
            return cleaned
    return _validate_email_address(cleaned, context="ContactLedger.repo_maintainer_contacts")
def _deduplicate_contacts(items: Sequence[AuthorContact]) -> tuple[AuthorContact, ...]:
    seen: set[tuple[str, str | None]] = set()
    ordered: list[AuthorContact] = []
    for item in items:
        key = (item.name.strip().lower(), item.email.strip().lower() if item.email else None)
        if key not in seen:
            seen.add(key)
            ordered.append(item)
    return tuple(ordered)


def _has_completed_no_cuda_proof(
    checks: Sequence[InnocentCheckItem],
    counter_summary: str | None,
) -> bool:
    if not checks or not counter_summary or not counter_summary.strip():
        return False
    if any(
        item.status in {InnocentCheckStatus.PENDING, InnocentCheckStatus.BLOCKED_BY_HARDWARE}
        for item in checks
    ):
        return False

    has_cpu_check = False
    has_protocol_check = False
    for item in checks:
        if item.status is not InnocentCheckStatus.RULED_OUT:
            continue
        blob = f"{item.check_id} {item.description} {item.evidence}".lower()
        if any(token in blob for token in _CPU_PROOF_KEYWORDS):
            has_cpu_check = True
        if any(token in blob for token in _PROTOCOL_PROOF_KEYWORDS):
            has_protocol_check = True
    return has_cpu_check and has_protocol_check


def _format_metric(value: float | None, metric_name: str) -> str:
    if value is None:
        return "N/A"
    return f"{value:.4g} {metric_name}".strip()


def _assert_no_prechecked_boxes(text: str | None) -> None:
    if text is not None and re.search(r"-\s*\[[xX]\]", text):
        raise AssertionError("Generated outreach draft must never contain pre-checked '- [x]' items")


class OutreachBuilder:
    """Validate reproduction findings and render HITL-gated outreach drafts.

    Applies the 4-Step Reasonable Skepticism Filter to ``FindingEvidence`` and
    ``ContactLedger``, blocking defamatory language and placeholder emails,
    auto-downgrading unverified or hardware-blocked discrepancies, and
    producing review-only drafts for GitHub and dual-author academic email.

    Example::

        from paper_audit.base import (
            AuthorContact,
            ContactLedger,
            FindingEvidence,
            InnocentCheckItem,
            InnocentCheckStatus,
            SeverityTier,
        )
        from paper_audit.outreach import OutreachBuilder

        evidence = FindingEvidence(
            paper_title="Dynamic Spatial-Temporal Attention for Pose Estimation",
            canonical_venue="CVPR",
            publication_year=2024,
            repo_url="https://github.com/zgspose/DSTA",
            commit_sha="a1b2c3d4",
            paper_anchor="Table 1, Row 8: 76.2 AP on COCO val2017",
            code_anchor="configs/coco_256x192.yaml#L18",
            host_boundary_tag="macos_arm64_no_cuda",
            innocent_checks=(
                InnocentCheckItem(
                    check_id="hw_mps",
                    description="CPU FP32 cross-check on subset",
                    status=InnocentCheckStatus.PENDING,
                    evidence="Only evaluated on Apple MPS so far",
                ),
            ),
            requested_severity=SeverityTier.REPRODUCIBILITY_BLOCKER,
        )
        contacts = ContactLedger(
            paper_id="2403.19926",
            first_authors=(
                AuthorContact(
                    name="Jijie He",
                    roles=("first",),
                    email=None,
                    provenance="arXiv 2403.19926 TeX header",
                ),
            ),
            corresponding_authors=(
                AuthorContact(
                    name="Wenwu Yang",
                    roles=("corresponding",),
                    email="wwyang@zjgsu.edu.cn",
                    provenance="arXiv 2403.19926 main.tex footnote",
                ),
            ),
        )
        packet = OutreachBuilder().build_packet(evidence, contacts)
        assert packet.adjudicated_severity is SeverityTier.UNVERIFIED_HYPOTHESIS
        assert packet.surgical_pr_markdown is None
    """

    def __init__(self, *, require_hitl_confirmation: bool = True) -> None:
        if not require_hitl_confirmation:
            raise ValueError("OutreachBuilder requires HITL confirmation to remain enabled")
        self._require_hitl_confirmation = require_hitl_confirmation

    def build_packet(
        self,
        evidence: FindingEvidence,
        contacts: ContactLedger,
    ) -> OutreachPacket:
        """Validate ``evidence`` and ``contacts`` and build a HITL outreach packet."""
        self._validate_evidence_fields(evidence)
        first_authors, corresponding_authors = self._validate_contacts(contacts)

        claim_impact_ratio = self._compute_claim_impact_ratio(evidence)
        adjudicated, downgrade_reasons = self._adjudicate_severity(evidence)

        github_issue_md = self._render_github_issue(
            evidence=evidence,
            adjudicated=adjudicated,
            claim_impact_ratio=claim_impact_ratio,
        )
        surgical_pr_md = self._render_surgical_pr(
            evidence=evidence,
            adjudicated=adjudicated,
        )
        email_text = self._render_academic_email(
            evidence=evidence,
            first_authors=first_authors,
            corresponding_authors=corresponding_authors,
            adjudicated=adjudicated,
            claim_impact_ratio=claim_impact_ratio,
        )
        summary_md = self._render_preflight_summary(
            evidence=evidence,
            first_authors=first_authors,
            corresponding_authors=corresponding_authors,
            adjudicated=adjudicated,
            claim_impact_ratio=claim_impact_ratio,
            downgrade_reasons=downgrade_reasons,
            has_pr_draft=surgical_pr_md is not None,
        )

        for draft in (github_issue_md, surgical_pr_md, email_text, summary_md):
            _assert_no_prechecked_boxes(draft)

        return OutreachPacket(
            adjudicated_severity=adjudicated,
            claim_impact_ratio=claim_impact_ratio,
            downgrade_reasons=downgrade_reasons,
            hitl_required=self._require_hitl_confirmation,
            github_issue_markdown=github_issue_md,
            surgical_pr_markdown=surgical_pr_md,
            academic_email_text=email_text,
            preflight_summary_markdown=summary_md,
        )

    async def write_packet(
        self,
        packet: OutreachPacket,
        output_dir: Path,
    ) -> dict[str, Path]:
        """Persist local HITL drafts under ``output_dir`` without transmitting anything."""
        return await asyncio.to_thread(self._write_packet_sync, packet, output_dir)

    @staticmethod
    def _write_packet_sync(packet: OutreachPacket, output_dir: Path) -> dict[str, Path]:
        output_dir.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}

        summary_path = output_dir / "preflight_summary.md"
        summary_path.write_text(packet.preflight_summary_markdown, encoding="utf-8")
        written["preflight_summary"] = summary_path

        issue_path = output_dir / "github_issue.md"
        issue_path.write_text(packet.github_issue_markdown, encoding="utf-8")
        written["github_issue"] = issue_path

        email_path = output_dir / "academic_email.txt"
        email_path.write_text(packet.academic_email_text, encoding="utf-8")
        written["academic_email"] = email_path

        if packet.surgical_pr_markdown is not None:
            pr_path = output_dir / "surgical_pr.md"
            pr_path.write_text(packet.surgical_pr_markdown, encoding="utf-8")
            written["surgical_pr"] = pr_path

        return written

    def _validate_evidence_fields(self, evidence: FindingEvidence) -> None:
        required_anchors = (
            ("paper_title", evidence.paper_title),
            ("canonical_venue", evidence.canonical_venue),
            ("repo_url", evidence.repo_url),
            ("commit_sha", evidence.commit_sha),
            ("paper_anchor", evidence.paper_anchor),
            ("code_anchor", evidence.code_anchor),
        )
        for field_name, val in required_anchors:
            if not val or not val.strip():
                raise OutreachPolicyError(
                    f"FindingEvidence.{field_name} is required for Step 1 paper-to-code anchoring."
                )

        text_fields = (
            ("paper_title", evidence.paper_title),
            ("canonical_venue", evidence.canonical_venue),
            ("repo_url", evidence.repo_url),
            ("commit_sha", evidence.commit_sha),
            ("paper_anchor", evidence.paper_anchor),
            ("code_anchor", evidence.code_anchor),
            ("metric_name", evidence.metric_name),
            ("host_boundary_tag", evidence.host_boundary_tag),
            ("counter_experiment_summary", evidence.counter_experiment_summary),
            ("legacy_flag_name", evidence.legacy_flag_name),
            ("sender_name", evidence.sender_name),
            ("sender_affiliation", evidence.sender_affiliation),
            ("sender_contact", evidence.sender_contact),
        )
        for field_name, val in text_fields:
            _scan_banned_terms(f"FindingEvidence.{field_name}", val)

        for idx, check in enumerate(evidence.innocent_checks):
            _scan_banned_terms(f"innocent_checks[{idx}].check_id", check.check_id)
            _scan_banned_terms(f"innocent_checks[{idx}].description", check.description)
            _scan_banned_terms(f"innocent_checks[{idx}].evidence", check.evidence)

    def _validate_contacts(
        self,
        contacts: ContactLedger,
    ) -> tuple[tuple[AuthorContact, ...], tuple[AuthorContact, ...]]:
        _scan_banned_terms("ContactLedger.paper_id", contacts.paper_id)
        for trace_idx, trace_item in enumerate(contacts.extraction_trace):
            _scan_banned_terms(f"ContactLedger.extraction_trace[{trace_idx}]", trace_item)

        first_pool: list[AuthorContact] = list(contacts.first_authors)
        corr_pool: list[AuthorContact] = list(contacts.corresponding_authors)

        for author in contacts.corresponding_authors:
            role_tokens = {r.strip().lower() for r in author.roles}
            if role_tokens & _FIRST_ROLE_TOKENS:
                first_pool.append(author)
        for author in contacts.first_authors:
            role_tokens = {r.strip().lower() for r in author.roles}
            if role_tokens & _CORRESPONDING_ROLE_TOKENS:
                corr_pool.append(author)

        effective_first = _deduplicate_contacts(first_pool)
        effective_corr = _deduplicate_contacts(corr_pool)

        if not effective_first:
            raise OutreachPolicyError(
                "ContactLedger must include at least one First Author record."
            )
        if not effective_corr:
            raise OutreachPolicyError(
                "ContactLedger must include at least one Corresponding Author record."
            )

        for label, group in (
            ("first_authors", effective_first),
            ("corresponding_authors", effective_corr),
        ):
            for author in group:
                if not author.name or not author.name.strip():
                    raise OutreachPolicyError(f"AuthorContact.name must be non-empty in {label}.")
                if not author.provenance or not author.provenance.strip():
                    raise OutreachPolicyError(
                        f"AuthorContact.provenance is required for '{author.name}' in {label}."
                    )
                _scan_banned_terms(f"{label}[{author.name}].provenance", author.provenance)
                _scan_banned_terms(f"{label}[{author.name}].missing_reason", author.missing_reason)
                if author.email is not None:
                    _validate_email_address(author.email, context=f"{label}[{author.name}]")

        for extra_email in contacts.unassigned_paper_emails:
            _validate_email_address(extra_email, context="ContactLedger.unassigned_paper_emails")
        for maintainer_entry in contacts.repo_maintainer_contacts:
            _validate_maintainer_contact(maintainer_entry)

        return (effective_first, effective_corr)

    @staticmethod
    def _compute_claim_impact_ratio(evidence: FindingEvidence) -> float | None:
        if (
            evidence.paper_metric is None
            or evidence.observed_metric is None
            or evidence.fair_baseline_metric is None
        ):
            return None
        denom = abs(evidence.paper_metric - evidence.fair_baseline_metric)
        if denom <= 0.0:
            return None
        return abs(evidence.paper_metric - evidence.observed_metric) / denom

    @staticmethod
    def _adjudicate_severity(
        evidence: FindingEvidence,
    ) -> tuple[SeverityTier, tuple[str, ...]]:
        reasons: list[str] = []

        if not evidence.innocent_checks and evidence.requested_severity in _ASSERTED_DEFECT_TIERS:
            reasons.append(
                "Step 2 innocent explanation checklist is empty; cannot assert a defect before ruling out benign causes."
            )

        for item in evidence.innocent_checks:
            if item.status in {
                InnocentCheckStatus.PENDING,
                InnocentCheckStatus.BLOCKED_BY_HARDWARE,
            }:
                reasons.append(
                    f"Step 2 check '{item.check_id}' is {item.status.value}: {item.description}"
                )

        if evidence.host_boundary_tag.strip().lower().endswith("no_cuda"):
            if not _has_completed_no_cuda_proof(
                evidence.innocent_checks,
                evidence.counter_experiment_summary,
            ):
                reasons.append(
                    f"Host boundary '{evidence.host_boundary_tag}' has no NVIDIA CUDA device and lacks a completed CPU FP32 + protocol alignment proof."
                )

        if evidence.requested_severity in _ASSERTED_DEFECT_TIERS and (
            evidence.counter_experiment_summary is None
            or not evidence.counter_experiment_summary.strip()
        ):
            reasons.append(
                f"Step 3 controlled counter-experiment summary is required before claiming '{evidence.requested_severity.value}'."
            )

        if reasons:
            return (SeverityTier.UNVERIFIED_HYPOTHESIS, tuple(reasons))

        return (evidence.requested_severity, ())

    def _render_github_issue(
        self,
        *,
        evidence: FindingEvidence,
        adjudicated: SeverityTier,
        claim_impact_ratio: float | None,
    ) -> str:
        short_sha = evidence.commit_sha[:8]
        paper_val = _format_metric(evidence.paper_metric, evidence.metric_name)
        obs_val = _format_metric(evidence.observed_metric, evidence.metric_name)
        venue_tag = f"{evidence.canonical_venue} {evidence.publication_year}"

        if adjudicated in {
            SeverityTier.UNVERIFIED_HYPOTHESIS,
            SeverityTier.REPRODUCIBILITY_BLOCKER,
            SeverityTier.VERIFIED_NOISE,
        }:
            check_lines = (
                "\n".join(
                    f"- `{item.check_id}` ({item.status.value}): {item.description} -- {item.evidence}"
                    for item in evidence.innocent_checks
                )
                or "- Initial environment and protocol configuration audit recorded locally."
            )
            return (
                f"Title: [Reproducibility Inquiry] Clarifying evaluation protocol / configuration for "
                f"{evidence.paper_anchor} ({venue_tag})\n\n"
                f"### Context\n"
                f"Thank you for releasing the implementation for **\"{evidence.paper_title}\"** ({venue_tag}). "
                f"We are conducting a reproduction study referencing `{evidence.repo_url}` at commit `{short_sha}`.\n\n"
                f"### Current Observation Summary\n"
                f"| Paper Anchor | Paper Reported | Local Observed | Commit SHA | Host Boundary |\n"
                f"| :--- | :---: | :---: | :---: | :--- |\n"
                f"| {evidence.paper_anchor} | `{paper_val}` | `{obs_val}` | `{short_sha}` | `{evidence.host_boundary_tag}` |\n\n"
                f"### Paper & Code Reference\n"
                f"- **Paper Reference**: {evidence.paper_anchor}\n"
                f"- **Code Reference**: `{evidence.code_anchor}`\n\n"
                f"### Checks Performed So Far\n"
                f"{check_lines}\n\n"
                f"### Clarification Questions\n"
                f"1. Could you confirm whether additional evaluation flags, preprocessing steps, or configuration overrides "
                f"apply to `{evidence.code_anchor}` when reproducing {evidence.paper_anchor}?\n"
                f"2. If a reference evaluation log or environment lockfile is available, could you share a pointer so we can align our setup accurately?\n\n"
                f"Thank you very much for your time and open-source contribution.\n"
            )

        ratio_line = (
            f"- **Quantified Claim Impact Ratio**: `{claim_impact_ratio:.3f}`\n"
            if claim_impact_ratio is not None
            else ""
        )
        counter_text = (
            evidence.counter_experiment_summary.strip()
            if evidence.counter_experiment_summary
            else "Controlled single-variable comparison recorded."
        )
        return (
            f"Title: [Paper-Code Question] Behavior at `{evidence.code_anchor}` vs. {evidence.paper_anchor}\n\n"
            f"### Summary\n"
            f"While tracing **{evidence.paper_anchor}** of **\"{evidence.paper_title}\"** ({venue_tag}) "
            f"against `{evidence.repo_url}` (commit `{short_sha}`), we observed an implementation difference "
            f"at `{evidence.code_anchor}`.\n\n"
            f"### Paper Anchor vs. Code Path\n"
            f"- **Paper**: {evidence.paper_anchor}\n"
            f"- **Code (`{short_sha}`)**: `{evidence.code_anchor}`\n"
            f"- **Host Boundary**: `{evidence.host_boundary_tag}`\n\n"
            f"### Controlled Single-Variable Diagnostic\n"
            f"- **Paper Reported**: `{paper_val}`\n"
            f"- **Observed Under Official Commit**: `{obs_val}`\n"
            f"- **Counter-Experiment**: {counter_text}\n"
            f"{ratio_line}\n"
            f"### Pre-Submission Verification Checklist\n"
            f"- [ ] Confirm no open or closed issue in `{evidence.repo_url}` already documents this behavior.\n"
            f"- [ ] Attach minimal reproducible script and exact environment manifest.\n\n"
            f"Could you let us know whether this behavior at `{evidence.code_anchor}` is an intentional configuration choice "
            f"or an unintended discrepancy? If helpful, we can provide a backward-compatible patch preserving legacy behavior.\n"
        )

    def _render_surgical_pr(
        self,
        *,
        evidence: FindingEvidence,
        adjudicated: SeverityTier,
    ) -> str | None:
        if adjudicated in {
            SeverityTier.UNVERIFIED_HYPOTHESIS,
            SeverityTier.VERIFIED_NOISE,
        }:
            return None
        if (
            adjudicated is SeverityTier.REPRODUCIBILITY_BLOCKER
            and evidence.legacy_flag_name is None
        ):
            return None

        legacy_flag = evidence.legacy_flag_name or "--legacy-paper-behavior"
        if not legacy_flag.startswith("--"):
            legacy_flag = f"--{legacy_flag.lstrip('-')}"

        short_sha = evidence.commit_sha[:8]
        paper_val = _format_metric(evidence.paper_metric, evidence.metric_name)
        obs_val = _format_metric(evidence.observed_metric, evidence.metric_name)
        counter_text = (
            evidence.counter_experiment_summary.strip()
            if evidence.counter_experiment_summary
            else "Controlled single-variable intervention."
        )

        return (
            f"Title: Align `{evidence.code_anchor}` with {evidence.paper_anchor} (preserving `{legacy_flag}`)\n\n"
            f"### Motivation\n"
            f"Aligns `{evidence.code_anchor}` (commit `{short_sha}`) with **{evidence.paper_anchor}** "
            f"in **\"{evidence.paper_title}\"** ({evidence.canonical_venue} {evidence.publication_year}).\n\n"
            f"### Surgical Change Summary\n"
            f"- Restricts diff strictly to `{evidence.code_anchor}` with zero unrelated formatting or refactoring.\n"
            f"- Preserves historical checkpoint reproduction when `{legacy_flag}` is passed.\n"
            f"- Controlled diagnostic summary: {counter_text}\n\n"
            f"### Regression Proof Table\n"
            f"| Mode | Commit / Flag | `{evidence.metric_name}` | Notes |\n"
            f"| :--- | :--- | :---: | :--- |\n"
            f"| Baseline (`{short_sha}`) | default | `{obs_val}` | Unmodified upstream behavior |\n"
            f"| Aligned (Paper Target) | aligned default | `{paper_val}` | Target paper specification |\n"
            f"| Legacy Compatibility | `{legacy_flag}` | `{obs_val}` | Preserves historical behavior |\n\n"
            f"### Author & Maintainer Review Checklist (Human Verification Required)\n"
            f"- [ ] Run unit tests and confirm zero regressions across unaffected modules.\n"
            f"- [ ] Verify `{legacy_flag}` reproduces unmodified commit `{short_sha}` outputs identically.\n"
            f"- [ ] Confirm surgical diff modifies only lines required for `{evidence.code_anchor}`.\n"
        )

    def _render_academic_email(
        self,
        *,
        evidence: FindingEvidence,
        first_authors: Sequence[AuthorContact],
        corresponding_authors: Sequence[AuthorContact],
        adjudicated: SeverityTier,
        claim_impact_ratio: float | None,
    ) -> str:
        joint_recipients = _deduplicate_contacts((*corresponding_authors, *first_authors))
        verified_to_entries = [
            f"{author.name.strip()} <{author.email}>"
            for author in joint_recipients
            if author.email is not None
        ]
        unverified_authors = [
            author.name.strip() for author in joint_recipients if author.email is None
        ]

        to_header = (
            ", ".join(verified_to_entries)
            if verified_to_entries
            else f"{_UNVERIFIED_EMAIL_MARKER} (manual institutional lookup required before sending)"
        )

        corr_names = [a.name.strip() for a in corresponding_authors]
        first_names = [a.name.strip() for a in first_authors if a.name.strip() not in corr_names]
        if first_names:
            salutation = (
                f"Dear Prof./Dr. {', '.join(corr_names)} and {', '.join(first_names)},"
            )
        else:
            salutation = f"Dear Prof./Dr. {', '.join(corr_names)},"

        provenance_lines = []
        for author in joint_recipients:
            email_display = author.email if author.email is not None else _UNVERIFIED_EMAIL_MARKER
            roles_display = "/".join(author.roles) if author.roles else "author"
            provenance_lines.append(
                f"  - {author.name.strip()} ({roles_display}): {email_display} [Source: {author.provenance}]"
            )
        provenance_block = "\n".join(provenance_lines)

        forwarding_paragraph = ""
        if unverified_authors and verified_to_entries:
            missing_names = ", ".join(unverified_authors)
            forwarding_paragraph = (
                f"\nNote on recipient addressing: We could not locate a published primary-source email "
                f"address for {missing_names} ({_UNVERIFIED_EMAIL_MARKER}). We would be grateful if you "
                f"could copy or forward this inquiry to them so both first and corresponding authors are included.\n"
            )

        short_sha = evidence.commit_sha[:8]
        venue_tag = f"{evidence.canonical_venue} {evidence.publication_year}"
        paper_val = _format_metric(evidence.paper_metric, evidence.metric_name)
        obs_val = _format_metric(evidence.observed_metric, evidence.metric_name)
        counter_line = (
            f"Controlled diagnostic note: {evidence.counter_experiment_summary.strip()}\n"
            if evidence.counter_experiment_summary
            else ""
        )
        impact_line = (
            f"Relative claim-margin ratio observed: {claim_impact_ratio:.3f}\n"
            if claim_impact_ratio is not None
            else ""
        )
        contact_footer = f"\n{evidence.sender_contact.strip()}" if evidence.sender_contact.strip() else ""

        return (
            f"Subject: Technical inquiry regarding reproduction of \"{evidence.paper_title}\" ({venue_tag})\n"
            f"To: {to_header}\n"
            f"Recipient Provenance Ledger:\n"
            f"{provenance_block}\n\n"
            f"{salutation}\n\n"
            f"I hope this email finds you well.\n\n"
            f"My name is {evidence.sender_name}, affiliated with {evidence.sender_affiliation}. "
            f"We have been studying your {venue_tag} paper, \"{evidence.paper_title},\" and are conducting "
            f"a systematic reproduction using your repository ({evidence.repo_url}, commit {short_sha}).\n"
            f"{forwarding_paragraph}\n"
            f"We are writing to respectfully clarify a technical detail regarding {evidence.paper_anchor} "
            f"and `{evidence.code_anchor}` (current internal status: {adjudicated.value}):\n\n"
            f"--------------------------------------------------------------------------------\n"
            f"Paper Anchor      : {evidence.paper_anchor}\n"
            f"Code Anchor       : {evidence.code_anchor} (commit {short_sha})\n"
            f"Paper Reported    : {paper_val}\n"
            f"Local Observed    : {obs_val}\n"
            f"Host Boundary     : {evidence.host_boundary_tag}\n"
            f"--------------------------------------------------------------------------------\n"
            f"{counter_line}"
            f"{impact_line}\n"
            f"Specifically, we would greatly appreciate your guidance on:\n"
            f"1. Which runtime configuration flags, evaluation switches, or checkpoint export settings "
            f"were active when producing {evidence.paper_anchor}?\n"
            f"2. Whether the behavior at `{evidence.code_anchor}` reflects an intended implementation "
            f"choice or requires an additional flag during evaluation/training?\n\n"
            f"We are happy to share our full environment lockfile and minimal reproduction commands, "
            f"and we will gladly incorporate any clarification or official update into our notes.\n\n"
            f"Thank you very much for your time and contributions to open research.\n\n"
            f"Sincerely,\n\n"
            f"{evidence.sender_name}\n"
            f"{evidence.sender_affiliation}{contact_footer}\n"
        )

    def _render_preflight_summary(
        self,
        *,
        evidence: FindingEvidence,
        first_authors: Sequence[AuthorContact],
        corresponding_authors: Sequence[AuthorContact],
        adjudicated: SeverityTier,
        claim_impact_ratio: float | None,
        downgrade_reasons: Sequence[str],
        has_pr_draft: bool,
    ) -> str:
        checks_rows = (
            "\n".join(
                f"| `{c.check_id}` | `{c.status.value}` | {c.description} | {c.evidence} |"
                for c in evidence.innocent_checks
            )
            or "| `(none)` | `pending` | No innocent explanation checks supplied | N/A |"
        )
        downgrade_block = (
            "\n".join(f"- {reason}" for reason in downgrade_reasons)
            if downgrade_reasons
            else "- None (all 4 verification steps satisfied for adjudicated tier)."
        )
        joint_recipients = _deduplicate_contacts((*corresponding_authors, *first_authors))
        recipient_rows = "\n".join(
            f"| {a.name.strip()} | {', '.join(a.roles) or 'author'} | "
            f"`{a.email if a.email is not None else _UNVERIFIED_EMAIL_MARKER}` | {a.provenance} |"
            for a in joint_recipients
        )
        ratio_text = f"{claim_impact_ratio:.3f}" if claim_impact_ratio is not None else "N/A"
        pr_status = "Generated (`surgical_pr.md`)" if has_pr_draft else "Suppressed (`None`)"

        return (
            f"# Pre-Flight Outbound Review Packet (HITL Gate Locked)\n\n"
            f"> [!IMPORTANT]\n"
            f"> **HUMAN-IN-THE-LOOP (HITL) OUTBOUND GATE ACTIVE**: No GitHub Issue, Pull Request, "
            f"or Academic Email has been sent or posted. Automated outbound transmission is disabled. "
            f"Review every factual anchor below and manually approve each external action.\n\n"
            f"## 1. Severity Adjudication Summary\n\n"
            f"- **Paper**: {evidence.paper_title} ({evidence.canonical_venue} {evidence.publication_year})\n"
            f"- **Repository & Commit**: `{evidence.repo_url}` @ `{evidence.commit_sha}`\n"
            f"- **Host Boundary Tag**: `{evidence.host_boundary_tag}`\n"
            f"- **Requested Severity**: `{evidence.requested_severity.value}`\n"
            f"- **Adjudicated Severity**: `{adjudicated.value}`\n"
            f"- **Claim Impact Ratio**: `{ratio_text}`\n"
            f"- **Surgical PR Draft**: {pr_status}\n\n"
            f"### Auto-Downgrade / Gate Notes\n"
            f"{downgrade_block}\n\n"
            f"## 2. Four-Step Verification Filter Trail\n\n"
            f"- **Step 1 Paper Anchor**: {evidence.paper_anchor}\n"
            f"- **Step 1 Code Anchor**: `{evidence.code_anchor}`\n"
            f"- **Step 3 Counter-Experiment**: {evidence.counter_experiment_summary or 'Not completed'}\n\n"
            f"### Step 2 Innocent Explanation Exhaustion Table\n\n"
            f"| Check ID | Status | Description | Audit Evidence |\n"
            f"| :--- | :---: | :--- | :--- |\n"
            f"{checks_rows}\n\n"
            f"## 3. Dual-Recipient Contact & Provenance Ledger\n\n"
            f"| Author Name | Role(s) | Verified Email or Status | Primary Source Provenance |\n"
            f"| :--- | :--- | :--- | :--- |\n"
            f"{recipient_rows}\n\n"
            f"## 4. Mandatory Human Pre-Send Checklist\n\n"
            f"- [ ] Verify commit SHA `{evidence.commit_sha[:8]}` and line numbers in `{evidence.code_anchor}` against upstream HEAD.\n"
            f"- [ ] Confirm both First Author and Corresponding Author addresses before sending any email.\n"
            f"- [ ] Search open and closed GitHub Issues/PRs in `{evidence.repo_url}` for prior author clarifications.\n"
            f"- [ ] Explicitly authorize which single draft (if any) may be submitted externally.\n"
        )
