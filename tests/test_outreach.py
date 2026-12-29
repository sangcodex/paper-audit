"""Unit, epistemic policy boundary, and CLI exit-code tests for OutreachBuilder."""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys

import pytest

from paper_audit.base import (
    AuthorContact,
    ContactLedger,
    FindingEvidence,
    InnocentCheckItem,
    InnocentCheckStatus,
    OutreachPolicyError,
    SeverityTier,
)
from paper_audit.outreach import OutreachBuilder


def _sample_contacts(
    *,
    first_email: str | None = None,
    corr_email: str | None = "wwyang@zjgsu.edu.cn",
) -> ContactLedger:
    return ContactLedger(
        paper_id="2403.19926",
        first_authors=(
            AuthorContact(
                name="Jijie He",
                roles=("first",),
                email=first_email,
                provenance="arXiv 2403.19926 main.tex author block",
                missing_reason="Not listed in TeX or PDF" if first_email is None else None,
            ),
        ),
        corresponding_authors=(
            AuthorContact(
                name="Wenwu Yang",
                roles=("corresponding",),
                email=corr_email,
                provenance="arXiv 2403.19926 main.tex line 28 footnote",
            ),
        ),
    )


def _complete_checks() -> tuple[InnocentCheckItem, ...]:
    return (
        InnocentCheckItem(
            check_id="config_override",
            description="Verified child YAML and launch script CLI overrides",
            status=InnocentCheckStatus.RULED_OUT,
            evidence="Checked tools/dist_test.sh and configs/coco_256x192.yaml",
        ),
        InnocentCheckItem(
            check_id="eval_protocol_flags",
            description="Aligned detector bbox JSON, flip-test TTA, and UDP decoding",
            status=InnocentCheckStatus.RULED_OUT,
            evidence="Tested 2x2 grid of flip-test and GT vs detector boxes",
        ),
        InnocentCheckItem(
            check_id="hardware_backend_cpu_fp32",
            description="Verified numerical parity on reference backend and CPU FP32 subset",
            status=InnocentCheckStatus.RULED_OUT,
            evidence="Ran 1x A100 CUDA FP16 and CPU FP32 500-image cross-check",
        ),
    )


def _base_finding(
    *,
    code_anchor: str = "models/heads/pose_head.py#L142-L149",
    observed_metric: float | None = 72.4,
    host_boundary_tag: str = "macos_arm64_no_cuda",
    innocent_checks: tuple[InnocentCheckItem, ...] | None = None,
    counter_experiment_summary: str | None = None,
    requested_severity: SeverityTier = SeverityTier.FATAL_DEFECT,
    legacy_flag_name: str | None = "--legacy-mask-denom",
) -> FindingEvidence:
    resolved_checks = (
        innocent_checks
        if innocent_checks is not None
        else (
            InnocentCheckItem(
                check_id="cpu_fp32_crosscheck",
                description="Run pure CPU FP32 evaluation to rule out Apple MPS grid_sample drift",
                status=InnocentCheckStatus.PENDING,
                evidence="Only evaluated on Apple M2 Ultra MPS backend so far",
            ),
        )
    )
    return FindingEvidence(
        paper_title="Dynamic Spatial-Temporal Attention for 3D Human Pose Estimation",
        canonical_venue="CVPR",
        publication_year=2024,
        repo_url="https://github.com/zgspose/DSTA",
        commit_sha="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
        paper_anchor="Table 1, Row 8 (COCO val2017: 76.2 AP)",
        code_anchor=code_anchor,
        paper_metric=76.2,
        fair_baseline_metric=74.8,
        observed_metric=observed_metric,
        metric_name="AP",
        host_boundary_tag=host_boundary_tag,
        innocent_checks=resolved_checks,
        counter_experiment_summary=counter_experiment_summary,
        requested_severity=requested_severity,
        legacy_flag_name=legacy_flag_name,
        sender_name="Reproducibility Study Group",
        sender_affiliation="Open Science Lab",
        sender_contact="https://github.com/open-science-lab",
    )


@pytest.mark.parametrize(
    "banned_snippet",
    [
        "This proves fatal data fraud in Table 1",
        "Suspected academic misconduct in evaluation script",
        "Numbers appear fabricated across seeds",
        "Authors posted fake results",
        "Evidence of \u9020\u5047 in validation loader",
        "Confirmed \u5b66\u672f\u4e0d\u7aef and \u9524\u6b7b",
    ],
)
def test_banned_defamatory_terms_rejected_with_policy_error(banned_snippet: str) -> None:
    builder = OutreachBuilder()
    evidence = _base_finding(counter_experiment_summary=banned_snippet)
    with pytest.raises(OutreachPolicyError, match="Banned"):
        builder.build_packet(evidence, _sample_contacts())


def test_technical_fake_quantize_identifier_is_not_false_positive() -> None:
    builder = OutreachBuilder()
    evidence = _base_finding(
        code_anchor="models/quant/fake_quantize.py#L44",
        counter_experiment_summary="Toggled fake_quantize observer buffer in eval mode.",
    )
    packet = builder.build_packet(evidence, _sample_contacts())
    assert packet.hitl_required is True


def test_cli_exits_6_on_banned_word_without_writing_drafts(tmp_path: Path) -> None:
    finding_path = tmp_path / "finding_banned.json"
    contacts_path = tmp_path / "contacts.json"
    out_dir = tmp_path / "outreach_drafts"

    finding_path.write_text(
        json.dumps(
            {
                "paper_title": "Example Pose Paper",
                "canonical_venue": "CVPR",
                "publication_year": 2024,
                "repo_url": "https://github.com/zgspose/DSTA",
                "commit_sha": "a1b2c3d4e5f6",
                "paper_anchor": "Table 1",
                "code_anchor": "eval.py#L10",
                "counter_experiment_summary": "Clear \u9020\u5047 and fraud in Table 1",
                "requested_severity": "fatal_defect",
            }
        ),
        encoding="utf-8",
    )
    contacts_path.write_text(
        json.dumps(
            {
                "paper_id": "2403.19926",
                "first_authors": [
                    {
                        "name": "Jijie He",
                        "roles": ["first"],
                        "email": None,
                        "provenance": "TeX header",
                    }
                ],
                "corresponding_authors": [
                    {
                        "name": "Wenwu Yang",
                        "roles": ["corresponding"],
                        "email": "wwyang@zjgsu.edu.cn",
                        "provenance": "TeX footnote",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "preflight_outreach.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--finding-json",
            str(finding_path),
            "--contacts-json",
            str(contacts_path),
            "--output-dir",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 6
    assert "OutreachPolicyError" in completed.stderr
    assert not out_dir.exists()


@pytest.mark.parametrize(
    "bad_email",
    [
        "firstauthor@i1.org",
        "secondauthor@i2.org",
        "author@example.com",
        "scholar@university.edu",
        "[First Author Email]",
        "wwyang@zjgsu.edu.cn>",
    ],
)
def test_placeholder_and_template_emails_rejected(bad_email: str) -> None:
    builder = OutreachBuilder()
    contacts = _sample_contacts(first_email=bad_email)
    with pytest.raises(OutreachPolicyError, match="email"):
        builder.build_packet(_base_finding(), contacts)


def test_missing_first_or_corresponding_author_rejected_unless_dual_role() -> None:
    builder = OutreachBuilder()
    only_first = ContactLedger(
        paper_id="p1",
        first_authors=(
            AuthorContact(
                name="Alice Chen",
                roles=("first",),
                email="achen@cs.stanford.edu",
                provenance="PDF p.1",
            ),
        ),
        corresponding_authors=(),
    )
    with pytest.raises(OutreachPolicyError, match="Corresponding Author"):
        builder.build_packet(_base_finding(), only_first)

    dual_role_single_person = ContactLedger(
        paper_id="p2",
        first_authors=(
            AuthorContact(
                name="Alice Chen",
                roles=("first", "corresponding"),
                email="achen@cs.stanford.edu",
                provenance="PDF p.1 footnote *",
            ),
        ),
        corresponding_authors=(),
    )
    packet = builder.build_packet(_base_finding(), dual_role_single_person)
    assert "Dear Prof./Dr. Alice Chen," in packet.academic_email_text


def test_macos_no_cuda_pending_check_auto_downgrades_and_suppresses_pr(
    tmp_path: Path,
) -> None:
    builder = OutreachBuilder()
    evidence = _base_finding(
        host_boundary_tag="macos_arm64_no_cuda",
        requested_severity=SeverityTier.FATAL_DEFECT,
    )
    contacts = _sample_contacts(first_email=None, corr_email="wwyang@zjgsu.edu.cn")
    packet = builder.build_packet(evidence, contacts)

    assert packet.adjudicated_severity is SeverityTier.UNVERIFIED_HYPOTHESIS
    assert packet.surgical_pr_markdown is None
    assert packet.hitl_required is True
    assert len(packet.downgrade_reasons) >= 2
    assert any("cpu_fp32_crosscheck" in r for r in packet.downgrade_reasons)
    assert any("macos_arm64_no_cuda" in r for r in packet.downgrade_reasons)
    assert packet.claim_impact_ratio == pytest.approx(abs(76.2 - 72.4) / abs(76.2 - 74.8))

    # Zero pre-checked '- [x]' boxes anywhere
    for text in (
        packet.github_issue_markdown,
        packet.academic_email_text,
        packet.preflight_summary_markdown,
    ):
        assert re.search(r"-\s*\[[xX]\]", text) is None

    # Dual salutation + honest unverified marker + forwarding request (zero guessed email!)
    assert "To: Wenwu Yang <wwyang@zjgsu.edu.cn>" in packet.academic_email_text
    assert "Dear Prof./Dr. Wenwu Yang and Jijie He," in packet.academic_email_text
    assert "[UNVERIFIED \u2014 NOT PUBLISHED IN PRIMARY SOURCES]" in packet.academic_email_text
    assert "forward" in packet.academic_email_text.lower()
    assert "jijie" not in packet.academic_email_text.split("\n")[1].lower()

    # Verify CLI writes 3 review files and omits surgical_pr.md
    finding_json = tmp_path / "finding.json"
    contacts_json = tmp_path / "contacts.json"
    out_dir = tmp_path / "hitl_packet"
    finding_json.write_text(
        json.dumps(
            {
                "paper_title": evidence.paper_title,
                "canonical_venue": evidence.canonical_venue,
                "publication_year": evidence.publication_year,
                "repo_url": evidence.repo_url,
                "commit_sha": evidence.commit_sha,
                "paper_anchor": evidence.paper_anchor,
                "code_anchor": evidence.code_anchor,
                "paper_metric": evidence.paper_metric,
                "fair_baseline_metric": evidence.fair_baseline_metric,
                "observed_metric": evidence.observed_metric,
                "metric_name": evidence.metric_name,
                "host_boundary_tag": evidence.host_boundary_tag,
                "innocent_checks": [
                    {
                        "check_id": "cpu_fp32_crosscheck",
                        "description": "CPU FP32 subset check",
                        "status": "pending",
                        "evidence": "MPS only",
                    }
                ],
                "requested_severity": "fatal_defect",
            }
        ),
        encoding="utf-8",
    )
    contacts_json.write_text(
        json.dumps(
            {
                "paper_id": "2403.19926",
                "first_authors": [
                    {
                        "name": "Jijie He",
                        "roles": ["first"],
                        "email": None,
                        "provenance": "arXiv 2403.19926 TeX",
                    }
                ],
                "corresponding_authors": [
                    {
                        "name": "Wenwu Yang",
                        "roles": ["corresponding"],
                        "email": "wwyang@zjgsu.edu.cn",
                        "provenance": "arXiv 2403.19926 TeX",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "preflight_outreach.py"
    completed = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--finding-json",
            str(finding_path := finding_json),
            "--contacts-json",
            str(contacts_json),
            "--output-dir",
            str(out_dir),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert finding_path.is_file()
    assert completed.returncode == 0
    manifest = json.loads(completed.stdout)
    assert manifest["adjudicated_severity"] == "unverified_hypothesis"
    assert manifest["surgical_pr_generated"] is False
    assert (out_dir / "preflight_summary.md").is_file()
    assert (out_dir / "github_issue.md").is_file()
    assert (out_dir / "academic_email.txt").is_file()
    assert not (out_dir / "surgical_pr.md").exists()


def test_verified_bug_on_cuda_generates_surgical_pr_with_legacy_flag_and_unchecked_boxes() -> None:
    builder = OutreachBuilder()
    evidence = _base_finding(
        host_boundary_tag="linux_nvidia_cuda",
        innocent_checks=_complete_checks(),
        counter_experiment_summary=(
            "Controlled single-variable test on 1x A100 FP16 (seed=42): "
            "official denominator yields 74.9 AP; active-joint mask denominator yields 76.2 AP."
        ),
        observed_metric=74.9,
        requested_severity=SeverityTier.MINOR_FLAW,
        legacy_flag_name="--legacy-mask-denom",
    )
    contacts = _sample_contacts(
        first_email="jijiehe@mail.zjgsu.edu.cn",
        corr_email="wwyang@zjgsu.edu.cn",
    )
    packet = builder.build_packet(evidence, contacts)

    assert packet.adjudicated_severity is SeverityTier.MINOR_FLAW
    assert packet.downgrade_reasons == ()
    assert packet.surgical_pr_markdown is not None
    assert "--legacy-mask-denom" in packet.surgical_pr_markdown
    assert "- [ ]" in packet.surgical_pr_markdown
    assert re.search(r"-\s*\[[xX]\]", packet.surgical_pr_markdown) is None
    # Real ContactExtractor output uses 'Name <email@domain>' in repo_maintainer_contacts
    contacts_with_maintainer = ContactLedger(
        paper_id="arXiv:2403.19926",
        first_authors=contacts.first_authors,
        corresponding_authors=contacts.corresponding_authors,
        repo_maintainer_contacts=("zgspose <juskino@qq.com>",),
    )
    maint_packet = builder.build_packet(evidence, contacts_with_maintainer)
    assert maint_packet.adjudicated_severity is SeverityTier.MINOR_FLAW
