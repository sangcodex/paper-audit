"""Core domain contracts, value objects, and exceptions for paper_audit.

This module defines narrow protocols, immutable dataclasses, and sanitized
exceptions shared across providers, gate checks, contact extractors,
environment/checkpoint auditors, and HITL outreach builders.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path


class GateVerdict(StrEnum):
    """Deterministic admissibility outcome for a candidate document."""

    ACCEPT_TOP_VENUE = "accept_top_venue"
    REJECT_THESIS = "reject_thesis"
    REJECT_WORKSHOP_OR_COMPANION = "reject_workshop_or_companion"
    REJECT_FINDINGS_TRACK = "reject_findings_track"
    REJECT_UNACCEPTED_PREPRINT = "reject_unaccepted_preprint"
    REJECT_NON_TOP_VENUE = "reject_non_top_venue"


class SeverityTier(StrEnum):
    """Objective 4-tier reproducibility outcome plus pre-filter hypothesis lock."""

    UNVERIFIED_HYPOTHESIS = "unverified_hypothesis"
    VERIFIED_NOISE = "verified_noise"
    MINOR_FLAW = "minor_flaw"
    REPRODUCIBILITY_BLOCKER = "reproducibility_blocker"
    FATAL_DEFECT = "fatal_defect"


class InnocentCheckStatus(StrEnum):
    """Audit status for each item in the 7-point innocent explanation checklist."""

    RULED_OUT = "ruled_out"
    CONFIRMED_CAUSE = "confirmed_cause"
    PENDING = "pending"
    BLOCKED_BY_HARDWARE = "blocked_by_hardware"


class ReproMode(StrEnum):
    """Execution track selected during upfront reproduction planning."""

    OFFICIAL_CHECKPOINT = "official_checkpoint"
    OFFICIAL_RETRAIN = "official_retrain"
    FROM_ZERO = "from_zero"


class LadderStage(StrEnum):
    """Ordered verification ladder stages for continuous & from-zero loops."""

    GATE_AND_CLAIM = "gate_and_claim"
    ENV_AND_LOCK = "env_and_lock"
    SHAPE_AND_GRAD_SANITY = "shape_and_grad_sanity"
    SINGLE_BATCH_OVERFIT = "single_batch_overfit"
    SUBSET_CONVERGENCE = "subset_convergence"
    FULL_BENCHMARK_EVAL = "full_benchmark_eval"
    COUNTER_EXPERIMENT = "counter_experiment"


class RunStatus(StrEnum):
    """Outcome classification of a single logged reproduction run."""

    PASS = "pass"
    METRIC_GAP = "metric_gap"
    CRASH = "crash"
    BLOCKED = "blocked"


class BugCategory(StrEnum):
    """Structured taxonomy for persistent issue, bug, and ambiguity tracking."""

    ENV_DEPENDENCY = "env_dependency"
    MATH_CODE_MISMATCH = "math_code_mismatch"
    SILENT_TENSOR_BUG = "silent_tensor_bug"
    DATA_SPLIT_OR_LEAKAGE = "data_split_or_leakage"
    MISSING_SPEC_FOR_FROM_ZERO = "missing_spec_for_from_zero"
    CHECKPOINT_MISMATCH = "checkpoint_mismatch"
    HARDWARE_PRECISION = "hardware_precision"
    RUNTIME_CRASH = "runtime_crash"


class PaperAuditError(RuntimeError):
    """Base domain exception with credential-sanitized diagnostic details."""


class ConfigurationError(PaperAuditError):
    """Raised when required boundary configuration is missing or invalid."""


class ProviderChallengeError(PaperAuditError):
    """Raised when an upstream endpoint gates access behind an anti-bot challenge."""


class RateLimitExceededError(PaperAuditError):
    """Raised when an upstream scholarly or repository API rejects due to quota."""


class AmbiguousAuthorError(PaperAuditError):
    """Raised when multiple homonymous scholar profiles remain tied after filtering."""

    def __init__(self, message: str, *, candidates: tuple[AuthorCandidate, ...] = ()) -> None:
        super().__init__(message)
        self.candidates = candidates


class UnsafeCheckpointError(PaperAuditError):
    """Raised when a checkpoint contains unsafe pickle globals or malformed headers."""


class OutreachPolicyError(PaperAuditError):
    """Raised when an outreach payload violates epistemic, recipient, or HITL rules."""


@dataclass(frozen=True, slots=True, kw_only=True)
class GateSignal:
    """Single auditable evidence item contributing to a GateDecision.

    Example::

        signal = GateSignal(
            source="openalex",
            field_name="type",
            matched_value="dissertation",
            rule_id="gate_a.openalex_dissertation",
        )
        assert signal.rule_id.startswith("gate_a.")
    """

    source: str
    field_name: str
    matched_value: str
    rule_id: str


@dataclass(frozen=True, slots=True, kw_only=True)
class GateDecision:
    """Admissibility decision produced by VenueThesisGate.

    Example::

        decision = GateDecision(
            verdict=GateVerdict.ACCEPT_TOP_VENUE,
            canonical_venue="CVPR",
            publication_year=2024,
            track="main",
        )
        assert decision.accepted is True
    """

    verdict: GateVerdict
    canonical_venue: str | None = None
    publication_year: int | None = None
    track: str | None = None
    signals: tuple[GateSignal, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.verdict is GateVerdict.ACCEPT_TOP_VENUE


@dataclass(frozen=True, slots=True, kw_only=True)
class AuthorCandidate:
    """Disambiguated scholar profile candidate returned by bibliographic search."""

    openalex_id: str
    display_name: str
    orcid: str | None = None
    institutions: tuple[str, ...] = ()
    top_topics: tuple[str, ...] = ()
    works_count: int = 0
    cited_by_count: int = 0
    match_score: float = 0.0


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkAuthorEntry:
    """Single authorship record attached to a scholarly work."""

    name: str
    position: str
    is_corresponding: bool = False
    openalex_author_id: str | None = None
    orcid: str | None = None
    institutions: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkLocation:
    """Landing/PDF location record from OpenAlex, Crossref, or arXiv."""

    source_id: str | None = None
    source_name: str | None = None
    source_type: str | None = None
    raw_type: str | None = None
    issn_l: str | None = None
    landing_page_url: str | None = None
    pdf_url: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class WorkRecord:
    """Normalized scholarly work metadata prior to and after gate evaluation."""

    title: str
    openalex_id: str | None = None
    doi: str | None = None
    arxiv_id: str | None = None
    dblp_key: str | None = None
    s2_paper_id: str | None = None
    publication_year: int | None = None
    work_type: str | None = None
    bibtex_type: str | None = None
    venue_name: str | None = None
    volume: str | None = None
    issue: str | None = None
    arxiv_comment: str | None = None
    abstract_text: str | None = None
    cited_by_count: int = 0
    authors: tuple[WorkAuthorEntry, ...] = ()
    locations: tuple[WorkLocation, ...] = ()
    referenced_work_ids: tuple[str, ...] = ()
    related_work_ids: tuple[str, ...] = ()
    cited_by_api_url: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointFile:
    """Discovered model weight artifact and its authority provenance."""

    url: str
    filename: str
    host: str
    authority: str
    requires_manual_download: bool = False
    access_note: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ArtifactBundle:
    """Official code repository and model checkpoints linked to a paper."""

    official_repo_url: str | None = None
    repo_authority: str = "not_found"
    repo_stars: int | None = None
    unofficial_repo_urls: tuple[str, ...] = ()
    checkpoints: tuple[CheckpointFile, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class EvaluatedWork:
    """WorkRecord enriched with GateDecision, ArtifactBundle, and readiness score."""

    work: WorkRecord
    gate: GateDecision
    artifacts: ArtifactBundle = field(default_factory=ArtifactBundle)
    readiness_score: float = 0.0
    relation: str = "authored"


@dataclass(frozen=True, slots=True, kw_only=True)
class ScholarDossier:
    """Complete disambiguated publication and related-paper graph for a scholar."""

    author: AuthorCandidate
    candidate_ties: tuple[AuthorCandidate, ...] = ()
    authored_works: tuple[EvaluatedWork, ...] = ()
    accepted_top_venue_works: tuple[EvaluatedWork, ...] = ()
    rejected_works: tuple[EvaluatedWork, ...] = ()
    upstream_foundations: tuple[EvaluatedWork, ...] = ()
    downstream_followups: tuple[EvaluatedWork, ...] = ()
    related_neighbors: tuple[EvaluatedWork, ...] = ()
    provider_warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class AuthorContact:
    """Verified contact record for a First or Corresponding Author."""

    name: str
    roles: tuple[str, ...]
    email: str | None
    provenance: str
    missing_reason: str | None = None
    orcid: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ContactLedger:
    """Dual-recipient contact extraction result with zero guessed emails."""

    paper_id: str
    first_authors: tuple[AuthorContact, ...] = ()
    corresponding_authors: tuple[AuthorContact, ...] = ()
    unassigned_paper_emails: tuple[str, ...] = ()
    repo_maintainer_contacts: tuple[str, ...] = ()
    extraction_trace: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class EnvironmentReport:
    """Host hardware capability boundary and repository temporal lock summary."""

    os_name: str
    machine_arch: str
    cpu_brand: str
    has_nvidia_cuda: bool
    cuda_devices: tuple[str, ...]
    has_apple_mps: bool
    honest_boundary_tag: str
    repo_commit_sha: str | None = None
    repo_commit_date: str | None = None
    custom_cuda_files: tuple[str, ...] = ()
    lockfile_path: Path | None = None
    allowed_claims: tuple[str, ...] = ()
    forbidden_claims: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class CheckpointAuditReport:
    """Cryptographic and structural audit report for a model checkpoint."""

    checkpoint_path: Path
    size_bytes: int
    sha256: str
    format_name: str
    safe_loaded: bool
    tensor_count: int = 0
    dtypes: tuple[str, ...] = ()
    missing_keys: tuple[str, ...] = ()
    unexpected_keys: tuple[str, ...] = ()
    shape_mismatches: tuple[str, ...] = ()
    non_finite_tensors: tuple[str, ...] = ()
    suspicious_bn_buffers: tuple[str, ...] = ()
    pickle_globals: tuple[str, ...] = ()
    strict_match: bool = False
    notes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class InnocentCheckItem:
    """Single check entry inside Step 2 of the 4-step skepticism filter."""

    check_id: str
    description: str
    status: InnocentCheckStatus
    evidence: str


@dataclass(frozen=True, slots=True, kw_only=True)
class FindingEvidence:
    """Structured evidence input required before rendering any outreach drafts."""

    paper_title: str
    canonical_venue: str
    publication_year: int
    repo_url: str
    commit_sha: str
    paper_anchor: str
    code_anchor: str
    paper_metric: float | None = None
    fair_baseline_metric: float | None = None
    observed_metric: float | None = None
    metric_name: str = "metric"
    host_boundary_tag: str = "linux_nvidia_cuda"
    innocent_checks: tuple[InnocentCheckItem, ...] = ()
    counter_experiment_summary: str | None = None
    requested_severity: SeverityTier = SeverityTier.UNVERIFIED_HYPOTHESIS
    legacy_flag_name: str | None = None
    sender_name: str = "Reproduction Study Team"
    sender_affiliation: str = "Independent Research Group"
    sender_contact: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class OutreachPacket:
    """HITL-locked pre-flight packet containing verified severity and local drafts."""

    adjudicated_severity: SeverityTier
    claim_impact_ratio: float | None
    downgrade_reasons: tuple[str, ...]
    hitl_required: bool
    github_issue_markdown: str
    surgical_pr_markdown: str | None
    academic_email_text: str
    preflight_summary_markdown: str


@dataclass(frozen=True, slots=True, kw_only=True)
class ThinkingPlan:
    """Upfront reproduction thinking blueprint & multi-agent role allocation.

    Example::

        plan = ThinkingPlan(
            paper_id="arxiv:2403.19926",
            paper_title="Video-Based Human Pose Regression via DSTA",
            canonical_venue="CVPR 2024",
            repro_mode=ReproMode.FROM_ZERO,
            core_hypothesis="Decoupled temporal/spatial aggregation matches 79.7 mAP at T=2.",
            risk_hotspots=("5-frame window loader missing in public repo",),
            agent_assignments={"auditor": "Trace Eq. 1-10", "builder": "Implement T=2 loader"},
        )
        assert plan.repro_mode is ReproMode.FROM_ZERO
    """

    paper_id: str
    paper_title: str
    canonical_venue: str
    repro_mode: ReproMode
    core_hypothesis: str
    risk_hotspots: tuple[str, ...] = ()
    agent_assignments: dict[str, str] = field(default_factory=dict)
    ladder_targets: tuple[LadderStage, ...] = (
        LadderStage.GATE_AND_CLAIM,
        LadderStage.ENV_AND_LOCK,
        LadderStage.SHAPE_AND_GRAD_SANITY,
        LadderStage.SINGLE_BATCH_OVERFIT,
        LadderStage.SUBSET_CONVERGENCE,
        LadderStage.FULL_BENCHMARK_EVAL,
        LadderStage.COUNTER_EXPERIMENT,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class ExperimentRunRecord:
    """Immutable log entry for one execution iteration in a continuous repro loop."""

    run_id: str
    timestamp_utc: str
    stage: LadderStage
    agent_role: str
    commit_or_module: str
    command: str
    seed: int | None
    hardware_tag: str
    status: RunStatus
    metrics: dict[str, float] = field(default_factory=dict)
    target_claim_id: str | None = None
    delta_vs_paper: float | None = None
    notes: str = ""
    log_path: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class BugRecord:
    """Persistent record of a bug, paper-code mismatch, or missing from-zero spec."""

    bug_id: str
    timestamp_utc: str
    category: BugCategory
    title: str
    paper_anchor: str
    code_anchor: str
    symptom: str
    root_cause: str
    innocent_check_status: InnocentCheckStatus = InnocentCheckStatus.PENDING
    severity: SeverityTier = SeverityTier.UNVERIFIED_HYPOTHESIS
    minimal_repro_cmd: str = ""
    fix_or_workaround: str = ""
    verified_by_run_id: str | None = None
    resolved: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class FromZeroModuleRecord:
    """Clean-room paper-to-code component verification status across 5 sanity gates."""

    module_id: str
    name: str
    paper_anchor: str
    input_shape: str
    output_shape: str
    unspecified_assumptions: tuple[str, ...] = ()
    shape_test_passed: bool = False
    grad_flow_passed: bool = False
    determinism_passed: bool = False
    single_batch_overfit_passed: bool = False
    ablation_parity_note: str = ""

    @property
    def all_sanity_gates_passed(self) -> bool:
        return (
            self.shape_test_passed
            and self.grad_flow_passed
            and self.determinism_passed
            and self.single_batch_overfit_passed
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ReproductionStateSummary:
    """Aggregated progress snapshot driving autonomous multi-round continuation."""

    paper_slug: str
    repro_mode: ReproMode
    current_stage: LadderStage
    completed_stages: tuple[LadderStage, ...]
    total_runs: int
    open_bugs: int
    resolved_bugs: int
    from_zero_modules_ready: int
    from_zero_modules_total: int
    next_recommended_action: str
