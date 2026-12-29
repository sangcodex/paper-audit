"""Continuous autonomous reproduction state machine and persistent ledger.

Provides atomic JSON and JSONL file-backed persistence for upfront reproduction
planning (``ThinkingPlan``), clean-room From-Zero module sanity gates
(``FromZeroModuleRecord``), structured bug and missing-specification tracking
(``BugRecord``), chronological experiment run logging (``ExperimentRunRecord``)
with anti-infinite-loop duplicate-crash blocking, deterministic next-action
synthesis (``ReproductionStateSummary``), and publication-grade Markdown
dashboard rendering (``REPRODUCTION_LOG.md``).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import suppress
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile

from paper_audit.base import (
    BugCategory,
    BugRecord,
    ConfigurationError,
    ExperimentRunRecord,
    FromZeroModuleRecord,
    InnocentCheckStatus,
    LadderStage,
    OutreachPolicyError,
    PaperAuditError,
    ReproMode,
    ReproductionStateSummary,
    RunStatus,
    SeverityTier,
    ThinkingPlan,
)

_PLAN_FILENAME = "thinking_plan.json"
_RUNS_FILENAME = "experiment_runs.jsonl"
_BUGS_FILENAME = "bug_ledger.jsonl"
_MODULES_FILENAME = "from_zero_modules.json"
_MARKDOWN_FILENAME = "REPRODUCTION_LOG.md"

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
_BLOCKING_BUG_CATEGORIES = frozenset(
    {
        BugCategory.RUNTIME_CRASH,
        BugCategory.ENV_DEPENDENCY,
    }
)
_BLOCKING_SEVERITIES = frozenset(
    {
        SeverityTier.REPRODUCIBILITY_BLOCKER,
        SeverityTier.FATAL_DEFECT,
    }
)
_RETRY_BLOCKED_RUN_STATUSES = frozenset(
    {
        RunStatus.CRASH,
        RunStatus.BLOCKED,
    }
)
_NUMERIC_ID_PATTERN = re.compile(r"^(?:RUN|BUG)-(\d+)$")


class DuplicateRetryLoopError(PaperAuditError):
    """Raised when an identical command, commit/module, and hardware configuration
    is retried after already ending in ``RunStatus.CRASH`` or ``RunStatus.BLOCKED``.
    """


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _require_non_empty(field_name: str, value: str) -> str:
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} must be a non-empty string")
    return cleaned


def _scan_banned_terms(field_name: str, text: str | None) -> None:
    if not text:
        return
    eng_match = _BANNED_ENGLISH_PATTERN.search(text)
    if eng_match is not None:
        raise OutreachPolicyError(
            f"Banned defamatory or accusatory term '{eng_match.group(0)}' detected in {field_name}. "
            "Technical ledgers record objective discrepancies only and never allege misconduct."
        )
    for phrase, label in _BANNED_UNICODE_PHRASES:
        if phrase in text:
            raise OutreachPolicyError(
                f"Banned accusatory phrase ({label}) detected in {field_name}. "
                "Technical ledgers record objective discrepancies only and never allege misconduct."
            )


def _atomic_write_text(target_path: Path, content: str) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_name = handle.name
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target_path)
    except BaseException:
        if tmp_name is not None:
            with suppress(OSError):
                Path(tmp_name).unlink(missing_ok=True)
        raise


def _md_cell(text: str) -> str:
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return "-"
    return cleaned.replace("|", "\\|").replace("\n", "; ")


def _slugify(value: str) -> str:
    lowered = re.sub(r"[^a-zA-Z0-9._-]+", "-", value.strip()).strip("-").lower()
    return lowered or "paper-run"


def _next_prefixed_id(prefix: str, existing_ids: Sequence[str]) -> str:
    highest = len(existing_ids)
    for raw_id in existing_ids:
        match = _NUMERIC_ID_PATTERN.match(raw_id)
        if match is not None:
            highest = max(highest, int(match.group(1)))
    return f"{prefix}-{highest + 1:03d}"


def _expect_mapping(payload: object, *, context: str) -> dict[str, object]:
    if not isinstance(payload, Mapping):
        raise ConfigurationError(f"Corrupted ledger data in {context}: expected JSON object")
    return {str(k): v for k, v in payload.items()}


def _expect_str(mapping: Mapping[str, object], key: str, *, default: str | None = None) -> str:
    raw = mapping.get(key)
    if raw is None:
        if default is not None:
            return default
        raise ConfigurationError(f"Missing string field '{key}' in persisted ledger record")
    if not isinstance(raw, str):
        raise ConfigurationError(f"Field '{key}' must be a string in persisted ledger record")
    return raw


def _expect_opt_str(mapping: Mapping[str, object], key: str) -> str | None:
    raw = mapping.get(key)
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ConfigurationError(f"Field '{key}' must be string or null in persisted ledger record")
    return raw


def _expect_bool(mapping: Mapping[str, object], key: str, *, default: bool = False) -> bool:
    raw = mapping.get(key, default)
    if not isinstance(raw, bool):
        raise ConfigurationError(f"Field '{key}' must be a boolean in persisted ledger record")
    return raw


def _expect_opt_int(mapping: Mapping[str, object], key: str) -> int | None:
    raw = mapping.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ConfigurationError(f"Field '{key}' must be integer or null in persisted ledger record")
    return raw


def _expect_opt_float(mapping: Mapping[str, object], key: str) -> float | None:
    raw = mapping.get(key)
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ConfigurationError(f"Field '{key}' must be number or null in persisted ledger record")
    return float(raw)


def _expect_str_tuple(mapping: Mapping[str, object], key: str) -> tuple[str, ...]:
    raw = mapping.get(key)
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        raise ConfigurationError(f"Field '{key}' must be a JSON array of strings")
    result: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            raise ConfigurationError(f"Elements of '{key}' must be strings")
        result.append(item)
    return tuple(result)


def _serialize_plan(plan: ThinkingPlan) -> dict[str, object]:
    return {
        "paper_id": plan.paper_id,
        "paper_title": plan.paper_title,
        "canonical_venue": plan.canonical_venue,
        "repro_mode": plan.repro_mode.value,
        "core_hypothesis": plan.core_hypothesis,
        "risk_hotspots": list(plan.risk_hotspots),
        "agent_assignments": dict(plan.agent_assignments),
        "ladder_targets": [stage.value for stage in plan.ladder_targets],
    }


def _deserialize_plan(payload: object) -> ThinkingPlan:
    data = _expect_mapping(payload, context=_PLAN_FILENAME)
    raw_assignments = data.get("agent_assignments")
    assignments: dict[str, str] = {}
    if raw_assignments is not None:
        if not isinstance(raw_assignments, Mapping):
            raise ConfigurationError("Field 'agent_assignments' must be a JSON object")
        for role, task in raw_assignments.items():
            if not isinstance(role, str) or not isinstance(task, str):
                raise ConfigurationError("Entries in 'agent_assignments' must map string to string")
            assignments[role] = task

    raw_targets = _expect_str_tuple(data, "ladder_targets")
    ladder_targets = (
        tuple(LadderStage(item) for item in raw_targets)
        if raw_targets
        else (
            LadderStage.GATE_AND_CLAIM,
            LadderStage.ENV_AND_LOCK,
            LadderStage.SHAPE_AND_GRAD_SANITY,
            LadderStage.SINGLE_BATCH_OVERFIT,
            LadderStage.SUBSET_CONVERGENCE,
            LadderStage.FULL_BENCHMARK_EVAL,
            LadderStage.COUNTER_EXPERIMENT,
        )
    )
    return ThinkingPlan(
        paper_id=_expect_str(data, "paper_id"),
        paper_title=_expect_str(data, "paper_title"),
        canonical_venue=_expect_str(data, "canonical_venue"),
        repro_mode=ReproMode(_expect_str(data, "repro_mode")),
        core_hypothesis=_expect_str(data, "core_hypothesis", default=""),
        risk_hotspots=_expect_str_tuple(data, "risk_hotspots"),
        agent_assignments=assignments,
        ladder_targets=ladder_targets,
    )


def _serialize_run(record: ExperimentRunRecord) -> dict[str, object]:
    return {
        "run_id": record.run_id,
        "timestamp_utc": record.timestamp_utc,
        "stage": record.stage.value,
        "agent_role": record.agent_role,
        "commit_or_module": record.commit_or_module,
        "command": record.command,
        "seed": record.seed,
        "hardware_tag": record.hardware_tag,
        "status": record.status.value,
        "metrics": dict(record.metrics),
        "target_claim_id": record.target_claim_id,
        "delta_vs_paper": record.delta_vs_paper,
        "notes": record.notes,
        "log_path": record.log_path,
    }


def _deserialize_run(payload: object) -> ExperimentRunRecord:
    data = _expect_mapping(payload, context=_RUNS_FILENAME)
    raw_metrics = data.get("metrics")
    metrics: dict[str, float] = {}
    if raw_metrics is not None:
        if not isinstance(raw_metrics, Mapping):
            raise ConfigurationError("Field 'metrics' in experiment run must be a JSON object")
        for key, value in raw_metrics.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ConfigurationError(f"Metric '{key}' in persisted run must be numeric")
            metrics[str(key)] = float(value)
    return ExperimentRunRecord(
        run_id=_expect_str(data, "run_id"),
        timestamp_utc=_expect_str(data, "timestamp_utc"),
        stage=LadderStage(_expect_str(data, "stage")),
        agent_role=_expect_str(data, "agent_role"),
        commit_or_module=_expect_str(data, "commit_or_module"),
        command=_expect_str(data, "command"),
        seed=_expect_opt_int(data, "seed"),
        hardware_tag=_expect_str(data, "hardware_tag"),
        status=RunStatus(_expect_str(data, "status")),
        metrics=metrics,
        target_claim_id=_expect_opt_str(data, "target_claim_id"),
        delta_vs_paper=_expect_opt_float(data, "delta_vs_paper"),
        notes=_expect_str(data, "notes", default=""),
        log_path=_expect_opt_str(data, "log_path"),
    )


def _serialize_bug(record: BugRecord) -> dict[str, object]:
    return {
        "bug_id": record.bug_id,
        "timestamp_utc": record.timestamp_utc,
        "category": record.category.value,
        "title": record.title,
        "paper_anchor": record.paper_anchor,
        "code_anchor": record.code_anchor,
        "symptom": record.symptom,
        "root_cause": record.root_cause,
        "innocent_check_status": record.innocent_check_status.value,
        "severity": record.severity.value,
        "minimal_repro_cmd": record.minimal_repro_cmd,
        "fix_or_workaround": record.fix_or_workaround,
        "verified_by_run_id": record.verified_by_run_id,
        "resolved": record.resolved,
    }


def _deserialize_bug(payload: object) -> BugRecord:
    data = _expect_mapping(payload, context=_BUGS_FILENAME)
    return BugRecord(
        bug_id=_expect_str(data, "bug_id"),
        timestamp_utc=_expect_str(data, "timestamp_utc"),
        category=BugCategory(_expect_str(data, "category")),
        title=_expect_str(data, "title"),
        paper_anchor=_expect_str(data, "paper_anchor"),
        code_anchor=_expect_str(data, "code_anchor"),
        symptom=_expect_str(data, "symptom"),
        root_cause=_expect_str(data, "root_cause"),
        innocent_check_status=InnocentCheckStatus(
            _expect_str(data, "innocent_check_status", default=InnocentCheckStatus.PENDING.value)
        ),
        severity=SeverityTier(
            _expect_str(data, "severity", default=SeverityTier.UNVERIFIED_HYPOTHESIS.value)
        ),
        minimal_repro_cmd=_expect_str(data, "minimal_repro_cmd", default=""),
        fix_or_workaround=_expect_str(data, "fix_or_workaround", default=""),
        verified_by_run_id=_expect_opt_str(data, "verified_by_run_id"),
        resolved=_expect_bool(data, "resolved", default=False),
    )


def _serialize_module(record: FromZeroModuleRecord) -> dict[str, object]:
    return {
        "module_id": record.module_id,
        "name": record.name,
        "paper_anchor": record.paper_anchor,
        "input_shape": record.input_shape,
        "output_shape": record.output_shape,
        "unspecified_assumptions": list(record.unspecified_assumptions),
        "shape_test_passed": record.shape_test_passed,
        "grad_flow_passed": record.grad_flow_passed,
        "determinism_passed": record.determinism_passed,
        "single_batch_overfit_passed": record.single_batch_overfit_passed,
        "ablation_parity_note": record.ablation_parity_note,
        "all_sanity_gates_passed": record.all_sanity_gates_passed,
    }


def _deserialize_module(payload: object) -> FromZeroModuleRecord:
    data = _expect_mapping(payload, context=_MODULES_FILENAME)
    return FromZeroModuleRecord(
        module_id=_expect_str(data, "module_id"),
        name=_expect_str(data, "name"),
        paper_anchor=_expect_str(data, "paper_anchor"),
        input_shape=_expect_str(data, "input_shape"),
        output_shape=_expect_str(data, "output_shape"),
        unspecified_assumptions=_expect_str_tuple(data, "unspecified_assumptions"),
        shape_test_passed=_expect_bool(data, "shape_test_passed"),
        grad_flow_passed=_expect_bool(data, "grad_flow_passed"),
        determinism_passed=_expect_bool(data, "determinism_passed"),
        single_batch_overfit_passed=_expect_bool(data, "single_batch_overfit_passed"),
        ablation_parity_note=_expect_str(data, "ablation_parity_note", default=""),
    )


def _first_failing_from_zero_gate(module: FromZeroModuleRecord) -> str:
    if not module.shape_test_passed:
        return "Gate Z1 (shape & dtype assertions)"
    if not module.grad_flow_passed:
        return "Gate Z2 (finite gradient flow & mask isolation)"
    if not module.determinism_passed:
        return "Gate Z3 (eval determinism & batch-size invariance)"
    return "Gate Z4 (single-batch overfit)"


class ReproductionLedger:
    """Atomic file-backed state machine for continuous and From-Zero paper reproduction.

    Persists ``thinking_plan.json``, ``experiment_runs.jsonl``, ``bug_ledger.jsonl``,
    ``from_zero_modules.json``, and renders ``REPRODUCTION_LOG.md`` inside ``run_dir``
    using atomic temporary-file renames without raw SQL or external services.

    Example::

        >>> from pathlib import Path
        >>> import tempfile
        >>> from paper_audit.base import LadderStage, ReproMode, RunStatus
        >>> from paper_audit.ledger import ReproductionLedger
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     ledger = ReproductionLedger(run_dir=Path(tmp) / "dsta_cvpr24")
        ...     plan = ledger.initialize(
        ...         paper_id="arxiv:2403.19926",
        ...         paper_title="Video-Based Human Pose Regression via DSTA",
        ...         canonical_venue="CVPR 2024",
        ...         repro_mode=ReproMode.OFFICIAL_CHECKPOINT,
        ...         core_hypothesis="Verify Table 1 79.7 mAP checkpoint parity.",
        ...     )
        ...     run = ledger.append_run(
        ...         stage=LadderStage.GATE_AND_CLAIM,
        ...         agent_role="scout",
        ...         commit_or_module="a1b2c3d",
        ...         command="uv run python scripts/verify_gate.py --arxiv 2403.19926",
        ...         hardware_tag="macos_arm64_no_cuda",
        ...         status=RunStatus.PASS,
        ...     )
        ...     summary = ledger.summarize()
        ...     (plan.repro_mode.value, run.run_id, len(summary.completed_stages))
        ('official_checkpoint', 'RUN-001', 1)
    """

    def __init__(self, *, run_dir: Path) -> None:
        if not str(run_dir).strip():
            raise ValueError("run_dir must be a non-empty path")
        self._run_dir = Path(run_dir)

    @property
    def run_dir(self) -> Path:
        return self._run_dir

    @property
    def plan_path(self) -> Path:
        return self._run_dir / _PLAN_FILENAME

    @property
    def runs_path(self) -> Path:
        return self._run_dir / _RUNS_FILENAME

    @property
    def bugs_path(self) -> Path:
        return self._run_dir / _BUGS_FILENAME

    @property
    def modules_path(self) -> Path:
        return self._run_dir / _MODULES_FILENAME

    @property
    def markdown_path(self) -> Path:
        return self._run_dir / _MARKDOWN_FILENAME

    def initialize(
        self,
        *,
        paper_id: str,
        paper_title: str,
        canonical_venue: str,
        repro_mode: ReproMode,
        core_hypothesis: str = "",
    ) -> ThinkingPlan:
        cleaned_id = _require_non_empty("paper_id", paper_id)
        cleaned_title = _require_non_empty("paper_title", paper_title)
        cleaned_venue = _require_non_empty("canonical_venue", canonical_venue)
        resolved_mode = ReproMode(repro_mode)
        cleaned_hypothesis = core_hypothesis.strip()

        _scan_banned_terms("paper_title", cleaned_title)
        _scan_banned_terms("core_hypothesis", cleaned_hypothesis)

        plan = ThinkingPlan(
            paper_id=cleaned_id,
            paper_title=cleaned_title,
            canonical_venue=cleaned_venue,
            repro_mode=resolved_mode,
            core_hypothesis=cleaned_hypothesis,
        )
        self._run_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(self.plan_path, json.dumps(_serialize_plan(plan), indent=2) + "\n")
        _atomic_write_text(self.runs_path, "")
        _atomic_write_text(self.bugs_path, "")
        _atomic_write_text(self.modules_path, "[]\n")
        self.render_markdown()
        return plan

    def update_plan(
        self,
        *,
        core_hypothesis: str | None = None,
        repro_mode: ReproMode | None = None,
        risk_hotspots: Sequence[str] | None = None,
        agent_assignments: Mapping[str, str] | None = None,
    ) -> ThinkingPlan:
        current = self.load_plan()

        next_hypothesis = current.core_hypothesis
        if core_hypothesis is not None:
            _scan_banned_terms("core_hypothesis", core_hypothesis)
            next_hypothesis = core_hypothesis.strip()

        next_mode = ReproMode(repro_mode) if repro_mode is not None else current.repro_mode

        next_hotspots = current.risk_hotspots
        if risk_hotspots is not None:
            cleaned_hotspots: list[str] = []
            for idx, item in enumerate(risk_hotspots):
                _scan_banned_terms(f"risk_hotspots[{idx}]", item)
                stripped = item.strip()
                if stripped:
                    cleaned_hotspots.append(stripped)
            next_hotspots = tuple(cleaned_hotspots)

        next_assignments = dict(current.agent_assignments)
        if agent_assignments is not None:
            if len(agent_assignments) == 0:
                next_assignments = {}
            else:
                for raw_role, raw_task in agent_assignments.items():
                    role = _require_non_empty("agent_assignments role", raw_role)
                    task = _require_non_empty(f"agent_assignments['{role}']", raw_task)
                    _scan_banned_terms(f"agent_assignments['{role}']", task)
                    next_assignments[role] = task

        updated = ThinkingPlan(
            paper_id=current.paper_id,
            paper_title=current.paper_title,
            canonical_venue=current.canonical_venue,
            repro_mode=next_mode,
            core_hypothesis=next_hypothesis,
            risk_hotspots=next_hotspots,
            agent_assignments=next_assignments,
            ladder_targets=current.ladder_targets,
        )
        _atomic_write_text(self.plan_path, json.dumps(_serialize_plan(updated), indent=2) + "\n")
        self.render_markdown()
        return updated

    def append_run(
        self,
        *,
        stage: LadderStage,
        agent_role: str,
        commit_or_module: str,
        command: str,
        hardware_tag: str,
        status: RunStatus,
        seed: int | None = None,
        metrics: Mapping[str, float] | None = None,
        target_claim_id: str | None = None,
        delta_vs_paper: float | None = None,
        notes: str = "",
        log_path: str | None = None,
        block_duplicate_retry: bool = False,
    ) -> ExperimentRunRecord:
        self._require_initialized()
        resolved_stage = LadderStage(stage)
        cleaned_role = _require_non_empty("agent_role", agent_role)
        cleaned_commit = _require_non_empty("commit_or_module", commit_or_module)
        cleaned_command = _require_non_empty("command", command)
        cleaned_hw = _require_non_empty("hardware_tag", hardware_tag)
        resolved_status = RunStatus(status)
        cleaned_notes = notes.strip()
        _scan_banned_terms("notes", cleaned_notes)

        if seed is not None and isinstance(seed, bool):
            raise ValueError("seed must be an integer or None")

        cleaned_metrics: dict[str, float] = {}
        if metrics is not None:
            for raw_key, raw_val in metrics.items():
                key = _require_non_empty("metric key", str(raw_key))
                if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                    raise ValueError(f"Metric '{key}' must be a numeric float/int")
                numeric_val = float(raw_val)
                if not math.isfinite(numeric_val):
                    raise ValueError(f"Metric '{key}' must be finite, got {raw_val!r}")
                cleaned_metrics[key] = numeric_val

        resolved_delta: float | None = None
        if delta_vs_paper is not None:
            if isinstance(delta_vs_paper, bool) or not isinstance(delta_vs_paper, (int, float)):
                raise ValueError("delta_vs_paper must be a numeric float/int or None")
            resolved_delta = float(delta_vs_paper)
            if not math.isfinite(resolved_delta):
                raise ValueError("delta_vs_paper must be finite")

        existing_runs = list(self.list_runs())
        if block_duplicate_retry:
            candidate_key = (cleaned_command, cleaned_commit, cleaned_hw)
            for prior in existing_runs:
                prior_key = (
                    prior.command.strip(),
                    prior.commit_or_module.strip(),
                    prior.hardware_tag.strip(),
                )
                if prior.status in _RETRY_BLOCKED_RUN_STATUSES and prior_key == candidate_key:
                    raise DuplicateRetryLoopError(
                        f"Duplicate retry blocked: prior run {prior.run_id} already ended in "
                        f"'{prior.status.value}' with identical (command, commit_or_module, "
                        f"hardware_tag)={candidate_key!r}. Diagnose and modify commit_or_module, "
                        "command, or hardware_tag before retrying."
                    )

        run_id = _next_prefixed_id("RUN", [item.run_id for item in existing_runs])
        record = ExperimentRunRecord(
            run_id=run_id,
            timestamp_utc=_utc_now_iso(),
            stage=resolved_stage,
            agent_role=cleaned_role,
            commit_or_module=cleaned_commit,
            command=cleaned_command,
            seed=seed,
            hardware_tag=cleaned_hw,
            status=resolved_status,
            metrics=cleaned_metrics,
            target_claim_id=target_claim_id.strip() if target_claim_id and target_claim_id.strip() else None,
            delta_vs_paper=resolved_delta,
            notes=cleaned_notes,
            log_path=log_path.strip() if log_path and log_path.strip() else None,
        )
        existing_runs.append(record)
        self._write_runs(existing_runs)
        self.render_markdown()
        return record

    def record_bug(
        self,
        *,
        category: BugCategory,
        title: str,
        paper_anchor: str,
        code_anchor: str,
        symptom: str,
        root_cause: str,
        innocent_check_status: InnocentCheckStatus = InnocentCheckStatus.PENDING,
        severity: SeverityTier = SeverityTier.UNVERIFIED_HYPOTHESIS,
        minimal_repro_cmd: str = "",
        fix_or_workaround: str = "",
        bug_id: str | None = None,
    ) -> BugRecord:
        self._require_initialized()
        resolved_category = BugCategory(category)
        cleaned_title = _require_non_empty("title", title)
        cleaned_paper_anchor = _require_non_empty("paper_anchor", paper_anchor)
        cleaned_code_anchor = _require_non_empty("code_anchor", code_anchor)
        cleaned_symptom = _require_non_empty("symptom", symptom)
        cleaned_root_cause = _require_non_empty("root_cause", root_cause)
        resolved_innocent = InnocentCheckStatus(innocent_check_status)
        resolved_severity = SeverityTier(severity)
        cleaned_repro = minimal_repro_cmd.strip()
        cleaned_fix = fix_or_workaround.strip()

        _scan_banned_terms("title", cleaned_title)
        _scan_banned_terms("paper_anchor", cleaned_paper_anchor)
        _scan_banned_terms("code_anchor", cleaned_code_anchor)
        _scan_banned_terms("symptom", cleaned_symptom)
        _scan_banned_terms("root_cause", cleaned_root_cause)
        _scan_banned_terms("minimal_repro_cmd", cleaned_repro)
        _scan_banned_terms("fix_or_workaround", cleaned_fix)

        existing_bugs = list(self.list_bugs())
        if bug_id is not None:
            target_id = _require_non_empty("bug_id", bug_id)
            for idx, existing in enumerate(existing_bugs):
                if existing.bug_id == target_id:
                    updated = BugRecord(
                        bug_id=existing.bug_id,
                        timestamp_utc=existing.timestamp_utc,
                        category=resolved_category,
                        title=cleaned_title,
                        paper_anchor=cleaned_paper_anchor,
                        code_anchor=cleaned_code_anchor,
                        symptom=cleaned_symptom,
                        root_cause=cleaned_root_cause,
                        innocent_check_status=resolved_innocent,
                        severity=resolved_severity,
                        minimal_repro_cmd=cleaned_repro,
                        fix_or_workaround=cleaned_fix or existing.fix_or_workaround,
                        verified_by_run_id=existing.verified_by_run_id,
                        resolved=existing.resolved,
                    )
                    existing_bugs[idx] = updated
                    self._write_bugs(existing_bugs)
                    self.render_markdown()
                    return updated
            assigned_id = target_id
        else:
            assigned_id = _next_prefixed_id("BUG", [item.bug_id for item in existing_bugs])

        created = BugRecord(
            bug_id=assigned_id,
            timestamp_utc=_utc_now_iso(),
            category=resolved_category,
            title=cleaned_title,
            paper_anchor=cleaned_paper_anchor,
            code_anchor=cleaned_code_anchor,
            symptom=cleaned_symptom,
            root_cause=cleaned_root_cause,
            innocent_check_status=resolved_innocent,
            severity=resolved_severity,
            minimal_repro_cmd=cleaned_repro,
            fix_or_workaround=cleaned_fix,
            verified_by_run_id=None,
            resolved=False,
        )
        existing_bugs.append(created)
        self._write_bugs(existing_bugs)
        self.render_markdown()
        return created

    def resolve_bug(
        self,
        *,
        bug_id: str,
        fix_or_workaround: str,
        verified_by_run_id: str | None = None,
    ) -> BugRecord:
        self._require_initialized()
        target_id = _require_non_empty("bug_id", bug_id)
        cleaned_fix = _require_non_empty("fix_or_workaround", fix_or_workaround)
        _scan_banned_terms("fix_or_workaround", cleaned_fix)
        cleaned_run_id = (
            verified_by_run_id.strip()
            if verified_by_run_id is not None and verified_by_run_id.strip()
            else None
        )

        existing_bugs = list(self.list_bugs())
        for idx, existing in enumerate(existing_bugs):
            if existing.bug_id == target_id:
                resolved_record = BugRecord(
                    bug_id=existing.bug_id,
                    timestamp_utc=existing.timestamp_utc,
                    category=existing.category,
                    title=existing.title,
                    paper_anchor=existing.paper_anchor,
                    code_anchor=existing.code_anchor,
                    symptom=existing.symptom,
                    root_cause=existing.root_cause,
                    innocent_check_status=existing.innocent_check_status,
                    severity=existing.severity,
                    minimal_repro_cmd=existing.minimal_repro_cmd,
                    fix_or_workaround=cleaned_fix,
                    verified_by_run_id=cleaned_run_id or existing.verified_by_run_id,
                    resolved=True,
                )
                existing_bugs[idx] = resolved_record
                self._write_bugs(existing_bugs)
                self.render_markdown()
                return resolved_record

        raise PaperAuditError(f"Bug ID '{target_id}' not found in ledger at '{self._run_dir}'")

    def upsert_module(
        self,
        *,
        module_id: str,
        name: str,
        paper_anchor: str,
        input_shape: str,
        output_shape: str,
        unspecified_assumptions: Sequence[str] = (),
        shape_test_passed: bool = False,
        grad_flow_passed: bool = False,
        determinism_passed: bool = False,
        single_batch_overfit_passed: bool = False,
        ablation_parity_note: str = "",
    ) -> FromZeroModuleRecord:
        self._require_initialized()
        cleaned_id = _require_non_empty("module_id", module_id)
        cleaned_name = _require_non_empty("name", name)
        cleaned_anchor = _require_non_empty("paper_anchor", paper_anchor)
        cleaned_in = _require_non_empty("input_shape", input_shape)
        cleaned_out = _require_non_empty("output_shape", output_shape)
        cleaned_note = ablation_parity_note.strip()

        _scan_banned_terms("name", cleaned_name)
        _scan_banned_terms("paper_anchor", cleaned_anchor)
        _scan_banned_terms("ablation_parity_note", cleaned_note)

        cleaned_assumptions: list[str] = []
        for idx, entry in enumerate(unspecified_assumptions):
            _scan_banned_terms(f"unspecified_assumptions[{idx}]", entry)
            stripped = entry.strip()
            if stripped:
                cleaned_assumptions.append(stripped)

        record = FromZeroModuleRecord(
            module_id=cleaned_id,
            name=cleaned_name,
            paper_anchor=cleaned_anchor,
            input_shape=cleaned_in,
            output_shape=cleaned_out,
            unspecified_assumptions=tuple(cleaned_assumptions),
            shape_test_passed=bool(shape_test_passed),
            grad_flow_passed=bool(grad_flow_passed),
            determinism_passed=bool(determinism_passed),
            single_batch_overfit_passed=bool(single_batch_overfit_passed),
            ablation_parity_note=cleaned_note,
        )

        modules = list(self.list_modules())
        replaced = False
        for idx, existing in enumerate(modules):
            if existing.module_id == cleaned_id:
                modules[idx] = record
                replaced = True
                break
        if not replaced:
            modules.append(record)

        self._write_modules(modules)
        self.render_markdown()
        return record

    def summarize(self) -> ReproductionStateSummary:
        plan = self.load_plan()
        runs = self.list_runs()
        bugs = self.list_bugs()
        modules = self.list_modules()

        passed_stage_set = {run.stage for run in runs if run.status is RunStatus.PASS}
        completed_stages = tuple(
            stage for stage in plan.ladder_targets if stage in passed_stage_set
        )
        incomplete_stages = tuple(
            stage for stage in plan.ladder_targets if stage not in passed_stage_set
        )
        current_stage = (
            incomplete_stages[0]
            if incomplete_stages
            else (plan.ladder_targets[-1] if plan.ladder_targets else LadderStage.COUNTER_EXPERIMENT)
        )

        open_bug_list = [bug for bug in bugs if not bug.resolved]
        resolved_bug_count = sum(1 for bug in bugs if bug.resolved)
        modules_ready = sum(1 for mod in modules if mod.all_sanity_gates_passed)
        modules_total = len(modules)

        next_action = self._compute_next_action(
            plan=plan,
            runs=runs,
            open_bugs=open_bug_list,
            modules=modules,
            incomplete_stages=incomplete_stages,
            current_stage=current_stage,
        )

        dir_name = self._run_dir.name.strip()
        paper_slug = dir_name if dir_name and dir_name not in {".", ".."} else _slugify(plan.paper_id)

        return ReproductionStateSummary(
            paper_slug=paper_slug,
            repro_mode=plan.repro_mode,
            current_stage=current_stage,
            completed_stages=completed_stages,
            total_runs=len(runs),
            open_bugs=len(open_bug_list),
            resolved_bugs=resolved_bug_count,
            from_zero_modules_ready=modules_ready,
            from_zero_modules_total=modules_total,
            next_recommended_action=next_action,
        )

    def render_markdown(self) -> Path:
        plan = self.load_plan()
        runs = self.list_runs()
        bugs = self.list_bugs()
        modules = self.list_modules()
        summary = self.summarize()

        completed_set = set(summary.completed_stages)
        total_targets = len(plan.ladder_targets)

        ladder_rows: list[str] = []
        for idx, stage in enumerate(plan.ladder_targets, start=1):
            if stage in completed_set:
                stage_state = "PASS"
            elif stage is summary.current_stage:
                stage_state = "CURRENT"
            else:
                stage_state = "PENDING"
            ladder_rows.append(f"| {idx} | `{stage.value}` | `{stage_state}` |")
        ladder_table = "\n".join(ladder_rows)

        hotspot_lines = (
            "\n".join(f"- {item}" for item in plan.risk_hotspots)
            if plan.risk_hotspots
            else "- None recorded yet."
        )
        if plan.agent_assignments:
            assignment_rows = "\n".join(
                f"| `{_md_cell(role)}` | {_md_cell(task)} |"
                for role, task in plan.agent_assignments.items()
            )
        else:
            assignment_rows = (
                "| `(unassigned)` | Allocate concurrent agent roles via `manage_ledger.py plan --assign role=task` |"
            )

        if modules:
            module_rows_list: list[str] = []
            for mod in modules:
                passed_count = sum(
                    (
                        mod.shape_test_passed,
                        mod.grad_flow_passed,
                        mod.determinism_passed,
                        mod.single_batch_overfit_passed,
                    )
                )
                gate_badge = f"READY ({passed_count}/4)" if mod.all_sanity_gates_passed else f"GATED ({passed_count}/4)"
                notes_parts: list[str] = []
                if mod.unspecified_assumptions:
                    notes_parts.append("Assumptions: " + ", ".join(mod.unspecified_assumptions))
                if mod.ablation_parity_note:
                    notes_parts.append("Ablation: " + mod.ablation_parity_note)
                combined_notes = " | ".join(notes_parts) if notes_parts else "-"
                io_shapes = f"{mod.input_shape} -> {mod.output_shape}"
                module_rows_list.append(
                    f"| `{_md_cell(mod.module_id)}` "
                    f"| {_md_cell(mod.name)} "
                    f"| {_md_cell(mod.paper_anchor)} "
                    f"| `{_md_cell(io_shapes)}` "
                    f"| `{'PASS' if mod.shape_test_passed else 'PENDING'}` "
                    f"| `{'PASS' if mod.grad_flow_passed else 'PENDING'}` "
                    f"| `{'PASS' if mod.determinism_passed else 'PENDING'}` "
                    f"| `{'PASS' if mod.single_batch_overfit_passed else 'PENDING'}` "
                    f"| `{gate_badge}` "
                    f"| {_md_cell(combined_notes)} |"
                )
            module_rows = "\n".join(module_rows_list)
        else:
            module_rows = (
                "| `(none)` | No clean-room modules registered | - | - "
                "| `N/A` | `N/A` | `N/A` | `N/A` | `N/A` | - |"
            )

        if bugs:
            bug_rows_list: list[str] = []
            for bug in bugs:
                if bug.resolved:
                    status_label = (
                        f"RESOLVED ({bug.verified_by_run_id})"
                        if bug.verified_by_run_id
                        else "RESOLVED"
                    )
                else:
                    status_label = "OPEN"
                anchors = f"Paper: {bug.paper_anchor}; Code: {bug.code_anchor}"
                title_symptom = f"{bug.title} ({bug.symptom})"
                fix_cell = bug.fix_or_workaround if bug.fix_or_workaround else "Pending"
                bug_rows_list.append(
                    f"| `{_md_cell(bug.bug_id)}` "
                    f"| `{bug.category.value}` "
                    f"| {_md_cell(title_symptom)} "
                    f"| {_md_cell(anchors)} "
                    f"| {_md_cell(bug.root_cause)} "
                    f"| `{bug.innocent_check_status.value}` "
                    f"| `{bug.severity.value}` "
                    f"| `{_md_cell(status_label)}` "
                    f"| {_md_cell(fix_cell)} |"
                )
            bug_rows = "\n".join(bug_rows_list)
        else:
            bug_rows = (
                "| `(none)` | - | No bugs, discrepancies, or missing specs recorded yet "
                "| - | - | - | - | - | - |"
            )

        if runs:
            run_rows_list: list[str] = []
            for run in runs:
                seed_text = str(run.seed) if run.seed is not None else "N/A"
                if run.metrics:
                    metrics_text = ", ".join(
                        f"{k}={run.metrics[k]:.6g}" for k in sorted(run.metrics)
                    )
                else:
                    metrics_text = "-"
                delta_text = (
                    f"{run.delta_vs_paper:+.4f}" if run.delta_vs_paper is not None else "N/A"
                )
                note_parts: list[str] = []
                if run.target_claim_id:
                    note_parts.append(f"[{run.target_claim_id}]")
                if run.notes:
                    note_parts.append(run.notes)
                if run.log_path:
                    note_parts.append(f"log={run.log_path}")
                run_note = " ".join(note_parts) if note_parts else "-"
                run_rows_list.append(
                    f"| `{_md_cell(run.run_id)}` "
                    f"| `{run.timestamp_utc}` "
                    f"| `{run.stage.value}` "
                    f"| `{_md_cell(run.agent_role)}` "
                    f"| `{_md_cell(run.commit_or_module)}` "
                    f"| `{_md_cell(run.command)}` "
                    f"| `{seed_text}` "
                    f"| `{_md_cell(run.hardware_tag)}` "
                    f"| {_md_cell(metrics_text)} "
                    f"| `{delta_text}` "
                    f"| `{run.status.value.upper()}` "
                    f"| {_md_cell(run_note)} |"
                )
            run_rows = "\n".join(run_rows_list)
        else:
            run_rows = (
                "| `(none)` | - | - | - | - | No experiment runs logged yet "
                "| - | - | - | - | - | - |"
            )

        hypothesis_text = plan.core_hypothesis if plan.core_hypothesis else "(not specified yet)"
        markdown = (
            f"# Autonomous Paper Reproduction & Audit Log\n\n"
            f"## 1. Autonomous Loop Status\n\n"
            f"- **Paper ID**: `{plan.paper_id}`\n"
            f"- **Paper Title**: {plan.paper_title}\n"
            f"- **Canonical Venue**: `{plan.canonical_venue}`\n"
            f"- **Paper Slug**: `{summary.paper_slug}`\n"
            f"- **Reproduction Mode**: `{plan.repro_mode.value}`\n"
            f"- **Current Verification Stage**: `{summary.current_stage.value}` "
            f"(`{len(summary.completed_stages)}/{total_targets}` stages completed)\n"
            f"- **Logged Experiment Runs**: `{summary.total_runs}`\n"
            f"- **Bug & Discrepancy Ledger**: `{summary.open_bugs} open` / "
            f"`{summary.resolved_bugs} resolved`\n"
            f"- **From-Zero Clean-Room Modules**: "
            f"`{summary.from_zero_modules_ready}/{summary.from_zero_modules_total} ready`\n\n"
            f"> [!IMPORTANT]\n"
            f"> **Next Recommended Action**: {summary.next_recommended_action}\n\n"
            f"### Verification Ladder Progress\n\n"
            f"| Step | Ladder Stage | Status |\n"
            f"| :---: | :--- | :---: |\n"
            f"{ladder_table}\n\n"
            f"## 2. Structured Thinking Plan & Multi-Agent Role Allocation\n\n"
            f"- **Core Reproduction Hypothesis**: {hypothesis_text}\n\n"
            f"### Predicted Risk Hotspots\n\n"
            f"{hotspot_lines}\n\n"
            f"### Multi-Agent Role Table\n\n"
            f"| Agent Role | Assigned Responsibility |\n"
            f"| :--- | :--- |\n"
            f"{assignment_rows}\n\n"
            f"## 3. From-Zero Clean-Room Module Gate Matrix\n\n"
            f"| Module ID | Component Name | Paper Anchor | I/O Shapes | Z1 Shape | Z2 Grad/Mask | Z3 Determinism | Z4 1-Batch Overfit | Gate Status | Unspecified Paper Assumptions & Ablation |\n"
            f"| :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |\n"
            f"{module_rows}\n\n"
            f"## 4. Persistent Bug, Mismatch & Missing-Spec Ledger\n\n"
            f"| Bug ID | Category | Title & Symptom | Paper vs Code Anchor | Root Cause | Innocent Check | Severity | Status | Fix / Workaround |\n"
            f"| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :--- |\n"
            f"{bug_rows}\n\n"
            f"## 5. Chronological Experiment Run Log\n\n"
            f"| Run ID | Timestamp (UTC) | Stage | Agent | Commit / Module | Command | Seed | Hardware | Metrics | Delta | Status | Notes |\n"
            f"| :--- | :---: | :--- | :--- | :--- | :--- | :---: | :--- | :--- | :---: | :---: | :--- |\n"
            f"{run_rows}\n"
        )
        _atomic_write_text(self.markdown_path, markdown)
        return self.markdown_path

    def load_plan(self) -> ThinkingPlan:
        self._require_initialized()
        try:
            raw = json.loads(self.plan_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON in '{self.plan_path}': {exc}") from exc
        return _deserialize_plan(raw)

    def list_runs(self) -> tuple[ExperimentRunRecord, ...]:
        self._require_initialized()
        if not self.runs_path.is_file():
            return ()
        records: list[ExperimentRunRecord] = []
        for line_no, line in enumerate(
            self.runs_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(
                    f"Invalid JSONL in '{self.runs_path}' line {line_no}: {exc}"
                ) from exc
            records.append(_deserialize_run(raw))
        return tuple(records)

    def list_bugs(self) -> tuple[BugRecord, ...]:
        self._require_initialized()
        if not self.bugs_path.is_file():
            return ()
        records: list[BugRecord] = []
        for line_no, line in enumerate(
            self.bugs_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                raw = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ConfigurationError(
                    f"Invalid JSONL in '{self.bugs_path}' line {line_no}: {exc}"
                ) from exc
            records.append(_deserialize_bug(raw))
        return tuple(records)

    def list_modules(self) -> tuple[FromZeroModuleRecord, ...]:
        self._require_initialized()
        if not self.modules_path.is_file():
            return ()
        text = self.modules_path.read_text(encoding="utf-8").strip()
        if not text:
            return ()
        try:
            raw: object = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(f"Invalid JSON in '{self.modules_path}': {exc}") from exc

        items_obj: object = raw.get("modules") if isinstance(raw, Mapping) else raw
        if not isinstance(items_obj, Sequence) or isinstance(items_obj, (str, bytes)):
            raise ConfigurationError(f"Expected JSON array of modules in '{self.modules_path}'")
        return tuple(_deserialize_module(entry) for entry in items_obj)

    def _require_initialized(self) -> None:
        if not self.plan_path.is_file():
            raise ConfigurationError(
                f"Reproduction ledger at '{self._run_dir}' is not initialized "
                f"(missing {_PLAN_FILENAME}); run initialize() first."
            )

    def _write_runs(self, records: Sequence[ExperimentRunRecord]) -> None:
        payload = "".join(json.dumps(_serialize_run(item)) + "\n" for item in records)
        _atomic_write_text(self.runs_path, payload)

    def _write_bugs(self, records: Sequence[BugRecord]) -> None:
        payload = "".join(json.dumps(_serialize_bug(item)) + "\n" for item in records)
        _atomic_write_text(self.bugs_path, payload)

    def _write_modules(self, records: Sequence[FromZeroModuleRecord]) -> None:
        payload = json.dumps([_serialize_module(item) for item in records], indent=2) + "\n"
        _atomic_write_text(self.modules_path, payload)

    def _compute_next_action(
        self,
        *,
        plan: ThinkingPlan,
        runs: Sequence[ExperimentRunRecord],
        open_bugs: Sequence[BugRecord],
        modules: Sequence[FromZeroModuleRecord],
        incomplete_stages: Sequence[LadderStage],
        current_stage: LadderStage,
    ) -> str:
        blocking_bugs = [
            bug
            for bug in open_bugs
            if bug.category in _BLOCKING_BUG_CATEGORIES or bug.severity in _BLOCKING_SEVERITIES
        ]
        if blocking_bugs:
            blocker = blocking_bugs[0]
            return (
                f"Resolve blocking open bug {blocker.bug_id} "
                f"({blocker.category.value}: {blocker.title}) and verify with a clean run."
            )

        if plan.repro_mode is ReproMode.FROM_ZERO:
            for mod in modules:
                if not mod.all_sanity_gates_passed:
                    failing_gate = _first_failing_from_zero_gate(mod)
                    return (
                        f"Pass {failing_gate} on From-Zero module {mod.module_id} ({mod.name}) "
                        "before advancing full training or evaluation stages."
                    )
            if (
                not modules
                and current_stage
                not in {LadderStage.GATE_AND_CLAIM, LadderStage.ENV_AND_LOCK}
            ):
                return (
                    "Register clean-room From-Zero modules via track-module (MOD-01...) "
                    "and pass sanity gates Z1-Z4 before advancing."
                )

        if open_bugs:
            pending_bug = open_bugs[0]
            return (
                f"Investigate and resolve open bug {pending_bug.bug_id} "
                f"({pending_bug.category.value}: {pending_bug.title}) before completing "
                f"stage '{current_stage.value}'."
            )

        if incomplete_stages:
            stage_runs = [run for run in runs if run.stage is current_stage]
            if stage_runs:
                latest = stage_runs[-1]
                if latest.status in _RETRY_BLOCKED_RUN_STATUSES:
                    return (
                        f"Diagnose {latest.status.value} in {latest.run_id} at stage "
                        f"'{current_stage.value}', record root cause in bug ledger, and modify "
                        "commit_or_module or command before retrying."
                    )
                if latest.status is RunStatus.METRIC_GAP:
                    return (
                        f"Audit metric gap observed in {latest.run_id} at stage "
                        f"'{current_stage.value}' against 7-point innocent explanations."
                    )
            return f"Execute verification ladder stage '{current_stage.value}'."

        return (
            "All verification ladder stages passed with zero open bugs; reproduction audit is "
            "complete and ready for final reporting or HITL preflight_outreach.py review."
        )
