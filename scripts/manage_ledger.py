"""CLI entry point for the Continuous Reproduction State Machine and Bug Ledger."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import sys
from typing import NoReturn

from paper_audit.base import (
    BugCategory,
    BugRecord,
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
from paper_audit.ledger import DuplicateRetryLoopError, ReproductionLedger


class _CliArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        sys.stderr.write(f"error: {message}\n")
        raise SystemExit(1)


def _parse_assignments(entries: Sequence[str] | None) -> dict[str, str] | None:
    if entries is None:
        return None
    assignments: dict[str, str] = {}
    for item in entries:
        role, sep, task = item.partition("=")
        cleaned_role = role.strip()
        cleaned_task = task.strip()
        if not sep or not cleaned_role or not cleaned_task:
            raise ValueError(f"Invalid --assign entry '{item}'; expected 'role=task'")
        assignments[cleaned_role] = cleaned_task
    return assignments


def _parse_metrics(entries: Sequence[str] | None) -> dict[str, float] | None:
    if entries is None:
        return None
    metrics: dict[str, float] = {}
    for item in entries:
        key, sep, raw_value = item.partition("=")
        cleaned_key = key.strip()
        cleaned_val = raw_value.strip()
        if not sep or not cleaned_key or not cleaned_val:
            raise ValueError(f"Invalid --metric entry '{item}'; expected 'key=float'")
        numeric = float(cleaned_val)
        if not math.isfinite(numeric):
            raise ValueError(f"Metric '{cleaned_key}' must be finite, got '{cleaned_val}'")
        metrics[cleaned_key] = numeric
    return metrics


def _serialize_plan_output(plan: ThinkingPlan, ledger: ReproductionLedger) -> dict[str, object]:
    return {
        "run_dir": str(ledger.run_dir),
        "markdown_log": str(ledger.markdown_path),
        "paper_id": plan.paper_id,
        "paper_title": plan.paper_title,
        "canonical_venue": plan.canonical_venue,
        "repro_mode": plan.repro_mode.value,
        "core_hypothesis": plan.core_hypothesis,
        "risk_hotspots": list(plan.risk_hotspots),
        "agent_assignments": dict(plan.agent_assignments),
        "ladder_targets": [stage.value for stage in plan.ladder_targets],
    }


def _serialize_run_output(
    record: ExperimentRunRecord,
    ledger: ReproductionLedger,
) -> dict[str, object]:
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
        "markdown_log": str(ledger.markdown_path),
    }


def _serialize_bug_output(record: BugRecord, ledger: ReproductionLedger) -> dict[str, object]:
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
        "markdown_log": str(ledger.markdown_path),
    }


def _serialize_module_output(
    record: FromZeroModuleRecord,
    ledger: ReproductionLedger,
) -> dict[str, object]:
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
        "markdown_log": str(ledger.markdown_path),
    }


def _serialize_summary_output(
    summary: ReproductionStateSummary,
    ledger: ReproductionLedger,
) -> dict[str, object]:
    return {
        "paper_slug": summary.paper_slug,
        "repro_mode": summary.repro_mode.value,
        "current_stage": summary.current_stage.value,
        "completed_stages": [stage.value for stage in summary.completed_stages],
        "total_runs": summary.total_runs,
        "open_bugs": summary.open_bugs,
        "resolved_bugs": summary.resolved_bugs,
        "from_zero_modules_ready": summary.from_zero_modules_ready,
        "from_zero_modules_total": summary.from_zero_modules_total,
        "next_recommended_action": summary.next_recommended_action,
        "markdown_log": str(ledger.markdown_path),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = _CliArgumentParser(
        prog="manage_ledger.py",
        description=(
            "Manage the persistent continuous reproduction state machine, From-Zero "
            "clean-room module gate matrix, bug ledger, and REPRODUCTION_LOG.md dashboard."
        ),
    )
    parser.add_argument(
        "--run-dir",
        dest="run_dir",
        type=Path,
        default=None,
        help="Target reproduction run directory (supported before or after subcommand).",
    )

    sub_parent = _CliArgumentParser(add_help=False)
    sub_parent.add_argument(
        "--run-dir",
        dest="run_dir_sub",
        type=Path,
        default=None,
        help="Target reproduction run directory.",
    )

    subparsers = parser.add_subparsers(
        dest="subcommand",
        required=True,
        parser_class=_CliArgumentParser,
    )

    mode_choices = [item.value for item in ReproMode]
    stage_choices = [item.value for item in LadderStage]
    status_choices = [item.value for item in RunStatus]
    category_choices = [item.value for item in BugCategory]
    innocent_choices = [item.value for item in InnocentCheckStatus]
    severity_choices = [item.value for item in SeverityTier]

    init_parser = subparsers.add_parser(
        "init",
        parents=[sub_parent],
        help="Initialize a reproduction run directory and render REPRODUCTION_LOG.md.",
    )
    init_parser.add_argument("--paper-id", required=True, type=str, help="Canonical paper ID.")
    init_parser.add_argument("--title", required=True, type=str, help="Paper title.")
    init_parser.add_argument("--venue", required=True, type=str, help="Verified top venue.")
    init_parser.add_argument(
        "--mode",
        required=True,
        choices=mode_choices,
        help="Execution track mode.",
    )
    init_parser.add_argument(
        "--hypothesis",
        default="",
        type=str,
        help="Initial core reproduction hypothesis.",
    )

    plan_parser = subparsers.add_parser(
        "plan",
        parents=[sub_parent],
        help="Update ThinkingPlan hypothesis, mode, risk hotspots, and multi-agent assignments.",
    )
    plan_parser.add_argument("--hypothesis", default=None, type=str, help="Updated core hypothesis.")
    plan_parser.add_argument(
        "--mode",
        default=None,
        choices=mode_choices,
        help="Updated reproduction mode.",
    )
    plan_parser.add_argument(
        "--risk",
        action="extend",
        nargs="+",
        default=None,
        help="Predicted risk hotspot(s).",
    )
    plan_parser.add_argument(
        "--assign",
        action="extend",
        nargs="+",
        default=None,
        help="Agent role assignment(s) formatted as role=task.",
    )

    run_parser = subparsers.add_parser(
        "log-run",
        parents=[sub_parent],
        help="Append an ExperimentRunRecord with optional anti-loop duplicate crash protection.",
    )
    run_parser.add_argument("--stage", required=True, choices=stage_choices, help="Ladder stage.")
    run_parser.add_argument("--agent", required=True, type=str, help="Executing agent role.")
    run_parser.add_argument(
        "--commit-or-module",
        required=True,
        type=str,
        help="Git commit SHA or From-Zero module identifier.",
    )
    run_parser.add_argument("--command", required=True, type=str, help="Exact command executed.")
    run_parser.add_argument(
        "--hardware-tag",
        required=True,
        type=str,
        help="Honest hardware boundary tag (e.g. linux_nvidia_cuda or macos_arm64_no_cuda).",
    )
    run_parser.add_argument("--status", required=True, choices=status_choices, help="Run outcome.")
    run_parser.add_argument("--seed", default=None, type=int, help="Random seed if applicable.")
    run_parser.add_argument(
        "--metric",
        action="extend",
        nargs="+",
        default=None,
        help="Observed metric key=float pair(s).",
    )
    run_parser.add_argument("--claim-id", default=None, type=str, help="Target claim identifier.")
    run_parser.add_argument(
        "--delta",
        default=None,
        type=float,
        help="Signed metric delta versus paper claim.",
    )
    run_parser.add_argument("--notes", default="", type=str, help="Diagnostic notes.")
    run_parser.add_argument("--log-path", default=None, type=str, help="Raw execution log path.")
    run_parser.add_argument(
        "--block-duplicate-retry",
        action="store_true",
        default=False,
        help="Exit 7 if an identical (command, commit-or-module, hardware-tag) already crashed/blocked.",
    )

    bug_parser = subparsers.add_parser(
        "log-bug",
        parents=[sub_parent],
        help="Create or update a persistent bug, paper-code mismatch, or missing-spec entry.",
    )
    bug_parser.add_argument("--category", required=True, choices=category_choices)
    bug_parser.add_argument("--title", required=True, type=str)
    bug_parser.add_argument("--paper-anchor", required=True, type=str)
    bug_parser.add_argument("--code-anchor", required=True, type=str)
    bug_parser.add_argument("--symptom", required=True, type=str)
    bug_parser.add_argument("--root-cause", required=True, type=str)
    bug_parser.add_argument(
        "--innocent-status",
        default=InnocentCheckStatus.PENDING.value,
        choices=innocent_choices,
    )
    bug_parser.add_argument(
        "--severity",
        default=SeverityTier.UNVERIFIED_HYPOTHESIS.value,
        choices=severity_choices,
    )
    bug_parser.add_argument("--repro-cmd", default="", type=str)
    bug_parser.add_argument("--fix", default="", type=str)
    bug_parser.add_argument("--bug-id", default=None, type=str)

    resolve_parser = subparsers.add_parser(
        "resolve-bug",
        parents=[sub_parent],
        help="Mark an existing BUG-xxx entry as resolved with its fix and optional verification run.",
    )
    resolve_parser.add_argument("--bug-id", required=True, type=str)
    resolve_parser.add_argument("--fix", required=True, type=str)
    resolve_parser.add_argument("--verified-by-run", default=None, type=str)

    mod_parser = subparsers.add_parser(
        "track-module",
        parents=[sub_parent],
        help="Upsert a clean-room From-Zero module and its Z1-Z4 sanity gate statuses.",
    )
    mod_parser.add_argument("--module-id", required=True, type=str)
    mod_parser.add_argument("--name", required=True, type=str)
    mod_parser.add_argument("--paper-anchor", required=True, type=str)
    mod_parser.add_argument("--input-shape", required=True, type=str)
    mod_parser.add_argument("--output-shape", required=True, type=str)
    mod_parser.add_argument(
        "--assumption",
        action="extend",
        nargs="+",
        default=None,
        help="Unstated paper hyperparameter or architectural assumption(s).",
    )
    mod_parser.add_argument("--shape-ok", action="store_true", default=False)
    mod_parser.add_argument("--grad-ok", action="store_true", default=False)
    mod_parser.add_argument("--det-ok", action="store_true", default=False)
    mod_parser.add_argument("--overfit-ok", action="store_true", default=False)
    mod_parser.add_argument("--ablation-note", default="", type=str)

    status_parser = subparsers.add_parser(
        "status",
        parents=[sub_parent],
        help="Compute deterministic ReproductionStateSummary and next_recommended_action.",
    )
    status_parser.add_argument(
        "--output",
        default=None,
        type=Path,
        help="Optional file path to write JSON status summary.",
    )

    subparsers.add_parser(
        "render",
        parents=[sub_parent],
        help="Re-render REPRODUCTION_LOG.md from persisted ledger files.",
    )

    return parser


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    before: Path | None = args.run_dir
    after: Path | None = getattr(args, "run_dir_sub", None)
    if before is not None and after is not None and before.resolve() != after.resolve():
        raise ValueError(
            f"Conflicting --run-dir values provided before ('{before}') and after ('{after}') subcommand"
        )
    resolved = after if after is not None else before
    if resolved is None:
        raise ValueError("--run-dir <path> is required (before or after subcommand)")
    return resolved


def _dispatch(args: argparse.Namespace, ledger: ReproductionLedger) -> Mapping[str, object]:
    cmd: str = args.subcommand
    if cmd == "init":
        plan = ledger.initialize(
            paper_id=args.paper_id,
            paper_title=args.title,
            canonical_venue=args.venue,
            repro_mode=ReproMode(args.mode),
            core_hypothesis=args.hypothesis,
        )
        return _serialize_plan_output(plan, ledger)

    if cmd == "plan":
        plan = ledger.update_plan(
            core_hypothesis=args.hypothesis,
            repro_mode=ReproMode(args.mode) if args.mode is not None else None,
            risk_hotspots=args.risk,
            agent_assignments=_parse_assignments(args.assign),
        )
        return _serialize_plan_output(plan, ledger)

    if cmd == "log-run":
        run_record = ledger.append_run(
            stage=LadderStage(args.stage),
            agent_role=args.agent,
            commit_or_module=args.commit_or_module,
            command=args.command,
            hardware_tag=args.hardware_tag,
            status=RunStatus(args.status),
            seed=args.seed,
            metrics=_parse_metrics(args.metric),
            target_claim_id=args.claim_id,
            delta_vs_paper=args.delta,
            notes=args.notes,
            log_path=args.log_path,
            block_duplicate_retry=bool(args.block_duplicate_retry),
        )
        return _serialize_run_output(run_record, ledger)

    if cmd == "log-bug":
        bug_record = ledger.record_bug(
            category=BugCategory(args.category),
            title=args.title,
            paper_anchor=args.paper_anchor,
            code_anchor=args.code_anchor,
            symptom=args.symptom,
            root_cause=args.root_cause,
            innocent_check_status=InnocentCheckStatus(args.innocent_status),
            severity=SeverityTier(args.severity),
            minimal_repro_cmd=args.repro_cmd,
            fix_or_workaround=args.fix,
            bug_id=args.bug_id,
        )
        return _serialize_bug_output(bug_record, ledger)

    if cmd == "resolve-bug":
        resolved_record = ledger.resolve_bug(
            bug_id=args.bug_id,
            fix_or_workaround=args.fix,
            verified_by_run_id=args.verified_by_run,
        )
        return _serialize_bug_output(resolved_record, ledger)

    if cmd == "track-module":
        mod_record = ledger.upsert_module(
            module_id=args.module_id,
            name=args.name,
            paper_anchor=args.paper_anchor,
            input_shape=args.input_shape,
            output_shape=args.output_shape,
            unspecified_assumptions=args.assumption or (),
            shape_test_passed=bool(args.shape_ok),
            grad_flow_passed=bool(args.grad_ok),
            determinism_passed=bool(args.det_ok),
            single_batch_overfit_passed=bool(args.overfit_ok),
            ablation_parity_note=args.ablation_note,
        )
        return _serialize_module_output(mod_record, ledger)

    if cmd == "status":
        summary = ledger.summarize()
        output_payload = _serialize_summary_output(summary, ledger)
        if args.output is not None:
            out_path: Path = args.output
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(output_payload, indent=2) + "\n", encoding="utf-8")
        return output_payload

    if cmd == "render":
        md_path = ledger.render_markdown()
        return {
            "run_dir": str(ledger.run_dir),
            "markdown_log": str(md_path),
        }

    raise ValueError(f"Unsupported subcommand '{cmd}'")


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        run_dir = _resolve_run_dir(args)
        ledger = ReproductionLedger(run_dir=run_dir)
        payload = _dispatch(args, ledger)
    except DuplicateRetryLoopError as exc:
        sys.stderr.write(
            json.dumps(
                {
                    "error_type": "DuplicateRetryLoopError",
                    "error": str(exc),
                },
                indent=2,
            )
            + "\n"
        )
        return 7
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
    except (PaperAuditError, OSError, ValueError) as exc:
        sys.stderr.write(json.dumps({"error": str(exc)}, indent=2) + "\n")
        return 1

    sys.stdout.write(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
