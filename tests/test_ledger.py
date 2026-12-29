"""Unit, boundary, anti-infinite-loop, and CLI exit-code tests for ReproductionLedger."""

from __future__ import annotations

import doctest
import json
from pathlib import Path
import subprocess
import sys

import pytest

from paper_audit.base import (
    BugCategory,
    ConfigurationError,
    InnocentCheckStatus,
    LadderStage,
    OutreachPolicyError,
    PaperAuditError,
    ReproMode,
    RunStatus,
    SeverityTier,
)
import paper_audit.ledger as ledger_module
from paper_audit.ledger import DuplicateRetryLoopError, ReproductionLedger

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "manage_ledger.py"


def _run_cli(*cli_args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT_PATH), *cli_args],
        check=False,
        capture_output=True,
        text=True,
    )


def test_reproduction_ledger_docstring_example_is_runnable() -> None:
    results = doctest.testmod(ledger_module, raise_on_error=True)
    assert results.attempted >= 1
    assert results.failed == 0


def test_initialize_and_plan_multi_agent_assignments_persist_and_render(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "dsta_cvpr24"
    ledger = ReproductionLedger(run_dir=run_dir)

    plan = ledger.initialize(
        paper_id="arxiv:2403.19926",
        paper_title="Video-Based Human Pose Regression via DSTA",
        canonical_venue="CVPR 2024",
        repro_mode=ReproMode.OFFICIAL_RETRAIN,
        core_hypothesis="Decoupled spatial-temporal attention reaches 79.7 mAP on PoseTrack21.",
    )
    assert plan.repro_mode is ReproMode.OFFICIAL_RETRAIN
    assert ledger.plan_path.is_file()
    assert ledger.runs_path.is_file()
    assert ledger.bugs_path.is_file()
    assert ledger.modules_path.is_file()
    assert ledger.markdown_path.is_file()

    updated = ledger.update_plan(
        risk_hotspots=("Temporal window boundary padding unspecified", "Custom COCO bbox JSON"),
        agent_assignments={
            "scout": "Lock CVPR 2024 gate and claim ledger",
            "auditor": "Trace Eq. 3-8 attention mask vs models/dsta.py",
        },
    )
    updated = ledger.update_plan(
        agent_assignments={
            "builder": "Compile temporal uv lock and run 1-batch sanity",
            "verifier": "Independently run PoseTrack21 val subset",
        },
    )
    assert len(updated.agent_assignments) == 4
    assert updated.risk_hotspots[0] == "Temporal window boundary padding unspecified"

    reloaded = ReproductionLedger(run_dir=run_dir)
    reloaded_plan = reloaded.load_plan()
    assert reloaded_plan.agent_assignments == updated.agent_assignments

    md_text = reloaded.markdown_path.read_text(encoding="utf-8")
    assert "## 1. Autonomous Loop Status" in md_text
    assert "## 2. Structured Thinking Plan & Multi-Agent Role Allocation" in md_text
    assert "`scout`" in md_text
    assert "`verifier`" in md_text
    assert "Temporal window boundary padding unspecified" in md_text


def test_from_zero_four_gate_module_progression_and_status_transitions(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "cleanroom_attn"
    ledger = ReproductionLedger(run_dir=run_dir)
    ledger.initialize(
        paper_id="arxiv:2401.00001",
        paper_title="Clean-Room Sparse Attention Transformer",
        canonical_venue="ICLR 2025",
        repro_mode=ReproMode.FROM_ZERO,
        core_hypothesis="Reimplement Eq. 4-7 from scratch without official source code.",
    )

    # Record an unstated hyperparameter assumption in bug ledger (non-crash missing spec)
    missing_spec = ledger.record_bug(
        category=BugCategory.MISSING_SPEC_FOR_FROM_ZERO,
        title="Attention dropout rate omitted in Section 3.2",
        paper_anchor="Section 3.2, Eq. 5",
        code_anchor="cleanroom/attn.py#L48",
        symptom="Dropout probability p_drop not stated in paper or appendix",
        root_cause="Paper omits regularization hyperparameter; defaulted to 0.0 and 0.1 sweep",
    )
    assert missing_spec.bug_id == "BUG-001"

    # Register MOD-01 with all 4 sanity gates initially false -> points to Gate Z1
    mod = ledger.upsert_module(
        module_id="MOD-01",
        name="DecoupledTemporalBlock",
        paper_anchor="Section 3.2, Eq. 4-6",
        input_shape="(B, T, J, C)",
        output_shape="(B, J, C)",
        unspecified_assumptions=("dropout=0.0", "pre_norm=True"),
    )
    assert mod.all_sanity_gates_passed is False
    s0 = ledger.summarize()
    assert s0.from_zero_modules_ready == 0
    assert s0.from_zero_modules_total == 1
    assert "Gate Z1" in s0.next_recommended_action
    assert "MOD-01" in s0.next_recommended_action

    # Pass Z1 -> next_recommended_action points to Gate Z2
    ledger.upsert_module(
        module_id="MOD-01",
        name="DecoupledTemporalBlock",
        paper_anchor="Section 3.2, Eq. 4-6",
        input_shape="(B, T, J, C)",
        output_shape="(B, J, C)",
        unspecified_assumptions=("dropout=0.0", "pre_norm=True"),
        shape_test_passed=True,
    )
    assert "Gate Z2" in ledger.summarize().next_recommended_action

    # Pass Z1 + Z2 -> next_recommended_action points to Gate Z3
    ledger.upsert_module(
        module_id="MOD-01",
        name="DecoupledTemporalBlock",
        paper_anchor="Section 3.2, Eq. 4-6",
        input_shape="(B, T, J, C)",
        output_shape="(B, J, C)",
        unspecified_assumptions=("dropout=0.0", "pre_norm=True"),
        shape_test_passed=True,
        grad_flow_passed=True,
    )
    assert "Gate Z3" in ledger.summarize().next_recommended_action

    # Pass Z1 + Z2 + Z3 -> next_recommended_action points to Gate Z4
    ledger.upsert_module(
        module_id="MOD-01",
        name="DecoupledTemporalBlock",
        paper_anchor="Section 3.2, Eq. 4-6",
        input_shape="(B, T, J, C)",
        output_shape="(B, J, C)",
        unspecified_assumptions=("dropout=0.0", "pre_norm=True"),
        shape_test_passed=True,
        grad_flow_passed=True,
        determinism_passed=True,
    )
    assert "Gate Z4" in ledger.summarize().next_recommended_action

    # Pass all Z1..Z4 -> module ready (1/1), upsert kept single entry, transitions to open BUG-001
    ready_mod = ledger.upsert_module(
        module_id="MOD-01",
        name="DecoupledTemporalBlock",
        paper_anchor="Section 3.2, Eq. 4-6",
        input_shape="(B, T, J, C)",
        output_shape="(B, J, C)",
        unspecified_assumptions=("dropout=0.0", "pre_norm=True"),
        shape_test_passed=True,
        grad_flow_passed=True,
        determinism_passed=True,
        single_batch_overfit_passed=True,
        ablation_parity_note="Z5: +3.1 mAP over identity temporal pooling in same loop",
    )
    assert ready_mod.all_sanity_gates_passed is True
    assert len(ledger.list_modules()) == 1

    s_after_gates = ledger.summarize()
    assert s_after_gates.from_zero_modules_ready == 1
    assert s_after_gates.from_zero_modules_total == 1
    assert "BUG-001" in s_after_gates.next_recommended_action

    # Resolve BUG-001 -> transitions to next incomplete LadderStage (gate_and_claim)
    ledger.resolve_bug(
        bug_id="BUG-001",
        fix_or_workaround="Swept dropout in {0.0, 0.1}; variance < 0.08 mAP documented in log.",
    )
    s_ladder = ledger.summarize()
    assert s_ladder.open_bugs == 0
    assert s_ladder.resolved_bugs == 1
    assert s_ladder.current_stage is LadderStage.GATE_AND_CLAIM
    assert "gate_and_claim" in s_ladder.next_recommended_action

    md_text = ledger.markdown_path.read_text(encoding="utf-8")
    assert "READY (4/4)" in md_text
    assert "dropout=0.0" in md_text
    assert "Z5: +3.1 mAP" in md_text


def test_duplicate_crash_retry_blocker_and_recovery_when_commit_or_command_changes(
    tmp_path: Path,
) -> None:
    ledger = ReproductionLedger(run_dir=tmp_path / "loop_guard")
    ledger.initialize(
        paper_id="arxiv:2405.12345",
        paper_title="Test Anti-Loop Paper",
        canonical_venue="NeurIPS 2024",
        repro_mode=ReproMode.OFFICIAL_RETRAIN,
    )

    r1 = ledger.append_run(
        stage=LadderStage.SINGLE_BATCH_OVERFIT,
        agent_role="builder",
        commit_or_module="deadbeef",
        command="uv run python train.py --overfit-one-batch",
        hardware_tag="linux_nvidia_cuda",
        status=RunStatus.CRASH,
        seed=42,
        notes="RuntimeError: tensor size mismatch at head.py:88",
        block_duplicate_retry=True,
    )
    assert r1.run_id == "RUN-001"

    # Exact duplicate (including padded whitespace) with block_duplicate_retry=True raises!
    with pytest.raises(DuplicateRetryLoopError, match="RUN-001"):
        ledger.append_run(
            stage=LadderStage.SINGLE_BATCH_OVERFIT,
            agent_role="builder",
            commit_or_module="  deadbeef  ",
            command="  uv run python train.py --overfit-one-batch ",
            hardware_tag="linux_nvidia_cuda ",
            status=RunStatus.CRASH,
            block_duplicate_retry=True,
        )
    assert len(ledger.list_runs()) == 1

    # Changing commit_or_module allows retry
    r2 = ledger.append_run(
        stage=LadderStage.SINGLE_BATCH_OVERFIT,
        agent_role="builder",
        commit_or_module="deadbeef+patch1",
        command="uv run python train.py --overfit-one-batch",
        hardware_tag="linux_nvidia_cuda",
        status=RunStatus.BLOCKED,
        block_duplicate_retry=True,
    )
    assert r2.run_id == "RUN-002"

    # Duplicate of BLOCKED run is also blocked when block_duplicate_retry=True
    with pytest.raises(DuplicateRetryLoopError, match="RUN-002"):
        ledger.append_run(
            stage=LadderStage.SINGLE_BATCH_OVERFIT,
            agent_role="builder",
            commit_or_module="deadbeef+patch1",
            command="uv run python train.py --overfit-one-batch",
            hardware_tag="linux_nvidia_cuda",
            status=RunStatus.PASS,
            block_duplicate_retry=True,
        )
    assert len(ledger.list_runs()) == 2

    # Changing command allows retry and succeeds
    r3 = ledger.append_run(
        stage=LadderStage.SINGLE_BATCH_OVERFIT,
        agent_role="builder",
        commit_or_module="deadbeef+patch1",
        command="uv run python train.py --overfit-one-batch --batch-size 4",
        hardware_tag="linux_nvidia_cuda",
        status=RunStatus.PASS,
        metrics={"train_loss": 0.0032},
        delta_vs_paper=-0.0001,
        block_duplicate_retry=True,
    )
    assert r3.run_id == "RUN-003"

    # Re-running an already-PASSing (command, commit, hardware) across seeds is NOT blocked
    r4 = ledger.append_run(
        stage=LadderStage.SINGLE_BATCH_OVERFIT,
        agent_role="verifier",
        commit_or_module="deadbeef+patch1",
        command="uv run python train.py --overfit-one-batch --batch-size 4",
        hardware_tag="linux_nvidia_cuda",
        status=RunStatus.PASS,
        seed=123,
        metrics={"train_loss": 0.0031},
        block_duplicate_retry=True,
    )
    assert r4.run_id == "RUN-004"


@pytest.mark.parametrize(
    "banned_text",
    [
        "Clear data fraud in Table 2 evaluation",
        "Authors committed academic misconduct",
        "Results are fabricated",
        "Posted fake benchmark numbers",
        "Suspected \u9020\u5047 in test split",
        "Confirmed \u5b66\u672f\u4e0d\u7aef and \u9524\u6b7b",
    ],
)
def test_banned_defamatory_words_rejected_with_outreach_policy_error(
    tmp_path: Path,
    banned_text: str,
) -> None:
    ledger = ReproductionLedger(run_dir=tmp_path / "policy_guard")
    ledger.initialize(
        paper_id="arxiv:2403.19926",
        paper_title="Clean Title",
        canonical_venue="CVPR 2024",
        repro_mode=ReproMode.OFFICIAL_CHECKPOINT,
    )
    with pytest.raises(OutreachPolicyError, match="Banned"):
        ledger.record_bug(
            category=BugCategory.MATH_CODE_MISMATCH,
            title="Mismatch check",
            paper_anchor="Eq. 4",
            code_anchor="model.py#L12",
            symptom="Output delta",
            root_cause=banned_text,
        )
    assert ledger.list_bugs() == ()


def test_technical_fake_quantize_identifier_allowed_and_pipe_escaping_in_markdown(
    tmp_path: Path,
) -> None:
    ledger = ReproductionLedger(run_dir=tmp_path / "quant_run")
    ledger.initialize(
        paper_id="arxiv:2407.99999",
        paper_title="Quantized Pose Network",
        canonical_venue="ECCV 2024",
        repro_mode=ReproMode.OFFICIAL_CHECKPOINT,
    )
    bug = ledger.record_bug(
        category=BugCategory.SILENT_TENSOR_BUG,
        title="Observer | buffer stale in fake_quantize",
        paper_anchor="Section 4.1 | Table 3",
        code_anchor="models/quant/fake_quantize.py#L44",
        symptom="Eval drift when batch_size=1 | fp32",
        root_cause="fake_quantize scale buffer left uninitialized before calibration pass",
        innocent_check_status=InnocentCheckStatus.CONFIRMED_CAUSE,
        severity=SeverityTier.MINOR_FLAW,
    )
    assert bug.bug_id == "BUG-001"
    md = ledger.markdown_path.read_text(encoding="utf-8")
    assert "Observer \\| buffer stale in fake_quantize" in md


def test_uninitialized_ledger_and_unknown_bug_errors(tmp_path: Path) -> None:
    uninit = ReproductionLedger(run_dir=tmp_path / "never_initialized")
    with pytest.raises(ConfigurationError, match="not initialized"):
        uninit.summarize()
    with pytest.raises(ConfigurationError, match="not initialized"):
        uninit.update_plan(core_hypothesis="Should fail")

    uninit.initialize(
        paper_id="p1",
        paper_title="Valid Paper",
        canonical_venue="ICML 2024",
        repro_mode=ReproMode.OFFICIAL_CHECKPOINT,
    )
    with pytest.raises(PaperAuditError, match="BUG-999"):
        uninit.resolve_bug(bug_id="BUG-999", fix_or_workaround="No such bug")
    with pytest.raises(ValueError, match="finite"):
        uninit.append_run(
            stage=LadderStage.GATE_AND_CLAIM,
            agent_role="scout",
            commit_or_module="abc",
            command="pytest",
            hardware_tag="macos_arm64_no_cuda",
            status=RunStatus.PASS,
            metrics={"loss": float("nan")},
        )


def test_cli_end_to_end_subcommands_and_exit_codes_0_6_7_1(tmp_path: Path) -> None:
    run_dir = tmp_path / "cli_run"

    # Missing --run-dir -> exit 1
    missing_dir = _run_cli("status")
    assert missing_dir.returncode == 1

    # 1. init (--run-dir BEFORE subcommand)
    res_init = _run_cli(
        "--run-dir",
        str(run_dir),
        "init",
        "--paper-id",
        "arxiv:2403.19926",
        "--title",
        "Video-Based Human Pose Regression via DSTA",
        "--venue",
        "CVPR 2024",
        "--mode",
        "from_zero",
        "--hypothesis",
        "Clean-room temporal attention matches 79.7 mAP.",
    )
    assert res_init.returncode == 0, res_init.stderr
    init_json = json.loads(res_init.stdout)
    assert init_json["repro_mode"] == "from_zero"

    # 2. plan (--run-dir AFTER subcommand)
    res_plan = _run_cli(
        "plan",
        "--run-dir",
        str(run_dir),
        "--hypothesis",
        "Updated hypothesis with 5-frame PoseTrack21 window.",
        "--risk",
        "Missing LR warmup schedule",
        "--risk",
        "Detector bbox threshold unspecified",
        "--assign",
        "auditor=Check Eq. 1-10",
        "--assign",
        "builder=Implement MOD-01 Z1-Z4",
    )
    assert res_plan.returncode == 0, res_plan.stderr
    plan_json = json.loads(res_plan.stdout)
    assert plan_json["agent_assignments"]["builder"] == "Implement MOD-01 Z1-Z4"
    assert len(plan_json["risk_hotspots"]) == 2

    # 3. track-module (partial gates -> full gates)
    res_mod_partial = _run_cli(
        "--run-dir",
        str(run_dir),
        "track-module",
        "--module-id",
        "MOD-01",
        "--name",
        "DSTATemporalEncoder",
        "--paper-anchor",
        "Section 3.2, Eq. 5",
        "--input-shape",
        "(B, 5, 17, 256)",
        "--output-shape",
        "(B, 17, 256)",
        "--assumption",
        "warmup_steps=1000",
        "--shape-ok",
        "--grad-ok",
    )
    assert res_mod_partial.returncode == 0, res_mod_partial.stderr
    assert json.loads(res_mod_partial.stdout)["all_sanity_gates_passed"] is False

    # status check points to Gate Z3 on MOD-01
    status_out = tmp_path / "status_snapshot.json"
    res_status_1 = _run_cli("status", "--run-dir", str(run_dir), "--output", str(status_out))
    assert res_status_1.returncode == 0, res_status_1.stderr
    assert status_out.is_file()
    status_1_json = json.loads(res_status_1.stdout)
    assert "Gate Z3" in status_1_json["next_recommended_action"]

    # 4. log-bug with banned defamatory word -> exit 6 (OutreachPolicyError)
    res_banned = _run_cli(
        "--run-dir",
        str(run_dir),
        "log-bug",
        "--category",
        "math_code_mismatch",
        "--title",
        "Bad accusation",
        "--paper-anchor",
        "Table 1",
        "--code-anchor",
        "eval.py#L10",
        "--symptom",
        "Gap observed",
        "--root-cause",
        "This is obvious fraud in Table 1",
    )
    assert res_banned.returncode == 6
    assert "OutreachPolicyError" in res_banned.stderr

    # 5. log-bug valid blocking crash bug -> status points to resolving BUG-001
    res_bug = _run_cli(
        "--run-dir",
        str(run_dir),
        "log-bug",
        "--category",
        "runtime_crash",
        "--title",
        "Mask broadcast shape mismatch on T=5",
        "--paper-anchor",
        "Eq. 5",
        "--code-anchor",
        "cleanroom/dsta.py#L72",
        "--symptom",
        "RuntimeError: size of tensor a (5) must match tensor b (17)",
        "--root-cause",
        "Unsqueezed dim 1 instead of dim 2 for temporal mask",
        "--severity",
        "reproducibility_blocker",
    )
    assert res_bug.returncode == 0, res_bug.stderr
    assert json.loads(res_bug.stdout)["bug_id"] == "BUG-001"

    res_status_2 = _run_cli("--run-dir", str(run_dir), "status")
    assert "BUG-001" in json.loads(res_status_2.stdout)["next_recommended_action"]

    # 6. log-run crash + duplicate retry -> exit 7 (DuplicateRetryLoopError)
    res_crash = _run_cli(
        "--run-dir",
        str(run_dir),
        "log-run",
        "--stage",
        "shape_and_grad_sanity",
        "--agent",
        "builder",
        "--commit-or-module",
        "MOD-01@v1",
        "--command",
        "uv run pytest tests/test_mod01.py",
        "--hardware-tag",
        "macos_arm64_no_cuda",
        "--status",
        "crash",
        "--block-duplicate-retry",
    )
    assert res_crash.returncode == 0, res_crash.stderr
    assert json.loads(res_crash.stdout)["run_id"] == "RUN-001"

    res_dup = _run_cli(
        "--run-dir",
        str(run_dir),
        "log-run",
        "--stage",
        "shape_and_grad_sanity",
        "--agent",
        "builder",
        "--commit-or-module",
        "MOD-01@v1",
        "--command",
        "uv run pytest tests/test_mod01.py",
        "--hardware-tag",
        "macos_arm64_no_cuda",
        "--status",
        "crash",
        "--block-duplicate-retry",
    )
    assert res_dup.returncode == 7
    assert "DuplicateRetryLoopError" in res_dup.stderr

    # Fix module version -> retry allowed (exit 0), resolve BUG-001, complete MOD-01 Z1..Z4
    res_retry_ok = _run_cli(
        "--run-dir",
        str(run_dir),
        "log-run",
        "--stage",
        "shape_and_grad_sanity",
        "--agent",
        "builder",
        "--commit-or-module",
        "MOD-01@v2",
        "--command",
        "uv run pytest tests/test_mod01.py",
        "--hardware-tag",
        "macos_arm64_no_cuda",
        "--status",
        "pass",
        "--seed",
        "42",
        "--metric",
        "grad_norm=1.24",
        "--claim-id",
        "CLAIM-01",
        "--delta",
        "0.0",
        "--notes",
        "Mask axis fixed at dim=2",
        "--block-duplicate-retry",
    )
    assert res_retry_ok.returncode == 0, res_retry_ok.stderr
    assert json.loads(res_retry_ok.stdout)["run_id"] == "RUN-002"

    res_resolve = _run_cli(
        "--run-dir",
        str(run_dir),
        "resolve-bug",
        "--bug-id",
        "BUG-001",
        "--fix",
        "Changed temporal mask unsqueeze from dim=1 to dim=2.",
        "--verified-by-run",
        "RUN-002",
    )
    assert res_resolve.returncode == 0, res_resolve.stderr
    assert json.loads(res_resolve.stdout)["resolved"] is True

    res_mod_ready = _run_cli(
        "--run-dir",
        str(run_dir),
        "track-module",
        "--module-id",
        "MOD-01",
        "--name",
        "DSTATemporalEncoder",
        "--paper-anchor",
        "Section 3.2, Eq. 5",
        "--input-shape",
        "(B, 5, 17, 256)",
        "--output-shape",
        "(B, 17, 256)",
        "--assumption",
        "warmup_steps=1000",
        "--shape-ok",
        "--grad-ok",
        "--det-ok",
        "--overfit-ok",
        "--ablation-note",
        "Matches single-batch target loss < 1e-3",
    )
    assert res_mod_ready.returncode == 0, res_mod_ready.stderr
    assert json.loads(res_mod_ready.stdout)["all_sanity_gates_passed"] is True

    # 7. render explicitly and verify REPRODUCTION_LOG.md contents
    res_render = _run_cli("render", "--run-dir", str(run_dir))
    assert res_render.returncode == 0, res_render.stderr
    md_path = Path(json.loads(res_render.stdout)["markdown_log"])
    md_content = md_path.read_text(encoding="utf-8")
    assert "RESOLVED (RUN-002)" in md_content
    assert "READY (4/4)" in md_content
    assert "RUN-002" in md_content
    assert "grad_norm=1.24" in md_content

    # 8. resolve-bug also enforces banned defamatory check -> exit 6
    res_resolve_banned = _run_cli(
        "--run-dir",
        str(run_dir),
        "resolve-bug",
        "--bug-id",
        "BUG-001",
        "--fix",
        "Confirmed \u9020\u5047 in official evaluation loop",
    )
    assert res_resolve_banned.returncode == 6
    assert "OutreachPolicyError" in res_resolve_banned.stderr

    # 9. Malformed --metric and --assign return exit 1
    assert _run_cli("--run-dir", str(run_dir), "plan", "--assign", "missing_equals").returncode == 1
    assert (
        _run_cli(
            "--run-dir",
            str(run_dir),
            "log-run",
            "--stage",
            "gate_and_claim",
            "--agent",
            "scout",
            "--commit-or-module",
            "c1",
            "--command",
            "echo ok",
            "--hardware-tag",
            "macos_arm64_no_cuda",
            "--status",
            "pass",
            "--metric",
            "mAP=not_a_float",
        ).returncode
        == 1
    )


def test_update_existing_bug_in_place_and_complete_all_ladder_stages(tmp_path: Path) -> None:
    ledger = ReproductionLedger(run_dir=tmp_path / "full_ladder")
    plan = ledger.initialize(
        paper_id="arxiv:2403.19926",
        paper_title="Complete Ladder Run",
        canonical_venue="CVPR 2024",
        repro_mode=ReproMode.OFFICIAL_CHECKPOINT,
    )

    b1 = ledger.record_bug(
        category=BugCategory.CHECKPOINT_MISMATCH,
        title="Initial key prefix mismatch",
        paper_anchor="Table 1",
        code_anchor="load.py#L20",
        symptom="module. prefix in state_dict",
        root_cause="DDP wrapper saved module. prefix",
    )
    assert b1.bug_id == "BUG-001"

    updated_b1 = ledger.record_bug(
        bug_id="BUG-001",
        category=BugCategory.CHECKPOINT_MISMATCH,
        title="DDP module. prefix mismatch",
        paper_anchor="Table 1",
        code_anchor="load.py#L20-L28",
        symptom="module. prefix in state_dict keys",
        root_cause="DistributedDataParallel wrapper saved 'module.' key prefix",
        innocent_check_status=InnocentCheckStatus.CONFIRMED_CAUSE,
        severity=SeverityTier.MINOR_FLAW,
    )
    assert updated_b1.bug_id == "BUG-001"
    assert len(ledger.list_bugs()) == 1
    assert updated_b1.severity is SeverityTier.MINOR_FLAW

    ledger.resolve_bug(
        bug_id="BUG-001",
        fix_or_workaround="Stripped 'module.' prefix before strict=True load_state_dict.",
        verified_by_run_id="RUN-001",
    )

    for stage in plan.ladder_targets:
        ledger.append_run(
            stage=stage,
            agent_role="verifier",
            commit_or_module="a1b2c3d",
            command=f"uv run python verify_{stage.value}.py",
            hardware_tag="linux_nvidia_cuda",
            status=RunStatus.PASS,
            metrics={"mAP": 79.7},
            delta_vs_paper=0.0,
        )

    final_summary = ledger.summarize()
    assert final_summary.completed_stages == plan.ladder_targets
    assert final_summary.current_stage is LadderStage.COUNTER_EXPERIMENT
    assert final_summary.open_bugs == 0
    assert final_summary.resolved_bugs == 1
    assert "All verification ladder stages passed" in final_summary.next_recommended_action

