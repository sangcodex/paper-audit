# From-Zero Clean-Room Implementation and Continuous Multi-Agent Loop Manual

This reference governs upfront reproduction planning (`ThinkingPlan`), 4-role multi-agent concurrent orchestration (`/swarm` and parallel subagents), the 5-Gate Clean-Room Verification Ladder (`Z1..Z5`) for building missing or incomplete paper code from scratch (`from_zero`), and the persistent state machine enforced by `scripts/manage_ledger.py`.

## Table of Contents

- [1. Upfront Reproduction Thinking Blueprint (ThinkingPlan)](#1-upfront-reproduction-thinking-blueprint-thinkingplan)
  - [1.1 Decomposing Core Scientific Claim vs Engineering Scaffolding](#11-decomposing-core-scientific-claim-vs-engineering-scaffolding)
  - [1.2 Selecting ReproMode Across Artifact and Hardware Realities](#12-selecting-repromode-across-artifact-and-hardware-realities)
  - [1.3 Predicting High-Risk Equations and Silent Failure Hotspots](#13-predicting-high-risk-equations-and-silent-failure-hotspots)
- [2. Multi-Agent Concurrent Orchestration](#2-multi-agent-concurrent-orchestration)
  - [2.1 Four-Role Fan-Out Topology and Disjoint File Ownership](#21-four-role-fan-out-topology-and-disjoint-file-ownership)
  - [2.2 Ledger-Mediated Handoffs and Anti-Self-Grading Invariant](#22-ledger-mediated-handoffs-and-anti-self-grading-invariant)
- [3. From-Zero Paper-to-Code Protocol (5-Gate Clean-Room Ladder)](#3-from-zero-paper-to-code-protocol-5-gate-clean-room-ladder)
  - [3.1 Unstated Hyperparameter Logging (missing_spec_for_from_zero)](#31-unstated-hyperparameter-logging-missing_spec_for_from_zero)
  - [3.2 Progressive Clean-Room Verification Gates (Z1 through Z5)](#32-progressive-clean-room-verification-gates-z1-through-z5)
  - [3.3 Runnable Gate Z1 to Z4 Verification Harness](#33-runnable-gate-z1-to-z4-verification-harness)
- [4. Continuous Multi-Round Loop and Persistent Ledger](#4-continuous-multi-round-loop-and-persistent-ledger)
  - [4.1 scripts/manage_ledger.py Commands and Exit-Code Contract](#41-scriptsmanage_ledgerpy-commands-and-exit-code-contract)
  - [4.2 DuplicateRetryLoopError (Exit 7) Recovery Loop](#42-duplicateretrylooperror-exit-7-recovery-loop)
  - [4.3 BugCategory Taxonomy, LadderStage Progression, and REPRODUCTION_LOG.md](#43-bugcategory-taxonomy-ladderstage-progression-and-reproduction_logmd)

---

## 1. Upfront Reproduction Thinking Blueprint (ThinkingPlan)

### 1.1 Decomposing Core Scientific Claim vs Engineering Scaffolding

Before installing dependencies or writing a single `nn.Module`, separate the paper into two disjoint layers inside `thinking_plan.json`:
1. **Core Scientific Claim (`core_hypothesis`)**: The exact mathematical or algorithmic delta the paper claims over its nearest fair baseline (for example, *"Decoupled spatial-temporal token aggregation reduces Human3.6M MPJPE from 40.9 mm to 39.8 mm under identical 243-frame CPN detections"*).
2. **Engineering Scaffolding**: Data loaders, coordinate transforms, pretrained backbones, optimizer warmup/decay schedules, and post-processing decoders. Most reproduction failures originate either in misaligned scaffolding flags or in unstated coupling between scaffolding and the novel module.

### 1.2 Selecting ReproMode Across Artifact and Hardware Realities

Select one deterministic `ReproMode` upfront when running `scripts/manage_ledger.py init`:

| `ReproMode` Value | When to Select | Mandatory Ladder Path |
|---|---|---|
| `official_checkpoint` | Official author repository **and** official pretrained checkpoints are publicly downloadable. | `gate_and_claim` -> `env_and_lock` -> `audit_checkpoint.py` (`strict_match`) -> deterministic smoke (`shape_and_grad_sanity`) -> `full_benchmark_eval` (or `CPU FP32` subset within `honest_boundary_tag`) -> `counter_experiment` if a discrepancy emerges. |
| `official_retrain` | Official training repository exists, but checkpoints are unreleased, corrupted (`strict_match == False`), or require multi-seed training verification on `linux_nvidia_cuda`. | `gate_and_claim` -> `env_and_lock` -> `shape_and_grad_sanity` -> `single_batch_overfit` -> `subset_convergence` -> `full_benchmark_eval` -> `counter_experiment`. |
| `from_zero` | Official repository is absent ("code coming soon"), omits core modules/training loaders, or fails irreparably against the paper's equations. | Clean-room build passing **all 5 From-Zero Gates (`Z1..Z5`)** tracked via `manage_ledger.py track-module` before full-scale benchmark training. |

### 1.3 Predicting High-Risk Equations and Silent Failure Hotspots

Populate `risk_hotspots` via `manage_ledger.py plan --risk "..."` before coding by scanning the paper for:
- Multi-axis tensor reshapes (`B, T, J, C` flattened into `B*T, J, C` or `B*J, T, C`, where `view` without `transpose().contiguous()` silently scrambles spatial and temporal axes).
- Masked attention, variable-length sequence padding, or visibility-weighted losses lacking explicit denominator clamping.
- Multi-term objectives ($L = L_1 + \lambda_2 L_2 + \lambda_3 L_3$) where balancing weights $\lambda_i$, gradient clipping, or stop-gradient boundaries are mentioned only in passing or omitted from tables.

---

## 2. Multi-Agent Concurrent Orchestration

### 2.1 Four-Role Fan-Out Topology and Disjoint File Ownership

When orchestrating parallel subagents or an active `/swarm`, split work across four non-overlapping roles so two agents never edit the same file concurrently:

| Role Key | Primary Responsibility | Owned Files inside `runs/<paper-slug>/` | Isolation Rule |
|---|---|---|---|
| `scout` (`Scout & Gatekeeper`) | Runs `discover_scholar.py`, `verify_gate.py`, and `extract_contacts.py`; freezes `claim_ledger.json` and initializes `thinking_plan.json`. | `gate_decision.json`, `contacts.json`, `claim_ledger.json`, `thinking_plan.json` | Read-only after initialization; blocks swarm immediately on exit codes `2`, `3`, or `4`. |
| `auditor` (`Math-to-Code & Leakage Auditor`) | Traces paper equations against official or clean-room code; checks 8 silent bug classes and data leakage; logs defects/missing specs. | `code_math_trace.md`, `bug_ledger.jsonl` (via `manage_ledger.py log-bug`) | Never modifies target repo or clean-room training scripts. |
| `builder` (`Env & From-Zero Builder`) | Runs `audit_environment.py` and `audit_checkpoint.py`; implements clean-room modules or environment fixes in an isolated worktree/`.venv`; executes `Z1..Z5` gates and runs. | `clean_room/`, `.venv/`, `from_zero_modules.json`, `experiment_runs.jsonl` | Uses dedicated worktree (`workspace:"share"`) when building alongside concurrent audits. |
| `verifier` (`Skeptic & Independent Verifier`) | Re-runs decisive evaluation and `do(X)` counter-experiments independently; validates all 7 `innocent_checks`; calls `resolve-bug` and `preflight_outreach.py`. | `finding.json`, `outreach_drafts/*` | Holds exclusive authority to mark bugs resolved or prepare HITL outreach packets. |

### 2.2 Ledger-Mediated Handoffs and Anti-Self-Grading Invariant

1. **Ledger as Single Source of Truth**: Agents hand off exact artifact IDs (`MOD-01`, `BUG-003`, `RUN-007`) recorded in `runs/<paper-slug>/` rather than summarizing metrics from memory.
2. **Hard Anti-Self-Grading Rule**: The `Env & From-Zero Builder` is **forbidden** from certifying its own final benchmark parity or adjudicating defect severity. An optimistic builder under pressure will rationalize a gap or over-tune clean-room hyperparameters on the test split. The `Skeptic & Independent Verifier` must independently inspect test-split isolation, confirm `innocent_checks`, and verify every reported metric against raw run logs and `claim_ledger.json`.

---

## 3. From-Zero Paper-to-Code Protocol (5-Gate Clean-Room Ladder)

### 3.1 Unstated Hyperparameter Logging (missing_spec_for_from_zero)

Top-venue papers regularly omit implementation constants required for executable code (weight initialization scheme, LayerNorm epsilon, dropout placement, warmup epoch count, learning-rate decay floor, gradient clip norm, or padding value). In `from_zero` mode:
- **Never silently invent hidden architectural enhancements** (extra residual blocks, undisclosed pretrained backbones, or test-set early stopping) to force metrics close to the paper.
- Choose the most standard baseline default from the paper's cited upstream codebase, declare it explicitly in `--assumption` on `track-module`, and log an auditable record via `manage_ledger.py log-bug --category missing_spec_for_from_zero`.

### 3.2 Progressive Clean-Room Verification Gates (Z1 through Z5)

Every clean-room module (`MOD-01`, `MOD-02`, ...) and assembled model must clear five progressive gates in strict sequence before launching full multi-epoch benchmark training:

| Gate | Name & `manage_ledger.py` Flag | Exact Pass Criterion | Silent Bug Caught Before Burning Compute |
|---|---|---|---|
| **Gate Z1** | **Shape, Dtype, and Broadcast Assertions** (`--shape-ok`) | Assert exact input/output shapes (`(B, T, J, C)`) and dtypes at module boundaries using prime/distinct dummy dimensions (e.g., `B=2, T=5, J=17, C=32`) so transposed axes cannot accidentally match. | Silent `(B, 1)` vs `(B, N)` broadcasting; swapped spatial/temporal axes after `.view()`. |
| **Gate Z2** | **Finite Gradient Flow and Stop-Grad/Mask Isolation** (`--grad-ok`) | Run backward pass with padded/masked inputs: every intended trainable parameter has finite non-zero `.grad` (`norm > 0`); detached branches have `grad is None`; corrupting masked padding positions changes unmasked outputs and gradients by `0.0`. | Dead auxiliary modules; broken `.detach()` boundaries; padding tokens leaking into attention or BatchNorm/LayerNorm. |
| **Gate Z3** | **Eval Determinism and Batch-Size Invariance (`B=1 vs B=8`)** (`--det-ok`) | Under `model.eval()` and `torch.inference_mode()` (`FP32`), two repeated passes yield `max_abs_diff == 0.0`, **and** sample `0` evaluated alone (`B=1`) matches slice `[0]` of a batch (`B=8`) within `1e-5`. | Active test-time stochasticity; cross-sample leakage across the batch dimension via mis-indexed `.reshape()`. |
| **Gate Z4** | **Single-Batch Overfit (`>= 90%` Loss Drop)** (`--overfit-ok`) | Disable data augmentation and dropout; train on 1 fixed real mini-batch (`4--16` samples) for `50--200` steps. Require `>= 90%` loss reduction (`final_loss <= 0.10 * initial_loss`) with finite gradients. | Inverted loss sign, learning-rate/optimizer miswiring, broken coordinate decoding, or detached prediction head. |
| **Gate Z5** | **Same-Loop Strawman Baseline vs Proposed Module Ablation** (`--ablation-note`) | Inside the **exact same** clean-room data loader, optimizer, and step budget on a controlled subset (`subset_convergence`), compare `Strawman Baseline (Module OFF)` against `Proposed Module (Module ON)`. | Distinguishes genuine algorithmic gain from data-pipeline bugs or broken scaffolding before full training. |

### 3.3 Runnable Gate Z1 to Z4 Verification Harness

Execute a self-contained PyTorch verification script like the pattern below inside the isolated virtual environment before setting `--shape-ok --grad-ok --det-ok --overfit-ok`:

```python
from __future__ import annotations

import torch
from torch import nn


def verify_clean_room_module(
    model: nn.Module,
    sample_batch: torch.Tensor,
    target_batch: torch.Tensor,
    loss_fn: nn.Module,
    expected_out_shape: tuple[int, ...],
) -> None:
    torch.manual_seed(42)
    # Gate Z1: Exact shape and dtype check with distinct axis sizes
    model.train()
    out = model(sample_batch)
    assert tuple(out.shape) == expected_out_shape, f"Z1 shape mismatch: {out.shape}"
    assert torch.isfinite(out).all(), "Z1 non-finite forward output"

    # Gate Z2: Finite non-zero gradient flow across all trainable parameters
    model.zero_grad(set_to_none=True)
    loss0 = loss_fn(out, target_batch)
    loss0.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Z2 missing grad on {name}"
            assert torch.isfinite(param.grad).all(), f"Z2 non-finite grad on {name}"
            assert float(param.grad.abs().sum().item()) > 0.0, f"Z2 zero grad on {name}"

    # Gate Z3: Eval determinism and B=1 vs B=N batch-size invariance (FP32)
    model.eval()
    with torch.inference_mode():
        ref_a = model(sample_batch)
        ref_b = model(sample_batch)
        assert float((ref_a - ref_b).abs().max().item()) == 0.0, "Z3 non-deterministic eval"
        solo = model(sample_batch[:1])
        batch_diff = float((solo - ref_a[:1]).abs().max().item())
        assert batch_diff <= 1e-5, f"Z3 cross-batch leakage: max_abs_diff={batch_diff}"

    # Gate Z4: Single-batch overfit (>= 90% loss drop on fixed mini-batch)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.0)
    initial_loss: float | None = None
    final_loss = 0.0
    for _ in range(150):
        optimizer.zero_grad(set_to_none=True)
        step_loss = loss_fn(model(sample_batch), target_batch)
        if initial_loss is None:
            initial_loss = float(step_loss.item())
        step_loss.backward()
        optimizer.step()
        final_loss = float(step_loss.item())
    assert initial_loss is not None and final_loss <= 0.10 * initial_loss, (
        f"Z4 overfit failed: initial={initial_loss:.6f}, final={final_loss:.6f}"
    )
```

---

## 4. Continuous Multi-Round Loop and Persistent Ledger

### 4.1 scripts/manage_ledger.py Commands and Exit-Code Contract

**Run** `scripts/manage_ledger.py` at every state transition so multi-hour or multi-agent sessions survive context compaction with zero lost evidence:

```bash
# 1. Initialize run directory and upfront ThinkingPlan
uv run --directory paper-audit python scripts/manage_ledger.py \
  --run-dir ./runs/dsta_cvpr \
  init --paper-id "arxiv:2403.19926" \
  --title "Video-Based Human Pose Regression via Decoupled Space-Time Aggregation" \
  --venue "CVPR" --mode from_zero \
  --hypothesis "Decoupled spatial-temporal aggregation improves sequence regression over coupled baseline."

# 2. Record risk hotspots and multi-agent role assignments
uv run --directory paper-audit python scripts/manage_ledger.py \
  --run-dir ./runs/dsta_cvpr \
  plan --risk "Multi-frame window stride and visibility mask denominator unstated in Sec. 3.2" \
  --assign scout="Freeze claim_ledger.json" \
  --assign auditor="Audit Eq. 1-10 vs clean_room/" \
  --assign builder="Pass Z1-Z5 gates" \
  --assign verifier="Run independent ablation & innocent_checks"

# 3. Track From-Zero module progress across Z1..Z5
uv run --directory paper-audit python scripts/manage_ledger.py \
  --run-dir ./runs/dsta_cvpr \
  track-module --module-id MOD-01 --name "DecoupledSTA" \
  --paper-anchor "Sec. 3.2, Eq. (3)-(7)" \
  --input-shape "(B, T, J, C)" --output-shape "(B, J, 3)" \
  --assumption "LayerNorm eps=1e-6; AdamW cosine decay floor=1e-6" \
  --shape-ok --grad-ok --det-ok --overfit-ok \
  --ablation-note "Z5 10% subset: Strawman 48.2 mm -> DecoupledSTA 44.9 mm"

# 4. Log unstated assumptions, silent bugs, or runtime crashes
uv run --directory paper-audit python scripts/manage_ledger.py \
  --run-dir ./runs/dsta_cvpr \
  log-bug --category missing_spec_for_from_zero \
  --title "Temporal dropout rate unstated in Section 3.2" \
  --paper-anchor "Sec. 3.2, Eq. (6)" \
  --code-anchor "clean_room/dsta_block.py#L48" \
  --symptom "Paper omits dropout probability between spatial and temporal branches" \
  --root-cause "Defaulted to p=0.1 matching upstream baseline config"

# 5. Log every execution iteration with duplicate-crash loop protection
uv run --directory paper-audit python scripts/manage_ledger.py \
  --run-dir ./runs/dsta_cvpr \
  log-run --stage single_batch_overfit --agent builder \
  --commit-or-module "MOD-01@v2" \
  --command "uv run python clean_room/verify_z1_z4.py" \
  --hardware-tag macos_arm64_no_cuda --status pass --seed 42 \
  --metric initial_loss=1.240 --metric final_loss=0.041 \
  --block-duplicate-retry

# 6. Resolve a bug once verified by a passing run and query next autonomous action
uv run --directory paper-audit python scripts/manage_ledger.py \
  --run-dir ./runs/dsta_cvpr \
  resolve-bug --bug-id BUG-001 --fix "Pinned p=0.1 and verified Z5 subset gain" \
  --verified-by-run RUN-001

uv run --directory paper-audit python scripts/manage_ledger.py \
  --run-dir ./runs/dsta_cvpr status
```

Exit codes for `scripts/manage_ledger.py`:
- **`0`**: State atomically persisted and `REPRODUCTION_LOG.md` re-rendered.
- **`7`**: `DuplicateRetryLoopError` -- identical `(command, commit_or_module, hardware_tag)` already ended in `crash` or `blocked`.
- **`6`**: `OutreachPolicyError` -- banned defamatory/accusatory term detected in bug title, symptom, root cause, or fix.
- **`1`**: CLI argument, schema, or filesystem error.

### 4.2 DuplicateRetryLoopError (Exit 7) Recovery Loop

Autonomous agents frequently get trapped re-running a failing training command without altering any variable. Always pass `--block-duplicate-retry` to `manage_ledger.py log-run`. If exit code **`7`** fires:
1. **Halt execution immediately** -- do not re-execute the command under a different shell wrapper to evade deduplication.
2. Inspect the traceback and **Run** `manage_ledger.py log-bug` with the appropriate `BugCategory` (`runtime_crash`, `env_dependency`, `silent_tensor_bug`, etc.).
3. Apply a concrete mutation (new Git commit, incremented module revision `MOD-01@v2`, updated lockfile, or corrected CLI flag).
4. Execute the mutated run, log it via `log-run --block-duplicate-retry`, and close the open bug via `resolve-bug --bug-id BUG-xxx --verified-by-run RUN-yyy`.

### 4.3 BugCategory Taxonomy, LadderStage Progression, and REPRODUCTION_LOG.md

- **Allowed `BugCategory` values**: `env_dependency`, `math_code_mismatch`, `silent_tensor_bug`, `data_split_or_leakage`, `missing_spec_for_from_zero`, `checkpoint_mismatch`, `hardware_precision`, `runtime_crash`.
- **Ordered `LadderStage` values**: `gate_and_claim` -> `env_and_lock` -> `shape_and_grad_sanity` -> `single_batch_overfit` -> `subset_convergence` -> `full_benchmark_eval` -> `counter_experiment`.
- **Allowed `RunStatus` values**: `pass`, `metric_gap`, `crash`, `blocked`.
- **Persistent `runs/<paper-slug>/` Artifact Contract**:
  - `thinking_plan.json` (mode, hypothesis, risk hotspots, multi-agent assignments)
  - `from_zero_modules.json` (`Z1..Z4` boolean gates, `Z5` ablation note, unspecified paper assumptions)
  - `bug_ledger.jsonl` (`BUG-001..N` append/update audit trail)
  - `experiment_runs.jsonl` (`RUN-001..N` append-only chronological execution trail)
  - `REPRODUCTION_LOG.md` (auto-rendered 5-section English dashboard featuring `next_recommended_action`, Thinking Plan & Role Table, From-Zero Module Gate Matrix, Persistent Bug/Missing-Spec Ledger, and Chronological Experiment Run Log).
