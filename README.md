# paper-audit

[![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](./LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square&logo=python&logoColor=white)](./pyproject.toml)
[![Agent Skill: SKILL.md (100% EN)](https://img.shields.io/badge/Agent_Skill-SKILL.md_(100%25_EN)-059669?style=flat-square)](./SKILL.md)
[![Multi-Agent: /swarm Ready](https://img.shields.io/badge/Multi--Agent-%2Fswarm_Ready-0284c7?style=flat-square)](#multi-agent-concurrent-topology--from-zero-verification)
[![Venue Gate: Top Conferences Only](https://img.shields.io/badge/Venue_Gate-Top_Conferences_Only-7c3aed?style=flat-square)](#venue--thesis-gate)
[![Outreach: HITL Locked](https://img.shields.io/badge/Outreach-HITL_Locked-d97706?style=flat-square)](#reasonable-skepticism--outreach-matrix)

**English** | [简体中文](./README.zh.md) | [繁體中文](./README.zh-TW.md) | [日本語](./README.ja.md) | [한국어](./README.ko.md)

An autonomous multi-agent Agent Skill and deterministic async Python CLI toolkit for disambiguating scholar citation graphs, auditing or clean-room reproducing peer-reviewed top-venue conference papers, maintaining persistent bug and experiment ledgers, filtering discrepancies through four-step skepticism, and drafting HITL-locked academic correspondence.

> [!IMPORTANT]
> **Hard Scope & Autonomous Safety Boundaries:**
> 1. **Top-Venue Conferences Only (Theses Hard-Rejected)**: Multi-signal gating admits verified peer-reviewed top-venue main tracks (plus allowlisted journal-hosted conference tracks such as `SIGGRAPH / ACM TOG`, `PVLDB`, `PACMPL`, `SIGMOD`, and `FSE`) and deterministically rejects Bachelor's, Master's, and PhD theses (`reject_thesis`, exit code `3`) before any setup begins.
> 2. **Multi-Agent Continuous & From-Zero Verification Ladder**: Coordinates upfront `ThinkingPlan` blueprints, four-role parallel agent fan-out, a 5-gate clean-room From-Zero ladder (`Z1..Z5`) when official code is missing or incomplete, and an atomic JSONL bug/run ledger (`manage_ledger.py`) with duplicate-crash retry blocking (exit code `7`).
> 3. **Honest Hardware Accounting**: Host capability detection separates `linux_nvidia_cuda` full benchmark parity from `macos_arm64_no_cuda` / `cpu_only_no_cuda` static, checkpoint `state_dict`, and `CPU FP32` subset verification—never extrapolating CUDA throughput or labeling `MPS`-only numerical drift as a paper defect.
> 4. **Human-in-the-Loop (HITL) Outbound Lock**: GitHub Issues, backward-compatible `--legacy-*` surgical PRs, and formal academic emails jointly addressing **Corresponding Author + First Author** are written strictly as local pre-flight drafts; zero external network writes or email dispatches ever execute autonomously.

## Architecture

```mermaid
flowchart LR
    A["Scholar / Paper Input"] --> B{"Gate A/B: Thesis & Top-Venue Check"}
    B -- "Thesis / Workshop / Preprint" --> X["Deterministic Reject (Exit 3 or 4)"]
    B -- "accept_top_venue (Exit 0)" --> C["ThinkingPlan & Multi-Agent Fan-Out"]
    C --> D1["Track A/B: Official Audit (--exclude-newer & strict state_dict)"]
    C --> D2["Track C: From-Zero 5-Gate Clean-Room Build (Z1..Z5)"]
    D1 --> E["Persistent Bug & Run Ledger (manage_ledger.py)"]
    D2 --> E
    E --> F{"4-Step Skepticism Filter & do(X) Check"}
    F --> G["HITL Pre-Flight Packet (Issue / Surgical PR / First+Corresponding Email)"]
```

## Multi-Agent Concurrent Topology & From-Zero Verification

### 1. Four-Role Concurrent Agent Fan-Out

| Agent Role | Owned CLI Entrypoints & Scope | Isolation & Anti-Self-Grading Boundary |
| :--- | :--- | :--- |
| `Scout & Gatekeeper` | `discover_scholar.py`, `verify_gate.py`, `extract_contacts.py`; homonym disambiguation, Gate A/B provenance, verified First + Corresponding Author ledger | Read-only bibliographic & contact discovery; halts pipeline immediately on exit `2`, `3`, or `4` |
| `Math-to-Code & Leakage Auditor` | Static `Eq. (1..N) -> commit:file:line` trace, 8 silent tensor/eval bug checks, split/annotation leakage scan, `manage_ledger.py log-bug` | Read-only over target repo & TeX e-print; never mutates model or training code |
| `Env & From-Zero Builder` | `audit_environment.py`, `audit_checkpoint.py`, `manage_ledger.py track-module / log-run`; `--exclude-newer` lock, official run or `from_zero` build | Isolated worktree & `runs/<paper-slug>/`; prohibited from self-certifying final metric parity |
| `Skeptic & Independent Verifier` | Independent seed/subset re-verification, single-variable `do(X)` counter-experiments, 7-point innocent check audit, `preflight_outreach.py` | Audits Builder artifacts & `REPRODUCTION_LOG.md`; enforces `unverified_hypothesis` lock & HITL gate |

### 2. From-Zero Clean-Room 5-Gate Ladder (Z1..Z5)

| Gate | Clean-Room Verification Requirement | Ledger Enforcement (`manage_ledger.py`) |
| :---: | :--- | :--- |
| `Z1` | **Shape & Dtype Invariants**: Explicit symbolic tensor shape (`B, T, J, C`) and `dtype` assertions across every paper module | `track-module --shape-ok`; unstated hyperparameters logged as `missing_spec_for_from_zero` |
| `Z2` | **Finite Gradient Flow & Mask Isolation**: Non-zero finite gradients through all trainable parameters; causal/padding masks and `stop-grad` verified | `track-module --grad-ok`; blocks training launch until gradient isolation passes |
| `Z3` | **Eval Determinism & Batch Invariance**: `model.eval()` output parity between `B=1` and `B=8` within float tolerance (`atol=1e-5`) under fixed seed | `track-module --det-ok`; eliminates batch-stat leakage and cross-sample reshape bugs |
| `Z4` | **Single-Batch Overfit**: $\ge 90\%$ loss reduction on a frozen mini-batch (`8-32` samples) before launching any full-dataset training epoch | `track-module --overfit-ok` (`all_sanity_gates_passed == True` required before full training) |
| `Z5` | **Same-Loop Strawman Ablation**: Controlled ablation inside the identical training loop comparing the proposed module against a plain baseline | `track-module --ablation-note "..."` paired with `log-run --stage counter_experiment` |

## Quickstart

### 1. Natural-Language Autonomous Agent Prompts

- **One-Click Scholar & Citation Graph Discovery**:
  > *"Disambiguate researcher `Wenwu Yang` (`Zhejiang Gongshang University`, `pose estimation`), audit all works and upstream/downstream related papers against the top-venue and thesis gate, discover official repos and checkpoints, and rank the top reproduction candidate."*
- **Continuous Multi-Agent Official Reproduction & Checkpoint Audit**:
  > *"Run a continuous multi-agent reproduction audit on `arXiv:2403.19926`: initialize `ThinkingPlan` and `Claim Ledger`, lock dependencies with `--exclude-newer`, verify `state_dict` strictness, log every run and discrepancy via `manage_ledger.py --block-duplicate-retry`, and report within my host `honest_boundary_tag`."*
- **From-Zero Clean-Room Reproduction & Persistent Bug Ledger Audit**:
  > *"Reproduce the core module of `<Accepted Top-Venue Paper>` in `from_zero` mode across Gates `Z1..Z5`, record every unstated hyperparameter and paper-code discrepancy in `bug_ledger.jsonl`, run the 4-step skepticism filter, and generate local HITL outreach drafts."*

### 2. Deterministic CLI Execution

All network commands read outbound proxy configuration once at the process boundary (`HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` or `.env`) with zero hardcoded proxy ports:

```bash
cp .env.example .env
# Populate HTTPS_PROXY / HTTP_PROXY and SCHOLARLY_CONTACT_EMAIL in .env

# 1. Disambiguate a scholar, audit full bibliography + related graph, and score official repos/checkpoints
uv run python scripts/discover_scholar.py \
  --author "Wenwu Yang" --institution "Zhejiang Gongshang University" --topic "pose estimation" \
  --enrich-artifacts --output ./runs/wenwu_yang_dossier.json --markdown-output ./runs/wenwu_yang_dossier.md

# 2. Verify single-paper admissibility (Exit 0: accept_top_venue, 3: reject_thesis, 4: other reject)
uv run python scripts/verify_gate.py --arxiv "2403.19926" --output ./runs/dsta/gate_decision.json

# 3. Extract verified First Author (incl. co-first) + Corresponding Author contacts (zero email guessing)
uv run python scripts/extract_contacts.py \
  --arxiv "2403.19926" --repo "https://github.com/zgspose/DSTA" --output ./runs/dsta/contacts.json

# 4. Detect honest host hardware boundary, scan custom CUDA kernels, and compile temporal lockfile
uv run python scripts/audit_environment.py \
  --repo-dir ./runs/dsta/repo --compile-lock ./runs/dsta/env_manifest.lock.txt --output ./runs/dsta/environment_report.json

# 5. Streaming 8 MiB SHA256 + safe safetensors / pickletools + weights_only=True strict key audit
uv run python scripts/audit_checkpoint.py \
  --checkpoint ./runs/dsta/weights/model.safetensors --expected-keys-json ./runs/dsta/expected_keys.json \
  --strip-prefix "module." --output ./runs/dsta/checkpoint_audit.json

# 6. Initialize ThinkingPlan, track From-Zero gates, log bugs/runs with anti-loop guard, and inspect status
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta init \
  --paper-id "arxiv:2403.19926" --title "DSTA" --venue "CVPR 2024" --mode from_zero \
  --hypothesis "5-frame T=2 window reproduces Table 1 mAP"
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta plan \
  --risk "Public release hardcodes 3-frame loader" --assign auditor="Trace Eq. 1-10" --assign builder="Build Z1-Z5 module"
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta track-module \
  --module-id "MOD-01" --name "DecoupledSpaceTimeAggregator" --paper-anchor "Sec. 3.2 Eq. (5)-(9)" \
  --input-shape "(B, 5, J, C)" --output-shape "(B, J, C)" --assumption "Dropout=0.1 when unstated" \
  --shape-ok --grad-ok --det-ok --overfit-ok --ablation-note "Outperforms 3-frame baseline in matched loop"
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta log-bug \
  --category math_code_mismatch --title "Eq. (5) concat vs 1x1 conv fusion" --paper-anchor "Eq. (5)" \
  --code-anchor "dsta_std_resnet50.py:195" --symptom "32-d output vs 64-d concat" --root-cause "Conv2d(2,1) weighted sum"
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta log-run \
  --stage single_batch_overfit --agent builder --commit-or-module "MOD-01" \
  --command "uv run pytest tests/repro/test_mod01.py" --hardware-tag macos_arm64_no_cuda \
  --status pass --seed 42 --metric loss_drop_pct=94.2 --block-duplicate-retry
uv run python scripts/manage_ledger.py --run-dir ./runs/dsta status --output ./runs/dsta/ledger_status.json

# 7. Validate 4-step skepticism filter & render HITL-locked local drafts (never auto-sent)
uv run python scripts/preflight_outreach.py \
  --finding-json ./runs/dsta/finding.json --contacts-json ./runs/dsta/contacts.json --output-dir ./runs/dsta/outreach_drafts
```

### 3. CLI Exit-Code Contract

| Script | Primary Responsibility | Deterministic Exit Codes |
| :--- | :--- | :--- |
| `scripts/discover_scholar.py` | Homonym disambiguation, full bibliography + upstream/downstream/related graph, gate & artifact scoring | `0` ok · `2` homonym tie (lock via `--author-id`) · `1` runtime/config error |
| `scripts/verify_gate.py` | Gate A 3-layer thesis exclusion + Gate B top-venue main-track & journal-track verification | `0` `accept_top_venue` · `3` `reject_thesis` · `4` workshop/findings/preprint/non-top · `1` error |
| `scripts/extract_contacts.py` | TeX `%`-stripped & curly-brace expanded emails, full-page PDF scan, ORCID & verified-name commit audit | `0` ok (unpublished emails kept `null`) · `1` runtime/config error |
| `scripts/audit_environment.py` | Host CUDA vs `macos_arm64_no_cuda` detection, custom `.cu` kernel scan, `--exclude-newer` lockfile | `0` ok · `1` runtime/subprocess error |
| `scripts/audit_checkpoint.py` | Chunked 8 MiB SHA256, `safetensors` / `pickletools` allowlist + `weights_only=True`, strict key/NaN/BN check | `0` strict & healthy · `5` unsafe pickle, key/shape mismatch, or `NaN`/`Inf` · `1` IO/usage error |
| `scripts/manage_ledger.py` | Persistent `ThinkingPlan`, From-Zero `Z1..Z5` tracker, bug/run JSONL ledger & `REPRODUCTION_LOG.md` renderer | `0` updated · `7` `DuplicateRetryLoopError` · `6` `OutreachPolicyError` · `1` IO/usage error |
| `scripts/preflight_outreach.py` | 4-step filter enforcement, banned-term block, unverified PR suppression, local HITL outreach packet builder | `0` drafts written · `6` `OutreachPolicyError` · `1` IO/usage error |

## One-Line GitHub Installation Across Coding Agents

Clone directly into the standard skill discovery directory of your coding agent (never write into Cursor's internal system path `~/.cursor/skills-cursor/`):

| Agent Platform | Project-Scoped Path (Version-Controlled) | Personal / Machine-Global Path |
| :--- | :--- | :--- |
| **Antigravity** | `.agents/skills/paper-audit/SKILL.md` | `~/.gemini/config/skills/paper-audit/SKILL.md` |
| **Codex** | `.cursor/skills/paper-audit/SKILL.md` | `~/.codex/skills/paper-audit/SKILL.md` (or `~/.cursor/skills/paper-audit/`) |
| **Claude Code** | `.claude/skills/paper-audit/SKILL.md` | `~/.claude/skills/paper-audit/SKILL.md` |
| **Cursor** | `.cursor/skills/paper-audit/SKILL.md` | `~/.cursor/skills/paper-audit/SKILL.md` *(never `~/.cursor/skills-cursor/`)* |

```bash
# Antigravity (personal global or project-scoped):
git clone https://github.com/sangcodex/paper-audit.git ~/.gemini/config/skills/paper-audit

# Codex (personal global or project-scoped):
git clone https://github.com/sangcodex/paper-audit.git ~/.codex/skills/paper-audit

# Claude Code (personal global):
git clone https://github.com/sangcodex/paper-audit.git ~/.claude/skills/paper-audit

# Cursor (project-scoped or personal ~/.cursor/skills — never ~/.cursor/skills-cursor/):
git clone https://github.com/sangcodex/paper-audit.git .cursor/skills/paper-audit
```

## Venue & Thesis Gate

Configured externally via [`./config/venues.json`](./config/venues.json) across 26 peer-reviewed top conferences in Vision, ML, AI, NLP, Graphics, Data, Systems, PL/SE, Security, and HCI:

| `GateVerdict` | Exit Code | Multi-Source Detection Signals | Policy Decision |
| :--- | :---: | :--- | :--- |
| `reject_thesis` | `3` | OpenAlex/Crossref/DataCite `dissertation`, DBLP `phd/`/`ms/`, BibTeX `@phdthesis`/`@mastersthesis`, arXiv `comment` thesis markers, CNKI (`CMFD`/`CDFD`/`CDMD`)/ProQuest/ETD URLs, PDF pages 1-3 thesis cover phrases or `>= 3` metadata slots | **Hard Reject** (highest priority; never overridden) |
| `reject_workshop_or_companion` | `4` | Workshop OpenAlex Source IDs (`CVPRW`, `ACL Demo`), DOI/URL slugs (`10.1109/cvprw*`, `acl-srw`, `/workshops/`), Companion/Tutorial/Demo/Student Abstract markers | **Reject by Default** (`--allow-workshops` required to opt in) |
| `reject_findings_track` | `4` | `Findings of ACL / EMNLP / NAACL` (`10.18653/v1/*.findings-*`, OpenAlex `S4363605144`) | **Reject by Default** (`--allow-findings` required to opt in) |
| `reject_unaccepted_preprint` | `4` | Pure `arXiv` (`10.48550/*`), `bioRxiv`, `SSRN`, Crossref `posted-content`, or `Submitted to / Under review` with zero accepted venue location | **Reject** |
| `accept_top_venue` | `0` | Exact OpenAlex main-track `source_id`, verified conference DOI/proceedings URL, or allowlisted journal-hosted conference track (`SIGGRAPH / ACM TOG` Issues 4 & 6, `PVLDB`, `PACMPL`, `SIGMOD`, `FSE`) | **Admit to Reproduction Pipeline** |
| `reject_non_top_venue` | `4` | Published venues outside `./config/venues.json` | **Reject** |

## Reasonable Skepticism & Outreach Matrix

Every discrepancy must clear four sequential gates—**(1) Exact Paper & Code Anchor**, **(2) 7-Point Innocent Explanation Exhaustion**, **(3) Single-Variable Counter-Experiment (`do(X)`)**, and **(4) Quantified `claim_impact_ratio`**—before receiving a defect classification:

| `SeverityTier` | 4-Step Filter Threshold | Permitted Local Drafts (`outreach_drafts/`) | Outbound Gate |
| :--- | :--- | :--- | :---: |
| `unverified_hypothesis` | Any Step 2 check `pending` or `blocked_by_hardware` (e.g., `macos_arm64_no_cuda` MPS-only run), or missing `do(X)` counter-experiment | Polite protocol-clarification GitHub Issue + dual-author inquiry email (**Surgical PR suppressed**) | **HITL Approval Required** |
| `verified_noise` | Within multi-seed CI ($\pm 2\sigma$) or float tolerance; code difference algebraically/optimizationally equivalent (e.g., single-loss `0.5` factor) | Positive verification record in `REPRODUCTION_LOG.md`; zero bug issue or critique email | N/A |
| `minor_flaw` | Reproducible doc, unpinned dependency, or minor code delta preserving baseline rankings and core claims (`claim_impact_ratio < 0.25`) | Constructive GitHub Issue + minimal surgical PR (all checklists left unchecked `- [ ]`) | **HITL Approval Required** |
| `reproducibility_blocker` | Missing checkpoint/split/custom `.cu` kernel, crash on documented input, or unexplained gap after full CUDA & protocol alignment | Structured GitHub Issue + technical clarification email to **Corresponding + First Author** | **HITL Approval Required** |
| `fatal_defect` | Closed-loop code + `do(X)` proof of train/test data leakage, undisclosed GT-vs-detector protocol conflation, or broken core math overturning the claim | Fact-only technical verification email to **Corresponding + First Author** + reproducible `do(X)` bundle & `--legacy-*` surgical PR | **HITL Approval Required** |

## Repository Structure & Persistent Run Artifacts

```text
paper-audit/
├── README.md                             # Primary English landing page (1:1 multilingual parity)
├── README.zh.md                          # Simplified Chinese documentation
├── README.zh-TW.md                       # Traditional Chinese documentation
├── README.ja.md                          # Japanese documentation
├── README.ko.md                          # Korean documentation
├── LICENSE                               # MIT License
├── SKILL.md                              # 100% English Agent Skill specification
├── pyproject.toml                        # Python >= 3.11 package manifest (httpx, pypdf, safetensors)
├── .env.example                          # Process-boundary configuration template (zero hardcoded ports)
├── config/venues.json                    # Externalized 26-conference & journal-track registry
├── references/                           # 100% English 1-level domain manuals linked from SKILL.md
│   ├── venue-and-thesis-gate.md
│   ├── env-and-checkpoint.md
│   ├── from-zero-and-continuous-loop.md
│   ├── skepticism-and-outreach.md
│   └── readme-blueprint.md
├── scripts/                              # 7 deterministic CLI entrypoints executed via uv
└── paper_audit/ & tests/                 # Async domain engine, ledger state machine & pytest suite
```

Each reproduction run persists an atomic, resumable state bundle under `runs/<paper-slug>/`:

```text
runs/<paper-slug>/
├── gate_decision.json                    # GateVerdict + multi-source GateSignal provenance
├── thinking_plan.json                    # Upfront ThinkingPlan, repro_mode & multi-agent role map
├── claim_ledger.json                     # Frozen Table/Eq anchors, split counts & eval protocol flags
├── environment_report.json               # Host honest_boundary_tag & custom CUDA kernel scan
├── env_manifest.lock.txt                 # uv --exclude-newer <repo-commit-date> temporal lockfile
├── checkpoint_audit.json                 # 8 MiB streaming SHA256, safe load & strict state_dict report
├── from_zero_modules.json                # Clean-room Z1..Z5 gate states & unspecified assumptions
├── bug_ledger.jsonl                      # Append-only BUG-xxx discrepancies & missing-spec records
├── experiment_runs.jsonl                 # Append-only RUN-xxx execution log & duplicate-retry guard
├── REPRODUCTION_LOG.md                   # Auto-rendered dashboard & next_recommended_action state
├── contacts.json                         # First + Corresponding Author contacts & provenance trace
└── outreach_drafts/                      # Local HITL pre-flight drafts (never auto-submitted)
    ├── preflight_summary.md
    ├── github_issue.md
    ├── surgical_pr.md                    # Suppressed automatically when unverified_hypothesis
    └── academic_email.txt
```

## Configuration & Honest Hardware Boundaries

All external endpoints, proxy URLs, rate intervals, and streaming byte caps are validated once at the process boundary via [`./.env.example`](./.env.example):

| Environment Variable | Required | Purpose |
| :--- | :---: | :--- |
| `HTTPS_PROXY` / `HTTP_PROXY` / `ALL_PROXY` | Session-dependent | Outbound proxy URL read at process boundary; never defaulted to a hardcoded port in code. |
| `SCHOLARLY_CONTACT_EMAIL` | Recommended | Polite-pool `mailto` identification for OpenAlex and Crossref REST queries. |
| `REQUEST_TIMEOUT_S` / `CROSSREF_MAX_CONCURRENCY` | Optional | Per-request timeout (`25.0s`) and Crossref concurrency semaphore (`1..3`). |
| `ARXIV_MIN_INTERVAL_S` / `MAX_EPRINT_BYTES` / `MAX_PDF_BYTES` | Optional | arXiv `>= 3.0s` monotonic rate spacing and streaming byte caps (`20 MiB` TeX, `15 MiB` PDF). |
| `OPENALEX_API_KEY` / `SEMANTIC_SCHOLAR_API_KEY` / `GITHUB_TOKEN` / `HF_TOKEN` | Optional | Authenticated quota tiers for OpenAlex, Semantic Scholar, GitHub REST, and HuggingFace Hub. |

### Host Hardware Capability Tags (honest_boundary_tag)

| `honest_boundary_tag` | Host Condition | Allowed Verification Claims | Forbidden Claims |
| :--- | :--- | :--- | :--- |
| `linux_nvidia_cuda` | Linux + NVIDIA CUDA GPU | Full checkpoint metric parity, custom `.cu` kernel execution, multi-seed retraining, hardware-normalized latency | Raw wall-clock parity across mismatched GPU SKUs without precision/device annotation |
| `other_nvidia_cuda` | Non-Linux OS + NVIDIA CUDA GPU | Single-GPU CUDA checkpoint eval, static code/leakage audit, non-`nccl` training sanity | Unverified Linux-only `nccl` distributed or Triton kernel behavior |
| `macos_arm64_no_cuda` | Apple Silicon (`MPS` + `CPU`, no CUDA) | Claim Ledger, Eq-to-code trace, data leakage audit, streaming SHA256 & strict `state_dict`, `CPU FP32` subset smoke | Calling `MPS`-only metric gaps paper defects; fabricating or extrapolating CUDA throughput |
| `cpu_only_no_cuda` | CPU-only host (no CUDA) | Full static code-math & leakage audit, safe checkpoint strict key audit, `CPU FP32` deterministic forward smoke | Claiming multi-GPU training reproduction, AMP trajectory parity, or custom CUDA op verification |

## Responsible Academic Disclosure Pledge

- **Dual-Author Respect**: Formal emails address **Corresponding Author + First Author** (including equal-contribution co-first authors) from the first message, pairing codebase familiarity with long-term correspondence stewardship.
- **Zero Email Fabrication**: Emails are extracted strictly from `%`-comment-stripped TeX sources, full-page PDF scans, public ORCID records, or name-verified commits; unpublished addresses remain `[UNVERIFIED — NOT PUBLISHED IN PRIMARY SOURCES]`.
- **Epistemic Hygiene & Loop Safety**: Defamatory accusations (`fraud`, `fake`, `fabricated`, `academic misconduct`) are mechanically blocked (`OutreachPolicyError`, exit code `6`) across both outreach drafts and bug ledgers, while identical failing retries are blocked (`DuplicateRetryLoopError`, exit code `7`).
- **Anti-Bot & Deserialization Safety**: Upstream PoW/CAPTCHA walls fail closed (`ProviderChallengeError`) without bypass attempts, and untrusted checkpoints never execute `torch.load(..., weights_only=False)`.

## Verification & License

```bash
uv run pytest
```

Released under the **MIT License** (see [`./LICENSE`](./LICENSE), [`./pyproject.toml`](./pyproject.toml), and [`./SKILL.md`](./SKILL.md)).
