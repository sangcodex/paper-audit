# Flagship Multilingual Open-Source README Blueprint

This reference defines the positive **10-block flagship open-source README anatomy** and **5-language 1:1 parity contract** (`README.md`, `README.zh.md`, `README.zh-TW.md`, `README.ja.md`, `README.ko.md`) for top-venue paper reproduction repositories and research-auditing Agent Skills. A concrete structural blueprint prevents prototype hallucination (inventing fictional Rust/Cargo/Slurm CLIs), missing governance matrices, broken ASCII box diagrams, and language-file inversion.

## Table of Contents

- [1. Structural Design Principles](#1-structural-design-principles)
- [2. The Canonical 10-Block Flagship README Anatomy](#2-the-canonical-10-block-flagship-readme-anatomy)
  - [2.1 Blocks 1 to 4: First-Screen Identity, Scope Callout, Mermaid Pipeline, and Quickstart](#21-blocks-1-to-4-first-screen-identity-scope-callout-mermaid-pipeline-and-quickstart)
  - [2.2 Blocks 5 to 7: Coding Agent Installation, Governance Matrices, and Artifact Tree](#22-blocks-5-to-7-coding-agent-installation-governance-matrices-and-artifact-tree)
  - [2.3 Blocks 8 to 10: Boundary Configuration, Responsible Disclosure Pledge, and License](#23-blocks-8-to-10-boundary-configuration-responsible-disclosure-pledge-and-license)
- [3. Five-Language 1:1 Parity Contract](#3-five-language-11-parity-contract)
- [4. Pre-Delivery README Verification Checklist](#4-pre-delivery-readme-verification-checklist)

---

## 1. Structural Design Principles

Modeled on the empirical structure of flagship engineering and Agent Skill repositories (`astral-sh/uv`, `astral-sh/ruff`, `anthropics/skills`, `huggingface/accelerate`, and `stanford-oval/storm`), every flagship README suite enforces four invariants:

1. **1:1 Binding to Real Repository Contracts**: Every CLI command, flag, exit code, environment variable, directory path, and Python requirement documented in any README must match the actual files in the repository (`scripts/*.py`, `pyproject.toml`, `config/venues.json`, `.env.example`). **Never fabricate nonexistent language runtimes (such as fictional Rust AST crates, `cargo install`, PyPI packages, or Slurm daemons) and never embed static release version numbers or expiring date stamps.**
2. **60-Second First-Screen Clarity**: Keep each single-language README within **220--300 lines** with clean semantic headings (zero heading emojis and zero promotional AI boilerplate). Within the first screen, readers must see the 5-language switcher, functional shields, a one-sentence positioning hook, a `> [!IMPORTANT]` scope/safety callout, a rendered `mermaid` architecture diagram, and copy-pasteable commands.
3. **English Primary Landing Page + Reciprocal Multilingual Suite**: `README.md` at the repository root is always the English primary landing page, paired with synchronized sibling translations (`README.zh.md` for Simplified Chinese, `README.zh-TW.md` for Traditional Chinese, `README.ja.md` for Japanese, and `README.ko.md` for Korean; never write non-English prose into `README.md` while linking to a nonexistent `README_EN.md`).
4. **Non-Destructive Installation Guidance and Zero Hardcoded Proxy Ports**: Present multi-agent installation commands as clear user-run instructions without silently writing outside the workspace during skill authoring; read network proxies exclusively from session environment variables (`$HTTPS_PROXY` / `$HTTP_PROXY` or `.env`), never hardcoding local proxy ports.

---

## 2. The Canonical 10-Block Flagship README Anatomy

Organize `README.md` and every localized sibling file in the exact 10-block sequence below:

### 2.1 Blocks 1 to 4: First-Screen Identity, Scope Callout, Mermaid Pipeline, and Quickstart

1. **Block 1 -- Title, Functional Shield Row, and Top 5-Language Reciprocal Switcher**:
   - Place 5--6 uniform `flat-square` functional shields (`License: MIT` -> `./LICENSE`, `Python 3.11+` -> `./pyproject.toml`, `Agent Skill: SKILL.md (100% EN)` -> `./SKILL.md`, `Multi-Agent: /swarm Ready`, `Venue Gate: Top Conferences Only`, `Outreach: HITL Locked`), followed immediately by the reciprocal 5-language switcher bar (rendering each language in its authentic native display label and bolding the active language in that file):
   ```markdown
   # <Project Name>

   [![License: MIT](https://img.shields.io/badge/License-MIT-0f172a?style=flat-square)](./LICENSE)
   [![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-2563eb?style=flat-square&logo=python&logoColor=white)](./pyproject.toml)
   [![Agent Skill](https://img.shields.io/badge/Agent_Skill-SKILL.md_(100%25_EN)-059669?style=flat-square)](./SKILL.md)
   [![Multi-Agent](https://img.shields.io/badge/Multi--Agent-%2Fswarm_Ready-0284c7?style=flat-square)](#architecture)
   [![Venue Gate](https://img.shields.io/badge/Venue_Gate-Top_Conferences_Only-7c3aed?style=flat-square)](#domain-governance)
   [![Outreach Safety](https://img.shields.io/badge/Outreach-HITL_Locked-d97706?style=flat-square)](#responsible-disclosure)

   **English** | [<Simplified-Chinese-Native-Label>](./README.zh.md) | [<Traditional-Chinese-Native-Label>](./README.zh-TW.md) | [<Japanese-Native-Label>](./README.ja.md) | [<Korean-Native-Label>](./README.ko.md)
   ```
2. **Block 2 -- Unadorned One-Sentence Positioning Hook and `> [!IMPORTANT]` Scope Callout**:
   - Write one crisp declarative sentence stating exact capabilities (for a single-paper reproduction repository, name the reproduced top-venue paper, upstream commit SHA, and headline verification verdict; for `paper-audit`, state scholar graph discovery, top-venue gating, multi-agent official & from-zero reproduction with persistent bug/run ledgers, 4-step skepticism triage, and HITL-gated dual-author outreach).
   - Follow with a `> [!IMPORTANT]` alert declaring four non-negotiable guardrails: (1) Top-Venue Only / Bachelor's, Master's, and PhD Theses Rejected (`exit 3`); (2) Multi-Agent Continuous & From-Zero (`Z1..Z5`) Verification Ladder; (3) Honest Hardware Accounting (`linux_nvidia_cuda` vs `macos_arm64_no_cuda`); (4) HITL Outbound Lock.
3. **Block 3 -- GitHub-Native `mermaid` Architecture Diagram and Multi-Agent / From-Zero Topology**:
   - Render a `mermaid` `flowchart LR` (never fragile hand-drawn ASCII box characters). Always wrap node labels containing parentheses, slashes, colons, or punctuation in double quotes:
   ````markdown
   ```mermaid
   flowchart LR
       A["Scholar / Paper Input"] --> B{"Gate A/B (verify_gate.py)"}
       B -- "Thesis (Exit 3) / Non-Top (Exit 4)" --> X["Hard Stop + Signal Trace"]
       B -- "accept_top_venue (Exit 0)" --> C["ThinkingPlan & Multi-Agent Fan-Out"]
       C --> D["Official Audit (Env Lock + Safe Checkpoint) OR From-Zero (Z1..Z5 Gates)"]
       D --> E["Persistent Bug & Run Ledger (manage_ledger.py -> REPRODUCTION_LOG.md)"]
       E --> F{"4-Step Skepticism Filter"}
       F --> G["HITL Pre-Flight Packet (Issue / Surgical PR / First+Corresponding Email)"]
   ```
   ````
   - Pair the diagram with a compact table summarizing the 4 concurrent agent roles (`Scout & Gatekeeper`, `Math-to-Code & Leakage Auditor`, `Env & From-Zero Builder`, `Skeptic & Independent Verifier`) and the `Z1..Z5` clean-room verification gates.
4. **Block 4 -- First-Screen Quickstart (Natural-Language Prompts + All 7 Deterministic CLI Commands)**:
   - Show both entry points side-by-side: (a) realistic natural-language prompts for one-click scholar discovery, continuous official reproduction, and clean-room `from-zero` reproduction; and (b) copy-pasteable `uv run python scripts/<script>.py` invocations covering all 7 scripts (`discover_scholar.py`, `verify_gate.py`, `extract_contacts.py`, `audit_environment.py`, `audit_checkpoint.py`, `manage_ledger.py`, `preflight_outreach.py`) plus the exit-code contract table (`0, 2, 3, 4, 5, 6, 7, 1`).

### 2.2 Blocks 5 to 7: Coding Agent Installation, Governance Matrices, and Artifact Tree

5. **Block 5 -- One-Line Installation Across Coding Agents**:
   - Document standard project-level and user-level skill discovery paths across **Antigravity**, **Codex**, **Claude Code**, and **Cursor** (explicitly noting never to install into Cursor's system-reserved `~/.cursor/skills-cursor/` directory):

   | Coding Agent | Project-Scoped Skill Path | User-Global Skill Path |
   |---|---|---|
   | **Antigravity** | `.agents/skills/<skill-name>/SKILL.md` | `~/.gemini/config/skills/<skill-name>/SKILL.md` |
   | **Codex** | `.agents/skills/<skill-name>/SKILL.md` (or `.cursor/skills/<skill-name>/SKILL.md`) | `~/.agents/skills/<skill-name>/SKILL.md` |
   | **Claude Code** | `.claude/skills/<skill-name>/SKILL.md` | `~/.claude/skills/<skill-name>/SKILL.md` |
   | **Cursor** | `.cursor/skills/<skill-name>/SKILL.md` | `~/.cursor/skills/<skill-name>/SKILL.md` (never `~/.cursor/skills-cursor/`) |

6. **Block 6 -- Domain Governance Dual Matrices**:
   - **Table A (Venue & Thesis Gate Matrix)**: `accept_top_venue` (`0`), `reject_thesis` (`3`), `reject_workshop_or_companion` (`4`), `reject_findings_track` (`4`), `reject_unaccepted_preprint` (`4`), and `reject_non_top_venue` (`4`).
   - **Table B (4-Step Skepticism & Severity/Outreach Matrix)**: `unverified_hypothesis`, `verified_noise`, `minor_flaw`, `reproducibility_blocker`, and `fatal_defect` mapped to required evidence, permitted local drafts, and HITL lock status (for single-paper reproduction repositories, include the **Claim Ledger Results Table: `Claim | Paper Reported | Reproduced | Protocol & Hardware`**).
7. **Block 7 -- Repository Layout and Persistent `runs/<paper-slug>/` Artifact Tree**:
   - Present a clean `text` directory tree showing `SKILL.md`, `config/venues.json`, `references/` (all 5 manuals), `scripts/` (all 7 CLIs), `paper_audit/`, `tests/`, and the persistent per-paper run artifacts (`claim_ledger.json`, `thinking_plan.json`, `from_zero_modules.json`, `bug_ledger.jsonl`, `experiment_runs.jsonl`, `REPRODUCTION_LOG.md`, `environment_report.json`, `checkpoint_audit.json`, `contacts.json`, and `outreach_drafts/`).

### 2.3 Blocks 8 to 10: Boundary Configuration, Responsible Disclosure Pledge, and License

8. **Block 8 -- Boundary Configuration (`.env.example`) and Honest Hardware Capability Matrix**:
   - Document every environment variable in `.env.example` (proxy environment variables without default port numbers, polite-pool `SCHOLARLY_CONTACT_EMAIL`, rate/byte limits, optional tokens) alongside the 4-tier `honest_boundary_tag` table (`linux_nvidia_cuda`, `other_nvidia_cuda`, `macos_arm64_no_cuda`, `cpu_only_no_cuda`).
9. **Block 9 -- Responsible Academic Disclosure and HITL Safety Pledge**:
   - State the four ethical commitments: verified joint **Corresponding + First Author** outreach with zero guessed emails, permanent ban on subjective misconduct/fraud terminology, `--legacy-*` backward-compatibility flags on surgical patches, and zero automated public posting or email sending.
10. **Block 10 -- Verification Test Suite and License**:
    - Provide the exact `uv run pytest` test verification command and link to the repository `./LICENSE` (`MIT`).

---

## 3. Five-Language 1:1 Parity Contract

When maintaining the 5-language README suite (`README.md`, `README.zh.md`, `README.zh-TW.md`, `README.ja.md`, `README.ko.md`, plus any synced workspace-root `README*.md` pair):

1. **Strict Structural Isomorphism**: All 5 files must share the exact same 10-block heading hierarchy, identical table row/column dimensions, identical `mermaid` graph topology, and identical runnable CLI code blocks.
2. **Authentic Engineering Prose with Backticked Technical Identifiers**: Write idiomatic, authoritative ML systems prose in each target language (for example, authentic Traditional Chinese academic/engineering terminology in `README.zh-TW.md` rather than naive character-by-character conversion, and natural academic ML terminology in `README.ja.md` and `README.ko.md`) while keeping CLI flags, enum literals, file paths, environment variables, and protocol tokens in backticked English (`accept_top_venue`, `state_dict`, `--exclude-newer`, `REPRODUCTION_LOG.md`, `HITL`).
3. **Atomic Same-Turn Updates**: Whenever CLI arguments, exit codes, `.env.example` keys, or file trees change, update all synchronized README files in the same change set so no translation drifts stale.

---

## 4. Pre-Delivery README Verification Checklist

```text
- [ ] README.md is English primary; README.zh.md, README.zh-TW.md, README.ja.md, and README.ko.md all exist with working reciprocal top switcher links
- [ ] All 10 flagship blocks appear in order, 220-300 lines per file, zero heading emojis, zero AI marketing fluff
- [ ] Mermaid diagram uses flowchart LR/TD and double-quotes every node label containing parentheses, slashes, or punctuation
- [ ] All 7 CLI scripts, subcommands, exit codes (0, 2, 3, 4, 5, 6, 7, 1), .env.example variables, and relative file links resolve accurately
- [ ] Zero fictional binaries/crates, zero expiring static version/date badges, zero hardcoded proxy ports, and no ~/.cursor/skills-cursor/ install target
```
