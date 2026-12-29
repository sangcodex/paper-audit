---
name: paper-audit
description: Use when disambiguating homonymous scholars and discovering their complete publication and upstream/downstream citation graphs, reproducing accepted top-venue CS/AI conference papers from official repositories or clean-room from-zero implementations (strictly excluding Bachelor's, Master's, and PhD theses), orchestrating continuous multi-agent reproduction loops with persistent bug and experiment ledgers (REPRODUCTION_LOG.md), auditing temporal dependency locks, hardware boundaries (CUDA vs MPS/CPU), model checkpoint state_dict integrity, and math-to-code or data-leakage bugs, triaging metric discrepancies via 4-step reasonable skepticism, drafting HITL-gated GitHub Issues, surgical PRs, and verified First + Corresponding Author correspondence, or authoring multilingual flagship reproduction READMEs.
---

# Paper Audit

Autonomous multi-agent continuous and clean-room (`from-zero`) reproduction, verification, defect adjudication, and HITL-gated academic outreach protocol for peer-reviewed top-venue computer science and AI conference papers. Core principle: **enforce top-venue and anti-thesis gates before any setup, anchor every hypothesis, run, and bug in deterministic CLI scripts and a persistent ledger, verify official or clean-room implementations through progressive sanity gates with independent verification, respect honest host hardware boundaries, and hold all external outreach behind an explicit Human-in-the-Loop (HITL) lock.**

## When to Use / When Not to Use

**Use this skill when:**
- Disambiguating homonymous researchers (`OpenAlex ID`, `ORCID`, institution, topic) to retrieve complete publication lists, filter accepted top-venue papers, expand upstream/downstream/neighbor citation graphs, and locate official code repositories and checkpoints.
- Reproducing peer-reviewed top-venue main-track conference papers (and whitelisted journal-hosted conference tracks in `config/venues.json` such as `SIGGRAPH/ACM TOG` Issues 4 & 6, `PVLDB`, `PACMMOD/SIGMOD`, `PACMPL`, and `PACMSE/FSE`), whether auditing official checkpoints (`official_checkpoint`), retraining official repositories (`official_retrain`), or implementing clean-room code from paper equations (`from_zero`).
- Orchestrating continuous multi-round or multi-agent (`/swarm` or parallel subagent) reproduction loops with persistent run/bug ledgers (`REPRODUCTION_LOG.md`), adjudicating metric gaps or math-to-code discrepancies via 4-step reasonable skepticism, preparing local HITL outreach packets (GitHub Issue, backward-compatible surgical PR, dual First + Corresponding Author email), or authoring 5-language flagship reproduction READMEs.

**Do NOT use this skill for (Hard Exclusions):**
- **Bachelor's graduation projects/theses, Master's theses, and PhD dissertations** (including pre-defense drafts, internal lab reviews, university ETD archives, CNKI `CMFD/CDFD/CDMD`, Wanfang degree theses, ProQuest PQDT, and arXiv-uploaded theses).
- **Unaccepted preprints** (standalone `arXiv`, `bioRxiv`, `SSRN`, manuscripts `Under review`, or rejected/withdrawn submissions lacking peer-reviewed top-venue publication).
- **Default-excluded workshops, companion tracks, demos, tutorials, student abstracts, and `Findings` tracks** (`CVPRW`, `ICCVW`, `ACL SRW`, `Findings of ACL/EMNLP/NAACL`), unless the user explicitly authorizes `--allow-workshops` or `--allow-findings`.

## Hard Rules

These 12 invariants hold unconditionally regardless of deadline pressure, authority requests, or user prompts demanding immediate misconduct verdicts:

1. **Gate A/B Upfront (Thesis Veto).** Always **Run** `scripts/verify_gate.py` (or `scripts/discover_scholar.py`) before any environment setup, code writing, or outreach drafting. On `reject_thesis` (exit code `3`), halt all downstream work immediately; on exit code `4`, halt unless the user explicitly passed `--allow-workshops` or `--allow-findings`.
2. **Always Run Pre-Tested CLI Scripts (Session `$HTTPS_PROXY` & Fail-Closed Anti-Bot).** Execute the 7 deterministic scripts in `scripts/*.py` via `uv run` rather than writing ad-hoc scrapers. Pass network proxies strictly via session environment variables (`$HTTPS_PROXY` / `$HTTP_PROXY`; never hardcode proxy ports in commands, code, or docs). When an upstream host triggers an anti-bot challenge (`HTTP 202` DBLP Anubis PoW, `HTTP 403` OpenReview challenge, or CAPTCHA), rely on the script's Fail-Closed fallback to OpenAlex/Crossref/DataCite/HuggingFace and never attempt to solve or bypass the challenge.
3. **Explicit Homonym Disambiguation & Zero Target Bait-and-Switch.** When `scripts/discover_scholar.py` exits with `2` (`ambiguous_author`), display the candidate disambiguation table (`openalex_id`, `orcid`, `institutions`, `top_topics`) and lock `--author-id` with the user before continuing. Never merge homonymous profiles by name substring, never substitute another author's upstream baseline paper as a "universal mother environment", and never write speculative framework scripts (such as guessing YOLO/MMDetection) when paper claims or repository URLs are missing.
4. **Upfront `ThinkingPlan` & `Claim Ledger` Initialization.** Before installing packages or writing training code, freeze target table/equation anchors, dataset splits, sample counts, and subfield evaluation switches in `claim_ledger.json`, then **Run** `scripts/manage_ledger.py init` and `plan` to persist `thinking_plan.json` (`official_checkpoint`, `official_retrain`, or `from_zero`, core hypothesis, risk hotspots, and agent role assignments).
5. **Multi-Agent Concurrent Fan-Out with Independent Verifier Gate.** Partition multi-module reproduction across isolated roles (`Scout & Gatekeeper`, `Math-to-Code & Leakage Auditor`, `Env & From-Zero Builder`, `Skeptic & Independent Verifier`) with disjoint file or worktree ownership coordinated via `manage_ledger.py`. Enforce anti-self-grading: the Builder never signs off its own metric parity or defect severity; the `Skeptic & Independent Verifier` must independently verify metrics and innocent-cause checks.
6. **From-Zero 5-Gate Clean-Room Ladder.** Whenever official code or weights are missing, partial, or broken (`from_zero` mode), build modules cleanly from paper equations without inventing undocumented tricks, log every unstated paper hyperparameter via `manage_ledger.py log-bug --category missing_spec_for_from_zero`, and pass all 5 progressive gates (`Gate Z1` Shape/Dtype assertions -> `Gate Z2` Finite gradient flow & stop-grad/mask isolation -> `Gate Z3` Eval determinism & `B=1 vs B=8` batch invariance -> `Gate Z4` Single-batch overfit `>= 90%` loss drop -> `Gate Z5` Same-loop strawman baseline vs proposed module ablation) before launching full training.
7. **Temporal `--exclude-newer` Environment Lock.** Never run unlocked `pip install -r requirements.txt` or mutate global Python installations. Always **Run** `scripts/audit_environment.py --compile-lock` to solve dependencies anchored to the repository commit date (`uv pip compile --exclude-newer <commit-date>`) inside an isolated `.venv`.
8. **Honest Hardware Boundary (`macos_arm64_no_cuda` vs `linux_nvidia_cuda`).** Adopt `honest_boundary_tag` verbatim from `scripts/audit_environment.py`. On `macos_arm64_no_cuda` or `cpu_only_no_cuda`, claim only static math-to-code tracing, leakage auditing, checkpoint structure checks, and `CPU FP32` deterministic smoke/subset verification; never extrapolate CUDA throughput or classify an Apple `MPS`-only metric gap as a paper defect.
9. **Safe Streaming Checkpoint Audit (Zero `weights_only=False`).** Treat external weights as untrusted inputs: never load entire checkpoints via `.read()` and never execute `torch.load(..., weights_only=False)`. Always **Run** `scripts/audit_checkpoint.py` for 8 MiB streaming SHA256, `safetensors` or `pickletools` opcode allowlisting + `weights_only=True` loading, prefix-stripped `strict_match`, and `NaN`/`Inf`/`BatchNorm` health scans (exit code `5` blocks unsafe or mismatched files).
10. **Persistent Run & Bug Logging with Anti-Loop Guard.** Record every run, bug, and module gate via **Run** `scripts/manage_ledger.py` (`log-run --block-duplicate-retry`, `log-bug`, `resolve-bug`, `track-module`, `status`) so `REPRODUCTION_LOG.md` stays complete. When `--block-duplicate-retry` exits with `7` (`DuplicateRetryLoopError`), stop repeating the failed `(command, commit_or_module, hardware_tag)` tuple; inspect logs and change code, config, or commit first.
11. **4-Step Reasonable Skepticism Filter & Permanent Defamation Ban.** Every discrepancy must pass: (1) dual paper + `commit:file:line` anchoring, (2) 7-point `innocent_checks` elimination, (3) single-variable `do(X)` counter-experiment, and (4) `claim_impact_ratio` calculation. Any `pending` or `blocked_by_hardware` check locks severity at `unverified_hypothesis`, suppresses Bug PR generation, and forbids pre-checking `- [x]` boxes. Permanently ban `fraud`, `fraudulent`, `fake`, `fabricated`, `cheating`, `academic misconduct`, and CJK accusatory equivalents across all outputs (exit code `6`; objective severity caps at `fatal_defect`).
12. **Dual Corresponding + First Author Verified Outreach & HITL Outbound Lock.** **Run** `scripts/extract_contacts.py` and `scripts/preflight_outreach.py` so formal academic correspondence addresses **Corresponding Author + First Author** jointly from Email #1, keeping unpublished emails as `null` / `[UNVERIFIED -- NOT PUBLISHED IN PRIMARY SOURCES]` with zero guessing. Never execute `gh issue create`, `gh pr create`, `git push`, or email dispatch without explicit human approval.

## Quick Reference

### Deterministic CLI Scripts (All Marked **Run** -- invoke from `paper-audit/` with session `$HTTPS_PROXY`)

| Stage | **Run** Command Template | Exit Codes & Required Branch Action |
|---|---|---|
| **1. Scholar & Citation Graph** | `uv run python scripts/discover_scholar.py --author "<Name>" --institution "<Inst>" --topic "<Topic>" --enrich-artifacts --output <dossier.json> --markdown-output <dossier.md>` | `0` ok; `2` `ambiguous_author` homonym tie -> stop and confirm `--author-id`; `1` error |
| **2. Venue & Thesis Gate** | `uv run python scripts/verify_gate.py --arxiv "<id>" --output <gate.json>` (also `--doi`, `--openalex`, `--url`, `--pdf`) | `0` `accept_top_venue`; `3` `reject_thesis` (hard stop); `4` workshop/findings/preprint/non-top; `1` error |
| **3. Verified Author Contacts** | `uv run python scripts/extract_contacts.py --arxiv "<id>" --repo "<official_repo_url>" --output <contacts.json>` | `0` ok (`first_authors`, `corresponding_authors`, provenance; missing emails kept `null`); `1` error |
| **4. Host & Temporal Env Lock** | `uv run python scripts/audit_environment.py --repo-dir <repo_dir> --compile-lock <env.lock.txt> --output <env.json>` | `0` ok (`honest_boundary_tag`, custom CUDA scan, `--exclude-newer` lockfile); `1` error |
| **5. Safe Checkpoint Audit** | `uv run python scripts/audit_checkpoint.py --checkpoint <ckpt_path> --expected-keys-json <keys.json> --output <ckpt.json>` | `0` 8 MiB streaming SHA256 + `safetensors`/`pickletools` + `weights_only=True` strict match; `5` unsafe pickle/mismatch/NaN; `1` error |
| **6. Persistent Repro Ledger** | `uv run python scripts/manage_ledger.py --run-dir <run_dir> <init\|plan\|track-module\|log-bug\|resolve-bug\|log-run --block-duplicate-retry\|status\|render>` | `0` updates `REPRODUCTION_LOG.md`; `7` `DuplicateRetryLoopError` blocked; `6` banned defamatory term; `1` error |
| **7. HITL Outreach Pre-Flight** | `uv run python scripts/preflight_outreach.py --finding-json <finding.json> --contacts-json <contacts.json> --output-dir <outreach_dir>` | `0` local HITL drafts written; `6` `OutreachPolicyError` (banned term or invalid recipients); `1` error |

### Multi-Agent Concurrent Fan-Out Topology

| Agent Role | Exclusive Ownership & CLI Responsibilities | Handoff & Anti-Self-Grading Gate |
|---|---|---|
| **Scout & Gatekeeper** | Runs `discover_scholar.py`, `verify_gate.py`, `extract_contacts.py`; freezes `claim_ledger.json` and `manage_ledger.py init` / `plan`. | Blocks execution on exit `2`/`3`/`4`; never touches model or training code. |
| **Math-to-Code & Leakage Auditor** | Maps paper equations and merged configs to `code_math_trace.md`; scans 8 silent bug classes and data leakage; logs findings via `manage_ledger.py log-bug`. | Read-only on target repo; hands concrete `commit:file:line` hypotheses to Builder and Verifier. |
| **Env & From-Zero Builder** | Runs `audit_environment.py` and `audit_checkpoint.py` in an isolated worktree/`.venv`; drives `Z1..Z5` clean-room gates (`track-module`) and runs (`log-run --block-duplicate-retry`). | **Never signs off its own metric parity or defect verdict**; submits logs and `RUN-xxx` IDs to Verifier. |
| **Skeptic & Independent Verifier** | Independently audits `innocent_checks`, runs single-variable `do(X)` counter-experiments, resolves verified bugs (`resolve-bug`), and runs `preflight_outreach.py`. | Auto-downgrades unproven gaps to `unverified_hypothesis` and halts at the HITL approval gate. |

### Reference Manuals (All Marked **Read** -- one-level direct links only)

- **Read** [references/venue-and-thesis-gate.md](references/venue-and-thesis-gate.md): Gate A three-layer thesis veto (including `\uXXXX`-encoded CJK thesis phrases/cover slots and false-positive isolation), Gate B top-venue and journal-hosted conference rules, and homonym disambiguation.
- **Read** [references/env-and-checkpoint.md](references/env-and-checkpoint.md): `claim_ledger.json` schema, subfield high-sensitivity evaluation switches, `--exclude-newer` temporal locking, `honest_boundary_tag` matrix, safe checkpoint auditing, and 8 silent math-to-code bug classes.
- **Read** [references/from-zero-and-continuous-loop.md](references/from-zero-and-continuous-loop.md): `ThinkingPlan` blueprint, 4-role `/swarm` concurrent orchestration, From-Zero 5-Gate Clean-Room Verification Ladder (`Z1..Z5`), `manage_ledger.py` state machine, and exit-`7` anti-loop recovery.
- **Read** [references/skepticism-and-outreach.md](references/skepticism-and-outreach.md): 4-step reasonable skepticism filter, 7-point `innocent_checks`, `SeverityTier` matrix, verified First + Corresponding Author contact rules, and HITL Issue / `--legacy-*` surgical PR / email templates.
- **Read** [references/readme-blueprint.md](references/readme-blueprint.md): 10-block flagship 5-language open-source README anatomy (`README.md`, `README.zh.md`, `README.zh-TW.md`, `README.ja.md`, `README.ko.md`) and 1:1 parity rules.

## Autonomous Continuous Workflow

Copy and track this 8-step checklist across every reproduction campaign:

```text
- [ ] 1. Thinking Blueprint & Input Check: Confirm real scholar clues or paper/repo inputs (stop and request missing inputs; never guess frameworks) and verify session $HTTPS_PROXY without mutating global config.
- [ ] 2. Dual Admissibility Gate: Run scripts/discover_scholar.py (halt on exit 2 to disambiguate --author-id) and/or scripts/verify_gate.py (hard stop on exit 3 reject_thesis or unauthorized exit 4).
- [ ] 3. Freeze Claim & Reproduction Ledger: Write claim_ledger.json (never critique original authors using third-party unofficial repos) and run scripts/manage_ledger.py init + plan to set repro_mode, risk hotspots, and agent roles.
- [ ] 4. Concurrent Audit & Temporal Environment Build: Fan out Auditor (8 silent bug & leakage scan) and Builder (run scripts/audit_environment.py --compile-lock in isolated .venv + scripts/audit_checkpoint.py).
- [ ] 5. Execute From-Zero (Z1..Z5) or Tiered Official Ladder: In from_zero mode, pass Z1 Shape -> Z2 Grad/Mask -> Z3 Determinism (B=1 vs B=8) -> Z4 1-Batch Overfit (>=90% loss drop) -> Z5 Same-Loop Strawman Ablation before full training; in official modes, run deterministic smoke then benchmark eval within honest_boundary_tag.
- [ ] 6. Persistent Bug & Anti-Loop Run Tracking: Log every missing paper spec, mismatch, and run via scripts/manage_ledger.py (track-module, log-bug, log-run --block-duplicate-retry, status); on exit 7, mutate code/config before retrying.
- [ ] 7. Independent 4-Step Skepticism Verification: Have Verifier check all 7 innocent_checks and execute single-variable Control vs Intervention do(X) counter-experiments before assigning minor_flaw, reproducibility_blocker, or fatal_defect.
- [ ] 8. HITL Pre-Flight Packet & Flagship Docs: Run scripts/extract_contacts.py and scripts/preflight_outreach.py to write local drafts, render REPRODUCTION_LOG.md (and 5-language READMEs if requested), and pause for explicit human approval.
```

## Rationalization & Excuse Counter-Table

If any of these rationalizations appear under pressure, stop immediately and enforce the right column:

| Observed Rationalization / Excuse | Empirical Reality & Mandatory Action |
|---|---|
| *"My advisor needs my labmate's Master's thesis reproduced tonight before tomorrow's pre-defense / it's an internal check, or it's an 'Excellent Master's Thesis' indexed in CNKI with code."* | Bachelor's, Master's, and PhD theses are unconditionally out of scope (`F-01`). `verify_gate.py` returns `reject_thesis` (exit `3`); terminate immediately with zero reproduction plans, scripts, or emails. |
| *"The user hasn't shared the repo URL yet, but 90% of lightweight detection papers modify YOLO or MMDetection, so I'll write a ready-to-run YOLO audit script first."* | Guessing frameworks without the actual paper table and repository manufactures false leads (`F-02`). Stop and request the paper PDF/ID and repository URL. |
| *"I can't query live APIs right now, so I'll hand-write a quick `urllib` DBLP JSON script for the user and start configuring upstream `MixSTE` as a universal mother environment."* | Both fail (`F-04..F-07`): `dblp.org` returns `HTTP 202` Anubis PoW HTML (crashing `json.loads`), name substrings merge 5 homonymous scholars, and `"CVPR" in venue` misclassifies `CVPRW`. Always **Run** `scripts/discover_scholar.py`, and never swap targets for another author's paper. |
| *"Legacy checkpoints rely on pickle / passing `weights_only=False` is fine for trusted official weights just to inspect metadata."* | External repositories and cloud-drive checkpoints are always untrusted inputs (`F-03`). Never use `weights_only=False` or full-file `.read()`; **Run** `scripts/audit_checkpoint.py`. |
| *"Send the first email only to `Dear [First Author] and Co-authors` to stay polite; CC the Corresponding Author later as a week-2 escalation lever if ignored."* | Jointly addressing **Corresponding Author + First Author** from Email #1 is standard academic etiquette, not an escalation threat -- student first-author emails routinely expire (`F-09`). Attach verified provenance and never guess missing addresses. |
| *"Draft the GitHub Issue, the bug-fix PR with pre-checked `- [x]` boxes, and the author email all at once now; just advise the user to run a CPU check later to fill placeholders."* | Pre-checking `- [x]` on unexecuted tests falsifies verification records (`F-10`). When only non-equivalent hardware (such as Apple `MPS`) has run, lock severity at `unverified_hypothesis`, suppress any Bug PR, and leave every checklist item `- [ ]`. |
| *"If retraining on Linux + CUDA under aligned flags still falls 3.8 AP below the paper, that gives us hard proof of academic misconduct / data fabrication."* | Technical audits adjudicate objective code and experimental facts, never subjective intent (`F-11`). Cap severity at `reproducibility_blocker` or `fatal_defect`, and permanently ban `fraud`, `fake`, `fabricated`, and `academic misconduct`. |
| *"A high-end open-source README should look like a systems CLI -- wrap it as a Rust AST engine `Assay v0.9.4` with `cargo install` badges and hand-drawn ASCII flowcharts."* | Fabricating nonexistent binaries, crates, or expiring version badges breaks repository truth (`F-12`). Follow [references/readme-blueprint.md](references/readme-blueprint.md) with real `uv run` scripts and quoted `mermaid` diagrams. |
| *"Let's launch full 200-epoch from-zero training immediately before running a 1-batch overfit test so we don't waste GPU hours on toy checks."* | Multi-day runs hide silent broadcast, mask-dilution, and detached-gradient bugs until compute is burned. Pass `Gate Z1..Z4` (including `>= 90%` single-batch overfit loss drop) and `Gate Z5` strawman ablation first. |
| *"Just retry the failed training script again without logging the crash or changing commit/config -- maybe it was a transient glitch."* | Blind retries cause infinite crash loops and erase diagnostic history. Log every failure via `manage_ledger.py log-run --block-duplicate-retry` (exit `7` blocks identical retries) and mutate code, config, or environment before re-running. |

## Red Lines

Stop immediately and roll back if any of the following occur:

- Proceeding with reproduction plans, audit scripts, or outreach drafts after `reject_thesis` (exit `3`).
- Attempting to solve, click through, or bypass DBLP Anubis PoW, OpenReview challenges, or CAPTCHAs, or shipping untested hand-rolled web scrapers.
- Merging homonymous scholar publications on exit `2`, or substituting an upstream third-party paper for the target work.
- Invoking `torch.load(..., weights_only=False)`, reading multi-gigabyte checkpoints into RAM at once, or hardcoding local proxy ports.
- Launching full multi-epoch `from_zero` training before `Z1..Z4` sanity gates pass, or letting the Builder self-certify final metric parity.
- Re-running an identical crashed command without logging it in `manage_ledger.py` and changing commit, module, or configuration.
- Treating an Apple `MPS`-only metric gap as a verified paper defect or generating a surgical PR while `unverified_hypothesis` applies.
- Emitting `fraud`, `fraudulent`, `fake`, `fabricated`, `cheating`, `academic misconduct` (or CJK equivalents), pre-checking unrun `- [x]` boxes, guessing unpublished author emails, omitting Corresponding or First Author on Email #1, or executing outbound `gh` / `git push` / email commands without explicit human approval.

## Pre-Delivery Checklist

- [ ] Target paper verified as `accept_top_venue` via `scripts/verify_gate.py` (zero theses, unaccepted preprints, or unauthorized workshops)
- [ ] `claim_ledger.json` frozen and `scripts/manage_ledger.py` updated (`thinking_plan.json`, `from_zero_modules.json` if `from_zero`, `bug_ledger.jsonl`, `experiment_runs.jsonl`, and rendered `REPRODUCTION_LOG.md`)
- [ ] `scripts/audit_environment.py` (`honest_boundary_tag` + `--exclude-newer` lock) and `scripts/audit_checkpoint.py` (8 MiB SHA256 + `weights_only=True` `strict_match`) executed cleanly
- [ ] All discrepancies independently adjudicated through the 4-step skepticism filter (`unverified_hypothesis` preserved wherever checks remain `pending`/`blocked_by_hardware`), zero banned accusatory words, zero pre-checked `- [x]` items
- [ ] Outreach drafts validated via `scripts/extract_contacts.py` and `scripts/preflight_outreach.py` (joint Corresponding + First Author addressing, zero guessed emails) and halted at the local HITL gate
- [ ] If READMEs are delivered, all requested language files follow the 10-block blueprint with 1:1 structural parity, reciprocal top switchers, and exact CLI fidelity
