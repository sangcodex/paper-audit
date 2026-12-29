# Four-Step Reasonable Skepticism, Severity Matrix, and HITL Outreach Manual

This reference defines the **4-Step Reasonable Skepticism Filter**, the objective `SeverityTier` adjudication matrix, verified **First Author + Corresponding Author** contact extraction rules, and local Human-in-the-Loop (HITL) pre-flight packet generation via `scripts/preflight_outreach.py`.

## Table of Contents

- [1. Four-Step Reasonable Skepticism Filter](#1-four-step-reasonable-skepticism-filter)
  - [1.1 Sequential Four-Step Verification Contract](#11-sequential-four-step-verification-contract)
  - [1.2 Step 2 Seven-Point Innocent Explanation Checklist (innocent_checks)](#12-step-2-seven-point-innocent-explanation-checklist-innocent_checks)
- [2. Objective Severity Adjudication Matrix and Epistemic Guardrails](#2-objective-severity-adjudication-matrix-and-epistemic-guardrails)
  - [2.1 Standard SeverityTier Matrix](#21-standard-severitytier-matrix)
  - [2.2 Severity Ceiling and Permanently Banned Defamatory Terms](#22-severity-ceiling-and-permanently-banned-defamatory-terms)
- [3. Dual First and Corresponding Author Contact Extraction](#3-dual-first-and-corresponding-author-contact-extraction)
- [4. Running scripts/preflight_outreach.py and HITL Review Packets](#4-running-scriptspreflight_outreachpy-and-hitl-review-packets)
  - [4.1 finding.json and contacts.json Input Contract](#41-findingjson-and-contactsjson-input-contract)
  - [4.2 GitHub Issue, Surgical PR, and Dual-Author Email Specifications](#42-github-issue-surgical-pr-and-dual-author-email-specifications)
  - [4.3 Human-in-the-Loop Pre-Flight Summary Packet](#43-human-in-the-loop-pre-flight-summary-packet)

---

## 1. Four-Step Reasonable Skepticism Filter

### 1.1 Sequential Four-Step Verification Contract

Reasonable skepticism rejects both pedantic nitpicking over harmless notation differences and reckless misconduct accusations triggered by a single unaligned run. Every metric discrepancy or code-vs-paper mismatch must clear four sequential steps before receiving a defect tier:

1. **Step 1 -- Dual Paper and Code Anchoring**: Cite both the exact paper anchor (section, table/row/footnote, or numbered equation) and the exact repository anchor (Git commit SHA, relative file path, line range, and final merged runtime config value after resolving `_base_` inheritance).
2. **Step 2 -- Seven-Point Innocent Explanation Audit**: Evaluate all 7 non-defect causes below and mark each item `ruled_out`, `confirmed_cause`, `pending`, or `blocked_by_hardware`.
3. **Step 3 -- Single-Variable Counter-Experiment (`counter_experiment_summary`)**: Hold random seed, dataset split, checkpoint SHA256, and hardware backend fixed while toggling only the suspected variable (`Control` vs `Intervention`), recording exact commands and observed $\Delta$.
4. **Step 4 -- Claim Impact Ratio Quantification (`claim_impact_ratio`)**: Whenever the paper's reported metric $M_{\text{paper}}$, the strongest fair baseline metric under the identical protocol $M_{\text{base}}$, and the aligned observed metric $M_{\text{obs}}$ are known (with $|M_{\text{paper}} - M_{\text{base}}| > 0$), compute:
   $$\text{claim\_impact\_ratio} = \frac{|M_{\text{paper}} - M_{\text{obs}}|}{|M_{\text{paper}} - M_{\text{base}}|}$$

**Mechanical Auto-Downgrade Invariant**: If *any* entry in `innocent_checks` remains `pending` or `blocked_by_hardware`, if `host_boundary_tag` ends in `*_no_cuda` without a closed `CPU FP32` + protocol proof, or if a defect tier is requested without `counter_experiment_summary`, `scripts/preflight_outreach.py` **automatically locks `adjudicated_severity` at `unverified_hypothesis`**, records `downgrade_reasons`, and forces `surgical_pr_markdown = null` (preventing premature Bug PR generation).

### 1.2 Step 2 Seven-Point Innocent Explanation Checklist (innocent_checks)

| `check_id` | Innocent Technical Explanation to Eliminate | Evidence Required to Mark `ruled_out` |
|---|---|---|
| `config_override` | Child config inheritance, launcher script (`dist_test.sh`), or CLI default flags override class constructor defaults. | Printed the final merged runtime configuration dictionary and confirmed active parameter values. |
| `eval_protocol_flags` | `GT box vs detector box` (and specific detector JSON file), `flip_test` / multi-scale TTA, `DARK`/`UDP` sub-pixel decoding, input resolution, `EMA` weights, or `RGB/BGR` order. | Cross-checked every table footnote and evaluation flag and verified behavior across controlled runs. |
| `temporal_dep_drift` | Unpinned upstream dependencies (`torchvision` interpolation, `timm`, `transformers`, `numpy`, `pycocotools`) silently changed default behavior after publication. | Re-tested inside an isolated environment compiled with `uv pip compile --exclude-newer <repo_commit_date>`. |
| `hardware_precision` | Non-equivalent execution backend (such as macOS Apple `MPS` vs Linux `NVIDIA CUDA`, or `TF32`/`FP16`/`BF16` vs `FP32`) introduced kernel or reduction drift. | Cross-verified on equivalent `linux_nvidia_cuda` hardware or isolated on deterministic `CPU FP32`. |
| `algebraic_equivalence` | Algebraic or optimizer reparameterization (e.g., `0.5 * MSE` absorbed by L2 derivative cancellation or AdamW/LR scaling; log-domain identities; batch-sum loss paired with scaled LR). | Confirmed multi-loss relative weight distortion or direct inference/metric impact via a `do(X)` counter-experiment. |
| `world_size_scaling` | Paper trained across multi-GPU large global batches (with `SyncBatchNorm` and linear LR scaling) while local runs used single-GPU small batches without gradient accumulation parity. | Scope is pure checkpoint inference independent of training batch size, or effective global batch size and LR scaling match exactly. |
| `published_errata` | Authors already clarified the setting in an updated arXiv revision, appendix, repository README note, or closed GitHub Issue/PR. | Checked latest manuscript revision and both open and closed repository Issues/PRs. |

---

## 2. Objective Severity Adjudication Matrix and Epistemic Guardrails

### 2.1 Standard SeverityTier Matrix

| `SeverityTier` Enum | Objective Adjudication Meaning | Required Evidence Gate | Representative Technical Signature | Permitted Local HITL Drafts |
|---|---|---|---|---|
| `unverified_hypothesis` | **Unverified Hypothesis / Protocol Inquiry** | One or more `innocent_checks` remain `pending` or `blocked_by_hardware` (e.g., Apple `MPS`-only run), or `counter_experiment_summary` is absent. | Host lacks CUDA; `MPS` evaluation yields `72.4 vs 76.2 AP` before completing `CPU FP32` and `flip_test`/detector-box checks. | Polite protocol-clarification GitHub Issue and dual-author inquiry email draft **only**; **surgical PR strictly suppressed (`null`)**. |
| `verified_noise` | **Verified / Normal Variance** | Under aligned protocol, metrics fall within multi-seed variance ($\pm 2\sigma$) or standard floating-point tolerance; code differences are algebraically equivalent. | Official checkpoint reproduces `76.12 vs 76.2 AP`; single `0.5 * MSE` factor omitted from prose equation. | Positive reproduction verification record; **no bug Issue or discrepancy email required**. |
| `minor_flaw` | **Minor Engineering or Documentation Flaw** | Reproducible doc, lockfile, or minor implementation discrepancy that **preserves all baseline rankings, ablation ordering, and core scientific claims** (`claim_impact_ratio < 0.25`). | Unpinned `requirements.txt` crashes on newer packages (fixed via `--exclude-newer`); README omits `--flip-test` flag; minor config typo shifts score by `0.1`. | Constructive documentation/dependency GitHub Issue or minimal surgical PR draft. |
| `reproducibility_blocker` | **Reproducibility Blocker** | Essential artifacts missing (unreleased weights, missing `.cu` kernels/splits/detector boxes), documented commands crash, or **an unexplained suprathreshold metric gap persists on aligned `linux_nvidia_cuda` hardware**. | Official `state_dict` lacks decoder head weights; hardcoded private cluster paths; aligned 8-GPU CUDA run remains `2.4 AP` below Table 1 without identifiable code bug. | Structured reproduction-inquiry GitHub Issue + technical clarification email draft to **Corresponding + First Author**. |
| `fatal_defect` | **Fatal Technical Defect** | **Closed-loop code evidence plus a single-variable `do(X)` counter-experiment** prove a methodological or evaluation error whose correction overturns the core claim or drops performance to/below the fair baseline (`claim_impact_ratio >= 0.75` or rank reversal). | (1) **Data leakage**: selecting `best_ckpt.pth` on the Test split, train/test overlap, or passing GT boxes/lengths into test `forward()`;<br>(2) **Dual-standard table comparison**: evaluating proposed model with `GT box` against baselines using detector boxes without disclosure;<br>(3) **Broken core equation/metric**: claimed novel loss term weighted `0.0` or erroneously `.detach()`ed, erasing gain once fixed. | Strictly factual technical verification email draft to **Corresponding + First Author** (with minimal reproduction script) + objective Bug Issue / `--legacy-*` surgical PR draft. |

### 2.2 Severity Ceiling and Permanently Banned Defamatory Terms

- **Objective Technical Severity Ceiling**: Even when aligned `linux_nvidia_cuda` retraining fails to approach reported metrics, an unexplained gap is classified as **`reproducibility_blocker`**; even when closed-loop code evidence and counter-experiments confirm test-split leakage or protocol double-standards, severity caps strictly at **`fatal_defect`**. A technical audit never adjudicates human intent or alleges misconduct.
- **Mechanical Defamation Block (`OutreachPolicyError`, Exit Code `6`)**:
  - Both `scripts/preflight_outreach.py` and `scripts/manage_ledger.py` reject any payload containing accusatory or defamatory vocabulary: English terms `fraud`, `fraudulent`, `fake`, `fabricated`, `fabrication`, `cheating`, `academic misconduct`, `malicious tampering`, as well as banned CJK defamatory phrases for data fabrication, academic misconduct, fraud, accusatory slang for "proving misconduct", and malicious tampering (encoded via `\uXXXX` escapes in `paper_audit/outreach.py`).
  - Frame every statement around observable code and measurements (e.g., *"In commit `a1b2c3d` at `data/loader.py#L88`, the validation loader points to `test_split.json`; switching to `val_split.json` changes observed AP from `X` to `Y`. Could you confirm whether this path was intended?"*).

---

## 3. Dual First and Corresponding Author Contact Extraction

Formal academic correspondence must address **both the First Author (including all equal-contribution co-first authors, who know daily code and training flags) and the Corresponding Author (who holds long-term archival responsibility after student graduation)** from the very first email. Treating the Corresponding Author as a "second-stage escalation threat" violates academic communication norms.

Always **Run** `scripts/extract_contacts.py`:

```bash
uv run --directory paper-audit python scripts/extract_contacts.py \
  --arxiv "2403.19926" \
  --repo "https://github.com/zgspose/DSTA" \
  --output "./runs/contacts.json"
```

Four anti-hallucination guarantees built into `scripts/extract_contacts.py`:
1. **LaTeX `%` Comment Stripping Before Regex Matching**: Purges commented template placeholder emails (such as CVPR's `%{\tt\small firstauthor@i1.org}`) and commented-out defunct addresses while expanding `{alice, bob}@univ.edu` brace notation cleanly.
2. **Full Dual-Column Pages 1--2 and Biography Scan**: Scans complete text streams of pages 1--2 (where two-column `*Corresponding author` footnotes interleave mid-column inside `1. Introduction`) plus trailing biography blocks, repairing hyphenated line breaks automatically.
3. **Shared Lab Account Isolation**: Binds a GitHub commit email to an individual author **only** when the commit author's public display name matches that author and is not `*@users.noreply.github.com`; shared lab accounts (such as `zgspose`) are quarantined under `repo_maintainer_contacts`.
4. **Honest `null` Preservation (Zero Guessing)**: When an author's email is absent across TeX e-prints, PDFs, public ORCID records, and verified-name commits, `email` remains `null` (rendered as `[UNVERIFIED -- NOT PUBLISHED IN PRIMARY SOURCES]` in drafts while routing delivery to verified co-author/corresponding addresses with a polite forwarding request). **Never guess emails from author initials, romanized names, or institution domains.**

---

## 4. Running scripts/preflight_outreach.py and HITL Review Packets

### 4.1 finding.json and contacts.json Input Contract

Serialize the 4-step skepticism evidence into `finding.json` and pass it alongside `contacts.json` to `scripts/preflight_outreach.py`:

```json
{
  "paper_title": "Exact Published Conference Paper Title",
  "canonical_venue": "CVPR",
  "publication_year": 2024,
  "repo_url": "https://github.com/owner/repo",
  "commit_sha": "9f3e1a2b4c5d6e7f",
  "paper_anchor": "Section 3.2, Eq. (5) & Table 1 Row 8",
  "code_anchor": "models/losses.py#L64-L71 (resolved config configs/main.yaml)",
  "paper_metric": 76.2,
  "fair_baseline_metric": 74.8,
  "observed_metric": 73.9,
  "metric_name": "AP",
  "host_boundary_tag": "linux_nvidia_cuda",
  "innocent_checks": [
    {"check_id": "config_override", "description": "Merged YAML and launch flags", "status": "ruled_out", "evidence": "Printed resolved cfg dict; lambda_aux=0.0 confirmed"},
    {"check_id": "eval_protocol_flags", "description": "Detector boxes, flip_test, UDP decoding", "status": "ruled_out", "evidence": "Aligned COCO_val2017_detections_AP_H_56_person.json + --flip-test"},
    {"check_id": "temporal_dep_drift", "description": "Dependencies locked to commit date", "status": "ruled_out", "evidence": "Compiled lockfile via uv --exclude-newer"},
    {"check_id": "hardware_precision", "description": "CUDA FP16 vs FP32 parity", "status": "ruled_out", "evidence": "Verified on NVIDIA CUDA GPU in both FP16 and FP32"},
    {"check_id": "algebraic_equivalence", "description": "Check scale-factor absorption", "status": "ruled_out", "evidence": "Multi-term auxiliary loss weight zeroed out rather than rescaled"},
    {"check_id": "world_size_scaling", "description": "Global batch size and SyncBN", "status": "ruled_out", "evidence": "Pure checkpoint evaluation independent of training world size"},
    {"check_id": "published_errata", "description": "Checked updated PDF and closed GitHub issues", "status": "ruled_out", "evidence": "No existing issue or erratum mentions lambda_aux"}
  ],
  "counter_experiment_summary": "Control (commit 9f3e1a2 default): 73.9 AP; Intervention (--legacy-zero-aux=false restoring Eq. 5 lambda_aux=0.1): 76.1 AP.",
  "requested_severity": "reproducibility_blocker",
  "legacy_flag_name": "--legacy-zero-aux",
  "sender_name": "Your Name",
  "sender_affiliation": "Your Lab / Institution",
  "sender_contact": "your_verified_email@institution.edu"
}
```

```bash
uv run --directory paper-audit python scripts/preflight_outreach.py \
  --finding-json "./runs/finding.json" \
  --contacts-json "./runs/contacts.json" \
  --output-dir "./runs/outreach_drafts"
```

### 4.2 GitHub Issue, Surgical PR, and Dual-Author Email Specifications

`scripts/preflight_outreach.py` writes strictly governed local drafts inside `--output-dir`:

1. **`github_issue.md`**:
   - Uses a polite **Protocol & Configuration Clarification** template for `unverified_hypothesis` and `reproducibility_blocker`, or a neutral **Paper-to-Code Comparison & Minimal Working Example (MWE)** template for `minor_flaw` and `fatal_defect`.
2. **`surgical_pr.md` (emitted only when severity exceeds `unverified_hypothesis` and a concrete fix exists; otherwise suppressed)**:
   - **Minimal Surgical Diff**: Modifies only lines strictly required for the fix -- zero drive-by formatting, zero unrelated refactoring.
   - **Backward-Compatible `--legacy-*` Flag**: Preserves historical checkpoint behavior behind an explicit opt-in flag (e.g., `--legacy-zero-aux`).
   - **Zero Pre-Checked `- [x]` Verification Boxes**: Every checklist item is emitted unchecked (`- [ ]`) so the human reviewer checks items only after executing real regression runs.
3. **`academic_email.txt`**:
   - **Joint Corresponding + First Author Addressing from Email #1**: Lists both roles in headers and salutations (`Dear Prof./Dr. <Corresponding Author> and <First Author>,`).
   - **Bilingual Correspondence Note**: Default templates render in clean international academic English. When both the sender and the paper's authors share a common native academic language (such as Chinese, Japanese, or Korean) and the user prefers bilingual or native-language outreach, you may append or adapt the prose body in that shared language while preserving identical dual **Corresponding + First Author** salutations, exact English `commit:file:line` anchors, verified email provenance markers, and zero banned accusatory terms.
   - **Body Anatomy**: Concrete appreciation of the paper's technical contribution -> compact reproduction summary table (`Target Claim | Paper | Observed | Protocol & Hardware`) -> numbered, specific code/config clarification questions -> attached temporal lockfile and single-command reproduction note -> courteous closing acknowledging author guidance in the reproduction log.

### 4.3 Human-in-the-Loop Pre-Flight Summary Packet

Present `preflight_summary.md` to the user showing:
- The 4-step skepticism audit trail, any `downgrade_reasons`, `claim_impact_ratio`, and `adjudicated_severity`;
- Full `First Author` and `Corresponding Author` contact provenance (highlighting any `[UNVERIFIED -- NOT PUBLISHED IN PRIMARY SOURCES]` slots);
- Local draft paths (`github_issue.md`, `surgical_pr.md` if unsuppressed, `academic_email.txt`) and an explicit **HITL pause prompt**. Never run `gh issue create`, `gh pr create`, `git push`, or automated mail senders without explicit user instruction.
