# Environment Fidelity, Safe Checkpoint Auditing, and Math-to-Code Trace Manual

This reference defines the execution contract once a paper passes the top-venue admissibility gate: freezing `claim_ledger.json`, compiling commit-anchored dependency locks, enforcing honest host hardware boundaries, safely auditing checkpoints without `weights_only=False`, scanning 8 high-frequency silent math-to-code bug classes, and running single-variable `do(X)` counter-experiments.

## Table of Contents

- [1. Stage 1: Claim Ledger Contract and High-Sensitivity Protocol Switches](#1-stage-1-claim-ledger-contract-and-high-sensitivity-protocol-switches)
  - [1.1 Required claim_ledger.json Schema](#11-required-claim_ledgerjson-schema)
  - [1.2 Subfield High-Sensitivity Protocol Switch Matrix](#12-subfield-high-sensitivity-protocol-switch-matrix)
- [2. Stage 2: Temporal Environment Locking and Honest Hardware Boundaries](#2-stage-2-temporal-environment-locking-and-honest-hardware-boundaries)
  - [2.1 Running scripts/audit_environment.py](#21-running-scriptsaudit_environmentpy)
  - [2.2 honest_boundary_tag Capability and Forbidden-Claim Matrix](#22-honest_boundary_tag-capability-and-forbidden-claim-matrix)
- [3. Stage 3: Safe Streaming Checkpoint Audit and Strict State-Dict Reconciliation](#3-stage-3-safe-streaming-checkpoint-audit-and-strict-state-dict-reconciliation)
- [4. Stage 4: Eight Silent Math-to-Code Bug Classes and Counter-Experiments](#4-stage-4-eight-silent-math-to-code-bug-classes-and-counter-experiments)
  - [4.1 Eight High-Frequency Silent Bug Classes](#41-eight-high-frequency-silent-bug-classes)
  - [4.2 Deterministic Dual-Forward Smoke Test and Single-Variable do(X)](#42-deterministic-dual-forward-smoke-test-and-single-variable-dox)

---

## 1. Stage 1: Claim Ledger Contract and High-Sensitivity Protocol Switches

### 1.1 Required claim_ledger.json Schema

Before installing packages or launching `eval.py`, extract exact experimental claims from the paper text, table footnotes (`*`, `dagger`, `double-dagger`), appendix, and official repository configs into `claim_ledger.json`. This prevents comparing default-flag runs against incompatible table rows:

```json
{
  "paper_id": "dsta_cvpr_main",
  "canonical_venue": "CVPR",
  "official_repo_url": "https://github.com/zgspose/DSTA",
  "repo_authority": "official_author_declared",
  "claims": [
    {
      "claim_id": "C1",
      "source_anchor": "Table 1, Row 10 & Sec. 4.2",
      "dataset_and_split": {
        "name": "Human3.6M",
        "split": "S9, S11 test subjects",
        "expected_sample_count": "exact frame or clip count documented in protocol"
      },
      "evaluation_protocol": {
        "input_source": "2D CPN detected keypoints vs 2D GT keypoints (partitioned strictly)",
        "sequence_length": 243,
        "tta": "flip-test enabled/disabled flag",
        "post_processing": "Protocol #1 MPJPE (mm) vs Protocol #2 P-MPJPE Procrustes aligned"
      },
      "pretraining_provenance": "from-scratch or exact upstream backbone checkpoint SHA256/URL",
      "reported_metric": {
        "primary_name": "MPJPE",
        "value": 39.8,
        "variance_bound": "mean +/- std across N seeds (or single-run point estimate)",
        "fair_baseline_name": "MixSTE under identical 243-frame CPN input",
        "fair_baseline_value": 40.9
      },
      "documented_compute_budget": {
        "hardware": "GPU SKU and count stated in paper",
        "precision": "FP32 / AMP FP16 / BF16",
        "efficiency_claims": "Params (M), MACs/FLOPs (G), FPS or latency"
      }
    }
  ]
}
```

### 1.2 Subfield High-Sensitivity Protocol Switch Matrix

Verify and record every implicit switch below before diagnosing any metric discrepancy; a single misaligned switch routinely shifts metrics by `1` to `10+` points:

| Research Subfield | Mandatory Protocol Switches to Verify in `claim_ledger.json` |
|---|---|
| **2D/3D Pose Estimation and Object Detection** | Ground-truth boxes/2D keypoints (`GT box / GT 2D`) vs detector boxes/2D detections (exact detector JSON filename and person AP); horizontal `flip_test` and multi-scale TTA; input resolution (`256x192` vs `384x288`); sub-pixel decoding (`DARK`, `UDP`, or `0.25`-pixel shift); `RGB` vs `BGR` channel order; `pycocotools` vs `xtcocotools`. |
| **Image Classification and Representation Learning** | Evaluation center-crop ratio (`crop_pct=0.875` vs `1.0`); resize interpolation mode (`bicubic` vs `bilinear` and `antialias` flag); raw model weights vs exponential moving average (`model_ema`) weights. |
| **NLP and Large Language Models** | Exact chat/prompt template special tokens; few-shot exemplar selection and ordering; constrained log-likelihood scoring (`acc` vs byte/length-normalized `acc_norm`) vs free-generation regex extraction; left vs right context truncation; quantization precision (`BF16` vs `FP16` vs `INT8`). |
| **Time-Series Forecasting and Tabular/SciML** | Whether test `DataLoader` erroneously sets `drop_last=True` (silently discarding difficult tail windows); whether normalization mean/std scalers fit strictly on the `train` split; rolling temporal split vs random split. |
| **Generative Models (Diffusion, Image, Audio)** | FID reference statistics and resizing pipeline (`clean-fid` vs legacy PIL/TensorFlow interpolation); generated sample count (`50k` vs `10k` introduces systematic FID bias); classifier-free guidance (CFG) scale and solver step count. |

---

## 2. Stage 2: Temporal Environment Locking and Honest Hardware Boundaries

### 2.1 Running scripts/audit_environment.py

Research repositories frequently ship unpinned `requirements.txt` files. Installing latest upstream packages introduces breaking API removals or silent numerical behavior drift. After cloning the official repository, **Run** `scripts/audit_environment.py`:

```bash
# Detect honest host hardware boundaries, scan custom CUDA extensions, and lock dependencies to repo commit date
uv run --directory paper-audit python scripts/audit_environment.py \
  --repo-dir "./runs/target_repo" \
  --compile-lock "./runs/env_manifest.lock.txt" \
  --output "./runs/environment_report.json"
```

- The script extracts `git log -1 --format=%H` and `%cI` (commit ISO timestamp) and invokes `uv pip compile <manifest> --exclude-newer <repo_commit_date>` so every transitive dependency resolves to the historical snapshot active when the authors committed the code, forwarding `$HTTPS_PROXY` / `$HTTP_PROXY` automatically.
- Install locked packages exclusively inside a dedicated virtual environment (`uv venv ./runs/.venv`); never mutate tracked files inside the target repository and never pollute host system Python.

### 2.2 honest_boundary_tag Capability and Forbidden-Claim Matrix

Every audit report and ledger entry must adopt `honest_boundary_tag`, `allowed_claims`, and `forbidden_claims` directly from `environment_report.json`:

| `honest_boundary_tag` | Host Hardware Profile | Permitted Authoritative Claims (`allowed_claims`) | Strictly Forbidden Extrapolations (`forbidden_claims`) |
|---|---|---|---|
| `linux_nvidia_cuda` | Linux + available NVIDIA CUDA GPU(s) | Full checkpoint benchmark evaluation, custom `.cu` extension compilation, multi-seed retraining parity, and normalized same-class GPU latency comparisons. | Comparing raw wall-clock latency across mismatched GPU SKUs (e.g., consumer GPU vs datacenter H100/A100) without documenting SKU and `TF32`/`FP16` precision differences. |
| `other_nvidia_cuda` | Non-Linux OS + NVIDIA CUDA GPU | Single-GPU CUDA checkpoint evaluation, full static math-to-code and checkpoint audits, and training runs without Linux-only `nccl` or Triton dependencies. | Claiming verified multi-node `nccl` distributed scaling or Linux-only custom Triton kernel parity without testing on Linux. |
| `macos_arm64_no_cuda` | Apple Silicon Mac (`MPS` + `CPU`, no NVIDIA CUDA) | 100% Claim Ledger extraction, math-to-code silent bug tracing, data leakage audits, streaming SHA256 + `strict state_dict` checks, `CPU FP32` deterministic smoke/subset runs, and `CPU FP32 vs MPS` operator divergence isolation. | **Never** classify an Apple `MPS`-only metric gap as a paper defect (PyTorch `MPS` exhibits interpolation alignment, padding, and reduction differences vs CUDA); **never** extrapolate CUDA throughput or multi-GPU training curves. |
| `cpu_only_no_cuda` | CPU-only host (no NVIDIA CUDA) | Complete static math-to-code trace, data leakage verification, checkpoint SHA256 and `strict state_dict` audit, and small-batch `CPU FP32` deterministic forward/backward smoke tests. | Claiming full-scale GPU training reproduction, mixed-precision CUDA `AMP` numerical parity, or custom `.cu` kernel execution. |

---

## 3. Stage 3: Safe Streaming Checkpoint Audit and Strict State-Dict Reconciliation

Evaluation scripts in academic repositories routinely call `model.load_state_dict(ckpt, strict=False)` while ignoring the return tuple, silently leaving prediction heads or normalization layers **randomly initialized** when wrapper prefixes (`module.`, `_orig_mod.`, `model.`) mismatch. Meanwhile, untrusted `.pth/.pt/.ckpt` archives carry arbitrary Python `pickle` code-execution risk.

Always **Run** `scripts/audit_checkpoint.py` (never write ad-hoc `open().read()` or `weights_only=False` snippets):

```bash
# Stream 8 MiB SHA256, verify safe deserialization, strip DDP/compile prefixes, and enforce strict key/shape match
uv run --directory paper-audit python scripts/audit_checkpoint.py \
  --checkpoint "./runs/weights/model_best.pth" \
  --expected-keys-json "./runs/expected_model_keys.json" \
  --strip-prefix "module." \
  --strip-prefix "_orig_mod." \
  --output "./runs/checkpoint_audit.json"
```

Four mechanical safeguards enforced by `scripts/audit_checkpoint.py`:
1. **8 MiB Streaming SHA256**: Computes exact cryptographic digests in constant memory across multi-gigabyte checkpoints.
2. **Zero `weights_only=False` Deserialization**: `.safetensors` files open via `safetensors.safe_open`; PyTorch archives undergo static `zipfile` + `pickletools.genops` inspection of every `GLOBAL` and `STACK_GLOBAL` opcode before loading. Any non-whitelisted callable (`os.system`, `subprocess`, custom code globals) raises `UnsafeCheckpointError` and exits immediately with code **`5`**. Whitelisted files then load via `torch.load(..., map_location="cpu", weights_only=True)` (falling back gracefully to static header/key inspection if `torch` is not installed in the outer shell).
3. **Strict Key and Shape Reconciliation**: Strips declared wrapper prefixes and reports `missing_keys`, `unexpected_keys`, `shape_mismatches`, and `strict_match` (exiting with code **`5`** on any mismatch).
4. **Tensor and BatchNorm Health Scan**: Flags `NaN`/`Inf` entries (`non_finite_tensors`) and corrupted or untrained `BatchNorm` buffers (`running_var <= 0`, non-finite statistics, or `num_batches_tracked == 0`).

---

## 4. Stage 4: Eight Silent Math-to-Code Bug Classes and Counter-Experiments

### 4.1 Eight High-Frequency Silent Bug Classes

Trace numbered equations in the paper's Method section and the merged runtime configuration (resolving all `_base_` YAML/Python inheritance chains) into `code_math_trace.md`, checking all 8 silent bug vectors:

| # | Bug Class | Primary Code Inspection Targets | True Defect vs Innocent Equivalent Implementation |
|---|---|---|---|
| **1** | **Masked Loss Denominator Dilution** | `(loss * mask).mean()` vs `(loss * mask).sum() / mask.sum().clamp_min(1)` | **Defect**: Calling `.mean()` over a zero-masked tensor divides by total padded elements rather than valid tokens/joints, scaling effective gradients unpredictably with sequence sparsity. |
| **2** | **Global Scale Factor vs Multi-Loss Relative Weights** | $L = L_{\text{main}} + \lambda L_{\text{aux}}$ vs resolved config `loss_weight` | **Innocent**: Multiplying a single loss by `0.5` (`0.5 * MSE`) never runs at inference and is absorbed during training by L2 derivative cancellation or AdamW/learning-rate scaling. **True discrepancy**: Active config sets a claimed novel auxiliary loss weight $\lambda = 0.0$ (silently disabling the paper's core module) or inverts relative magnitudes. |
| **3** | **Stop-Gradient (`.detach()`) Boundary Errors** | Dashed stop-grad arrows / $\text{sg}(\cdot)$ in paper vs `.detach()` / `torch.no_grad()` | **Defect**: Omitting `.detach()` on a target/teacher branch causes representation collapse, whereas accidentally detaching an auxiliary supervision input blocks all gradient flow back into the backbone. |
| **4** | **Eval-Mode Omission and Raw vs EMA Export Mismatch** | `model.eval()`, `torch.inference_mode()`, `Dropout`, `BatchNorm`, `EMA` | **Defect**: Validation loop omits `model.eval()` (leaving Dropout stochastic or contaminating `BatchNorm` running stats with test batches), or paper tables report `EMA` weights while the export script saves unsmoothed raw parameters. |
| **5** | **Distributed Sampler Tail-Padding Duplicate Scoring** | `DistributedSampler(dataset, shuffle=False, drop_last=...)` | **Defect**: Multi-GPU evaluation pads tail samples to equalize ranks and `all_gather` forgets to slice back to `len(dataset)`, double-counting tail items; or `drop_last=True` silently drops difficult tail windows. |
| **6** | **Metric Aggregation Granularity and Custom Evaluators** | Unweighted mean of batch means vs corpus-level accumulation; custom AP/BLEU/PSNR | **Defect**: Averaging per-batch accuracy across an undersized final batch skews totals; computing PSNR on unclipped floats outside `[0, 255]` `uint8` inflates reported scores. |
| **7** | **Eight-Vector Data Leakage Scan** | Split construction, scaler/PCA/vocab fit scope, best-checkpoint selection loop, `forward()` args | **Fatal defect (once confirmed by counter-experiment)**: Selecting `best_ckpt.pth` directly on the **Test split** every epoch; fitting normalization/PCA/vocabulary on `train+val+test` prior to splitting; subject/video clip overlap across splits; leaking `gt_bbox` or `gt_length` into test-time `forward()`. |
| **8** | **Complexity and Latency Accounting Distortion** | `thop` / `fvcore` custom op hooks, `torch.cuda.synchronize()` | **Defect**: `thop` silently counts `0 FLOPs` for custom `einsum`/attention kernels (under-reporting compute by `30%+`), or wall-clock `time.time()` benchmarks omit `torch.cuda.synchronize()` before stopping timers. |

### 4.2 Deterministic Dual-Forward Smoke Test and Single-Variable do(X)

1. **Deterministic Dual-Forward Smoke Test**: Fix PRNG seeds and execute two consecutive forward passes on the identical preprocessed input under `model.eval()` and `torch.inference_mode()`. Verify `max_abs_diff == 0.0` (any non-zero delta exposes active stochasticity at test time) and confirm input normalization constants and `RGB/BGR` channel ordering match training.
2. **Single-Variable `do(X)` Counter-Experiment**: Never mutate three hyperparameters simultaneously when diagnosing a discrepancy. Hold seed, split, checkpoint SHA256, and hardware backend strictly constant, **flip exactly one variable $X$** (`Control` = unmodified official behavior vs `Intervention` = aligned protocol flag or single-line `--fix-<bug>` patch), and record exact commands and metric $\Delta$ in `manage_ledger.py` and `finding.json`.
