"""Host hardware capability boundary and repository temporal lock auditor.

Detects host OS, architecture, CPU brand, NVIDIA CUDA availability, and Apple
Silicon MPS capability without assuming GPU tooling is present. Also inspects
local repositories for commit metadata, custom C++/CUDA/Triton extensions, and
optional temporal dependency resolution bounded by ``--exclude-newer``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
import os
from pathlib import Path
import platform
import re
from typing import Protocol, runtime_checkable

from paper_audit.base import EnvironmentReport, PaperAuditError

_DEFAULT_SUBPROCESS_TIMEOUT_S = 30.0
_DEFAULT_LOCK_TIMEOUT_S = 180.0
_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        ".venv",
        "venv",
        "env",
        "__pycache__",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        "node_modules",
        "build",
        "dist",
    }
)
_CUDA_KERNEL_EXTENSIONS = frozenset({".cu", ".cuh"})
_CUDA_SCAN_EXTENSIONS = frozenset({".py", ".cpp", ".cc", ".cxx", ".h", ".hpp", ".cmake"})
_CUDA_SCAN_FILENAMES = frozenset({"setup.py", "CMakeLists.txt"})
_CUSTOM_CUDA_PATTERN = re.compile(
    r"(?:"
    r"\bCUDAExtension\b"
    r"|\btriton\.(?:jit|autotune)\b"
    r"|(?:^|\s)(?:import|from)\s+cupy\b"
    r"|(?:^|\s)(?:import|from)\s+pycuda\b"
    r"|\benable_language\s*\(\s*CUDA\s*\)"
    r"|\bfind_package\s*\(\s*(?:CUDA|CUDAToolkit)\b"
    r"|\btorch\.utils\.cpp_extension\.load\s*\([^)]*\.cu\b"
    r")",
    re.MULTILINE,
)
_MANIFEST_CANDIDATES = (
    "requirements.txt",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
)


@runtime_checkable
class CommandRunner(Protocol):
    """Narrow async subprocess execution protocol for pluggable host probing."""

    async def run(
        self,
        args: Sequence[str],
        /,
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = _DEFAULT_SUBPROCESS_TIMEOUT_S,
    ) -> tuple[int, str, str]: ...


class _AsyncSubprocessRunner:
    """Default asyncio subprocess runner returning ``(returncode, stdout, stderr)``."""

    async def run(
        self,
        args: Sequence[str],
        /,
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = _DEFAULT_SUBPROCESS_TIMEOUT_S,
    ) -> tuple[int, str, str]:
        if not args:
            raise ValueError("Subprocess command sequence must not be empty")
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=str(cwd) if cwd is not None else None,
                env=dict(env) if env is not None else None,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except (FileNotFoundError, PermissionError, OSError) as exc:
            return (127, "", str(exc))

        try:
            async with asyncio.timeout(timeout_s):
                stdout_bytes, stderr_bytes = await proc.communicate()
        except TimeoutError:
            proc.kill()
            await proc.communicate()
            return (124, "", f"Command timed out after {timeout_s:.1f}s: {args[0]}")

        return (
            proc.returncode if proc.returncode is not None else 1,
            stdout_bytes.decode("utf-8", errors="replace"),
            stderr_bytes.decode("utf-8", errors="replace"),
        )


def _claims_for_boundary(boundary_tag: str) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if boundary_tag == "linux_nvidia_cuda":
        return (
            (
                "Static equation-to-code trace and 8-category silent bug audit",
                "Data leakage and evaluation protocol switch verification",
                "Checkpoint streaming SHA256 and strict state_dict reconciliation",
                "NVIDIA CUDA checkpoint evaluation metric parity verification",
                "Custom C++/CUDA and Triton kernel compilation and execution",
                "Controlled single-variable do(X) counter-experiments within host VRAM",
            ),
            (
                "Claiming unnormalized raw wall-clock latency parity across mismatched GPU SKUs",
                "Claiming multi-GPU SyncBatchNorm or DDP scaling dynamics without matching world size",
            ),
        )
    if boundary_tag == "other_nvidia_cuda":
        return (
            (
                "Static equation-to-code trace and 8-category silent bug audit",
                "Data leakage and evaluation protocol switch verification",
                "Checkpoint streaming SHA256 and strict state_dict reconciliation",
                "Single-host NVIDIA CUDA checkpoint evaluation and controlled counter-experiments",
            ),
            (
                "Claiming Linux-only NCCL multi-GPU distributed training parity",
                "Claiming unnormalized raw wall-clock latency parity across mismatched GPU SKUs",
            ),
        )
    if boundary_tag == "macos_arm64_no_cuda":
        return (
            (
                "Static equation-to-code trace and 8-category silent bug audit",
                "Data leakage and evaluation protocol switch verification",
                "Checkpoint streaming SHA256 and strict state_dict reconciliation",
                "Deterministic CPU FP32 subset smoke forward/evaluation pass",
                "CPU-vs-MPS numerical divergence isolation",
            ),
            (
                "Claiming NVIDIA CUDA evaluation metric parity",
                "Extrapolating multi-GPU DDP throughput, latency, or AMP GradScaler trajectories",
                "Classifying MPS-only metric gaps as paper defects without CPU FP32 and protocol alignment",
                "Compiling or benchmarking custom C++/CUDA or Triton GPU kernels",
            ),
        )
    return (
        (
            "Static equation-to-code trace and 8-category silent bug audit",
            "Data leakage and evaluation protocol switch verification",
            "Checkpoint streaming SHA256 and strict state_dict reconciliation",
            "Deterministic CPU FP32 subset smoke forward/evaluation pass",
        ),
        (
            "Claiming NVIDIA CUDA evaluation metric parity",
            "Extrapolating GPU throughput, latency, or multi-GPU distributed training curves",
            "Compiling or benchmarking custom C++/CUDA or Triton GPU kernels",
        ),
    )


def _scan_custom_cuda_files(repo_dir: Path) -> tuple[str, ...]:
    matches: list[str] = []
    for root_str, dir_names, file_names in os.walk(repo_dir):
        dir_names[:] = sorted(d for d in dir_names if d not in _SKIP_DIR_NAMES)
        root_path = Path(root_str)
        for file_name in sorted(file_names):
            candidate = root_path / file_name
            suffix = candidate.suffix.lower()
            rel_posix = candidate.relative_to(repo_dir).as_posix()
            if suffix in _CUDA_KERNEL_EXTENSIONS:
                matches.append(rel_posix)
                continue
            if suffix not in _CUDA_SCAN_EXTENSIONS and file_name not in _CUDA_SCAN_FILENAMES:
                continue
            try:
                if candidate.stat().st_size > 2 * 1024 * 1024:
                    continue
                content = candidate.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            if _CUSTOM_CUDA_PATTERN.search(content):
                matches.append(rel_posix)
    return tuple(sorted(set(matches)))


def _select_manifest(repo_dir: Path, manifest_relpath: str | None) -> Path:
    if manifest_relpath is not None:
        explicit = repo_dir / manifest_relpath
        if not explicit.is_file():
            raise PaperAuditError(f"Dependency manifest not found: {explicit}")
        return explicit

    for name in _MANIFEST_CANDIDATES:
        candidate = repo_dir / name
        if not candidate.is_file():
            continue
        if name == "pyproject.toml":
            text = candidate.read_text(encoding="utf-8", errors="ignore")
            if "[project]" not in text:
                continue
        return candidate

    raise PaperAuditError(
        f"No supported dependency manifest ({', '.join(_MANIFEST_CANDIDATES)}) found in {repo_dir}"
    )


def _read_linux_cpu_brand() -> str | None:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return None
    try:
        for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
            if ":" not in line:
                continue
            key, val = line.split(":", 1)
            if key.strip().lower() in {"model name", "hardware", "processor"} and val.strip():
                return val.strip()
    except OSError:
        return None
    return None


class EnvironmentAuditor:
    """Audit host hardware boundaries, repository custom CUDA ops, and temporal locks.

    Detects host operating system, architecture, CPU brand, NVIDIA CUDA devices,
    and Apple Silicon MPS support, mapping them to an honest verification
    boundary tag with explicit allowed and forbidden scientific claims.

    Example::

        import asyncio
        from paper_audit.environment import EnvironmentAuditor

        async def main() -> None:
            auditor = EnvironmentAuditor()
            report = await auditor.audit()
            print(report.honest_boundary_tag, len(report.allowed_claims))

        asyncio.run(main())
    """

    def __init__(
        self,
        *,
        proxy_url: str | None = None,
        subprocess_timeout_s: float = _DEFAULT_SUBPROCESS_TIMEOUT_S,
        lock_compile_timeout_s: float = _DEFAULT_LOCK_TIMEOUT_S,
        runner: CommandRunner | None = None,
        os_name_override: str | None = None,
        machine_arch_override: str | None = None,
    ) -> None:
        if subprocess_timeout_s <= 0:
            raise ValueError("subprocess_timeout_s must be positive")
        if lock_compile_timeout_s <= 0:
            raise ValueError("lock_compile_timeout_s must be positive")
        self._proxy_url = proxy_url
        self._subprocess_timeout_s = subprocess_timeout_s
        self._lock_compile_timeout_s = lock_compile_timeout_s
        self._runner: CommandRunner = runner if runner is not None else _AsyncSubprocessRunner()
        self._os_name_override = os_name_override
        self._machine_arch_override = machine_arch_override

    async def audit(
        self,
        *,
        repo_dir: Path | None = None,
        compile_lock: bool = False,
        lock_output_path: Path | None = None,
        manifest_relpath: str | None = None,
    ) -> EnvironmentReport:
        """Inspect host execution boundaries and an optional target repository."""
        if repo_dir is not None and not repo_dir.is_dir():
            raise PaperAuditError(f"Repository directory does not exist: {repo_dir}")
        if compile_lock and repo_dir is None:
            raise PaperAuditError("repo_dir is required when compile_lock=True")

        os_name = (self._os_name_override or platform.system()).strip().lower()
        machine_arch = (self._machine_arch_override or platform.machine()).strip().lower()

        cpu_task = asyncio.create_task(self._detect_cpu_brand(os_name, machine_arch))
        cuda_task = asyncio.create_task(self._probe_nvidia_cuda())
        cpu_brand, cuda_devices = await asyncio.gather(cpu_task, cuda_task)

        has_nvidia_cuda = len(cuda_devices) > 0
        has_apple_mps = os_name == "darwin" and machine_arch in {"arm64", "aarch64"}

        if has_nvidia_cuda and os_name == "linux":
            boundary_tag = "linux_nvidia_cuda"
        elif has_nvidia_cuda:
            boundary_tag = "other_nvidia_cuda"
        elif has_apple_mps:
            boundary_tag = "macos_arm64_no_cuda"
        else:
            boundary_tag = "cpu_only_no_cuda"

        allowed_claims, forbidden_claims = _claims_for_boundary(boundary_tag)

        repo_commit_sha: str | None = None
        repo_commit_date: str | None = None
        custom_cuda_files: tuple[str, ...] = ()
        resolved_lock_path: Path | None = None

        if repo_dir is not None:
            git_task = asyncio.create_task(self._extract_git_head(repo_dir))
            scan_task = asyncio.create_task(asyncio.to_thread(_scan_custom_cuda_files, repo_dir))
            (repo_commit_sha, repo_commit_date), custom_cuda_files = await asyncio.gather(
                git_task,
                scan_task,
            )

            if compile_lock:
                if repo_commit_date is None:
                    raise PaperAuditError(
                        f"Cannot compile temporal lockfile without git commit timestamp in {repo_dir}"
                    )
                target_lock = (
                    lock_output_path
                    if lock_output_path is not None
                    else Path.cwd() / "env_manifest.lock.txt"
                )
                resolved_lock_path = await self._compile_temporal_lock(
                    repo_dir=repo_dir,
                    commit_date=repo_commit_date,
                    lock_path=target_lock,
                    manifest_relpath=manifest_relpath,
                )

        return EnvironmentReport(
            os_name=os_name,
            machine_arch=machine_arch,
            cpu_brand=cpu_brand,
            has_nvidia_cuda=has_nvidia_cuda,
            cuda_devices=cuda_devices,
            has_apple_mps=has_apple_mps,
            honest_boundary_tag=boundary_tag,
            repo_commit_sha=repo_commit_sha,
            repo_commit_date=repo_commit_date,
            custom_cuda_files=custom_cuda_files,
            lockfile_path=resolved_lock_path,
            allowed_claims=allowed_claims,
            forbidden_claims=forbidden_claims,
        )

    async def _detect_cpu_brand(self, os_name: str, machine_arch: str) -> str:
        if os_name == "darwin":
            code, stdout, _ = await self._runner.run(
                ("sysctl", "-n", "machdep.cpu.brand_string"),
                timeout_s=self._subprocess_timeout_s,
            )
            if code == 0 and stdout.strip():
                return stdout.strip()
        elif os_name == "linux":
            brand = await asyncio.to_thread(_read_linux_cpu_brand)
            if brand:
                return brand

        fallback = platform.processor().strip()
        return fallback or machine_arch or "unknown"

    async def _probe_nvidia_cuda(self) -> tuple[str, ...]:
        code, stdout, _ = await self._runner.run(
            (
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ),
            timeout_s=self._subprocess_timeout_s,
        )
        if code != 0 or not stdout.strip():
            return ()
        devices = tuple(line.strip() for line in stdout.splitlines() if line.strip())
        return devices

    async def _extract_git_head(self, repo_dir: Path) -> tuple[str | None, str | None]:
        code, stdout, _ = await self._runner.run(
            ("git", "-C", str(repo_dir), "log", "-1", "--format=%H%n%cI"),
            timeout_s=self._subprocess_timeout_s,
        )
        if code != 0:
            return (None, None)
        lines = [line.strip() for line in stdout.splitlines() if line.strip()]
        if len(lines) < 2:
            return (None, None)
        return (lines[0], lines[1])

    async def _compile_temporal_lock(
        self,
        *,
        repo_dir: Path,
        commit_date: str,
        lock_path: Path,
        manifest_relpath: str | None,
    ) -> Path:
        manifest = await asyncio.to_thread(_select_manifest, repo_dir, manifest_relpath)
        lock_path.parent.mkdir(parents=True, exist_ok=True)

        child_env = dict(os.environ)
        if self._proxy_url:
            for key in (
                "HTTPS_PROXY",
                "HTTP_PROXY",
                "ALL_PROXY",
                "https_proxy",
                "http_proxy",
                "all_proxy",
            ):
                child_env[key] = self._proxy_url

        code, _, stderr = await self._runner.run(
            (
                "uv",
                "pip",
                "compile",
                str(manifest),
                "--exclude-newer",
                commit_date,
                "--output-file",
                str(lock_path),
            ),
            cwd=repo_dir,
            env=child_env,
            timeout_s=self._lock_compile_timeout_s,
        )
        if code != 0:
            detail = stderr.strip() or f"exit status {code}"
            raise PaperAuditError(f"uv pip compile failed for {manifest.name}: {detail}")
        return lock_path
