"""Unit, boundary, and subprocess integration tests for EnvironmentAuditor."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import platform
import subprocess
import sys

import pytest

from paper_audit.base import PaperAuditError
from paper_audit.environment import EnvironmentAuditor


class _FakeRunner:
    """Deterministic fake CommandRunner recording invocations for unit tests."""

    def __init__(
        self,
        *,
        nvidia_smi_output: str = "",
        nvidia_smi_code: int = 127,
        sysctl_brand: str = "Apple M2 Ultra",
        git_sha: str = "9f3e1a2b4c5d6e7f8a9b0c1d2e3f4a5b6c7d8e9f",
        git_date: str = "2024-03-29T14:22:10+08:00",
        uv_compile_code: int = 0,
    ) -> None:
        self.nvidia_smi_output = nvidia_smi_output
        self.nvidia_smi_code = nvidia_smi_code
        self.sysctl_brand = sysctl_brand
        self.git_sha = git_sha
        self.git_date = git_date
        self.uv_compile_code = uv_compile_code
        self.calls: list[tuple[tuple[str, ...], dict[str, str] | None]] = []

    async def run(
        self,
        args: Sequence[str],
        /,
        *,
        cwd: Path | None = None,
        env: Mapping[str, str] | None = None,
        timeout_s: float = 30.0,
    ) -> tuple[int, str, str]:
        del cwd, timeout_s
        cmd = tuple(args)
        env_copy = dict(env) if env is not None else None
        self.calls.append((cmd, env_copy))

        if cmd[0] == "nvidia-smi":
            return (self.nvidia_smi_code, self.nvidia_smi_output, "")
        if cmd[0] == "sysctl":
            return (0, f"{self.sysctl_brand}\n", "")
        if cmd[0] == "git":
            return (0, f"{self.git_sha}\n{self.git_date}\n", "")
        if cmd[:3] == ("uv", "pip", "compile"):
            if self.uv_compile_code != 0:
                return (self.uv_compile_code, "", "solver failure")
            out_idx = cmd.index("--output-file") + 1
            Path(cmd[out_idx]).write_text("numpy==1.24.4\n", encoding="utf-8")
            return (0, "numpy==1.24.4\n", "")
        return (127, "", "unknown command")


async def test_macos_arm64_honest_boundary_detection() -> None:
    runner = _FakeRunner(nvidia_smi_code=127, sysctl_brand="Apple M2 Ultra")
    auditor = EnvironmentAuditor(
        runner=runner,
        os_name_override="Darwin",
        machine_arch_override="arm64",
    )
    report = await auditor.audit()

    assert report.os_name == "darwin"
    assert report.machine_arch == "arm64"
    assert report.cpu_brand == "Apple M2 Ultra"
    assert report.has_nvidia_cuda is False
    assert report.cuda_devices == ()
    assert report.has_apple_mps is True
    assert report.honest_boundary_tag == "macos_arm64_no_cuda"
    assert any("CPU FP32" in item for item in report.allowed_claims)
    assert any("state_dict" in item for item in report.allowed_claims)
    assert any("CUDA" in item for item in report.forbidden_claims)
    assert any("MPS-only" in item for item in report.forbidden_claims)


async def test_linux_nvidia_cuda_and_cpu_only_boundaries() -> None:
    cuda_runner = _FakeRunner(
        nvidia_smi_code=0,
        nvidia_smi_output="NVIDIA A100-SXM4-40GB, 550.54.15, 40960 MiB\n",
    )
    cuda_auditor = EnvironmentAuditor(
        runner=cuda_runner,
        os_name_override="Linux",
        machine_arch_override="x86_64",
    )
    cuda_report = await cuda_auditor.audit()
    assert cuda_report.has_nvidia_cuda is True
    assert cuda_report.has_apple_mps is False
    assert cuda_report.honest_boundary_tag == "linux_nvidia_cuda"
    assert cuda_report.cuda_devices == ("NVIDIA A100-SXM4-40GB, 550.54.15, 40960 MiB",)

    cpu_runner = _FakeRunner(nvidia_smi_code=127)
    cpu_auditor = EnvironmentAuditor(
        runner=cpu_runner,
        os_name_override="Linux",
        machine_arch_override="x86_64",
    )
    cpu_report = await cpu_auditor.audit()
    assert cpu_report.has_nvidia_cuda is False
    assert cpu_report.has_apple_mps is False
    assert cpu_report.honest_boundary_tag == "cpu_only_no_cuda"


async def test_custom_cuda_kernel_detection_and_temporal_lock_proxy_forwarding(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "pose_repo"
    (repo / "ops" / "csrc").mkdir(parents=True)
    (repo / ".venv" / "lib").mkdir(parents=True)

    (repo / "requirements.txt").write_text("einops>=0.6.0\n", encoding="utf-8")
    (repo / "setup.py").write_text(
        "from torch.utils.cpp_extension import CUDAExtension\n",
        encoding="utf-8",
    )
    (repo / "ops" / "csrc" / "deform_attn_cuda.cu").write_text(
        "__global__ void deform_kernel() {}\n",
        encoding="utf-8",
    )
    (repo / "ops" / "triton_attention.py").write_text(
        "import triton\n@triton.jit\ndef attn_fwd():\n    return None\n",
        encoding="utf-8",
    )
    (repo / "ops" / "pure_pytorch.py").write_text(
        "def linear_layer(x, w):\n    return x @ w\n",
        encoding="utf-8",
    )
    # Ignored virtualenv directory must never pollute custom_cuda_files
    (repo / ".venv" / "lib" / "ignored_kernel.cu").write_text("", encoding="utf-8")

    runner = _FakeRunner(
        git_sha="deadbeef1234567890abcdef1234567890abcdef",
        git_date="2024-04-01T09:30:00+00:00",
    )
    lock_target = tmp_path / "locks" / "env_manifest.lock.txt"
    auditor = EnvironmentAuditor(
        proxy_url="http://127.0.0.1:8123",
        runner=runner,
        os_name_override="Darwin",
        machine_arch_override="arm64",
    )
    report = await auditor.audit(
        repo_dir=repo,
        compile_lock=True,
        lock_output_path=lock_target,
    )

    assert report.repo_commit_sha == "deadbeef1234567890abcdef1234567890abcdef"
    assert report.repo_commit_date == "2024-04-01T09:30:00+00:00"
    assert report.custom_cuda_files == (
        "ops/csrc/deform_attn_cuda.cu",
        "ops/triton_attention.py",
        "setup.py",
    )
    assert report.lockfile_path == lock_target
    assert lock_target.is_file()

    uv_calls = [item for item in runner.calls if item[0][:3] == ("uv", "pip", "compile")]
    assert len(uv_calls) == 1
    uv_cmd, uv_env = uv_calls[0]
    assert "--exclude-newer" in uv_cmd
    assert uv_cmd[uv_cmd.index("--exclude-newer") + 1] == "2024-04-01T09:30:00+00:00"
    assert uv_env is not None
    assert uv_env["HTTPS_PROXY"] == "http://127.0.0.1:8123"
    assert uv_env["HTTP_PROXY"] == "http://127.0.0.1:8123"
    assert uv_env["ALL_PROXY"] == "http://127.0.0.1:8123"


async def test_real_git_repo_commit_extraction_and_cli_script(tmp_path: Path) -> None:
    repo = tmp_path / "real_git_repo"
    repo.mkdir()
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.name", "Audit Tester"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.email", "tester@univ.edu"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    (repo / "kernel.cu").write_text("// custom cuda kernel\n", encoding="utf-8")
    subprocess.run(["git", "add", "kernel.cu"], cwd=repo, check=True, capture_output=True)
    commit_env = {
        "GIT_AUTHOR_DATE": "2024-06-15T12:00:00+00:00",
        "GIT_COMMITTER_DATE": "2024-06-15T12:00:00+00:00",
        "PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin",
    }
    subprocess.run(
        ["git", "commit", "-m", "Initial release"],
        cwd=repo,
        env=commit_env,
        check=True,
        capture_output=True,
    )

    auditor = EnvironmentAuditor()
    report = await auditor.audit(repo_dir=repo)
    assert report.repo_commit_sha is not None and len(report.repo_commit_sha) == 40
    assert report.repo_commit_date in {"2024-06-15T12:00:00Z", "2024-06-15T12:00:00+00:00"}
    assert report.custom_cuda_files == ("kernel.cu",)
    if platform.system().lower() == "darwin" and platform.machine().lower() == "arm64":
        assert report.honest_boundary_tag == "macos_arm64_no_cuda"

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "audit_environment.py"
    out_json = tmp_path / "env_report.json"
    completed = subprocess.run(
        [sys.executable, str(script_path), "--repo-dir", str(repo), "--output", str(out_json)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0
    parsed = json.loads(out_json.read_text(encoding="utf-8"))
    assert parsed["repo_commit_date"] in {"2024-06-15T12:00:00Z", "2024-06-15T12:00:00+00:00"}
    assert parsed["custom_cuda_files"] == ["kernel.cu"]

    bad_completed = subprocess.run(
        [sys.executable, str(script_path), "--repo-dir", str(tmp_path / "missing_repo")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert bad_completed.returncode == 1


async def test_missing_repo_dir_raises_domain_error(tmp_path: Path) -> None:
    auditor = EnvironmentAuditor()
    with pytest.raises(PaperAuditError, match="Repository directory does not exist"):
        await auditor.audit(repo_dir=tmp_path / "nonexistent")
