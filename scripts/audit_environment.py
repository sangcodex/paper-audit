"""CLI entry point for host hardware boundary and repository temporal lock audit."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Sequence
import json
import os
from pathlib import Path
import sys
from typing import NoReturn

from paper_audit.base import EnvironmentReport, PaperAuditError
from paper_audit.environment import EnvironmentAuditor
from paper_audit.settings import AuditSettings


class _CliArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        sys.stderr.write(f"error: {message}\n")
        raise SystemExit(1)


def _serialize_report(report: EnvironmentReport) -> dict[str, object]:
    return {
        "os_name": report.os_name,
        "machine_arch": report.machine_arch,
        "cpu_brand": report.cpu_brand,
        "has_nvidia_cuda": report.has_nvidia_cuda,
        "cuda_devices": list(report.cuda_devices),
        "has_apple_mps": report.has_apple_mps,
        "honest_boundary_tag": report.honest_boundary_tag,
        "repo_commit_sha": report.repo_commit_sha,
        "repo_commit_date": report.repo_commit_date,
        "custom_cuda_files": list(report.custom_cuda_files),
        "lockfile_path": str(report.lockfile_path) if report.lockfile_path is not None else None,
        "allowed_claims": list(report.allowed_claims),
        "forbidden_claims": list(report.forbidden_claims),
    }


def _resolve_proxy_url() -> str | None:
    try:
        settings = AuditSettings.from_env(require_proxy=False)
        return settings.proxy_url
    except PaperAuditError:
        for key in ("HTTPS_PROXY", "https_proxy", "HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
            val = os.environ.get(key)
            if val and val.strip():
                return val.strip()
        return None


def _build_parser() -> argparse.ArgumentParser:
    parser = _CliArgumentParser(
        prog="audit_environment.py",
        description="Audit host hardware boundaries, custom CUDA dependencies, and temporal dependency locks.",
    )
    parser.add_argument(
        "--repo-dir",
        type=Path,
        default=None,
        help="Optional local git repository directory to inspect.",
    )
    parser.add_argument(
        "--compile-lock",
        nargs="?",
        const="auto",
        default=None,
        help="Compile a temporal lockfile via 'uv pip compile --exclude-newer <commit-date>'. Optionally pass target lock path.",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="Optional relative dependency manifest path inside --repo-dir.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON EnvironmentReport.",
    )
    return parser


async def _run_cli(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    compile_lock = args.compile_lock is not None
    lock_output_path: Path | None = None
    if compile_lock:
        if args.compile_lock != "auto":
            lock_output_path = Path(str(args.compile_lock))
        elif args.output is not None:
            lock_output_path = args.output.resolve().parent / "env_manifest.lock.txt"
        else:
            lock_output_path = Path.cwd() / "env_manifest.lock.txt"

    try:
        proxy_url = _resolve_proxy_url()
        auditor = EnvironmentAuditor(proxy_url=proxy_url)
        report = await auditor.audit(
            repo_dir=args.repo_dir,
            compile_lock=compile_lock,
            lock_output_path=lock_output_path,
            manifest_relpath=args.manifest,
        )
        payload = json.dumps(_serialize_report(report), indent=2)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
        sys.stdout.write(payload + "\n")
        return 0
    except (PaperAuditError, OSError, ValueError) as exc:
        err_payload = json.dumps({"error": str(exc)}, indent=2)
        sys.stderr.write(err_payload + "\n")
        return 1


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_run_cli(argv))


if __name__ == "__main__":
    raise SystemExit(main())
