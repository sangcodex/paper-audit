"""CLI entry point for safe streaming model checkpoint auditing."""

from __future__ import annotations

import argparse
import asyncio
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import NoReturn

from paper_audit.base import CheckpointAuditReport, PaperAuditError, UnsafeCheckpointError
from paper_audit.checkpoint import CheckpointAuditor


class _CliArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        sys.stderr.write(f"error: {message}\n")
        raise SystemExit(1)


def _load_expected_keys(path: Path) -> dict[str, tuple[int, ...] | None]:
    raw_text = path.read_text(encoding="utf-8")
    parsed: object = json.loads(raw_text)

    if isinstance(parsed, Sequence) and not isinstance(parsed, (str, bytes)):
        result_from_list: dict[str, tuple[int, ...] | None] = {}
        for item in parsed:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("Expected key list entries must be non-empty strings")
            result_from_list[item] = None
        return result_from_list

    if not isinstance(parsed, Mapping):
        raise ValueError("Expected keys JSON must be an object mapping or list of key names")

    source_map: Mapping[object, object] = parsed
    nested = parsed.get("expected_keys")
    if isinstance(nested, Mapping) and len(parsed) == 1:
        source_map = nested

    result: dict[str, tuple[int, ...] | None] = {}
    for raw_key, raw_shape in source_map.items():
        if not isinstance(raw_key, str) or not raw_key:
            raise ValueError("Expected key names must be non-empty strings")
        if raw_shape is None:
            result[raw_key] = None
            continue
        if isinstance(raw_shape, Sequence) and not isinstance(raw_shape, (str, bytes)):
            dims: list[int] = []
            for dim in raw_shape:
                if not isinstance(dim, int) or isinstance(dim, bool) or dim < 0:
                    raise ValueError(f"Invalid dimension '{dim}' for key '{raw_key}'")
                dims.append(dim)
            result[raw_key] = tuple(dims)
            continue
        raise ValueError(f"Expected shape for '{raw_key}' must be a list of integers or null")
    return result


def _serialize_report(report: CheckpointAuditReport) -> dict[str, object]:
    return {
        "checkpoint_path": str(report.checkpoint_path),
        "size_bytes": report.size_bytes,
        "sha256": report.sha256,
        "format_name": report.format_name,
        "safe_loaded": report.safe_loaded,
        "tensor_count": report.tensor_count,
        "dtypes": list(report.dtypes),
        "missing_keys": list(report.missing_keys),
        "unexpected_keys": list(report.unexpected_keys),
        "shape_mismatches": list(report.shape_mismatches),
        "non_finite_tensors": list(report.non_finite_tensors),
        "suspicious_bn_buffers": list(report.suspicious_bn_buffers),
        "pickle_globals": list(report.pickle_globals),
        "strict_match": report.strict_match,
        "notes": list(report.notes),
    }


def _has_audit_failures(
    report: CheckpointAuditReport,
    *,
    has_expected_schema: bool,
) -> bool:
    if not report.safe_loaded:
        return True
    if report.non_finite_tensors or report.suspicious_bn_buffers:
        return True
    if report.missing_keys or report.unexpected_keys or report.shape_mismatches:
        return True
    if has_expected_schema and not report.strict_match:
        return True
    return False


def _build_parser() -> argparse.ArgumentParser:
    parser = _CliArgumentParser(
        prog="audit_checkpoint.py",
        description="Compute streaming 8 MiB SHA256 and safely audit safetensors or PyTorch checkpoints.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Path to model checkpoint (.safetensors, .pth, .pt, .ckpt, .bin).",
    )
    parser.add_argument(
        "--expected-keys-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping expected state_dict keys to shape lists or null.",
    )
    parser.add_argument(
        "--strip-prefix",
        action="append",
        default=None,
        help="Wrapper prefix to strip before reconciliation (repeatable; defaults to module., _orig_mod., model.).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON CheckpointAuditReport.",
    )
    return parser


async def _run_cli(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    try:
        expected_keys = (
            _load_expected_keys(args.expected_keys_json)
            if args.expected_keys_json is not None
            else None
        )
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        sys.stderr.write(json.dumps({"error": f"Failed to load expected keys JSON: {exc}"}) + "\n")
        return 1

    auditor = CheckpointAuditor()
    try:
        report = await auditor.audit(
            args.checkpoint,
            expected_keys=expected_keys,
            strip_prefixes=args.strip_prefix,
        )
    except UnsafeCheckpointError as exc:
        err_doc = {
            "checkpoint_path": str(args.checkpoint),
            "safe_loaded": False,
            "error_type": "UnsafeCheckpointError",
            "error": str(exc),
        }
        serialized_err = json.dumps(err_doc, indent=2)
        if args.output is not None:
            try:
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(serialized_err + "\n", encoding="utf-8")
            except OSError:
                pass
        sys.stderr.write(serialized_err + "\n")
        return 5
    except (FileNotFoundError, OSError, PaperAuditError, ValueError) as exc:
        sys.stderr.write(json.dumps({"error": str(exc)}, indent=2) + "\n")
        return 1

    payload = json.dumps(_serialize_report(report), indent=2)
    try:
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload + "\n", encoding="utf-8")
    except OSError as exc:
        sys.stderr.write(json.dumps({"error": f"Failed to write output: {exc}"}) + "\n")
        return 1

    sys.stdout.write(payload + "\n")
    if _has_audit_failures(report, has_expected_schema=expected_keys is not None):
        return 5
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(_run_cli(argv))


if __name__ == "__main__":
    raise SystemExit(main())
