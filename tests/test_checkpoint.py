"""Unit, security boundary, and CLI exit-code tests for CheckpointAuditor."""

from __future__ import annotations

from collections import OrderedDict
import ctypes
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import pickle
import struct
import subprocess
import sys
import zipfile

import pytest
import safetensors

from paper_audit.base import UnsafeCheckpointError
from paper_audit.checkpoint import CheckpointAuditor


def _write_safetensors_fixture(
    path: Path,
    *,
    f32_values: tuple[float, float, float, float] = (0.25, -0.5, 1.25, 0.75),
    running_var_values: tuple[float, float] = (1.0, 0.8),
    num_batches_tracked: int = 120,
) -> None:
    w_buf = (ctypes.c_float * 4)(*f32_values)
    rv_buf = (ctypes.c_float * 2)(*running_var_values)
    nbt_buf = (ctypes.c_int64 * 1)(num_batches_tracked)

    tensors = {
        "module._orig_mod.backbone.conv.weight": safetensors.TensorSpec(
            dtype="float32",
            shape=[2, 2],
            data_ptr=ctypes.addressof(w_buf),
            data_len=ctypes.sizeof(w_buf),
        ),
        "module.backbone.bn.running_var": safetensors.TensorSpec(
            dtype="float32",
            shape=[2],
            data_ptr=ctypes.addressof(rv_buf),
            data_len=ctypes.sizeof(rv_buf),
        ),
        "module.backbone.bn.num_batches_tracked": safetensors.TensorSpec(
            dtype="int64",
            shape=[1],
            data_ptr=ctypes.addressof(nbt_buf),
            data_len=ctypes.sizeof(nbt_buf),
        ),
    }
    safetensors.serialize_file(tensors, str(path), metadata={"format": "pt"})


def _build_safe_pytorch_zip(
    path: Path,
    *,
    values: tuple[float, float, float, float] = (1.0, 2.0, 3.0, 4.0),
) -> None:
    """Construct an authentic PyTorch ZIP checkpoint using safe tensor rebuild opcodes."""
    # Hand-assemble a clean protocol-2 pickle referencing torch._utils._rebuild_tensor_v2
    # and persistent storage ('storage', torch.FloatStorage, '0', 'cpu', 4) without needing torch.
    buf = io.BytesIO()
    buf.write(b"\x80\x02")  # PROTO 2
    buf.write(b"ccollections\nOrderedDict\n")  # GLOBAL collections.OrderedDict
    buf.write(b")R")  # EMPTY_TUPLE + REDUCE -> OrderedDict()
    buf.write(b"X\x12\x00\x00\x00module.head.weight")  # BINUNICODE key
    buf.write(b"ctorch._utils\n_rebuild_tensor_v2\n")  # GLOBAL _rebuild_tensor_v2
    buf.write(b"(")  # MARK for _rebuild_tensor_v2 args
    # Persistent ID tuple: ('storage', torch.FloatStorage, '0', 'cpu', 4)
    buf.write(b"(")  # MARK for pid tuple
    buf.write(b"X\x07\x00\x00\x00storage")
    buf.write(b"ctorch\nFloatStorage\n")
    buf.write(b"X\x01\x00\x00\x000")
    buf.write(b"X\x03\x00\x00\x00cpu")
    buf.write(b"K\x04")
    buf.write(b"tQ")  # TUPLE + BINPERSID -> storage object
    buf.write(b"K\x00")  # storage_offset = 0
    buf.write(b"K\x02K\x02\x86")  # size = (2, 2)
    buf.write(b"K\x02K\x01\x86")  # stride = (2, 1)
    buf.write(b"\x89")  # NEWFALSE (requires_grad)
    buf.write(b"ccollections\nOrderedDict\n)R")  # backward_hooks = OrderedDict()
    buf.write(b"tR")  # TUPLE + REDUCE -> reconstructed tensor
    buf.write(b"s.")  # SETITEM + STOP

    raw_floats = struct.pack("<4f", *values)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("archive/data.pkl", buf.getvalue())
        zf.writestr("archive/data/0", raw_floats)


class _MaliciousOsSystemPayload:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (os.system, ("echo SHOULD_NEVER_EXECUTE",))


async def test_safetensors_clean_prefix_stripping_and_streaming_sha256(
    tmp_path: Path,
) -> None:
    ckpt_path = tmp_path / "model.safetensors"
    _write_safetensors_fixture(ckpt_path)
    expected_digest = sha256(ckpt_path.read_bytes()).hexdigest()

    auditor = CheckpointAuditor(chunk_size_bytes=4096)
    report = await auditor.audit(
        ckpt_path,
        expected_keys={
            "backbone.conv.weight": (2, 2),
            "backbone.bn.running_var": (2,),
            "backbone.bn.num_batches_tracked": (1,),
        },
    )

    assert report.sha256 == expected_digest
    assert report.size_bytes == ckpt_path.stat().st_size
    assert report.format_name == "safetensors"
    assert report.safe_loaded is True
    assert report.tensor_count == 3
    assert report.dtypes == ("float32", "int64")
    assert report.missing_keys == ()
    assert report.unexpected_keys == ()
    assert report.shape_mismatches == ()
    assert report.non_finite_tensors == ()
    assert report.suspicious_bn_buffers == ()
    assert report.strict_match is True


async def test_safetensors_nan_bn_and_shape_mismatch_detection(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "corrupted_stats.safetensors"
    _write_safetensors_fixture(
        ckpt_path,
        f32_values=(1.0, float("nan"), 0.5, -0.2),
        running_var_values=(1.0, -0.25),
        num_batches_tracked=0,
    )

    auditor = CheckpointAuditor()
    report = await auditor.audit(
        ckpt_path,
        expected_keys={
            "backbone.conv.weight": (2, 3),
            "backbone.bn.running_var": (2,),
            "decoder.missing_head.bias": (17,),
        },
    )

    assert report.strict_match is False
    assert report.non_finite_tensors == ("backbone.conv.weight",)
    assert len(report.suspicious_bn_buffers) == 2
    assert any("running_var" in item for item in report.suspicious_bn_buffers)
    assert any("num_batches_tracked" in item for item in report.suspicious_bn_buffers)
    assert report.missing_keys == ("decoder.missing_head.bias",)
    assert report.unexpected_keys == ("backbone.bn.num_batches_tracked",)
    assert len(report.shape_mismatches) == 1
    assert "backbone.conv.weight" in report.shape_mismatches[0]


async def test_safe_pytorch_zip_header_and_nan_slice_audit(tmp_path: Path) -> None:
    pt_path = tmp_path / "safe_weights.pt"
    _build_safe_pytorch_zip(pt_path, values=(0.1, 0.2, 0.3, 0.4))

    auditor = CheckpointAuditor()
    report = await auditor.audit(
        pt_path,
        expected_keys={"head.weight": (2, 2)},
    )

    assert report.format_name == "pytorch_zip"
    assert report.safe_loaded is True
    assert report.tensor_count == 1
    assert report.dtypes == ("float32",)
    assert "torch._utils._rebuild_tensor_v2" in report.pickle_globals
    assert "torch.FloatStorage" in report.pickle_globals
    assert report.strict_match is True

    nan_pt_path = tmp_path / "nan_weights.pt"
    _build_safe_pytorch_zip(nan_pt_path, values=(0.1, float("inf"), 0.3, 0.4))
    nan_report = await auditor.audit(
        nan_pt_path,
        expected_keys={"head.weight": (2, 2)},
    )
    assert nan_report.non_finite_tensors == ("head.weight",)
    assert nan_report.strict_match is False


async def test_safe_raw_pickle_metadata_dict_audit(tmp_path: Path) -> None:
    raw_pkl_path = tmp_path / "header_only.pth"
    payload = OrderedDict(
        [
            ("state_dict", OrderedDict([("model.encoder.weight", {"shape": [4, 4], "dtype": "float32"})])),
        ]
    )
    raw_pkl_path.write_bytes(pickle.dumps(payload, protocol=4))

    auditor = CheckpointAuditor()
    report = await auditor.audit(
        raw_pkl_path,
        expected_keys={"encoder.weight": (4, 4)},
    )
    assert report.format_name == "pytorch_pickle"
    assert report.safe_loaded is True
    assert report.strict_match is True


async def test_malicious_os_system_pickle_raises_unsafe_checkpoint_error_and_cli_exit_5(
    tmp_path: Path,
) -> None:
    marker_file = tmp_path / "pwned_marker.txt"
    malicious_raw_path = tmp_path / "malicious_raw.pt"
    malicious_raw_path.write_bytes(pickle.dumps(_MaliciousOsSystemPayload(), protocol=4))

    auditor = CheckpointAuditor()
    with pytest.raises(UnsafeCheckpointError, match="unsafe pickle globals"):
        await auditor.audit(malicious_raw_path)
    assert not marker_file.exists()

    # Also verify protocol-0 explicit 'os.system' inside a PyTorch-like ZIP archive
    malicious_zip_path = tmp_path / "malicious_zip.pth"
    with zipfile.ZipFile(malicious_zip_path, "w") as zf:
        zf.writestr("archive/data.pkl", b"cos\nsystem\n(S'echo unsafe'\ntR.")

    with pytest.raises(UnsafeCheckpointError, match="os.system"):
        await auditor.audit(malicious_zip_path)

    script_path = Path(__file__).resolve().parent.parent / "scripts" / "audit_checkpoint.py"
    cli_malicious = subprocess.run(
        [sys.executable, str(script_path), "--checkpoint", str(malicious_zip_path)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cli_malicious.returncode == 5
    assert "os.system" in cli_malicious.stderr

    # Verify CLI exit code 5 on NaN safetensors and exit code 0 on clean safetensors
    clean_st = tmp_path / "clean.safetensors"
    _write_safetensors_fixture(clean_st)
    expected_json = tmp_path / "expected.json"
    expected_json.write_text(
        json.dumps(
            {
                "backbone.conv.weight": [2, 2],
                "backbone.bn.running_var": [2],
                "backbone.bn.num_batches_tracked": [1],
            }
        ),
        encoding="utf-8",
    )
    cli_clean = subprocess.run(
        [
            sys.executable,
            str(script_path),
            "--checkpoint",
            str(clean_st),
            "--expected-keys-json",
            str(expected_json),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cli_clean.returncode == 0
    parsed_clean = json.loads(cli_clean.stdout)
    assert parsed_clean["strict_match"] is True

    nan_st = tmp_path / "nan.safetensors"
    _write_safetensors_fixture(nan_st, f32_values=(float("nan"), 1.0, 2.0, 3.0))
    cli_nan = subprocess.run(
        [sys.executable, str(script_path), "--checkpoint", str(nan_st)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cli_nan.returncode == 5

    cli_missing = subprocess.run(
        [sys.executable, str(script_path), "--checkpoint", str(tmp_path / "absent.pt")],
        check=False,
        capture_output=True,
        text=True,
    )
    assert cli_missing.returncode == 1
