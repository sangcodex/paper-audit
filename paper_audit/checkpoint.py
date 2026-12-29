"""Cryptographic and structural model checkpoint auditor.

Computes streaming SHA256 digests in bounded 8 MiB chunks, inspects
``.safetensors`` headers and slices natively, audits PyTorch ZIP/pickle
archives via ``pickletools.genops`` before any unpickling, enforces safe
``weights_only=True`` deserialization exclusively, and reconciles normalized
``state_dict`` keys and tensor shapes against expected model schemas.
"""

from __future__ import annotations

import asyncio
import codecs
from collections import OrderedDict, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
import importlib.util
import io
import json
import math
from pathlib import Path
import pickle
import pickletools
import struct
from typing import BinaryIO
import zipfile

import safetensors
from safetensors import SafetensorError

from paper_audit.base import CheckpointAuditReport, UnsafeCheckpointError

_DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024
_DEFAULT_STRIP_PREFIXES = ("module.", "_orig_mod.", "model.")
_MAX_SAFETENSORS_HEADER_BYTES = 100 * 1024 * 1024
_MAX_PICKLE_ENTRY_BYTES = 256 * 1024 * 1024
_STATE_DICT_ENVELOPE_KEYS = (
    "state_dict",
    "model_state_dict",
    "model",
    "state",
    "ema",
    "model_ema",
    "params",
    "weights",
)
_SAFETENSORS_DTYPE_INFO: dict[str, tuple[str, int]] = {
    "F64": ("float64", 8),
    "F32": ("float32", 4),
    "F16": ("float16", 2),
    "BF16": ("bfloat16", 2),
    "I64": ("int64", 8),
    "I32": ("int32", 4),
    "I16": ("int16", 2),
    "I8": ("int8", 1),
    "U64": ("uint64", 8),
    "U32": ("uint32", 4),
    "U16": ("uint16", 2),
    "U8": ("uint8", 1),
    "BOOL": ("bool", 1),
}
_TORCH_STORAGE_DTYPES: dict[str, str] = {
    "FloatStorage": "float32",
    "DoubleStorage": "float64",
    "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16",
    "LongStorage": "int64",
    "IntStorage": "int32",
    "ShortStorage": "int16",
    "CharStorage": "int8",
    "ByteStorage": "uint8",
    "BoolStorage": "bool",
    "QUInt8Storage": "quint8",
    "QInt8Storage": "qint8",
    "QInt32Storage": "qint32",
    "QUInt4x2Storage": "quint4x2",
    "ComplexFloatStorage": "complex64",
    "ComplexDoubleStorage": "complex128",
    "TypedStorage": "untyped",
    "UntypedStorage": "untyped",
}
_STORAGE_ITEMSIZE: dict[str, int] = {
    "float64": 8,
    "float32": 4,
    "float16": 2,
    "bfloat16": 2,
    "int64": 8,
    "int32": 4,
    "int16": 2,
    "int8": 1,
    "uint8": 1,
    "bool": 1,
}
_SAFE_PYTORCH_GLOBALS = frozenset(
    {
        "collections.OrderedDict",
        "collections.defaultdict",
        "builtins.dict",
        "builtins.list",
        "builtins.tuple",
        "builtins.set",
        "builtins.frozenset",
        "builtins.slice",
        "builtins.complex",
        "builtins.bytearray",
        "builtins.bytes",
        "builtins.str",
        "builtins.int",
        "builtins.float",
        "builtins.bool",
        "__builtin__.dict",
        "__builtin__.list",
        "__builtin__.tuple",
        "__builtin__.set",
        "_codecs.encode",
        "torch.Size",
        "torch.device",
        "torch.strided",
        "torch.memory_format",
        "torch.contiguous_format",
        "torch.channels_last",
        "torch.per_tensor_affine",
        "torch.per_channel_affine",
        "torch.float32",
        "torch.float64",
        "torch.float16",
        "torch.bfloat16",
        "torch.int64",
        "torch.int32",
        "torch.int16",
        "torch.int8",
        "torch.uint8",
        "torch.bool",
        "torch.complex64",
        "torch.complex128",
        "torch.nn.parameter.Parameter",
        "torch._utils._rebuild_tensor",
        "torch._utils._rebuild_tensor_v2",
        "torch._utils._rebuild_tensor_v3",
        "torch._utils._rebuild_parameter",
        "torch._utils._rebuild_parameter_with_state",
        "torch._tensor._rebuild_from_type_v2",
        "torch.storage._load_from_bytes",
        *(f"torch.{name}" for name in _TORCH_STORAGE_DTYPES),
        *(f"torch.cuda.{name}" for name in _TORCH_STORAGE_DTYPES),
    }
)


class _MarkSentinel:
    pass


class _NonStrSentinel:
    pass


_MARK = _MarkSentinel()
_NON_STR = _NonStrSentinel()


@dataclass(frozen=True, slots=True, kw_only=True)
class _TensorRecord:
    shape: tuple[int, ...]
    dtype: str
    has_non_finite: bool = False
    bn_issue: str | None = None


@dataclass(frozen=True, slots=True)
class _StubStorageType:
    dtype: str

    def __call__(self, *args: object) -> _StubStorage:
        return _StubStorage(dtype=self.dtype, key="", location="cpu", numel=0)


@dataclass(frozen=True, slots=True)
class _StubStorage:
    dtype: str
    key: str
    location: str
    numel: int


@dataclass(frozen=True, slots=True)
class _StubTensor:
    dtype: str
    shape: tuple[int, ...]
    storage_key: str = ""
    storage_offset: int = 0
    stride: tuple[int, ...] = ()


def _rebuild_stub_tensor_v1(
    storage: object,
    storage_offset: object,
    size: object,
    stride: object,
) -> _StubTensor:
    dtype = storage.dtype if isinstance(storage, _StubStorage) else "unknown"
    s_key = storage.key if isinstance(storage, _StubStorage) else ""
    offset = int(storage_offset) if isinstance(storage_offset, int) else 0
    shape = tuple(int(d) for d in size) if isinstance(size, Sequence) else ()
    strides = tuple(int(d) for d in stride) if isinstance(stride, Sequence) else ()
    return _StubTensor(
        dtype=dtype,
        shape=shape,
        storage_key=s_key,
        storage_offset=offset,
        stride=strides,
    )


def _rebuild_stub_tensor_v2(
    storage: object,
    storage_offset: object,
    size: object,
    stride: object,
    requires_grad: object = False,
    backward_hooks: object = None,
    metadata: object = None,
) -> _StubTensor:
    del requires_grad, backward_hooks, metadata
    return _rebuild_stub_tensor_v1(storage, storage_offset, size, stride)


def _rebuild_stub_tensor_v3(
    storage: object,
    storage_offset: object,
    size: object,
    stride: object,
    requires_grad: object = False,
    backward_hooks: object = None,
    dtype: object = None,
    metadata: object = None,
) -> _StubTensor:
    base = _rebuild_stub_tensor_v2(storage, storage_offset, size, stride)
    resolved_dtype = str(dtype) if isinstance(dtype, str) else base.dtype
    return _StubTensor(
        dtype=resolved_dtype,
        shape=base.shape,
        storage_key=base.storage_key,
        storage_offset=base.storage_offset,
        stride=base.stride,
    )


def _rebuild_stub_parameter(
    data: object,
    requires_grad: object = True,
    backward_hooks: object = None,
) -> object:
    del requires_grad, backward_hooks
    return data


def _rebuild_stub_parameter_with_state(
    data: object,
    requires_grad: object = True,
    backward_hooks: object = None,
    state: object = None,
) -> object:
    del requires_grad, backward_hooks, state
    return data


def _rebuild_from_type_v2(
    func: object,
    new_type: object,
    args: object,
    state: object,
) -> object:
    del new_type, state
    if callable(func) and isinstance(args, tuple):
        return func(*args)
    return _StubTensor(dtype="unknown", shape=())


def _stub_typed_storage(*args: object) -> _StubStorage:
    if len(args) >= 2 and isinstance(args[0], _StubStorage) and isinstance(args[1], str):
        base = args[0]
        return _StubStorage(
            dtype=args[1],
            key=base.key,
            location=base.location,
            numel=base.numel,
        )
    return _StubStorage(dtype="untyped", key="", location="cpu", numel=0)


def _stub_load_from_bytes(raw: object) -> _StubStorage:
    length = len(raw) if isinstance(raw, (bytes, bytearray)) else 0
    return _StubStorage(dtype="uint8", key="", location="cpu", numel=length)


def _stub_device(*args: object) -> str:
    return ":".join(str(a) for a in args) if args else "cpu"


def _build_safe_symbol_table() -> dict[str, object]:
    table: dict[str, object] = {
        "collections.OrderedDict": OrderedDict,
        "collections.defaultdict": defaultdict,
        "builtins.dict": dict,
        "builtins.list": list,
        "builtins.tuple": tuple,
        "builtins.set": set,
        "builtins.frozenset": frozenset,
        "builtins.slice": slice,
        "builtins.complex": complex,
        "builtins.bytearray": bytearray,
        "builtins.bytes": bytes,
        "builtins.str": str,
        "builtins.int": int,
        "builtins.float": float,
        "builtins.bool": bool,
        "__builtin__.dict": dict,
        "__builtin__.list": list,
        "__builtin__.tuple": tuple,
        "__builtin__.set": set,
        "_codecs.encode": codecs.encode,
        "torch.Size": tuple,
        "torch.device": _stub_device,
        "torch.strided": "strided",
        "torch.memory_format": "memory_format",
        "torch.contiguous_format": "contiguous_format",
        "torch.channels_last": "channels_last",
        "torch.per_tensor_affine": "per_tensor_affine",
        "torch.per_channel_affine": "per_channel_affine",
        "torch.float32": "float32",
        "torch.float64": "float64",
        "torch.float16": "float16",
        "torch.bfloat16": "bfloat16",
        "torch.int64": "int64",
        "torch.int32": "int32",
        "torch.int16": "int16",
        "torch.int8": "int8",
        "torch.uint8": "uint8",
        "torch.bool": "bool",
        "torch.complex64": "complex64",
        "torch.complex128": "complex128",
        "torch.nn.parameter.Parameter": _rebuild_stub_parameter,
        "torch._utils._rebuild_tensor": _rebuild_stub_tensor_v1,
        "torch._utils._rebuild_tensor_v2": _rebuild_stub_tensor_v2,
        "torch._utils._rebuild_tensor_v3": _rebuild_stub_tensor_v3,
        "torch._utils._rebuild_parameter": _rebuild_stub_parameter,
        "torch._utils._rebuild_parameter_with_state": _rebuild_stub_parameter_with_state,
        "torch._tensor._rebuild_from_type_v2": _rebuild_from_type_v2,
        "torch.storage._load_from_bytes": _stub_load_from_bytes,
    }
    for storage_name, dtype in _TORCH_STORAGE_DTYPES.items():
        stub: object = (
            _stub_typed_storage
            if storage_name == "TypedStorage"
            else _StubStorageType(dtype=dtype)
        )
        table[f"torch.{storage_name}"] = stub
        table[f"torch.cuda.{storage_name}"] = stub
    return table


_SAFE_SYMBOL_TABLE = _build_safe_symbol_table()


class _RestrictedTensorUnpickler(pickle.Unpickler):
    """Allowlist-locked unpickler that resolves PyTorch tensor metadata without importing modules."""

    def find_class(self, module: str, name: str) -> object:
        full_name = f"{module}.{name}"
        if full_name not in _SAFE_PYTORCH_GLOBALS or full_name not in _SAFE_SYMBOL_TABLE:
            raise UnsafeCheckpointError(
                f"Checkpoint attempted to resolve disallowed pickle global: {full_name}"
            )
        return _SAFE_SYMBOL_TABLE[full_name]

    def persistent_load(self, pid: object) -> object:
        if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
            storage_cls = pid[1]
            dtype = storage_cls.dtype if isinstance(storage_cls, _StubStorageType) else "unknown"
            key = str(pid[2])
            location = str(pid[3])
            numel = int(pid[4]) if isinstance(pid[4], int) else 0
            return _StubStorage(dtype=dtype, key=key, location=location, numel=numel)
        raise UnsafeCheckpointError(f"Unsupported persistent_load descriptor in pickle: {type(pid).__name__}")


def _compute_streaming_sha256(path: Path, chunk_size_bytes: int) -> tuple[str, int]:
    digest = sha256()
    total_bytes = 0
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size_bytes):
            digest.update(chunk)
            total_bytes += len(chunk)
    return (digest.hexdigest(), total_bytes)


def _pop_to_mark(stack: list[object]) -> None:
    while stack:
        top = stack.pop()
        if top is _MARK:
            return


def _scan_pickle_globals(stream: BinaryIO) -> tuple[str, ...]:
    discovered: set[str] = set()
    stack: list[object] = []
    memo: dict[int, object] = {}

    try:
        for opcode, arg, _ in pickletools.genops(stream):
            name = opcode.name
            if name in {"PROTO", "FRAME", "STOP", "READONLY_BUFFER"}:
                continue
            if name in {"EXT1", "EXT2", "EXT4"}:
                raise UnsafeCheckpointError(
                    f"Checkpoint uses disallowed pickle extension registry opcode: {name}"
                )
            if name in {"GLOBAL", "INST"}:
                parts = str(arg).split(" ", 1)
                fq_name = f"{parts[0]}.{parts[1]}" if len(parts) == 2 else str(arg)
                discovered.add(fq_name)
                if name == "INST":
                    _pop_to_mark(stack)
                stack.append(_NON_STR)
                continue
            if name == "STACK_GLOBAL":
                attr_obj = stack.pop() if stack else _NON_STR
                mod_obj = stack.pop() if stack else _NON_STR
                if isinstance(mod_obj, str) and isinstance(attr_obj, str):
                    discovered.add(f"{mod_obj}.{attr_obj}")
                else:
                    raise UnsafeCheckpointError(
                        "Checkpoint uses dynamic non-literal STACK_GLOBAL operands"
                    )
                stack.append(_NON_STR)
                continue
            if name in {
                "UNICODE",
                "BINUNICODE",
                "SHORT_BINUNICODE",
                "BINUNICODE8",
                "STRING",
            }:
                stack.append(arg if isinstance(arg, str) else str(arg))
                continue
            if name == "MARK":
                stack.append(_MARK)
                continue
            if name == "MEMOIZE":
                if stack:
                    memo[len(memo)] = stack[-1]
                continue
            if name in {"PUT", "BINPUT", "LONG_BINPUT"}:
                if stack and arg is not None:
                    memo[int(str(arg))] = stack[-1]
                continue
            if name in {"GET", "BINGET", "LONG_BINGET"}:
                idx = int(str(arg)) if arg is not None else -1
                stack.append(memo.get(idx, _NON_STR))
                continue
            if name == "DUP":
                stack.append(stack[-1] if stack else _NON_STR)
                continue
            if name == "POP":
                if stack:
                    stack.pop()
                continue
            if name == "POP_MARK":
                _pop_to_mark(stack)
                continue
            if name in {"TUPLE", "LIST", "DICT", "FROZENSET", "OBJ"}:
                _pop_to_mark(stack)
                stack.append(_NON_STR)
                continue
            if name in {"TUPLE1", "BINPERSID"}:
                if stack:
                    stack.pop()
                stack.append(_NON_STR)
                continue
            if name in {"TUPLE2", "NEWOBJ", "REDUCE", "BUILD"}:
                for _ in range(min(2, len(stack))):
                    stack.pop()
                stack.append(_NON_STR)
                continue
            if name in {"TUPLE3", "NEWOBJ_EX"}:
                for _ in range(min(3, len(stack))):
                    stack.pop()
                stack.append(_NON_STR)
                continue
            if name == "APPEND":
                if stack:
                    stack.pop()
                continue
            if name == "SETITEM":
                for _ in range(min(2, len(stack))):
                    stack.pop()
                continue
            if name in {"APPENDS", "SETITEMS", "ADDITEMS"}:
                _pop_to_mark(stack)
                continue
            stack.append(_NON_STR)
    except UnsafeCheckpointError:
        raise
    except (ValueError, EOFError, pickle.UnpicklingError, struct.error) as exc:
        raise UnsafeCheckpointError(f"Malformed pickle opcode stream: {exc}") from exc

    offending = sorted(g for g in discovered if g not in _SAFE_PYTORCH_GLOBALS)
    if offending:
        raise UnsafeCheckpointError(
            f"Checkpoint contains unsafe pickle globals outside allowlist: {', '.join(offending)}"
        )
    return tuple(sorted(discovered))


def _scan_raw_numeric_slice(
    reader: Callable[[int], bytes],
    *,
    byte_length: int,
    dtype_name: str,
    key_name: str,
    chunk_size_bytes: int,
) -> tuple[bool, str | None]:
    is_running_var = key_name == "running_var" or key_name.endswith(".running_var")
    is_batches_tracked = (
        key_name == "num_batches_tracked" or key_name.endswith(".num_batches_tracked")
    )

    itemsize = _STORAGE_ITEMSIZE.get(dtype_name)
    if itemsize is None or byte_length == 0:
        return (False, None)
    if byte_length % itemsize != 0:
        raise UnsafeCheckpointError(
            f"Tensor '{key_name}' byte length {byte_length} is not divisible by {dtype_name} itemsize {itemsize}"
        )

    is_float = dtype_name in {"float64", "float32", "float16", "bfloat16"}
    if not is_float and not is_batches_tracked:
        return (False, None)

    step = max(itemsize, (chunk_size_bytes // itemsize) * itemsize)
    remaining = byte_length
    has_non_finite = False
    bn_issue: str | None = None

    while remaining > 0:
        to_read = min(step, remaining)
        buf = reader(to_read)
        if len(buf) != to_read:
            raise UnsafeCheckpointError(f"Unexpected EOF while reading tensor '{key_name}'")
        remaining -= len(buf)

        if dtype_name == "float32":
            for (val,) in struct.iter_unpack("<f", buf):
                if not math.isfinite(val):
                    has_non_finite = True
                    if is_running_var and bn_issue is None:
                        bn_issue = f"{key_name}: non-finite BatchNorm running_var"
                elif is_running_var and val < 0.0 and bn_issue is None:
                    bn_issue = f"{key_name}: negative BatchNorm running_var ({val:.6g})"
        elif dtype_name == "float64":
            for (val,) in struct.iter_unpack("<d", buf):
                if not math.isfinite(val):
                    has_non_finite = True
                    if is_running_var and bn_issue is None:
                        bn_issue = f"{key_name}: non-finite BatchNorm running_var"
                elif is_running_var and val < 0.0 and bn_issue is None:
                    bn_issue = f"{key_name}: negative BatchNorm running_var ({val:.6g})"
        elif dtype_name == "float16":
            for (val,) in struct.iter_unpack("<e", buf):
                if not math.isfinite(val):
                    has_non_finite = True
                    if is_running_var and bn_issue is None:
                        bn_issue = f"{key_name}: non-finite BatchNorm running_var"
                elif is_running_var and val < 0.0 and bn_issue is None:
                    bn_issue = f"{key_name}: negative BatchNorm running_var ({val:.6g})"
        elif dtype_name == "bfloat16":
            for (u16,) in struct.iter_unpack("<H", buf):
                if (u16 & 0x7F80) == 0x7F80:
                    has_non_finite = True
                    if is_running_var and bn_issue is None:
                        bn_issue = f"{key_name}: non-finite BatchNorm running_var"
                elif is_running_var and (u16 & 0x8000) != 0 and (u16 & 0x7FFF) != 0 and bn_issue is None:
                    bn_issue = f"{key_name}: negative BatchNorm running_var"
        elif is_batches_tracked and dtype_name in {"int64", "int32"}:
            fmt = "<q" if dtype_name == "int64" else "<i"
            for (ival,) in struct.iter_unpack(fmt, buf):
                if ival <= 0 and bn_issue is None:
                    bn_issue = f"{key_name}: uninitialized num_batches_tracked == {ival}"

        if has_non_finite and (not is_running_var or bn_issue is not None):
            break

    return (has_non_finite, bn_issue)


def _strip_key_prefixes(
    raw_key: str,
    prefixes: Sequence[str],
    expected_keys: Mapping[str, Sequence[int] | None] | None,
) -> str:
    if expected_keys is not None and raw_key in expected_keys:
        return raw_key
    clean = raw_key
    active = tuple(p for p in prefixes if p)
    changed = True
    while changed:
        changed = False
        for prefix in active:
            if clean.startswith(prefix) and len(clean) > len(prefix):
                candidate = clean[len(prefix) :]
                clean = candidate
                changed = True
                if expected_keys is not None and clean in expected_keys:
                    return clean
                break
    return clean


def _unwrap_state_dict_mapping(root: object) -> Mapping[str, object]:
    if not isinstance(root, Mapping):
        raise UnsafeCheckpointError(
            f"Expected checkpoint root to deserialize to a Mapping, got {type(root).__name__}"
        )
    for wrapper_key in _STATE_DICT_ENVELOPE_KEYS:
        nested = root.get(wrapper_key)
        if isinstance(nested, Mapping) and nested and all(isinstance(k, str) for k in nested):
            return {str(k): v for k, v in nested.items()}
    return {str(k): v for k, v in root.items()}


def _has_torch() -> bool:
    return importlib.util.find_spec("torch") is not None


class CheckpointAuditor:
    """Safely audit model checkpoints for integrity, key parity, and numerical health.

    Computes streaming 8 MiB SHA256 hashes, inspects ``.safetensors`` and
    PyTorch ZIP/pickle checkpoints strictly under ``weights_only=True``,
    blocks arbitrary pickle ``GLOBAL``/``STACK_GLOBAL`` gadgets via
    ``pickletools.genops``, and reconciles stripped keys and shapes against an
    optional expected schema.

    Example::

        import asyncio
        from pathlib import Path
        from paper_audit.checkpoint import CheckpointAuditor

        async def main(ckpt: Path) -> None:
            auditor = CheckpointAuditor()
            report = await auditor.audit(ckpt)
            print(report.sha256, report.tensor_count, report.safe_loaded)
    """

    def __init__(
        self,
        *,
        chunk_size_bytes: int = _DEFAULT_CHUNK_BYTES,
        default_strip_prefixes: Sequence[str] = _DEFAULT_STRIP_PREFIXES,
    ) -> None:
        if chunk_size_bytes < 4096:
            raise ValueError("chunk_size_bytes must be >= 4096")
        self._chunk_size_bytes = chunk_size_bytes
        self._default_strip_prefixes = tuple(default_strip_prefixes)

    async def audit(
        self,
        checkpoint_path: Path,
        *,
        expected_keys: Mapping[str, Sequence[int] | None] | None = None,
        strip_prefixes: Sequence[str] | None = None,
    ) -> CheckpointAuditReport:
        """Stream-hash and structurally audit ``checkpoint_path`` off the event loop."""
        return await asyncio.to_thread(
            self._audit_sync,
            checkpoint_path,
            expected_keys=expected_keys,
            strip_prefixes=strip_prefixes,
        )

    def _audit_sync(
        self,
        checkpoint_path: Path,
        *,
        expected_keys: Mapping[str, Sequence[int] | None] | None,
        strip_prefixes: Sequence[str] | None,
    ) -> CheckpointAuditReport:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint file does not exist: {checkpoint_path}")

        active_prefixes = (
            tuple(strip_prefixes) if strip_prefixes is not None else self._default_strip_prefixes
        )
        digest, size_bytes = _compute_streaming_sha256(checkpoint_path, self._chunk_size_bytes)
        format_name = self._detect_format(checkpoint_path)

        notes: list[str] = []
        pickle_globals: tuple[str, ...] = ()

        if format_name == "safetensors":
            raw_tensors = self._inspect_safetensors(checkpoint_path, size_bytes, notes)
        elif format_name == "pytorch_zip":
            raw_tensors, pickle_globals = self._inspect_pytorch_zip(checkpoint_path, notes)
        else:
            raw_tensors, pickle_globals = self._inspect_pytorch_pickle(checkpoint_path, notes)

        normalized: dict[str, _TensorRecord] = {}
        for raw_key, record in raw_tensors.items():
            clean_key = _strip_key_prefixes(raw_key, active_prefixes, expected_keys)
            normalized[clean_key] = record

        dtypes = tuple(sorted({rec.dtype for rec in normalized.values()}))
        non_finite = tuple(sorted(k for k, rec in normalized.items() if rec.has_non_finite))
        suspicious_bn = tuple(
            sorted(rec.bn_issue for rec in normalized.values() if rec.bn_issue is not None)
        )

        missing_keys: tuple[str, ...] = ()
        unexpected_keys: tuple[str, ...] = ()
        shape_mismatches: tuple[str, ...] = ()
        strict_match = False

        if expected_keys is not None:
            missing_keys = tuple(sorted(k for k in expected_keys if k not in normalized))
            unexpected_keys = tuple(sorted(k for k in normalized if k not in expected_keys))
            mismatches: list[str] = []
            for key in sorted(expected_keys.keys() & normalized.keys()):
                exp_shape_seq = expected_keys[key]
                if exp_shape_seq is None:
                    continue
                exp_shape = tuple(int(d) for d in exp_shape_seq)
                obs_shape = normalized[key].shape
                if obs_shape != exp_shape:
                    mismatches.append(
                        f"{key}: expected {list(exp_shape)}, observed {list(obs_shape)}"
                    )
            shape_mismatches = tuple(mismatches)
            strict_match = (
                len(normalized) > 0
                and not missing_keys
                and not unexpected_keys
                and not shape_mismatches
                and not non_finite
                and not suspicious_bn
            )
        else:
            notes.append("No expected_keys schema provided; skipped state_dict key reconciliation.")

        return CheckpointAuditReport(
            checkpoint_path=checkpoint_path,
            size_bytes=size_bytes,
            sha256=digest,
            format_name=format_name,
            safe_loaded=True,
            tensor_count=len(normalized),
            dtypes=dtypes,
            missing_keys=missing_keys,
            unexpected_keys=unexpected_keys,
            shape_mismatches=shape_mismatches,
            non_finite_tensors=non_finite,
            suspicious_bn_buffers=suspicious_bn,
            pickle_globals=pickle_globals,
            strict_match=strict_match,
            notes=tuple(notes),
        )

    def _detect_format(self, path: Path) -> str:
        if path.suffix.lower() == ".safetensors":
            return "safetensors"
        if zipfile.is_zipfile(path):
            return "pytorch_zip"
        with path.open("rb") as handle:
            magic = handle.read(4)
        if not magic:
            raise UnsafeCheckpointError(f"Checkpoint file is empty: {path}")
        if magic[0] == 0x80 or magic[:1] in {b"(", b"}", b"]", b"c", b"d", b"l"}:
            return "pytorch_pickle"
        raise UnsafeCheckpointError(f"Unrecognized checkpoint binary format: {path.name}")

    def _inspect_safetensors(
        self,
        path: Path,
        size_bytes: int,
        notes: list[str],
    ) -> dict[str, _TensorRecord]:
        if _has_torch():
            return self._inspect_safetensors_with_torch(path)

        try:
            safetensors.safe_open(str(path), framework="pt")
        except SafetensorError as exc:
            raise UnsafeCheckpointError(f"Malformed safetensors archive: {exc}") from exc
        except ModuleNotFoundError:
            pass

        if size_bytes < 8:
            raise UnsafeCheckpointError("Safetensors file truncated before 8-byte header length")

        tensors: dict[str, _TensorRecord] = {}
        with path.open("rb") as handle:
            header_len = struct.unpack("<Q", handle.read(8))[0]
            if header_len == 0 or header_len > _MAX_SAFETENSORS_HEADER_BYTES:
                raise UnsafeCheckpointError(f"Invalid safetensors header size: {header_len}")
            if 8 + header_len > size_bytes:
                raise UnsafeCheckpointError("Safetensors header extends past end of file")

            try:
                header_obj = json.loads(handle.read(header_len).decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise UnsafeCheckpointError(f"Invalid safetensors JSON header: {exc}") from exc

            if not isinstance(header_obj, Mapping):
                raise UnsafeCheckpointError("Safetensors JSON header must be an object")

            payload_base = 8 + header_len
            payload_limit = size_bytes - payload_base

            for key, entry in header_obj.items():
                if key == "__metadata__":
                    continue
                if not isinstance(entry, Mapping):
                    raise UnsafeCheckpointError(f"Malformed safetensors tensor entry for '{key}'")
                raw_dtype = str(entry.get("dtype", ""))
                shape_raw = entry.get("shape")
                offsets_raw = entry.get("data_offsets")
                if (
                    raw_dtype not in _SAFETENSORS_DTYPE_INFO
                    or not isinstance(shape_raw, Sequence)
                    or not isinstance(offsets_raw, Sequence)
                    or len(offsets_raw) != 2
                ):
                    raise UnsafeCheckpointError(f"Invalid dtype/shape/offsets for '{key}'")

                dtype_name, itemsize = _SAFETENSORS_DTYPE_INFO[raw_dtype]
                shape = tuple(int(d) for d in shape_raw if isinstance(d, int))
                if len(shape) != len(shape_raw) or any(d < 0 for d in shape):
                    raise UnsafeCheckpointError(f"Invalid tensor shape for '{key}'")

                begin = int(offsets_raw[0]) if isinstance(offsets_raw[0], int) else -1
                end = int(offsets_raw[1]) if isinstance(offsets_raw[1], int) else -1
                expected_nbytes = math.prod(shape) * itemsize
                if begin < 0 or end < begin or end > payload_limit or (end - begin) != expected_nbytes:
                    raise UnsafeCheckpointError(f"Out-of-bounds safetensors slice for '{key}'")

                handle.seek(payload_base + begin)
                has_non_finite, bn_issue = _scan_raw_numeric_slice(
                    handle.read,
                    byte_length=end - begin,
                    dtype_name=dtype_name,
                    key_name=str(key),
                    chunk_size_bytes=self._chunk_size_bytes,
                )
                tensors[str(key)] = _TensorRecord(
                    shape=shape,
                    dtype=dtype_name,
                    has_non_finite=has_non_finite,
                    bn_issue=bn_issue,
                )

        notes.append("Inspected safetensors header and streamed raw tensor slices.")
        return tensors

    def _inspect_safetensors_with_torch(self, path: Path) -> dict[str, _TensorRecord]:
        import torch  # pragma: no cover - optional runtime dependency

        tensors: dict[str, _TensorRecord] = {}
        try:
            with safetensors.safe_open(str(path), framework="pt", device="cpu") as sf:
                for key in sf.keys():
                    tensor = sf.get_tensor(key)
                    tensors[str(key)] = self._record_from_torch_tensor(str(key), tensor)
        except SafetensorError as exc:
            raise UnsafeCheckpointError(f"Malformed safetensors archive: {exc}") from exc
        return tensors

    def _inspect_pytorch_zip(
        self,
        path: Path,
        notes: list[str],
    ) -> tuple[dict[str, _TensorRecord], tuple[str, ...]]:
        all_globals: set[str] = set()
        pkl_payloads: list[tuple[str, bytes]] = []

        try:
            with zipfile.ZipFile(path, "r") as zf:
                pkl_infos = [info for info in zf.infolist() if info.filename.endswith(".pkl")]
                if not pkl_infos:
                    raise UnsafeCheckpointError(
                        f"PyTorch ZIP archive contains no .pkl descriptor: {path.name}"
                    )
                for info in pkl_infos:
                    if info.file_size > _MAX_PICKLE_ENTRY_BYTES:
                        raise UnsafeCheckpointError(
                            f"Pickle descriptor exceeds safety cap ({info.file_size} bytes)"
                        )
                    raw_pkl = zf.read(info.filename)
                    discovered = _scan_pickle_globals(io.BytesIO(raw_pkl))
                    all_globals.update(discovered)
                    pkl_payloads.append((info.filename, raw_pkl))

                pickle_globals = tuple(sorted(all_globals))
                if _has_torch():
                    return (self._load_pytorch_with_torch(path), pickle_globals)

                primary_name, primary_bytes = next(
                    (item for item in pkl_payloads if item[0].endswith("data.pkl")),
                    pkl_payloads[0],
                )
                prefix_dir = primary_name.rsplit("/", 1)[0] + "/" if "/" in primary_name else ""
                root_obj = _RestrictedTensorUnpickler(io.BytesIO(primary_bytes)).load()
                state_map = _unwrap_state_dict_mapping(root_obj)
                records = self._extract_stub_records(state_map, zf=zf, zip_prefix=prefix_dir)
        except zipfile.BadZipFile as exc:
            raise UnsafeCheckpointError(f"Corrupted ZIP checkpoint archive: {exc}") from exc

        notes.append(
            "torch is not installed in active interpreter; parsed safe PyTorch ZIP pickle headers."
        )
        return (records, pickle_globals)

    def _inspect_pytorch_pickle(
        self,
        path: Path,
        notes: list[str],
    ) -> tuple[dict[str, _TensorRecord], tuple[str, ...]]:
        with path.open("rb") as handle:
            pickle_globals = _scan_pickle_globals(handle)

        if _has_torch():
            return (self._load_pytorch_with_torch(path), pickle_globals)

        with path.open("rb") as handle:
            root_obj = _RestrictedTensorUnpickler(handle).load()
        state_map = _unwrap_state_dict_mapping(root_obj)
        records = self._extract_stub_records(state_map, zf=None, zip_prefix="")
        notes.append(
            "torch is not installed in active interpreter; parsed safe PyTorch pickle header metadata."
        )
        return (records, pickle_globals)

    def _load_pytorch_with_torch(self, path: Path) -> dict[str, _TensorRecord]:
        import torch  # pragma: no cover - optional runtime dependency

        try:
            root_obj = torch.load(path, map_location="cpu", weights_only=True)
        except Exception as exc:  # pragma: no cover - defensive wrap
            raise UnsafeCheckpointError(
                f"Safe weights_only=True deserialization rejected checkpoint: {exc}"
            ) from exc

        state_map = _unwrap_state_dict_mapping(root_obj)
        records: dict[str, _TensorRecord] = {}
        for key, value in state_map.items():
            if isinstance(value, torch.Tensor):
                records[key] = self._record_from_torch_tensor(key, value)
        return records

    def _record_from_torch_tensor(self, key: str, tensor: object) -> _TensorRecord:
        import torch  # pragma: no cover - optional runtime dependency

        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"Expected torch.Tensor for '{key}'")
        dtype_str = str(tensor.dtype).removeprefix("torch.")
        shape = tuple(int(d) for d in tensor.shape)
        is_float = bool(torch.is_floating_point(tensor) or torch.is_complex(tensor))
        has_non_finite = bool(is_float and not bool(torch.isfinite(tensor).all().item()))

        bn_issue: str | None = None
        if key == "running_var" or key.endswith(".running_var"):
            if has_non_finite:
                bn_issue = f"{key}: non-finite BatchNorm running_var"
            elif tensor.numel() > 0 and bool((tensor < 0).any().item()):
                min_val = float(tensor.min().item())
                bn_issue = f"{key}: negative BatchNorm running_var ({min_val:.6g})"
        elif key == "num_batches_tracked" or key.endswith(".num_batches_tracked"):
            if tensor.numel() > 0 and int(tensor.reshape(-1)[0].item()) <= 0:
                ival = int(tensor.reshape(-1)[0].item())
                bn_issue = f"{key}: uninitialized num_batches_tracked == {ival}"

        return _TensorRecord(
            shape=shape,
            dtype=dtype_str,
            has_non_finite=has_non_finite,
            bn_issue=bn_issue,
        )

    def _extract_stub_records(
        self,
        state_map: Mapping[str, object],
        *,
        zf: zipfile.ZipFile | None,
        zip_prefix: str,
    ) -> dict[str, _TensorRecord]:
        zip_names = set(zf.namelist()) if zf is not None else set()
        records: dict[str, _TensorRecord] = {}

        for key, value in state_map.items():
            if isinstance(value, _StubTensor):
                has_non_finite = False
                bn_issue: str | None = None
                data_member = f"{zip_prefix}data/{value.storage_key}"
                itemsize = _STORAGE_ITEMSIZE.get(value.dtype)
                numel = math.prod(value.shape)
                is_contiguous = self._is_default_contiguous(value.shape, value.stride)
                if (
                    zf is not None
                    and value.storage_key
                    and data_member in zip_names
                    and itemsize is not None
                    and is_contiguous
                ):
                    byte_offset = value.storage_offset * itemsize
                    byte_len = numel * itemsize
                    with zf.open(data_member, "r") as member_stream:
                        if byte_offset > 0:
                            _discard_bytes(member_stream, byte_offset, self._chunk_size_bytes)
                        has_non_finite, bn_issue = _scan_raw_numeric_slice(
                            member_stream.read,
                            byte_length=byte_len,
                            dtype_name=value.dtype,
                            key_name=key,
                            chunk_size_bytes=self._chunk_size_bytes,
                        )
                records[key] = _TensorRecord(
                    shape=value.shape,
                    dtype=value.dtype,
                    has_non_finite=has_non_finite,
                    bn_issue=bn_issue,
                )
            elif isinstance(value, Mapping) and "shape" in value:
                raw_shape = value.get("shape")
                shape = (
                    tuple(int(d) for d in raw_shape if isinstance(d, int))
                    if isinstance(raw_shape, Sequence)
                    else ()
                )
                dtype = str(value.get("dtype", "unknown"))
                records[key] = _TensorRecord(shape=shape, dtype=dtype)

        return records

    @staticmethod
    def _is_default_contiguous(shape: tuple[int, ...], stride: tuple[int, ...]) -> bool:
        if not stride or len(shape) != len(stride):
            return len(shape) == 0
        expected = 1
        for dim, st in zip(reversed(shape), reversed(stride), strict=True):
            if dim > 1 and st != expected:
                return False
            expected *= max(dim, 1)
        return True


def _discard_bytes(stream: BinaryIO, count: int, chunk_size: int) -> None:
    remaining = count
    while remaining > 0:
        dropped = stream.read(min(chunk_size, remaining))
        if not dropped:
            raise UnsafeCheckpointError("Unexpected EOF while seeking into ZIP storage entry")
        remaining -= len(dropped)
