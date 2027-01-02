"""Model-agnostic GGUF metadata reader, KV estimator and empirical memory model.

Pure Python standard library only.  Nothing here is specific to a model
family: geometry comes from GGUF metadata (Stage A) and is replaced by
observed ``llama-server`` KV-cache allocation and live memory readings as
soon as the first rung has run (Stage B).
"""
from __future__ import annotations

import dataclasses
import math
import os
import re
import struct
from pathlib import Path
from typing import Any, Optional


GGUF_MAGIC = b"GGUF"
SUPPORTED_GGUF_VERSIONS = (2, 3)
MAX_ARRAY_ELEMENTS = 64
# Structural per-layer arrays (head_count_kv, sliding_window_pattern,
# key_length/value_length, ...) can legitimately exceed 64 elements for large
# models.  Only tokenizer.* arrays use the small cap; structural arrays are
# read up to this much larger limit.
MAX_STRUCTURAL_ARRAY_ELEMENTS = 4096

# Bytes per KV element for each llama.cpp KV cache type.
KV_MULTIPLIERS = {
    "f16": 2.0,
    "bf16": 2.0,
    "fp16": 2.0,
    "q8_0": 34.0 / 32.0,
    "q5_1": 24.0 / 32.0,
    "q5_0": 22.0 / 32.0,
    "q4_1": 20.0 / 32.0,
    "q4_0": 18.0 / 32.0,
    "iq4_nl": 18.0 / 32.0,
}

_SCALAR_FORMATS = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}
_TYPE_STRING = 8
_TYPE_ARRAY = 9


def _read_exact(f, size: int, what: str) -> bytes:
    data = f.read(size)
    if len(data) != size:
        raise ValueError(f"truncated GGUF file while reading {what}")
    return data


def _read_scalar(f, type_id: int):
    try:
        fmt, size = _SCALAR_FORMATS[type_id]
    except KeyError:
        raise ValueError(f"unsupported GGUF scalar type id {type_id}") from None
    return struct.unpack(fmt, _read_exact(f, size, "scalar"))[0]


def _read_string(f) -> str:
    (length,) = struct.unpack("<Q", _read_exact(f, 8, "string length"))
    return _read_exact(f, length, "string").decode("utf-8", errors="replace")


def _skip_scalar(f, type_id: int) -> None:
    try:
        _, size = _SCALAR_FORMATS[type_id]
    except KeyError:
        raise ValueError(f"unsupported GGUF scalar type id {type_id}") from None
    f.seek(size, os.SEEK_CUR)


def _skip_string(f) -> None:
    (length,) = struct.unpack("<Q", _read_exact(f, 8, "string length"))
    f.seek(length, os.SEEK_CUR)


def _read_value(f, type_id: int, key: str, *, max_array: int = MAX_ARRAY_ELEMENTS):
    if type_id in _SCALAR_FORMATS:
        return _read_scalar(f, type_id)
    if type_id == _TYPE_STRING:
        return _read_string(f)
    if type_id == _TYPE_ARRAY:
        (elem_type,) = struct.unpack("<I", _read_exact(f, 4, "array element type"))
        (length,) = struct.unpack("<Q", _read_exact(f, 8, "array length"))
        if elem_type == _TYPE_ARRAY:
            # GGUF does not define nested arrays; skip the whole payload when
            # the length is known, otherwise fail loudly rather than misparse.
            if length > 0:
                raise ValueError(f"nested GGUF array in key {key!r} is not supported")
            return []
        if length > max_array:
            # Advance past the payload without materialising it.  Huge
            # tokenizer arrays are common; fixed-size elements are a single
            # seek, strings need their length prefixes walked.
            if elem_type in _SCALAR_FORMATS:
                _, size = _SCALAR_FORMATS[elem_type]
                f.seek(size * length, os.SEEK_CUR)
            elif elem_type == _TYPE_STRING:
                for _ in range(length):
                    _skip_string(f)
            else:
                for _ in range(length):
                    _skip_value(f, elem_type)
            return {"__skipped_array__": True, "elem_type": elem_type,
                    "length": length}
        values = []
        for _ in range(length):
            if elem_type == _TYPE_ARRAY:
                raise ValueError(f"nested GGUF array in key {key!r} is not supported")
            values.append(_read_value(f, elem_type, key, max_array=max_array))
        return values
    raise ValueError(f"unsupported GGUF type id {type_id} for key {key!r}")


def _skip_value(f, type_id: int) -> None:
    if type_id in _SCALAR_FORMATS:
        _skip_scalar(f, type_id)
    elif type_id == _TYPE_STRING:
        _skip_string(f)
    elif type_id == _TYPE_ARRAY:
        (elem_type,) = struct.unpack("<I", _read_exact(f, 4, "array element type"))
        (length,) = struct.unpack("<Q", _read_exact(f, 8, "array length"))
        if elem_type == _TYPE_ARRAY:
            raise ValueError("nested GGUF arrays are not supported")
        if elem_type in _SCALAR_FORMATS:
            _, size = _SCALAR_FORMATS[elem_type]
            f.seek(size * length, os.SEEK_CUR)
        elif elem_type == _TYPE_STRING:
            for _ in range(length):
                _skip_string(f)
        else:
            raise ValueError(f"unsupported GGUF array element type {elem_type}")
    else:
        raise ValueError(f"unsupported GGUF type id {type_id}")


def read_gguf_metadata(path: Path) -> dict:
    """Read the GGUF v2/v3 header key/value section.

    ``tokenizer.*`` keys are skipped without decoding.  Structural arrays are
    materialised up to ``MAX_STRUCTURAL_ARRAY_ELEMENTS`` (4096) elements;
    arrays beyond that are stored as a small descriptor instead.
    """
    path = Path(path)
    with path.open("rb") as f:
        magic = _read_exact(f, 4, "magic")
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file (magic {magic!r})")
        (version,) = struct.unpack("<I", _read_exact(f, 4, "version"))
        if version not in SUPPORTED_GGUF_VERSIONS:
            raise ValueError(f"{path}: unsupported GGUF version {version}")
        # tensor count, then KV count (both uint64 in v2/v3)
        _tensor_count = struct.unpack("<Q", _read_exact(f, 8, "tensor count"))[0]
        kv_count = struct.unpack("<Q", _read_exact(f, 8, "kv count"))[0]
        meta: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_string(f)
            (type_id,) = struct.unpack("<I", _read_exact(f, 4, "value type"))
            if key.startswith("tokenizer."):
                _skip_value(f, type_id)
                continue
            max_array = (MAX_ARRAY_ELEMENTS if key.startswith("tokenizer.")
                          else MAX_STRUCTURAL_ARRAY_ELEMENTS)
            meta[key] = _read_value(f, type_id, key, max_array=max_array)
    return meta


@dataclasses.dataclass
class ModelSpec:
    path: str
    architecture: str
    context_length: int
    block_count: int
    embedding_length: int
    head_count: int
    head_count_kv: int | list[int]
    key_length: int
    value_length: int
    key_length_swa: Optional[int] = None
    value_length_swa: Optional[int] = None
    sliding_window: Optional[int] = None
    sliding_window_pattern: Optional[list[bool]] = None
    shared_kv_layers: int = 0
    full_attention_interval: Optional[int] = None
    file_size_mib: float = 0.0
    num_loops: int = 1

    @property
    def name(self) -> str:
        return Path(self.path).name


def _as_int(value, default: int = 0) -> int:
    if isinstance(value, bool) or value is None:
        return default
    if isinstance(value, (int, float)):
        return int(value)
    return default


def _as_optional_int(value) -> Optional[int]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return int(value)
    return None


def _as_head_count_kv(value, fallback: int) -> int | list[int]:
    if isinstance(value, list):
        vals: list[int] = []
        for v in value:
            if isinstance(v, (dict,)):
                continue
            if isinstance(v, bool) or not isinstance(v, int):
                raise ValueError(
                    f"invalid attention.head_count_kv entry: {v!r} "
                    "(expected non-negative integers)")
            if v < 0:
                raise ValueError(
                    f"invalid attention.head_count_kv entry: {v!r} "
                    "(negative KV head count)")
            vals.append(v)
        # Preserve per-layer 0 entries: hybrid architectures such as LFM3
        # encode non-KV short-convolution/recurrent layers as 0 KV heads, so
        # dropping them shifts the layer indices and overestimates KV cache.
        # Only fall back when the list is empty or entirely non-positive.
        if vals and any(v > 0 for v in vals):
            return vals
        return fallback
    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
        return value
    return fallback


def _as_bool_list(value) -> Optional[list[bool]]:
    if isinstance(value, list):
        return [bool(v) for v in value]
    return None


def extract_model_spec(path: Path) -> ModelSpec:
    path = Path(path)
    meta = read_gguf_metadata(path)
    arch = meta.get("general.architecture")
    if not isinstance(arch, str) or not arch:
        raise ValueError(f"{path}: missing general.architecture")
    prefix = f"{arch}."

    def structural(suffix: str):
        key = prefix + suffix
        value = meta.get(key)
        if isinstance(value, dict) and value.get("__skipped_array__"):
            raise ValueError(
                f"{path}: GGUF key {key!r} was skipped as an oversized array "
                f"(length {value.get('length')}); cannot determine model "
                f"geometry")
        return value

    context_length = _as_int(structural("context_length"), 0)
    block_count = _as_int(structural("block_count"), 0)
    embedding_length = _as_int(structural("embedding_length"), 0)
    head_count = _as_int(structural("attention.head_count"), 0)
    fallback_kv = head_count if head_count > 0 else 1
    head_count_kv = _as_head_count_kv(
        structural("attention.head_count_kv"), fallback_kv)
    if (isinstance(head_count_kv, list) and block_count > 0
            and len(head_count_kv) != block_count):
        raise ValueError(
            f"{path}: attention.head_count_kv has {len(head_count_kv)} "
            f"entries but block_count is {block_count}")
    default_dim = embedding_length // head_count if head_count else 0
    raw_key_len = _as_optional_int(structural("attention.key_length"))
    raw_val_len = _as_optional_int(structural("attention.value_length"))
    key_length = raw_key_len if raw_key_len and raw_key_len > 0 else default_dim
    if raw_val_len and raw_val_len > 0:
        value_length = raw_val_len
    elif key_length > 0:
        value_length = key_length
    else:
        value_length = default_dim
    key_length_swa = _as_optional_int(structural("attention.key_length_swa"))
    value_length_swa = _as_optional_int(structural("attention.value_length_swa"))
    sliding_window = _as_optional_int(structural("attention.sliding_window"))
    sliding_window_pattern = _as_bool_list(
        structural("attention.sliding_window_pattern"))
    shared_kv_layers = _as_int(structural("attention.shared_kv_layers"), 0)
    full_attention_interval = _as_optional_int(
        structural("full_attention_interval"))
    if full_attention_interval is not None and full_attention_interval <= 0:
        full_attention_interval = None
    num_loops = _as_int(structural("num_loops"), 1)
    if num_loops < 1:
        num_loops = 1
    try:
        file_size_mib = path.stat().st_size / (1024.0 * 1024.0)
    except OSError:
        file_size_mib = 0.0
    return ModelSpec(
        path=str(path),
        architecture=arch,
        context_length=context_length,
        block_count=block_count,
        embedding_length=embedding_length,
        head_count=head_count,
        head_count_kv=head_count_kv,
        key_length=key_length,
        value_length=value_length,
        key_length_swa=key_length_swa if key_length_swa and key_length_swa > 0 else None,
        value_length_swa=value_length_swa if value_length_swa and value_length_swa > 0 else None,
        sliding_window=sliding_window if sliding_window and sliding_window > 0 else None,
        sliding_window_pattern=sliding_window_pattern,
        shared_kv_layers=max(0, shared_kv_layers),
        full_attention_interval=full_attention_interval,
        file_size_mib=file_size_mib,
        num_loops=num_loops,
    )


def kv_bytes_per_element(kv_type: str) -> float:
    key = str(kv_type).lower()
    if key not in KV_MULTIPLIERS:
        raise ValueError(
            f"unsupported KV cache type {kv_type!r}; supported: "
            + ", ".join(sorted(KV_MULTIPLIERS)))
    return KV_MULTIPLIERS[key]


def _layer_kv_heads(spec: ModelSpec, layer: int) -> int:
    hk = spec.head_count_kv
    if isinstance(hk, list):
        if not hk:
            return spec.head_count
        if spec.block_count > 0 and len(hk) != spec.block_count:
            raise ValueError(
                f"head_count_kv has {len(hk)} entries but block_count is "
                f"{spec.block_count}")
        return int(hk[layer]) if layer < len(hk) else int(hk[layer % len(hk)])
    return int(hk)


def _spec_static_kv_bytes(spec: ModelSpec, window: int, kv_type: str) -> float:
    if window <= 0 or spec.block_count <= 0:
        return 0.0
    mult = kv_bytes_per_element(kv_type)
    unique_layers = spec.block_count - min(spec.shared_kv_layers, spec.block_count)
    if unique_layers <= 0:
        return 0.0
    total_bytes = 0.0
    pattern = spec.sliding_window_pattern
    interval = spec.full_attention_interval
    for layer in range(unique_layers):
        if interval is not None and interval > 1 and (layer + 1) % interval != 0:
            # Hybrid linear/SSM layer: its state does not grow with context.
            continue
        is_swa = False
        if pattern:
            is_swa = bool(pattern[layer]) if layer < len(pattern) else bool(
                pattern[layer % len(pattern)])
        elif spec.sliding_window is not None:
            is_swa = True
        if is_swa and spec.sliding_window is not None:
            effective_window = min(window, spec.sliding_window)
            key_len = spec.key_length_swa or spec.key_length
            value_len = spec.value_length_swa or spec.value_length
        else:
            effective_window = window
            key_len = spec.key_length
            value_len = spec.value_length
        heads = _layer_kv_heads(spec, layer)
        total_bytes += effective_window * heads * (key_len + value_len) * mult
    # Looped architectures (e.g. num_loops=2) execute the same block stack
    # twice and therefore allocate KV for every non-shared layer once per
    # loop.  Stage B still overrides this with the measured allocation.
    return total_bytes * max(1, spec.num_loops)


def estimate_static_kv_mib(spec: ModelSpec, window: int, kv_type: str,
                            draft_spec: ModelSpec | None = None,
                            draft_kv_type: str | None = None) -> float:
    """Stage A estimate of linear KV bytes for ``window`` tokens, in MiB.

    Accounts for ``full_attention_interval`` (only every Nth layer is a full
    attention layer), ``sliding_window_pattern`` (SWA layers are capped at
    ``min(window, sliding_window)``), SWA-specific key/value lengths and
    ``shared_kv_layers`` (the shared top layers do not own KV).
    """
    total_bytes = _spec_static_kv_bytes(spec, window, kv_type)
    if draft_spec is not None:
        total_bytes += _spec_static_kv_bytes(
            draft_spec, window, draft_kv_type or kv_type)
    return total_bytes / (1024.0 * 1024.0)


# ---------------------------------------------------------------------------
# llama-server KV log parsing (model agnostic)
# ---------------------------------------------------------------------------

_KV_LINE_RE = re.compile(
    r"llama_kv_cache:\s*size\s*=\s*([\d.]+)\s*MiB\s*\(\s*(\d+)\s*cells,\s*"
    r"(\d+)\s*layers,[^)]*\).*?K\s*\(([^)]+)\)\s*:.*?V\s*\(([^)]+)\)\s*:")
_RECURRENT_LINE_RE = re.compile(
    r"llama_memory_(?:recurrent|ssm)[^:]*:\s*size\s*=\s*([\d.]+)\s*MiB"
    r"(?:\s*\(\s*(\d+)\s*cells)?")
_RECURRENT_FALLBACK_RE = re.compile(
    r"\brecurrent\b[^\n]*?\bsize\s*=\s*([\d.]+)\s*MiB"
    r"(?:\s*\(\s*(\d+)\s*cells)?", re.IGNORECASE)
_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)/(\d+)\s+layers to GPU")
_TRUNCATION_RE = re.compile(r"stop processing:.*?truncated\s*=\s*(\d+)")


@dataclasses.dataclass
class KvCacheEntry:
    size_mib: float
    cells: int
    layers: int
    k_type: str
    v_type: str
    kind: str = "kv"
    raw: str = ""


@dataclasses.dataclass
class KvLogSummary:
    entries: list[KvCacheEntry] = dataclasses.field(default_factory=list)
    kv_total_mib: float = 0.0
    kv_types_seen: list[str] = dataclasses.field(default_factory=list)
    cells_seen: list[int] = dataclasses.field(default_factory=list)
    offload_pairs: list[tuple[int, int]] = dataclasses.field(default_factory=list)
    all_offloaded: bool = False
    offload_failures: list[str] = dataclasses.field(default_factory=list)
    truncation_flags: list[int] = dataclasses.field(default_factory=list)
    truncated_any: bool = False
    truncation_count: int = 0
    recurrent_entries: list[KvCacheEntry] = dataclasses.field(default_factory=list)
    kv_cache_total_mib: float = 0.0
    recurrent_total_mib: float = 0.0

    @property
    def total_cells(self) -> int:
        return sum(self.cells_seen)


def parse_kv_cache_log(log_text: str) -> KvLogSummary:
    """Parse every KV cache / recurrent buffer / offload / truncation line.

    No layer count or model name is hardcoded: whatever the server prints is
    recorded.  ``truncation_count`` is the number of ``stop processing:``
    lines observed and ``truncated_any`` is true when any ``truncated = N`` is
    non-zero.
    """
    text = log_text or ""
    entries: list[KvCacheEntry] = []
    recurrent: list[KvCacheEntry] = []
    for line in text.splitlines():
        m = _KV_LINE_RE.search(line)
        if m:
            k_type = m.group(4).strip().split(",")[0].strip().split()[0]
            v_type = m.group(5).strip().split(",")[0].strip().split()[0]
            entries.append(KvCacheEntry(
                size_mib=float(m.group(1)),
                cells=int(m.group(2)),
                layers=int(m.group(3)),
                k_type=k_type,
                v_type=v_type,
                kind="kv",
                raw=line.strip(),
            ))
            continue
        rm = _RECURRENT_LINE_RE.search(line)
        if not rm and "llama_memory_" not in line:
            # Only use the broader fallback for free-form "recurrent ...
            # size = X MiB" lines; llama_memory_recurrent also logs per-device
            # buffer lines (e.g. "CUDA0 RS buffer size = X MiB") that must not
            # be double-counted with its summary line.
            rm = _RECURRENT_FALLBACK_RE.search(line)
        if rm:
            recurrent.append(KvCacheEntry(
                size_mib=float(rm.group(1)),
                cells=int(rm.group(2)) if rm.group(2) else 0,
                layers=0,
                k_type="recurrent",
                v_type="recurrent",
                kind="recurrent",
                raw=line.strip(),
            ))
    kv_types: list[str] = []
    for e in entries:
        for t in (e.k_type, e.v_type):
            if t and t not in kv_types:
                kv_types.append(t)
    cells = [e.cells for e in entries]
    offload_pairs = [(int(a), int(b)) for a, b in _OFFLOAD_RE.findall(text)]
    offload_failures = [f"{a}/{b}" for a, b in offload_pairs if a != b]
    truncation_flags = [int(x) for x in _TRUNCATION_RE.findall(text)]
    kv_cache_total = sum(e.size_mib for e in entries)
    recurrent_total = sum(e.size_mib for e in recurrent)
    return KvLogSummary(
        entries=entries,
        kv_total_mib=kv_cache_total + recurrent_total,
        kv_types_seen=kv_types,
        cells_seen=cells,
        offload_pairs=offload_pairs,
        all_offloaded=bool(offload_pairs) and not offload_failures,
        offload_failures=offload_failures,
        truncation_flags=truncation_flags,
        truncated_any=any(flag != 0 for flag in truncation_flags),
        truncation_count=len(truncation_flags),
        recurrent_entries=recurrent,
        kv_cache_total_mib=kv_cache_total,
        recurrent_total_mib=recurrent_total,
    )


# ---------------------------------------------------------------------------
# Empirical memory model (Stage A static prior -> Stage B observations)
# ---------------------------------------------------------------------------

STAGE_STATIC = "static_prior"
STAGE_EMPIRICAL_1PT = "empirical_1pt"
STAGE_EMPIRICAL_2PT = "empirical_2pt"
DEFAULT_RUNTIME_OVERHEAD_MIB = 900.0


@dataclasses.dataclass
class RungObservation:
    window: int
    kv_total_mib: float
    peak_used_mib: float
    min_avail_mib: float
    min_swap_free_mib: Optional[float]
    cold_prefill_tok_s: Optional[float]
    recurrent_total_mib: float = 0.0
    # Host used memory immediately before this rung launched (idle baseline)
    # and the rung's own allocation above that baseline.  Optional so older
    # observations/tests stay compatible; when present, predict_fit accounts
    # for memory retained after earlier rungs.
    obs_start_used_mib: Optional[float] = None
    model_overhead_mib: Optional[float] = None

    def __post_init__(self) -> None:
        if (self.model_overhead_mib is None
                and self.obs_start_used_mib is not None):
            self.model_overhead_mib = max(
                0.0, float(self.peak_used_mib)
                - float(self.obs_start_used_mib))
        if (self.obs_start_used_mib is None
                and self.model_overhead_mib is not None):
            self.obs_start_used_mib = max(
                0.0, float(self.peak_used_mib)
                - float(self.model_overhead_mib))


@dataclasses.dataclass
class FitEstimate:
    window: int
    fits: bool
    stage: str
    reason: str
    projected_kv_mib: float
    fixed_kv_mib: Optional[float]
    kv_slope_mib_per_token: Optional[float]
    fixed_non_kv_mib: Optional[float]
    projected_peak_mib: float
    projected_avail_mib: float
    memory_cap_mib: float
    min_avail_mib: float
    safety_margin_mib: float
    required_avail_mib: float
    projected_cold_prefill_s: Optional[float]
    recommended_timeout_s: int


class EmpiricalMemoryModel:
    """Incremental KV/memory predictor backed by observed rungs."""

    def __init__(self, spec: Optional[ModelSpec], kv_type: str = "q4_0",
                 draft_spec: Optional[ModelSpec] = None,
                 draft_kv_type: Optional[str] = None, *,
                 runtime_overhead_mib: float = DEFAULT_RUNTIME_OVERHEAD_MIB):
        self.spec = spec
        self.kv_type = kv_type
        self.draft_spec = draft_spec
        self.draft_kv_type = draft_kv_type or kv_type
        self.runtime_overhead_mib = float(runtime_overhead_mib)
        self.observations: list[RungObservation] = []

    @property
    def total_file_size_mib(self) -> float:
        total = 0.0
        if self.spec is not None:
            total += float(self.spec.file_size_mib or 0.0)
        if self.draft_spec is not None:
            total += float(self.draft_spec.file_size_mib or 0.0)
        return total

    @property
    def stage(self) -> str:
        n = len(self.observations)
        if n == 0:
            return STAGE_STATIC
        if n == 1:
            return STAGE_EMPIRICAL_1PT
        return STAGE_EMPIRICAL_2PT

    def static_kv_mib(self, window: int) -> float:
        if self.spec is None:
            return 0.0
        return estimate_static_kv_mib(
            self.spec, window, self.kv_type, self.draft_spec, self.draft_kv_type)

    def add_observation(self, observation: RungObservation) -> None:
        self.observations.append(observation)

    def _ordered(self) -> list[RungObservation]:
        return sorted(self.observations, key=lambda o: o.window)

    def predict_fit(self, next_window: int, start_mem_avail_mib: float,
                     start_mem_total_mib: float, *,
                     cur_avail_mib: Optional[float] = None,
                     cur_total_mib: Optional[float] = None,
                     memory_cap_mib: float = 7100.0,
                     min_avail_mib: float = 512.0,
                     safety_margin_mib: float = 640.0) -> FitEstimate:
        if next_window <= 0:
            raise ValueError("next_window must be positive")
        baseline_used = max(0.0, float(start_mem_total_mib) -
                             float(start_mem_avail_mib))
        live_total = (float(cur_total_mib) if cur_total_mib is not None
                       else float(start_mem_total_mib))
        live_avail = (float(cur_avail_mib) if cur_avail_mib is not None
                       else float(start_mem_avail_mib))
        live_used = max(0.0, live_total - live_avail)
        ordered = self._ordered()
        fixed_kv: Optional[float]
        slope: Optional[float]
        fixed_non_kv: Optional[float]
        if not ordered:
            stage = STAGE_STATIC
            projected_kv = self.static_kv_mib(next_window)
            fixed_kv = None
            slope = None
            fixed_non_kv = self.total_file_size_mib + self.runtime_overhead_mib
            projected_peak = live_used + fixed_non_kv + projected_kv
            projected_avail = live_total - projected_peak
        else:
            if len(ordered) == 1:
                stage = STAGE_EMPIRICAL_1PT
                obs = ordered[0]
                fixed_kv = max(0.0, float(obs.recurrent_total_mib))
                linear_kv = max(0.0, float(obs.kv_total_mib) - fixed_kv)
                slope = (linear_kv / obs.window) if obs.window > 0 else 0.0
                fixed_non_kv = max(obs.peak_used_mib - obs.kv_total_mib,
                                    self.total_file_size_mib)
                projected_kv = fixed_kv + slope * next_window
                projected_peak = projected_kv + fixed_non_kv
            else:
                stage = STAGE_EMPIRICAL_2PT
                prev, last = ordered[-2], ordered[-1]
                delta_w = last.window - prev.window
                if delta_w > 0:
                    slope = max(0.0, (last.kv_total_mib - prev.kv_total_mib)
                                / delta_w)
                else:
                    slope = 0.0
                fixed_kv = max(0.0, last.kv_total_mib - slope * last.window)
                fixed_non_kv = max(
                    obs.peak_used_mib - obs.kv_total_mib for obs in ordered)
                projected_kv = fixed_kv + slope * next_window
                projected_peak = projected_kv + fixed_non_kv
            # Pair each observation with its own recorded idle baseline,
            # compute its implied non-KV allocation above that baseline, and
            # carry the most conservative (maximum) value forward.  Never
            # subtract one rung's baseline from another rung's peak: retained
            # idle memory (e.g. NvMap pool pages) is never assumed free.
            non_kv_nets: list[float] = []
            for obs in ordered:
                start_ref = (
                    float(obs.obs_start_used_mib)
                    if obs.obs_start_used_mib is not None
                    else baseline_used)
                non_kv_nets.append(max(
                    0.0,
                    float(obs.peak_used_mib) - start_ref
                    - float(obs.kv_total_mib)))
            max_non_kv_net = max(non_kv_nets) if non_kv_nets else 0.0
            projected_net_alloc = max_non_kv_net + projected_kv
            projected_peak = live_used + projected_net_alloc
            projected_avail = min(
                live_total - projected_peak,
                live_avail - projected_net_alloc)
        required_avail = float(min_avail_mib) + float(safety_margin_mib)
        cap_ok = projected_peak <= memory_cap_mib
        avail_ok = projected_avail >= required_avail
        reasons = []
        if not cap_ok:
            reasons.append("memory_cap_exceeded")
        if not avail_ok:
            reasons.append("insufficient_available_memory")
        fits = cap_ok and avail_ok
        reason = "ok" if fits else ",".join(reasons)

        projected_prefill_s: Optional[float] = None
        measured = [o for o in ordered
                     if o.cold_prefill_tok_s is not None and o.cold_prefill_tok_s > 0
                     and o.window > 0]
        if measured:
            ref = measured[-1]
            ratio = next_window / ref.window
            # 1.15x slowdown per doubling of window (modest quadratic
            # attention term) applied to the measured prefill rate.
            slowdown = 1.15 ** math.log2(ratio) if ratio > 0 else 1.0
            projected_prefill_s = (next_window / ref.cold_prefill_tok_s) * slowdown
        if projected_prefill_s is None:
            recommended_timeout = 180
        else:
            recommended_timeout = max(
                180, min(1800, int(3.0 * projected_prefill_s) + 60))
        return FitEstimate(
            window=next_window,
            fits=fits,
            stage=stage,
            reason=reason,
            projected_kv_mib=projected_kv,
            fixed_kv_mib=fixed_kv,
            kv_slope_mib_per_token=slope,
            fixed_non_kv_mib=fixed_non_kv,
            projected_peak_mib=projected_peak,
            projected_avail_mib=projected_avail,
            memory_cap_mib=float(memory_cap_mib),
            min_avail_mib=float(min_avail_mib),
            safety_margin_mib=float(safety_margin_mib),
            required_avail_mib=required_avail,
            projected_cold_prefill_s=projected_prefill_s,
            recommended_timeout_s=recommended_timeout,
        )

    def as_dict(self) -> dict:
        return {
            "observations": [dataclasses.asdict(o) for o in self.observations],
            "stage": self.stage,
            "static_prior_4k_kv_mib": self.static_kv_mib(4096)
            if self.spec is not None else None,
        }


def build_initial_ladder(native_ctx: int, max_window: int = 131072,
                          min_window: int = 4096) -> list[int]:
    """Power-of-two ladder from 4096 up, clipped to the model's native ctx."""
    if native_ctx < min_window or max_window < min_window:
        return []
    upper = min(int(native_ctx), int(max_window))
    upper = (upper // 256) * 256
    if upper < min_window:
        return []
    ladder = []
    window = 4096
    while window <= upper:
        if window >= min_window:
            ladder.append(window)
        window *= 2
    return ladder


def choose_midpoint(last_pass: int, blocked_window: int) -> Optional[int]:
    """Return a 256-aligned midpoint strictly between two ladder rungs."""
    if blocked_window <= last_pass:
        return None
    mid = (int(last_pass) + int(blocked_window)) // 2
    mid = (mid // 256) * 256
    if last_pass < mid < blocked_window and mid >= int(last_pass) + 1024:
        return mid
    return None
