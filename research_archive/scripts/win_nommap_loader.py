"""Zero-mmap safetensors reader for Windows (`win_nommap_loader.py`).

Why this exists:
  On Windows (64-bit, limited commit charge / 16 GB RAM), `safetensors.safe_open(..., framework="pt")`
  maps every shard simultaneously via `torch.UntypedStorage.from_file(..., shared=False)` (COW private
  commit). Multi-shard 4B+ models like `Qwen/Qwen3.5-4B` (5.33 GB + 3.99 GB = 9.32 GB private commit
  plus a 1.27 GB `embed_tokens` allocation) can exceed Windows virtual commit and trigger a hard C++
  `0xC0000005` access violation inside `torch/storage.py:456 UntypedStorage.__getitem__`.

  `FileSeekSafeOpen` parses only the tiny JSON header (~10 KB) and reads each tensor on demand via
  `seek` + `readinto` + `torch.frombuffer`, reducing virtual commit from ~9.3 GB to ~1 tensor at a time
  with bit-for-bit identical values and zero edits to `transformers` site-packages.
"""
from __future__ import annotations

import contextlib
import json
import os
import struct
import threading
from typing import Any, Iterator

import torch

_ST_DTYPE_TO_TORCH: dict[str, torch.dtype] = {
    "BOOL": torch.bool,
    "U8": torch.uint8,
    "I8": torch.int8,
    "I16": torch.int16,
    "I32": torch.int32,
    "I64": torch.int64,
    "F16": torch.float16,
    "BF16": torch.bfloat16,
    "F32": torch.float32,
    "F64": torch.float64,
}
for _st_name, _pt_attr in (("F8_E4M3", "float8_e4m3fn"), ("F8_E5M2", "float8_e5m2")):
    if hasattr(torch, _pt_attr):
        _ST_DTYPE_TO_TORCH[_st_name] = getattr(torch, _pt_attr)


class _FileSeekSlice:
    """Drop-in replacement for `safetensors` PySafeSlice using seek+readinto."""

    def __init__(self, parent: "FileSeekSafeOpen", key: str, meta: dict[str, Any]) -> None:
        self._parent = parent
        self._key = key
        self._dtype_str: str = str(meta["dtype"])
        self._shape: list[int] = list(meta["shape"])
        self._offsets: tuple[int, int] = (int(meta["data_offsets"][0]), int(meta["data_offsets"][1]))

    def get_shape(self) -> list[int]:
        return list(self._shape)

    def get_dtype(self) -> str:
        return self._dtype_str

    def __getitem__(self, slices: Any) -> torch.Tensor:
        t = self._parent.get_tensor(self._key)
        if slices is Ellipsis or slices == slice(None):
            return t
        return t[slices]


class FileSeekSafeOpen:
    """Drop-in `safe_open(filename, framework="pt", device="cpu")` without mmap commit pressure."""

    def __init__(self, filename: str | os.PathLike[str], framework: str = "pt", device: str = "cpu") -> None:
        self._path = os.fspath(filename)
        self._framework = framework
        self._device = device
        self._lock = threading.Lock()
        self._fp = open(self._path, "rb")
        hdr_len = struct.unpack("<Q", self._fp.read(8))[0]
        raw_hdr = self._fp.read(hdr_len)
        self._data_start = 8 + hdr_len
        parsed = json.loads(raw_hdr.decode("utf-8"))
        self._metadata: dict[str, str] | None = parsed.pop("__metadata__", None)
        self._tensors: dict[str, dict[str, Any]] = parsed

    def metadata(self) -> dict[str, str] | None:
        return self._metadata

    def keys(self) -> list[str]:
        return list(self._tensors.keys())

    def get_slice(self, key: str) -> _FileSeekSlice:
        return _FileSeekSlice(self, key, self._tensors[key])

    def get_tensor(self, key: str) -> torch.Tensor:
        meta = self._tensors[key]
        dtype_str = str(meta["dtype"])
        shape = list(meta["shape"])
        s0, s1 = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        tdtype = _ST_DTYPE_TO_TORCH[dtype_str]
        nbytes = s1 - s0
        if nbytes == 0:
            t = torch.empty(shape, dtype=tdtype)
        else:
            buf = bytearray(nbytes)
            with self._lock:
                self._fp.seek(self._data_start + s0)
                n_read = self._fp.readinto(buf)
            if n_read != nbytes:
                raise IOError(f"Short read on {self._path} key={key}: expected {nbytes}, got {n_read}")
            t = torch.frombuffer(buf, dtype=tdtype).reshape(shape)
        if self._device and str(self._device) != "cpu":
            t = t.to(self._device)
        return t

    def __enter__(self) -> "FileSeekSafeOpen":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        try:
            self._fp.close()
        except Exception:
            pass


@contextlib.contextmanager
def windows_nommap_safetensors() -> Iterator[None]:
    """Temporarily replace `transformers.modeling_utils.safe_open` with `FileSeekSafeOpen`."""
    import safetensors
    import transformers.modeling_utils as mu

    orig_mu = getattr(mu, "safe_open", None)
    orig_st = getattr(safetensors, "safe_open", None)

    def _patched_safe_open(filename: Any, framework: str = "pt", device: str = "cpu") -> Any:
        if framework == "pt":
            return FileSeekSafeOpen(filename, framework=framework, device=device)
        assert orig_st is not None
        return orig_st(filename, framework=framework, device=device)

    try:
        if orig_mu is not None:
            mu.safe_open = _patched_safe_open
        if orig_st is not None:
            safetensors.safe_open = _patched_safe_open
        yield
    finally:
        if orig_mu is not None:
            mu.safe_open = orig_mu
        if orig_st is not None:
            safetensors.safe_open = orig_st
