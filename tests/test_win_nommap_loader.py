"""CPU unit tests for `win_nommap_loader.py` (bit-for-bit parity with `safetensors.safe_open`)."""
from __future__ import annotations

import os
import sys
import tempfile

import safetensors
import safetensors.torch as st
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from win_nommap_loader import FileSeekSafeOpen, windows_nommap_safetensors


def test_file_seek_safe_open_parity() -> None:
    tensors = {
        "a_bf16": torch.randn(17, 32, dtype=torch.bfloat16),
        "b_f32": torch.randn(5, 7, 3, dtype=torch.float32),
        "c_i64": torch.arange(24, dtype=torch.int64).reshape(4, 6),
        "d_empty": torch.empty((0, 8), dtype=torch.float16),
        "e_bool": torch.tensor([True, False, True], dtype=torch.bool),
    }
    meta = {"format": "pt", "source": "unit_test"}
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "sample.safetensors")
        st.save_file(tensors, p, metadata=meta)

        with safetensors.safe_open(p, framework="pt", device="cpu") as f_ref, \
             FileSeekSafeOpen(p, framework="pt", device="cpu") as f_new:
            assert set(f_ref.keys()) == set(f_new.keys())
            assert f_ref.metadata() == f_new.metadata() == meta
            for k in tensors:
                assert f_ref.get_slice(k).get_shape() == f_new.get_slice(k).get_shape()
                assert f_ref.get_slice(k).get_dtype() == f_new.get_slice(k).get_dtype()
                assert torch.equal(f_ref.get_tensor(k), f_new.get_tensor(k))
                assert torch.equal(f_ref.get_slice(k)[...], f_new.get_slice(k)[...])
            assert torch.equal(f_ref.get_slice("a_bf16")[2:9, 4:12], f_new.get_slice("a_bf16")[2:9, 4:12])

        # Verify context manager patches and cleanly restores `safetensors.safe_open`
        orig = safetensors.safe_open
        with windows_nommap_safetensors():
            with safetensors.safe_open(p, framework="pt", device="cpu") as fp:
                assert isinstance(fp, FileSeekSafeOpen)
                assert torch.equal(fp.get_tensor("a_bf16"), tensors["a_bf16"])
        assert safetensors.safe_open is orig


if __name__ == "__main__":
    test_file_seek_safe_open_parity()
    print("ALL win_nommap_loader TESTS PASSED!")
