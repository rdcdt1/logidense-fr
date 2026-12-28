"""Compression Optimization Arena mutable laboratory package (`compression_lab`).

DeepSeek's autonomous optimization loop edits `compression_lab/candidate_codec.py`
(and optional helper modules inside `compression_lab/`) while `bench_compression_arena.py`
remains the immutable gatekeeper.
"""
from __future__ import annotations

__all__ = ["candidate_codec"]
