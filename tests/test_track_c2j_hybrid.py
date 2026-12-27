"""CPU unit tests for Stage D-9 (Track C-2j) reversible pre-transforms & hybrid helpers."""
from __future__ import annotations

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import eval_track_c2j_hybrid_classical_neural as m  # noqa: E402


def test_csv_columnar_transpose_roundtrip():
    s1 = "ts,cluster,region,status\n2026-01,alpha,us,PASS\n2026-02,beta,eu,WARN\n2026-03,alpha,us,PASS\n"
    enc1 = m.csv_columnar_transpose_encode(s1)
    assert enc1.startswith("COL:4:4:1\n")
    assert m.csv_columnar_transpose_decode(enc1) == s1

    s2 = "a,b\n1,2\n3,4"
    enc2 = m.csv_columnar_transpose_encode(s2)
    assert enc2.startswith("COL:3:2:0\n")
    assert m.csv_columnar_transpose_decode(enc2) == s2


def test_freq_token_alias_json_xml_python_roundtrip():
    j = '{"service":"auth-gateway","status_code":200,"latency_ms":12.4}\n' * 8
    ej = m.freq_token_alias_encode(j, r'"[A-Za-z0-9_]{3,28}":')
    assert ej.startswith("DICT")
    assert len(ej) < len(j)
    assert m.freq_token_alias_decode(ej) == j

    enwik_path = os.path.join(ROOT, "data", "enwik8_1mb.bin")
    if os.path.exists(enwik_path):
        with open(enwik_path, "rb") as f:
            w = f.read(3584).decode("utf-8", errors="ignore")
        ew = m.freq_token_alias_encode(w, r"</?[A-Za-z0-9_:]{2,24}>")
        assert m.freq_token_alias_decode(ew) == w

    py_path = os.path.join(ROOT, "qwen35_kv_v2_dedup_pyramid.py")
    if os.path.exists(py_path):
        with open(py_path, "r", encoding="utf-8") as f:
            p = f.read(3584)
        ep = m.freq_token_alias_encode(p, r"\b[A-Za-z_][A-Za-z0-9_]{5,32}\b")
        assert m.freq_token_alias_decode(ep) == p


def test_adaptive_raw_fallback_api_compat():
    raw = b"abcdef0123456789" * 4
    worse = raw + b"EXTRA"
    guarded, stats = m.AdaptiveRawFallbackWrapper.wrap_payload(raw, worse)
    assert stats["used_raw_fallback"] is True
    assert len(guarded) == len(raw) + 1
    rec, dec_meta = m.AdaptiveRawFallbackWrapper.decompress(guarded, lambda b: (b, {}))
    assert rec == raw
    assert dec_meta["used_raw_fallback"] is True
