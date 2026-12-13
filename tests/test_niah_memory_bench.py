"""0-GPU CPU unit tests for `eval_niah_memory_bench.py` (Hard Unstructured NIAH)."""
from __future__ import annotations

import os
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from eval_niah_memory_bench import (
    MULTIHOP_NEEDLES,
    UNSTRUCTURED_NEEDLES,
    build_unstructured_haystack,
)
from infinite_stream_engine import extract_symbolic_bindings


def test_haystack_is_truly_unstructured_zero_regex_cheat() -> None:
    """Verify the Hard NIAH haystack contains ZERO regex-tagged bindings (old regex scores 0/12!)."""
    tok = AutoTokenizer.from_pretrained(os.path.join(ROOT, "adapters", "native_mg_v2_final"))
    haystack, items = build_unstructured_haystack(
        tok, target_tokens=32_768, needles=UNSTRUCTURED_NEEDLES, multihops=MULTIHOP_NEEDLES, seed=2026
    )
    n_toks = len(tok.encode(haystack, add_special_tokens=False))
    assert n_toks >= 28_000, f"Expected >=28K tokens, got {n_toks}"
    assert len(items) == 12

    # Confirm our old regex extractor finds ZERO of our expected needle values!
    regex_hits = extract_symbolic_bindings(haystack)
    regex_vals = " ".join(v.lower() for _, v in regex_hits)
    for it in items:
        assert it["expected"].lower() not in regex_vals, (
            f"Regex cheated on needle {it['id']} ({it['expected']})!"
        )
        # Confirm expected value genuinely appears in the unstructured prose haystack
        assert it["expected"].lower() in haystack.lower(), f"Missing needle {it['id']} in haystack!"
