"""LogiDense-FR Gate 0 evaluation harness.

Language-pluggable harness for measuring reasoning baselines (direct vs
natural CoT, later symbolic CoT) on math, formal logic, and general-regression
categories. Backends: local HuggingFace (optional 4-bit) or any
OpenAI-compatible API endpoint.
"""

__all__ = ["extract", "score", "prompts", "datasets", "backends", "report"]