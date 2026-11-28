# Qwen3.5-4B Monday Step-Up Compatibility Report

- **Model:** `Qwen/Qwen3.5-4B`
- **Elapsed:** `37.0s`

| Check | Status | Details |
|---|---|---|
| `load_4bit_lora` | **PASS** | `{"model_type": "qwen3_5_text", "base_class": "Qwen3_5ForCausalLM", "has_model_layers": true, "has_language_model": false, "hidden_size": 2560, "num_hidden_layers": 32, "vocab_size": 248077, "layer_types_summary": {"full_` |
| `resolve_halting_tokens` | **PASS** | `{"htoks": {"final_sp": 64697, "final_raw": 95429, "true_sp": 7957, "contra_0": 11237, "contra_ids": [11237, 32, 25], "check_ids": [33371, 25], "check_last": 25, "step_ids": [48694, 25], "nl_ids": [198], "eos": 248046, "p` |
| `hooks_and_native_cache` | **PASS** | `{"tap_layers": [15, 20, 26, 31], "hook_shapes": {"L15": [1, 141, 2560], "L20": [1, 141, 2560], "L26": [1, 141, 2560], "L31": [1, 141, 2560], "norm": [1, 141, 2560]}, "native_cache_class": "Qwen3_5DynamicCache", "native_c` |
| `prealloc_dynamic_cache` | **NEEDS SHIM / FAIL** | `{"error": "'DynamicCache' object has no attribute 'has_previous_state'", "action_for_monday": "Use native Qwen3_5DynamicCache (pass past_key_values=None on prefill) instead of _PreallocDynamicLayer for hybrid Gated Delta` |
| `chunked_rlvr_backward` | **PASS** | `{"seq_len": 512, "loss_step_sec": 3.49, "vram": {"alloc_mib": 3116.3, "reserved_mib": 3204.0, "peak_mib": 3651.2}}` |
| `alu_and_generate` | **PASS** | `{"alu_injection": " 19", "continuation_preview": "\nSTEP: z := y * 3 = 57\nCHAIN: 12 + 7 = 19; 19 * ", "vram": {"alloc_mib": 3116.3, "reserved_mib": 3328.0, "peak_mib": 3651.2}}` |

