"""Mode-gated native RLVR eval chain.

Waits for /native_mg/final on the Modal volume, downloads individual files
(dir-download bug), then runs the transfer eval. Under mode-gating the Big-5
transfer (adapter ACTIVE, plain cot/SYS_MODE1 prompt, NO trigger) is the
GATE-LEAKAGE test: if the adapter only fires under the Mode-2 trigger, untriggered
general behavior should stay ~base (0pp bleed). Base preds are cached, so only
adapter generations run. Also surfaces the trainer's Mode-2 symbolic-skill gates.
"""
import json
import os
import subprocess
import sys
import time

os.environ["PYTHONIOENCODING"] = "utf-8"
os.environ["PYTHONUTF8"] = "1"
REPO = r"C:\Users\Iphone\logidense-fr"
FILES = ["adapter_config.json", "adapter_model.safetensors",
         "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
REMOTE = "/native_mg/final"
LABEL = "native_mg"


def get(remote, local):
    p = subprocess.run(["modal", "volume", "get", "rlvr-ckpts", remote, local],
                       capture_output=True, text=True, env=os.environ)
    return p.returncode == 0


def main():
    dest = os.path.join(REPO, "adapters", LABEL)
    os.makedirs(dest, exist_ok=True)
    print(f"waiting for {REMOTE} ...", flush=True)
    while not get(f"{REMOTE}/adapter_config.json",
                  os.path.join(dest, "adapter_config.json")):
        time.sleep(120)
    print(f"{LABEL} final detected; downloading files...", flush=True)
    for f in FILES:
        get(f"{REMOTE}/{f}", os.path.join(dest, f))
    get("/native_mg/telemetry.jsonl", os.path.join(dest, "telemetry.jsonl"))

    print(f"starting {LABEL} transfer eval (gate-leakage test)...", flush=True)
    r = subprocess.run([sys.executable, os.path.join(REPO, "eval_rlvr_transfer.py"),
                        "--adapter", dest, "--plain", "--n", "50", "--label", LABEL,
                        "--bs", "4", "--max-new", "1024"],
                       cwd=REPO, env=os.environ)
    print(f"{LABEL} transfer eval finished (exit {r.returncode})", flush=True)

    tel = os.path.join(dest, "telemetry.jsonl")
    if os.path.exists(tel):
        print("=== Mode-2 symbolic-skill gates (from trainer telemetry) ===", flush=True)
        for line in open(tel, encoding="utf-8"):
            try:
                d = json.loads(line)
            except Exception:
                continue
            if d.get("tag") in ("final_gates", "s0_gate", "base_bbh") or \
                    str(d.get("tag", "")).startswith("r") and d.get("tag", "").endswith("_val"):
                print(json.dumps(d), flush=True)
    print("mode-gated eval complete", flush=True)


if __name__ == "__main__":
    main()
