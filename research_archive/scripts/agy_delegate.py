"""Delegate a task to Antigravity and collect the reply.

Default engine: the official `agy` CLI headless mode (agy -p --output-format
json) — synchronous JSON envelope, workspace = --cwd, scoped permissions via
--settings. Fallback engine (--engine agentapi): the bundled agentapi client
against the running IDE's language server (IDE must be open); discovers the
live LS from ~/.gemini/antigravity/daemon/hub_<httpPort>.json, polls the local
conversation SQLite DB and extracts the reply from the step protobuf.

Examples:
  python agy_delegate.py --prompt-file TASK_neon_rlvr_design.md --model gemini-4-neon-xhigh --cwd . --out reply.txt --timeout 7200
  python agy_delegate.py --prompt "Reply with exactly: OK" --model gemini-3.8-flash-low
  python agy_delegate.py --conv-id <id> --prompt "continue" --follow-up
  python agy_delegate.py --engine agentapi --conv-id <id> --wait-only --out reply.txt
"""
import argparse
import csv
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HOME = Path.home()
AGY_EXE = HOME / "AppData/Local/agy/bin/agy.exe"
LS_EXE = HOME / "AppData/Local/Programs/antigravity/resources/bin/language_server.exe"
DAEMON_DIR = HOME / ".gemini/antigravity/daemon"
CONV_DIR = HOME / ".gemini/antigravity/conversations"
MAX_PROMPT = 30000  # CreateProcess command-line limit is 32767 chars total


def running_ls_pids():
    out = subprocess.run(
        ["tasklist", "/fi", "imagename eq language_server.exe", "/fo", "csv", "/nh"],
        capture_output=True, text=True, check=True).stdout
    pids = set()
    for row in csv.reader(io.StringIO(out)):
        if len(row) >= 2 and row[0].lower() == "language_server.exe":
            pids.add(int(row[1]))
    return pids


def live_ls():
    pids = running_ls_pids()
    hubs = sorted(DAEMON_DIR.glob("hub_*.json"),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    for hub in hubs:
        try:
            info = json.loads(hub.read_text())
        except (OSError, ValueError):
            continue
        if info.get("pid") not in pids:
            continue
        addr = f"localhost:{info['httpPort']}"
        try:
            with urllib.request.urlopen(f"http://{addr}/healthz", timeout=3) as r:
                if json.loads(r.read()).get("status") == "ok":
                    return {"addr": addr, "csrf": info["csrfToken"], "pid": info["pid"]}
        except (OSError, ValueError):
            continue
    raise SystemExit("No live Antigravity language server found. Open the Antigravity IDE first.")


def agentapi(args, ls):
    env = dict(os.environ,
               ANTIGRAVITY_LS_ADDRESS=ls["addr"],
               ANTIGRAVITY_CSRF_TOKEN=ls["csrf"])
    proc = subprocess.run([str(LS_EXE), "agentapi", *args],
                          capture_output=True, text=True, env=env)
    try:
        data = json.loads(proc.stdout)
    except ValueError:
        raise SystemExit(f"agentapi returned non-JSON (exit {proc.returncode}):\n"
                         f"{proc.stdout[:2000]}\n{proc.stderr[:2000]}")
    if data.get("error"):
        raise SystemExit(f"agentapi error: {data['error']}")
    return data.get("response", {})


def pb_fields(data):
    """Yield (field_number, wire_type, value) from a protobuf message."""
    i, n = 0, len(data)
    while i < n:
        key, i = _varint(data, i)
        num, wt = key >> 3, key & 7
        if wt == 0:
            val, i = _varint(data, i)
        elif wt == 2:
            ln, i = _varint(data, i)
            val, i = data[i:i + ln], i + ln
        elif wt == 5:
            val, i = data[i:i + 4], i + 4
        elif wt == 1:
            val, i = data[i:i + 8], i + 8
        else:
            raise ValueError(f"unsupported wire type {wt}")
        yield num, wt, val


def _varint(data, i):
    shift = result = 0
    while True:
        b = data[i]
        i += 1
        result |= (b & 0x7F) << shift
        if not b & 0x80:
            return result, i
        shift += 7


def pb_get(data, num):
    for n, wt, val in pb_fields(data):
        if n == num and wt == 2:
            return val
    return None


def _texts(data, depth=0):
    """Recursively collect UTF-8 decodable length-delimited strings."""
    if depth > 8:
        return
    try:
        fields = list(pb_fields(data))
    except (ValueError, IndexError):
        return
    for _, wt, val in fields:
        if wt != 2:
            continue
        try:
            s = val.decode("utf-8")
            if all(ch.isprintable() or ch in "\n\t\r" for ch in s):
                yield s
        except UnicodeDecodeError:
            pass
        yield from _texts(val, depth + 1)


def _is_id(s):
    return bool(re.fullmatch(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-"
                             r"[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", s)
                or re.fullmatch(r"[0-9a-f]{32}", s)
                or s.startswith("bot-"))


def extract_reply(payload):
    # Response text lives in a field-20 container (field 1 = text, field 8
    # mirrors it) at the step TOP LEVEL. Field 5 (details) also holds an
    # identity-only field-20 container whose field 1 is a UUID — skip ids.
    containers = [v for n, wt, v in pb_fields(payload) if n == 20 and wt == 2]
    details = pb_get(payload, 5)
    if details:
        containers += [v for n, wt, v in pb_fields(details) if n == 20 and wt == 2]
    best = ""
    for c in containers:
        for f in (1, 8):
            raw = pb_get(c, f)
            if not raw:
                continue
            try:
                s = raw.decode("utf-8")
            except UnicodeDecodeError:
                continue
            if not _is_id(s) and len(s) > len(best):
                best = s
    if best:
        return best
    cands = [s for s in _texts(payload) if len(s) > 1 and not _is_id(s)]
    return max(cands, key=len) if cands else ""


def read_steps(conv_id):
    db = CONV_DIR / f"{conv_id}.db"
    if not db.exists():
        return None
    con = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
    try:
        return list(con.execute(
            "SELECT idx, step_type, status, error_details, step_payload "
            "FROM steps ORDER BY idx"))
    finally:
        con.close()


def wait_reply(conv_id, timeout, poll, after_idx=None):
    t0 = time.time()
    last_beat = 0.0
    while True:
        steps = read_steps(conv_id)
        if steps:
            for _, _, _, err, _ in steps:
                if err:
                    raise SystemExit(f"Conversation {conv_id} has a step error: {err[:500]!r}")
            asst = [s for s in steps if s[1] == 15
                    and (after_idx is None or s[0] > after_idx)]
            if asst and asst[-1][2] == 3:
                return extract_reply(asst[-1][4] or b"")
        elapsed = time.time() - t0
        if elapsed > timeout:
            raise SystemExit(f"Timeout after {elapsed:.0f}s. Resume with: "
                             f"python agy_delegate.py --conv-id {conv_id} --wait-only")
        if elapsed - last_beat >= 60:
            print(f"... waiting ({elapsed:.0f}s, {len(steps or [])} steps)", file=sys.stderr)
            last_beat = elapsed
        time.sleep(poll)


def agy_exe():
    found = shutil.which("agy")
    if found:
        return found
    if AGY_EXE.exists():
        return str(AGY_EXE)
    raise SystemExit("agy CLI not found; install it or use --engine agentapi")


def run_agy(args, prompt):
    cmd = [agy_exe(), "-p", prompt, "--output-format", "json"]
    if args.model:
        cmd += ["--model", args.model]
    if args.settings:
        cmd += ["--settings", args.settings]
    if args.conv_id:
        cmd += ["--conversation", args.conv_id]
    try:
        proc = subprocess.run(cmd, cwd=args.cwd, capture_output=True,
                              text=True, encoding="utf-8", errors="replace",
                              timeout=args.timeout)
    except subprocess.TimeoutExpired:
        raise SystemExit(f"agy timed out after {args.timeout}s; resume the turn with: "
                         f'agy --continue -p "..." --output-format json')
    envelope = None
    for line in proc.stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                envelope = json.loads(line)
                break
            except ValueError:
                continue
    if envelope is None:
        raise SystemExit(f"agy produced no JSON envelope (exit {proc.returncode}):\n"
                         f"stdout: {proc.stdout[:1500]}\nstderr: {proc.stderr[:1500]}")
    conv_id = envelope.get("conversation_id", "")
    print(f"conversation: {conv_id} status={envelope.get('status')} "
          f"turns={envelope.get('num_turns')} usage={envelope.get('usage')}",
          file=sys.stderr)
    if proc.stderr.strip():
        print(proc.stderr[-2000:], file=sys.stderr)
    if envelope.get("status") != "SUCCESS":
        raise SystemExit(f"agy run failed: {envelope.get('error') or envelope}")
    return conv_id, envelope.get("response", "")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=["agy", "agentapi"], default="agy")
    ap.add_argument("--prompt", help="prompt text")
    ap.add_argument("--prompt-file", help="read prompt from file (UTF-8)")
    ap.add_argument("--model", help="agy: model slug (see `agy models`); "
                    "agentapi: flash_lite|flash|pro|<model_id> (default flash_lite)")
    ap.add_argument("--cwd", help="working directory / agy workspace (default: inherit)")
    ap.add_argument("--settings", help="agy per-session settings JSON file (permissions etc.)")
    ap.add_argument("--title", default="qwen-delegation", help="agentapi conversation title")
    ap.add_argument("--conv-id", help="existing conversation (agy: --conversation; "
                    "agentapi: with --wait-only or --follow-up)")
    ap.add_argument("--wait-only", action="store_true",
                    help="agentapi only: wait for and print the reply")
    ap.add_argument("--follow-up", action="store_true", help="send prompt to existing conversation")
    ap.add_argument("--out", help="write reply text to this file instead of stdout")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--poll", type=float, default=5, help="agentapi poll interval (s)")
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        prompt = Path(args.prompt_file).read_text(encoding="utf-8")
    if not args.wait_only and not prompt:
        ap.error("need --prompt or --prompt-file (or --wait-only with --conv-id)")
    if prompt and len(prompt) > MAX_PROMPT:
        ap.error(f"prompt is {len(prompt)} chars (> {MAX_PROMPT}); split the task")

    if args.engine == "agy":
        if args.wait_only:
            ap.error("--wait-only is agentapi-only; agy runs synchronously")
        conv_id, reply = run_agy(args, prompt)
    else:
        if args.settings or args.cwd:
            ap.error("--settings/--cwd are agy-only")
        ls = live_ls()
        print(f"LS live: {ls['addr']} (pid {ls['pid']})", file=sys.stderr)
        conv_id = args.conv_id
        baseline = None
        if args.wait_only:
            if not conv_id:
                ap.error("--wait-only needs --conv-id")
        elif args.follow_up:
            if not conv_id:
                ap.error("--follow-up needs --conv-id")
            steps = read_steps(conv_id)
            baseline = max((s[0] for s in steps), default=-1)
            resp = agentapi(["send-message", f"--title={args.title}", conv_id, prompt], ls)
            print(f"follow-up sent: {json.dumps(resp)[:300]}", file=sys.stderr)
        else:
            resp = agentapi(["new-conversation", f"--model={args.model or 'flash_lite'}",
                             f"--title={args.title}", prompt], ls)
            conv_id = resp["newConversation"]["conversationId"]
            print(f"conversation: {conv_id} (model {args.model or 'flash_lite'})",
                  file=sys.stderr)
        reply = wait_reply(conv_id, args.timeout, args.poll, after_idx=baseline)

    if args.out:
        Path(args.out).write_text(reply, encoding="utf-8")
        print(f"reply ({len(reply)} chars) -> {args.out}", file=sys.stderr)
    else:
        print(reply)
    print(f"done: {conv_id}", file=sys.stderr)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    main()
