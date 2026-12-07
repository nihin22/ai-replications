"""Call Claude through the Claude Code CLI (`claude -p`) with a neutral setup, and cache every reply.

Each call runs in an empty temporary folder with no tools, no MCP servers, no skills and the system
prompt "You are a helpful assistant." Multi-turn conversations continue the same session with
--resume, so the model sees its own earlier answers exactly as in a chat.

Replies are cached in a JSONL file keyed by (model, system prompt, turns), so a run can be stopped
and restarted without paying for the same call twice.
"""
import hashlib
import json
import subprocess
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SYSTEM = "You are a helpful assistant."
FLAGS = ["--tools", "", "--strict-mcp-config", "--disable-slash-commands",
         "--exclude-dynamic-system-prompt-sections", "--setting-sources", "", "--output-format", "json"]
EMPTY_DIR = tempfile.mkdtemp(prefix="llm_empty_")
_lock = threading.Lock()


class Cache:
    def __init__(self, path):
        self.path = Path(path)
        self.data = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                rec = json.loads(line)
                self.data[rec["key"]] = rec["replies"]

    def get(self, key):
        return self.data.get(key)

    def put(self, key, model, turns, replies):
        with _lock:
            self.data[key] = replies
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"key": key, "model": model, "turns": turns, "replies": replies}, ensure_ascii=False) + "\n")


def _call(prompt, model, system, session=None):
    cmd = ["claude", "-p", "--model", model, "--system-prompt", system] + FLAGS
    if session:
        cmd += ["--resume", session]
    for attempt in range(4):
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8", cwd=EMPTY_DIR, timeout=600)
        try:
            out = json.loads(r.stdout)
            if not out.get("is_error"):
                return out["result"], out["session_id"], out.get("modelUsage", {})
        except json.JSONDecodeError:
            pass
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"claude -p failed: {r.stdout[:300]} {r.stderr[:300]}")


def chat(turns, model="haiku", system=SYSTEM, cache=None):
    """Send the user turns one by one in a single conversation and return the model's replies."""
    key = hashlib.sha256(json.dumps([model, system, turns]).encode()).hexdigest()
    if cache and cache.get(key) is not None:
        return cache.get(key)
    replies, session = [], None
    for turn in turns:
        text, session, _ = _call(turn, model, system, session)
        replies.append(text)
    if cache:
        cache.put(key, model, turns, replies)
    return replies


def run_many(jobs, fn, workers=6):
    """Run fn(job) for every job in parallel and return the results in job order, printing progress."""
    done = [0]

    def wrap(job):
        res = fn(job)
        with _lock:
            done[0] += 1
            if done[0] % 20 == 0 or done[0] == len(jobs):
                print(f"  {done[0]}/{len(jobs)}", flush=True)
        return res

    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(wrap, jobs))
