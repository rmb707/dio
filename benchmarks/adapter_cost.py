#!/usr/bin/env python3
"""What the runtime LoRA costs: new-code and prompt-read speed with adapter 0 on and off.

The adapter is switched per request, so the running server is not restarted.

Usage: python3 bench_lora_cost.py http://HOST:PORT
"""
import json
import sys
import time
import urllib.request

from bench_ctx_ladder import build_prompt

PROMPTS = [
    "Write a Python class implementing a thread-safe LRU cache with per-entry TTL, with docstrings and three unit tests.",
    "Write a TypeScript function that debounces async calls and cancels stale ones using AbortController. Include types.",
    "Write a Rust function that parses a simple INI file into a HashMap, with error handling and tests.",
    "Write a PowerShell script that reports the five largest folders under a path, with a -Depth parameter.",
    "A queue consumer sometimes processes a message twice after a restart. Explain the likely causes and show a fix in Python.",
    "Write a SQL query and matching index for the latest order per customer in the last 30 days, then explain the plan.",
]


def ask(url: str, content: str, scale: float, max_tokens: int) -> dict:
    body = {"model": "glimmer", "messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "seed": 1, "cache_prompt": False, "lora": [{"id": 0, "scale": scale}],
            "chat_template_kwargs": {"reasoning_effort": "low"}}
    req = urllib.request.Request(f"{url}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["timings"]


def main() -> None:
    url = sys.argv[1].rstrip("/")
    document = build_prompt(32768)[0]
    for scale in (1.0, 0.0):
        timings = [ask(url, prompt, scale, 600) for prompt in PROMPTS]
        tokens = sum(t["predicted_n"] for t in timings)
        seconds = sum(t["predicted_ms"] for t in timings) / 1000
        drafted = sum(t.get("draft_n", 0) for t in timings)
        accepted = sum(t.get("draft_n_accepted", 0) for t in timings)
        read = ask(url, f"{time.time()}\n{document}", scale, 1)["prompt_per_second"]
        print(f"adapter {'on ' if scale else 'off'}  new code {tokens / seconds:6.1f} tok/s  "
              f"accept {accepted / max(drafted, 1):4.0%}  prompt read {read:6.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
