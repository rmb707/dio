#!/usr/bin/env python3
"""Context-ladder needle receipt for a llama-server node (262K -> 512K -> 1M).

Builds a deterministic filler prompt of a requested approximate size, plants
three unique facts at ~10/50/90% depth, asks for all three back verbatim, and
records: server prompt_tokens (the ground truth), prefill tok/s, decode tok/s,
wall time, verbatim recall per needle, and the /v1/models context block.
Filler is aimed slightly UNDER target; the receipt always reports the
server-counted prompt_tokens so a run can be re-aimed exactly.

Usage:
  python3 bench_ctx_ladder.py --url http://127.0.0.1:8090 --tokens 250000 \
      --out receipts/ctx_ladder_20261224/262k.json
"""
from __future__ import annotations

import argparse
import json
import os
import time
import urllib.request

CHUNK = (
    "def compute_sector_flux(grid, width, height, damping=0.985):\n"
    "    out = [0.0] * (width * height)\n"
    "    for y in range(1, height - 1):\n"
    "        row = y * width\n"
    "        for x in range(1, width - 1):\n"
    "            idx = row + x\n"
    "            out[idx] = damping * 0.25 * (grid[idx-1] + grid[idx+1] + grid[idx-width] + grid[idx+width])\n"
    "    return out\n\n"
)
# Measured 2026-12-24: aiming 30,000 with 75 produced 46,857 server
# tokens (388 chunks), so one chunk is ~120 server tokens.
TOK_PER_CHUNK = 120

NEEDLES = [
    ("ALPHA", "primary_grid_stride = 4096, thermal_ceiling_w = 385"),
    ("BRAVO", "coolant_loop_id = KX-2214, reserve_fraction = 0.173"),
    ("CHARLIE", "audit_beacon_hex = 9F3C77, retry_window_ms = 864"),
]


def build_prompt(target_tokens: int) -> tuple[str, list[dict]]:
    n_chunks = max(10, int(target_tokens * 0.97 / TOK_PER_CHUNK))
    at = {int(n_chunks * f): k for f, k in [(0.10, 0), (0.50, 1), (0.90, 2)]}
    parts = ["Below is an archived multi-module simulation codebase. Read it carefully.\n\n"]
    planted = []
    for i in range(n_chunks):
        if i in at:
            name, fact = NEEDLES[at[i]]
            parts.append(f"# AUDIT_MARKER_{name}: {fact}\n\n")
            planted.append({"marker": name, "fact": fact, "chunk": i, "of": n_chunks})
        parts.append(f"# --- module_{i:05d}.py ---\n" + CHUNK.replace("compute_sector_flux", f"compute_sector_flux_{i:05d}"))
    parts.append(
        "\nQuestion: the archive contains three AUDIT_MARKER lines (ALPHA, BRAVO, CHARLIE). "
        "Reproduce each marker's full fact text exactly as written, one per line, "
        "in the form 'ALPHA: <fact>'. Output only those three lines."
    )
    return "".join(parts), planted


def fetch_models(url: str) -> dict:
    try:
        with urllib.request.urlopen(f"{url.rstrip('/')}/v1/models", timeout=20) as r:
            d = json.loads(r.read().decode("utf-8"))["data"][0]
        return {"id": d.get("id"), "context_length": d.get("context_length"),
                "n_ctx_train": d.get("meta", {}).get("n_ctx_train"),
                "ftype": d.get("meta", {}).get("ftype"),
                "preset": d.get("status", {}).get("preset", "")[:2000]}
    except Exception as e:
        return {"error": str(e)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="glimmer")
    ap.add_argument("--tokens", type=int, required=True, help="approx prompt tokens to aim for")
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--timeout", type=int, default=7200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    prompt, planted = build_prompt(args.tokens)
    payload = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
               "max_tokens": args.max_tokens, "temperature": 0.0, "seed": 42,
               "reasoning_effort": "low", "chat_template_kwargs": {"reasoning_effort": "low"},
               "cache_prompt": False}
    req = urllib.request.Request(f"{args.url.rstrip('/')}/v1/chat/completions",
                                 data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    receipt = {"aim_tokens": args.tokens, "url": args.url, "models": fetch_models(args.url),
               "planted": planted, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=args.timeout) as r:
            data = json.loads(r.read().decode("utf-8"))
    except Exception as e:
        receipt.update({"error": str(e), "wall_s": round(time.monotonic() - t0, 1)})
        write(args.out, receipt)
        print(json.dumps(receipt, indent=1)[:1200])
        return 1
    wall = time.monotonic() - t0
    usage = data.get("usage", {})
    timings = data.get("timings", {})
    msg = data["choices"][0].get("message", {})
    answer = (msg.get("content") or "") + (msg.get("reasoning_content") or "")
    recall = {p["marker"]: (p["fact"] in answer) for p in planted}
    receipt.update({
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "wall_s": round(wall, 1),
        "prefill_tps": round(float(timings.get("prompt_per_second", 0.0)), 1),
        "prefill_ms": round(float(timings.get("prompt_ms", 0.0)), 1),
        "decode_tps": round(float(timings.get("predicted_per_second", 0.0)), 1),
        "recall": recall,
        "recall_pass": all(recall.values()),
        "finish_reason": data["choices"][0].get("finish_reason"),
        "answer": (msg.get("content") or "")[:2000],
    })
    write(args.out, receipt)
    print(json.dumps({k: receipt[k] for k in
                      ["prompt_tokens", "wall_s", "prefill_tps", "decode_tps", "recall", "recall_pass"]}, indent=1))
    return 0 if receipt["recall_pass"] else 2


def write(path: str, obj: dict) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1)


if __name__ == "__main__":
    raise SystemExit(main())
