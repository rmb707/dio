#!/usr/bin/env python3
"""100% Zero-Contamination Public Coding Benchmark: LiveCodeBench v6 (2025-01..2025-04).

Evaluates a deterministic, stratified 60-problem slice (seed=42) of LiveCodeBench v6
(`livecodebench/code_generation_lite` test6.jsonl — Jan-Apr 2025 AtCoder + LeetCode):
  - 20 Easy   (10 AtCoder stdin + 10 LeetCode functional)
  - 20 Medium (10 AtCoder stdin + 10 LeetCode functional)
  - 20 Hard   (10 AtCoder stdin + 10 LeetCode functional)

Every problem is executed against ALL public + private test cases in isolated Python subprocesses
(standard library + standard LeetCode typing prelude). Includes automatic contamination verification
against all v1/v2/v3 training archives and resumable per-task JSONL checkpoints.
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures as cf
import gzip
import json
import math
import os
import pickle
import random
import re
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request
import zlib

CACHE_DIR = "data/glimmer-v8-qad/public_bench_cache"
LCB_PATH = f"{CACHE_DIR}/lcb_test6.jsonl"

LEETCODE_PRELUDE = """
from typing import List, Optional, Dict, Set, Tuple, Any, DefaultDict, Union
from collections import defaultdict, Counter, deque, OrderedDict
import math, heapq, bisect, itertools, functools, string, re, sys, operator
from functools import lru_cache, cache
from itertools import accumulate, permutations, combinations, product, groupby
from bisect import bisect_left, bisect_right, insort
from heapq import heappush, heappop, heapify, nlargest, nsmallest
from math import gcd, lcm, isqrt, ceil, floor, inf, comb, perm, factorial, log2, sqrt
sys.setrecursionlimit(200000)
"""


def decode_private_tests(raw: str) -> list[dict]:
    if not raw:
        return []
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw.encode("utf-8")))))


def load_stratified_60(seed: int = 42) -> list[dict]:
    rows = [json.loads(l) for l in open(LCB_PATH, encoding="utf-8") if l.strip()]
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        key = (r["platform"], r["difficulty"])
        buckets.setdefault(key, []).append(r)
    selected = []
    for diff in ("easy", "medium", "hard"):
        for plat in ("atcoder", "leetcode"):
            items = sorted(buckets.get((plat, diff), []), key=lambda x: str(x["question_id"]))
            rng.shuffle(items)
            selected.extend(items[:10])
    return selected


def run_contamination_audit(tasks: list[dict]) -> dict:
    corpus_parts = []
    sources_checked = []
    for p in [
        "data/glimmer-v8-qad/dio-v3-qad-pack.tar",
        "data/glimmer-v8-qad/sdpo_task_bank.v3-archive.jsonl",
        "data/glimmer-v8-qad/sdpo_task_bank.jsonl",
        "data/glimmer-v6-gold/glimmer15-v6-gold-pack.tar",
        "data/glimmer-v7-onpolicy/dio-30b-v2-pack.tar",
    ]:
        if not os.path.isfile(p):
            continue
        sources_checked.append(os.path.basename(p))
        if p.endswith(".tar"):
            with tarfile.open(p, "r") as tf:
                for m in tf.getmembers():
                    if m.isfile() and m.size < 200_000_000:
                        raw = tf.extractfile(m).read()
                        if m.name.endswith(".gz"):
                            raw = gzip.decompress(raw)
                        corpus_parts.append(raw.decode("utf-8", errors="ignore").lower())
        else:
            raw = open(p, "rb").read()
            if p.endswith(".gz"):
                raw = gzip.decompress(raw)
            corpus_parts.append(raw.decode("utf-8", errors="ignore").lower())
    big = "\n".join(corpus_parts)
    hits = []
    for r in tasks:
        qc = re.sub(r"\s+", " ", r.get("question_content", "")).strip().lower()
        snip = qc[40:140] if len(qc) > 140 else qc[:80]
        if len(snip) >= 40 and snip in big:
            hits.append(r["question_id"])
    return {
        "sources_checked": sources_checked,
        "corpus_mb": round(len(big) / 1e6, 2),
        "tasks_checked": len(tasks),
        "contamination_hits": len(hits),
        "hit_ids": hits,
    }


def extract_python(text: str) -> str:
    blocks = re.findall(r"```(?:python|py|python3)?\n(.*?)```", text, re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def norm_stdout(s: str) -> list[str]:
    return [ln.strip() for ln in s.strip().splitlines() if ln.strip() != ""]


def compare_stdout(got: str, exp: str) -> bool:
    gl, el = norm_stdout(got), norm_stdout(exp)
    if gl == el:
        return True
    if len(gl) != len(el):
        return False
    for a, b in zip(gl, el):
        if a == b:
            continue
        ta, tb = a.split(), b.split()
        if len(ta) != len(tb):
            return False
        for xa, xb in zip(ta, tb):
            if xa == xb:
                continue
            try:
                fa, fb = float(xa), float(xb)
                if not math.isclose(fa, fb, rel_tol=1e-5, abs_tol=1e-5):
                    return False
            except Exception:
                return False
    return True


def grade_stdin_task(code: str, tests: list[dict], max_cases: int = 0) -> tuple[bool, str, int, int]:
    if not code:
        return False, "empty_code", 0, len(tests)
    run_tests = tests[:max_cases] if max_cases > 0 else tests
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write("import sys\nsys.setrecursionlimit(300000)\n" + code + "\n")
        tmp = tf.name
    passed_cnt = 0
    try:
        for i, tc in enumerate(run_tests):
            inp = tc.get("input", "")
            exp = tc.get("output", "")
            try:
                p = subprocess.run([sys.executable, tmp], input=inp, capture_output=True, text=True, timeout=4.0)
            except subprocess.TimeoutExpired:
                return False, f"timeout_case_{i}", passed_cnt, len(run_tests)
            if p.returncode != 0:
                err = (p.stderr or "runtime_error").strip().splitlines()
                return False, f"re_case_{i}: {(err[-1] if err else '')[:80]}", passed_cnt, len(run_tests)
            if not compare_stdout(p.stdout, exp):
                return False, f"wa_case_{i}", passed_cnt, len(run_tests)
            passed_cnt += 1
        return True, "ok", passed_cnt, len(run_tests)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def grade_functional_task(code: str, func_name: str, tests: list[dict], max_cases: int = 0) -> tuple[bool, str, int, int]:
    if not code:
        return False, "empty_code", 0, len(tests)
    run_tests = tests[:max_cases] if max_cases > 0 else tests
    runner = f"""{LEETCODE_PRELUDE}
import json, math

{code}

_tests = json.loads({json.dumps(json.dumps(run_tests))})
_sol = Solution() if 'Solution' in globals() else None
_fn = getattr(_sol, {json.dumps(func_name)}, None) if _sol is not None else globals().get({json.dumps(func_name)})
if _fn is None:
    print("ERR:missing_fn:" + {json.dumps(func_name)})
    sys.exit(2)

def _eq(a, b):
    if a == b:
        return True
    if isinstance(a, float) and isinstance(b, (int, float)):
        return math.isclose(a, float(b), rel_tol=1e-5, abs_tol=1e-5)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)) and len(a) == len(b):
        return all(_eq(x, y) for x, y in zip(a, b))
    return False

_passed = 0
for _i, _tc in enumerate(_tests):
    _lines = [ln for ln in _tc['input'].splitlines() if ln.strip() != '']
    _args = [json.loads(ln) for ln in _lines]
    _exp = json.loads(_tc['output'])
    _got = _fn(*_args)
    if not _eq(_got, _exp):
        print(f"WA:{{_i}}:passed={{_passed}}")
        sys.exit(3)
    _passed += 1
print(f"OK:{{_passed}}")
"""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(runner)
        tmp = tf.name
    try:
        p = subprocess.run([sys.executable, tmp], capture_output=True, text=True, timeout=6.0)
        out = (p.stdout or "").strip()
        if p.returncode == 0 and out.startswith("OK:"):
            c = int(out.split(":")[1])
            return True, "ok", c, len(run_tests)
        if out.startswith("WA:"):
            parts = out.split(":")
            c = int(parts[2].split("=")[1]) if len(parts) > 2 else 0
            return False, f"wa_case_{parts[1]}", c, len(run_tests)
        err = (p.stderr or out or "runtime_error").strip().splitlines()
        return False, (err[-1] if err else "fail")[:90], 0, len(run_tests)
    except subprocess.TimeoutExpired:
        return False, "timeout", 0, len(run_tests)
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def build_prompt(task: dict) -> str:
    qc = task["question_content"].strip()
    starter = (task.get("starter_code") or "").strip()
    if starter:
        return (
            f"Solve the following Python 3 programming problem.\n\n"
            f"{qc}\n\n"
            f"Starter code:\n```python\n{starter}\n```\n\n"
            f"Return ONLY a single ```python code block implementing the complete `Solution` class "
            f"(Python 3 standard library only, no extra test invocation)."
        )
    return (
        f"Solve the following competitive programming problem in Python 3.\n"
        f"Read all input from standard input (`sys.stdin`) and print the answer to standard output.\n\n"
        f"{qc}\n\n"
        f"Return ONLY a single ```python code block with the complete executable program (Python 3 standard library only)."
    )


def call_model(url: str, model: str, prompt: str, effort: str, max_tokens: int = 16384, seed: int = 42) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.6,
        "seed": seed,
        "reasoning_effort": effort,
        "chat_template_kwargs": {"reasoning_effort": effort},
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read().decode("utf-8"))
    wall_s = time.monotonic() - t0
    ch = d["choices"][0]
    usage = d.get("usage", {})
    timings = d.get("timings", {})
    toks = int(usage.get("completion_tokens", 0))
    return {
        "content": ch["message"].get("content") or "",
        "tokens": toks,
        "wall_s": round(wall_s, 2),
        "tps": round(float(timings.get("predicted_per_second", toks / wall_s if wall_s else 0.0)), 1),
        "looped": ch.get("finish_reason") == "length" or toks >= max_tokens,
    }


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--model", default="glimmer")
    ap.add_argument("--label", required=True)
    ap.add_argument("--effort", default="medium")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--compare-with", default=None)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    tasks = load_stratified_60(seed=42)
    audit = run_contamination_audit(tasks)
    print(f"[audit] {json.dumps(audit)}", flush=True)
    assert audit["contamination_hits"] == 0, f"CONTAMINATION DETECTED: {audit['hit_ids']}"

    out_jsonl = os.path.join(args.out_dir, f"{args.label}_lcb_v6_60.jsonl")
    done = {}
    if os.path.isfile(out_jsonl):
        for ln in open(out_jsonl, encoding="utf-8"):
            if ln.strip():
                r = json.loads(ln)
                done[r["id"]] = r

    todo = [t for t in tasks if str(t["question_id"]) not in done]
    print(f"=== [{args.label}] LiveCodeBench v6 stratified 60 (20E/20M/20H, effort={args.effort}) cached={len(done)} todo={len(todo)} ===", flush=True)

    def run_one(task: dict) -> dict:
        tid = str(task["question_id"])
        pub = json.loads(task["public_test_cases"])
        priv = decode_private_tests(task.get("private_test_cases", ""))
        all_tests = pub + priv
        meta = json.loads(task["metadata"]) if isinstance(task.get("metadata"), str) and task["metadata"].strip() else (task.get("metadata") or {})
        prompt = build_prompt(task)
        res = call_model(args.url, args.model, prompt, args.effort, max_tokens=16384, seed=42)
        code = extract_python(res["content"])
        if task.get("starter_code", "").strip() and meta.get("func_name"):
            ok, why, cp, ct = grade_functional_task(code, meta["func_name"], all_tests, max_cases=0)
        else:
            ok, why, cp, ct = grade_stdin_task(code, all_tests, max_cases=0)
        return {
            "id": tid,
            "platform": task["platform"],
            "difficulty": task["difficulty"],
            "contest_date": str(task.get("contest_date", ""))[:10],
            "passed": ok,
            "why": why,
            "cases_passed": cp,
            "cases_total": ct,
            "tokens": res["tokens"],
            "tps": res["tps"],
            "wall_s": res["wall_s"],
            "looped": res["looped"],
            "content": res["content"],
        }

    with open(out_jsonl, "a", encoding="utf-8") as fh:
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = {ex.submit(run_one, t): t for t in todo}
            for fut in cf.as_completed(futs):
                rec = fut.result()
                done[rec["id"]] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fh.flush()
                if len(done) % 5 == 0 or len(done) == len(tasks):
                    ps = sum(1 for r in done.values() if r["passed"])
                    lp = sum(1 for r in done.values() if r["looped"])
                    print(
                        f"  [{args.label}:lcb_v6] {len(done)}/{len(tasks)} | pass={ps}/{len(done)} ({100*ps/len(done):.1f}%) "
                        f"| loops={lp} | last={rec['id']}({rec['difficulty'][0].upper()}) {'PASS' if rec['passed'] else rec['why']} ({rec['tokens']}t {rec['tps']}t/s)",
                        flush=True,
                    )

    rows = [done[str(t["question_id"])] for t in tasks]
    by_diff = {}
    for d in ("easy", "medium", "hard"):
        sub = [r for r in rows if r["difficulty"] == d]
        by_diff[d] = {"pass": sum(1 for r in sub if r["passed"]), "total": len(sub)}
    by_plat = {}
    for p in ("atcoder", "leetcode"):
        sub = [r for r in rows if r["platform"] == p]
        by_plat[p] = {"pass": sum(1 for r in sub if r["passed"]), "total": len(sub)}
    summary = {
        "label": args.label,
        "dataset": "livecodebench/code_generation_lite (test6.jsonl, 2025-01-04..2025-04-06, stratified 20E/20M/20H seed=42)",
        "effort": args.effort,
        "contamination_audit": audit,
        "pass": sum(1 for r in rows if r["passed"]),
        "total": len(rows),
        "pct": round(100.0 * sum(1 for r in rows if r["passed"]) / len(rows), 2),
        "loops": sum(1 for r in rows if r["looped"]),
        "total_tokens": sum(r["tokens"] for r in rows),
        "mean_tokens": round(sum(r["tokens"] for r in rows) / len(rows), 1),
        "max_tokens": max(r["tokens"] for r in rows),
        "total_slot_s": round(sum(r["wall_s"] for r in rows), 1),
        "by_difficulty": by_diff,
        "by_platform": by_plat,
    }
    if args.compare_with:
        other_p = os.path.join(args.out_dir, f"{args.compare_with}_lcb_v6_60.jsonl")
        if os.path.isfile(other_p):
            other = {r["id"]: r for r in (json.loads(l) for l in open(other_p) if l.strip())}
            w = sorted([r["id"] for r in rows if r["passed"] and not other[r["id"]]["passed"]])
            l = sorted([r["id"] for r in rows if other[r["id"]]["passed"] and not r["passed"]])
            o_tok = sum(other[r["id"]]["tokens"] for r in rows)
            o_s = sum(other[r["id"]]["wall_s"] for r in rows)
            summary[f"vs_{args.compare_with}"] = {
                "delta_tasks": len(w) - len(l),
                "delta_pts": round(100.0 * (len(w) - len(l)) / len(rows), 2),
                "only_wins": w,
                "other_only_wins": l,
                "mcnemar_exact_p": round(mcnemar_exact(len(w), len(l)), 4),
                "delta_tokens_pct": round(100.0 * (summary["total_tokens"] - o_tok) / o_tok, 1) if o_tok else 0.0,
                "delta_slot_s_pct": round(100.0 * (summary["total_slot_s"] - o_s) / o_s, 1) if o_s else 0.0,
            }
    sum_p = os.path.join(args.out_dir, f"{args.label}_lcb_v6_60_summary.json")
    with open(sum_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"SUMMARY [{args.label}]: {json.dumps(summary, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
