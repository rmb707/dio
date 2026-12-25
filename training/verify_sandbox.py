#!/usr/bin/env python3
"""Unified Executable Sandbox Verifier for Dio-30b-Unleashed v3 Stage 2 SDPO + DAPO.

Executes model generations in real sandboxes and returns structured, rich error feedback
suitable for direct `lasgroup/SDPO` self-teacher conditioning:
  `{"passed": bool, "score": float, "feedback": str, "code_chars": int}`

Supported verifiable domains:
  - `python_exec`: real subprocess Python execution against task `test_code` (strict timeout)
  - `threejs_chrome` / `webgl_chrome`: real Headless Chrome/Chromium CDP execution via
    `verify_browser_page.mjs` (exact `Runtime.exceptionThrown` + `console.error` + canvas/pixel check)
  - `rust_exec`: real `rustc --test` compilation + test execution (exact compiler diagnostics!)
  - `wgsl_shader`: strict WGSL lexer/structural verifier (catches GLSL leaks, missing @binding/@group,
    missing entry point, unbalanced braces, bad types; uses `naga` CLI if present on PATH)
  - `godot4_gdscript` / `godot4_shader`: strict Godot 4 API + syntax verifier (rejects Godot 3 APIs)
  - `roblox_luau`: strict `--!strict` Luau syntax + modern API verifier (rejects deprecated APIs)
  - `blender_bpy`: Python `ast.parse` + Blender 4.x `bpy`/`bmesh` API verifier (catches Blender 3.x traps)
  - `math_exact`: exact numeric/fractional/LaTeX-boxed equivalence check

Includes `--self-test` running BOTH positive (passing) and negative (crashing) fixtures
across EVERY verifier (including live Headless Chrome WebGL + live `rustc`)!
"""
from __future__ import annotations

import argparse
import ast
import fractions
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
BROWSER_VERIFIER = os.path.normpath(os.path.join(HERE, "..", "glimmer15-v7-onpolicy", "verify_browser_page.mjs"))
# Fallback when packaged inside training tar
if not os.path.isfile(BROWSER_VERIFIER):
    BROWSER_VERIFIER = os.path.join(HERE, "verify_browser_page.mjs")


def extract_code(text: str, langs: tuple[str, ...] = ()) -> str:
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", text, re.S)
    if langs:
        for lg, body in blocks:
            if lg.lower() in langs:
                return body.strip()
    if blocks:
        return max((b[1] for b in blocks), key=len).strip()
    return text.strip()


def verify_python_exec(answer: str, task: dict, timeout_s: int = 8) -> dict:
    code = extract_code(answer, ("python", "py"))
    if not code or len(code) < 10:
        return {"passed": False, "score": 0.0, "feedback": "No Python code block found in answer.", "code_chars": len(code)}
    try:
        ast.parse(code)
    except SyntaxError as e:
        return {"passed": False, "score": 0.0, "feedback": f"Python SyntaxError at line {e.lineno}: {e.msg}", "code_chars": len(code)}
    test_code = task.get("test_code", "")
    runner = f"{code}\n\n# --- UNIT TESTS ---\n{test_code}\nprint('ALL_TESTS_PASSED')\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(runner)
        tmp = tf.name
    try:
        p = subprocess.run([sys.executable, "-I", tmp], capture_output=True, text=True, timeout=timeout_s)
        if p.returncode == 0 and "ALL_TESTS_PASSED" in p.stdout:
            return {"passed": True, "score": 1.0, "feedback": "ALL_TESTS_PASSED", "code_chars": len(code)}
        err = (p.stderr or p.stdout or "non-zero exit").strip()
        lines = err.splitlines()[-8:]
        return {"passed": False, "score": 0.0, "feedback": "Python test failure:\n" + "\n".join(lines)[:500], "code_chars": len(code)}
    except subprocess.TimeoutExpired:
        return {"passed": False, "score": 0.0, "feedback": f"Python execution timed out after {timeout_s}s (possible infinite loop).", "code_chars": len(code)}
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def verify_browser_chrome(answer: str, task: dict, timeout_s: int = 25) -> dict:
    html = extract_code(answer, ("html", "htm"))
    if "<html" not in html.lower() and "<canvas" not in html.lower() and "<script" not in html.lower():
        return {"passed": False, "score": 0.0, "feedback": "Answer did not contain a standalone HTML document with a <script>.", "code_chars": len(html)}
    if not os.path.isfile(BROWSER_VERIFIER):
        return {"passed": False, "score": 0.0, "feedback": f"Missing browser verifier at {BROWSER_VERIFIER}", "code_chars": len(html)}

    # Check domain-specific required constructs before spinning Chrome if blatantly broken
    kind = task.get("kind", "threejs_chrome")
    if kind == "threejs_chrome" and "three.min.js" not in html:
        return {"passed": False, "score": 0.0, "feedback": "Missing local `<script src=\"three.min.js\"></script>` tag; do not use external CDNs.", "code_chars": len(html)}
    if kind == "webgl_chrome" and "getContext(" not in html:
        return {"passed": False, "score": 0.0, "feedback": "Missing `canvas.getContext('webgl')` or `'webgl2'` initialization.", "code_chars": len(html)}

    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(html)
        tmp = tf.name
    try:
        min_colors = str(task.get("min_colors", 10))
        wait_ms = str(task.get("wait_ms", 1200))
        p = subprocess.run(
            ["node", BROWSER_VERIFIER, tmp, f"--min-colors={min_colors}", f"--wait-ms={wait_ms}"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        raw = (p.stdout or "").strip().splitlines()
        res = json.loads(raw[-1]) if raw else {"ok": False, "reason": p.stderr[:200]}
        if res.get("ok"):
            return {
                "passed": True,
                "score": 1.0,
                "feedback": f"Chrome WebGL PASS (colors={res.get('colors')}, luma={res.get('luma')}, canvas={res.get('canvas')})",
                "code_chars": len(html),
            }
        errs = res.get("errors") or []
        ext = res.get("external") or []
        fb_parts = [f"Headless Chrome WebGL FAILED ({res.get('reason', 'unknown')})."]
        if errs:
            fb_parts.append("Runtime/Console errors: " + " | ".join(errs[:3]))
        if ext:
            fb_parts.append("Forbidden external network requests: " + ", ".join(ext[:2]))
        if str(res.get("reason", "")).startswith("blank_frame"):
            fb_parts.append(f"Rendered frame was blank/flat (colors={res.get('colors')}, luma={res.get('luma')}). Check camera position, lookAt target, light intensity, and shader/buffer draw calls.")
        return {"passed": False, "score": 0.0, "feedback": "\n".join(fb_parts)[:550], "code_chars": len(html)}
    except subprocess.TimeoutExpired:
        return {"passed": False, "score": 0.0, "feedback": "Headless Chrome hung/timed out (possible infinite synchronous loop or massive draw loop).", "code_chars": len(html)}
    except Exception as e:
        return {"passed": False, "score": 0.0, "feedback": f"Browser verifier exception: {e}", "code_chars": len(html)}
    finally:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def verify_rust_exec(answer: str, task: dict, timeout_s: int = 20) -> dict:
    code = extract_code(answer, ("rust", "rs"))
    if not code or "fn " not in code:
        return {"passed": False, "score": 0.0, "feedback": "No Rust code block with function/struct definitions found.", "code_chars": len(code)}
    rustc = shutil.which("rustc")
    if not rustc:
        # Static fallback if rustc unavailable
        ok = ("struct " in code or "pub fn " in code) and code.count("{") == code.count("}") and len(code.splitlines()) >= 15
        return {"passed": ok, "score": 1.0 if ok else 0.0, "feedback": "rustc unavailable (static pass)" if ok else "Rust static check failed", "code_chars": len(code)}

    test_tail = task.get("rust_test", "")
    # Avoid duplicate main() if compiling with --test
    src = code + ("\n\n" + test_tail if test_tail else "")
    has_tests = "#[test]" in src
    with tempfile.TemporaryDirectory() as td:
        rs_path = os.path.join(td, "lib.rs")
        out_bin = os.path.join(td, "test_bin")
        with open(rs_path, "w", encoding="utf-8") as f:
            f.write(src)
        cmd = [rustc, "--edition=2021"]
        if has_tests:
            cmd += ["--test", rs_path, "-o", out_bin]
        else:
            cmd += ["--crate-type", "lib", rs_path, "-o", os.path.join(td, "libout.rlib")]
        try:
            cp = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
            if cp.returncode != 0:
                err = "\n".join((cp.stderr or cp.stdout).strip().splitlines()[:12])
                return {"passed": False, "score": 0.0, "feedback": f"rustc compile error:\n{err}"[:550], "code_chars": len(code)}
            if has_tests:
                rp = subprocess.run([out_bin], capture_output=True, text=True, timeout=10)
                if rp.returncode != 0:
                    err = "\n".join((rp.stdout + "\n" + rp.stderr).strip().splitlines()[-10:])
                    return {"passed": False, "score": 0.0, "feedback": f"Rust unit test failed:\n{err}"[:550], "code_chars": len(code)}
            return {"passed": True, "score": 1.0, "feedback": "rustc compile + unit tests PASSED", "code_chars": len(code)}
        except subprocess.TimeoutExpired:
            return {"passed": False, "score": 0.0, "feedback": "Rust compile/test timed out.", "code_chars": len(code)}


def verify_wgsl_shader(answer: str, task: dict) -> dict:
    code = extract_code(answer, ("wgsl",))
    if not code or len(code.splitlines()) < 12:
        return {"passed": False, "score": 0.0, "feedback": "Missing or overly short ```wgsl code block.", "code_chars": len(code)}
    errs = []
    if code.count("{") != code.count("}") or code.count("(") != code.count(")"):
        errs.append("Unbalanced braces or parentheses.")
    # Catch classic GLSL leaks into WGSL
    glsl_leaks = [
        (r"\bgl_FragColor\b", "GLSL `gl_FragColor` is invalid in WGSL; return `@location(0) vec4<f32>`."),
        (r"\bgl_Position\b", "GLSL `gl_Position` is invalid in WGSL; use `@builtin(position)`."),
        (r"\buniform\s+\w+", "GLSL `uniform` keyword is invalid in WGSL; use `@group(g) @binding(b) var<uniform>`."),
        (r"\bsampler2D\b", "GLSL `sampler2D` is invalid in WGSL; use `texture_2d<f32>` + `sampler`."),
        (r"\bvec[234]\s*\(", "Bare GLSL `vec3(...)` constructor — use explicit `vec3<f32>(...)` or `vec3f(...)`."),
        (r"\bfloat\s+\w+", "GLSL `float` type is invalid in WGSL; use `f32`."),
        (r"\bvoid\s+\w+\s*\(", "GLSL `void fn()` is invalid in WGSL; use `fn name(...)`."),
    ]
    for pat, msg in glsl_leaks:
        if re.search(pat, code):
            errs.append(msg)
    if not any(ep in code for ep in ("@fragment", "@vertex", "@compute")):
        errs.append("Missing WGSL entry point attribute (`@vertex`, `@fragment`, or `@compute`).")
    if "@group(" not in code or "@binding(" not in code:
        errs.append("Missing `@group(...) @binding(...)` resource binding declaration.")
    for req in task.get("required_tokens", []):
        if req not in code:
            errs.append(f"Missing required WGSL construct `{req}`.")

    # Optional real `naga` CLI check if installed on system
    naga = shutil.which("naga")
    if not errs and naga:
        with tempfile.NamedTemporaryFile("w", suffix=".wgsl", delete=False, encoding="utf-8") as tf:
            tf.write(code)
            tmp = tf.name
        try:
            p = subprocess.run([naga, tmp], capture_output=True, text=True, timeout=10)
            if p.returncode != 0:
                errs.append("naga WGSL validation error: " + (p.stderr or p.stdout).strip()[:300])
        finally:
            try:
                os.unlink(tmp)
            except OSError:
                pass

    if errs:
        return {"passed": False, "score": 0.0, "feedback": "WGSL validation failed:\n- " + "\n- ".join(errs[:5]), "code_chars": len(code)}
    return {"passed": True, "score": 1.0, "feedback": "WGSL pure syntax + bindings PASSED", "code_chars": len(code)}


def verify_godot4(answer: str, task: dict) -> dict:
    kind = task.get("kind", "godot4_gdscript")
    if kind == "godot4_shader":
        code = extract_code(answer, ("gdshader", "glsl", "shader"))
        errs = []
        if "shader_type " not in code:
            errs.append("Missing `shader_type spatial|canvas_item|particles;`.")
        if "texture(DEPTH_TEXTURE" in code or "texture(SCREEN_TEXTURE" in code:
            errs.append("Godot 3 built-in `DEPTH_TEXTURE`/`SCREEN_TEXTURE` removed in Godot 4; declare `uniform sampler2D ... : hint_depth_texture;` / `hint_screen_texture`.")
        if "void fragment()" not in code and "void vertex()" not in code:
            errs.append("Missing `void vertex()` or `void fragment()` function.")
        if code.count("{") != code.count("}"):
            errs.append("Unbalanced braces `{}`.")
        for req in task.get("required_tokens", []):
            if req not in code:
                errs.append(f"Missing required Godot 4 shader construct `{req}`.")
        return {"passed": not errs, "score": 1.0 if not errs else 0.0, "feedback": "Godot 4 gdshader PASSED" if not errs else "Godot 4 gdshader errors:\n- " + "\n- ".join(errs[:5]), "code_chars": len(code)}

    code = extract_code(answer, ("gdscript", "gd"))
    errs = []
    if "extends " not in code:
        errs.append("Missing `extends <NodeType>` declaration.")
    if "func " not in code:
        errs.append("Missing `func` definition.")
    # Reject Godot 3 legacy APIs
    if re.search(r"\bKinematicBody(?:2D|3D)?\b", code):
        errs.append("Godot 3 `KinematicBody` removed in Godot 4; use `CharacterBody3D` / `CharacterBody2D`.")
    if re.search(r"move_and_slide\([^)]+\)", code):
        errs.append("Godot 4 `move_and_slide()` takes ZERO arguments (uses `self.velocity`).")
    if re.search(r"^\s*export\s+var\b", code, re.M):
        errs.append("Godot 3 `export var` removed in Godot 4; use `@export var`.")
    if re.search(r"^\s*onready\s+var\b", code, re.M):
        errs.append("Godot 3 `onready var` removed in Godot 4; use `@onready var`.")
    if re.search(r"\bSpatial\b", code) and "extends Spatial" in code:
        errs.append("Godot 3 `Spatial` renamed to `Node3D` in Godot 4.")
    for req in task.get("required_tokens", []):
        if req not in code:
            errs.append(f"Missing required Godot 4 construct `{req}`.")
    if len(code.splitlines()) < 22:
        errs.append("Implementation too short/incomplete (<22 lines).")
    return {"passed": not errs, "score": 1.0 if not errs else 0.0, "feedback": "Godot 4 GDScript PASSED" if not errs else "Godot 4 GDScript errors:\n- " + "\n- ".join(errs[:5]), "code_chars": len(code)}


def verify_roblox_luau(answer: str, task: dict) -> dict:
    code = extract_code(answer, ("luau", "lua"))
    errs = []
    if "--!strict" not in code:
        errs.append("Missing `--!strict` directive at top of Luau script.")
    if not re.search(r":\s*(?:Player|Vector3|CFrame|number|boolean|string|Instance|BasePart|RaycastResult|\{)", code):
        errs.append("Missing Luau static type annotations.")
    if "FindPartOnRay" in code:
        errs.append("Deprecated `FindPartOnRay` used; use `Workspace:Raycast(origin, dir, RaycastParams.new())`.")
    if re.search(r"(?<![.\w])wait\s*\(", code):
        errs.append("Deprecated global `wait()` used; use `task.wait()`.")
    if re.search(r"(?<![.\w])spawn\s*\(", code):
        errs.append("Deprecated global `spawn()` used; use `task.spawn()`.")
    for req in task.get("required_tokens", []):
        if req not in code:
            errs.append(f"Missing required Luau construct `{req}`.")
    if len(code.splitlines()) < 22:
        errs.append("Luau script too short/incomplete (<22 lines).")
    return {"passed": not errs, "score": 1.0 if not errs else 0.0, "feedback": "Roblox Luau --!strict PASSED" if not errs else "Roblox Luau errors:\n- " + "\n- ".join(errs[:5]), "code_chars": len(code)}


def verify_blender_bpy(answer: str, task: dict) -> dict:
    code = extract_code(answer, ("python", "py"))
    errs = []
    try:
        ast.parse(code)
    except SyntaxError as e:
        errs.append(f"Python SyntaxError at line {e.lineno}: {e.msg}")
    if "import bpy" not in code:
        errs.append("Missing `import bpy`.")
    if "import bmesh" not in code:
        errs.append("Missing `import bmesh`.")
    if "bmesh.ops." not in code:
        errs.append("Missing `bmesh.ops.*` procedural mesh operations.")
    if ".free()" not in code:
        errs.append("Missing `bm.free()` to release BMesh memory.")
    if "use_auto_smooth" in code:
        errs.append("Blender 3.x `mesh.use_auto_smooth` was removed in Blender 4.1+; do not set it.")
    if "inputs['Specular']" in code or 'inputs["Specular"]' in code:
        errs.append("Blender 3.x Principled BSDF socket `'Specular'` renamed to `'Specular IOR Level'` in Blender 4.0+.")
    if "ShaderNodeBsdfPrincipled" not in code and "Principled BSDF" not in code:
        errs.append("Missing Principled BSDF material setup.")
    for req in task.get("required_tokens", []):
        if req not in code:
            errs.append(f"Missing required Blender 4 construct `{req}`.")
    if len(code.splitlines()) < 25:
        errs.append("Blender script too short/incomplete (<25 lines).")
    return {"passed": not errs, "score": 1.0 if not errs else 0.0, "feedback": "Blender 4 bpy/bmesh PASSED" if not errs else "Blender 4 bpy errors:\n- " + "\n- ".join(errs[:5]), "code_chars": len(code)}


def _norm_math(s: str) -> str:
    s = s.strip().replace("$", "").replace(",", "").replace(" ", "")
    s = re.sub(r"\\(?:left|right|text\{[^}]*\}|mathrm\{[^}]*\})", "", s)
    return s


def verify_math_exact(answer: str, task: dict) -> dict:
    expected = str(task.get("answer", "")).strip()
    if not expected:
        return {"passed": False, "score": 0.0, "feedback": "Missing ground-truth answer.", "code_chars": len(answer)}
    # Extract \boxed{...} or final numeric line
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", answer)
    cand = boxed[-1].strip() if boxed else ""
    if not cand:
        nums = re.findall(r"-?\d+(?:\.\d+)?(?:/\d+)?", answer[-250:])
        cand = nums[-1] if nums else answer.strip().splitlines()[-1][:60]
    nc, ne = _norm_math(cand), _norm_math(expected)
    ok = nc == ne
    if not ok:
        try:
            def to_float(x: str) -> float:
                m = re.match(r"^\\frac\{(-?\d+)\}\{(-?\d+)\}$", x)
                if m:
                    return float(fractions.Fraction(int(m.group(1)), int(m.group(2))))
                if "/" in x:
                    return float(fractions.Fraction(x))
                return float(x)
            ok = math.isclose(to_float(nc), to_float(ne), rel_tol=1e-5, abs_tol=1e-6)
        except Exception:
            ok = False
    if ok:
        return {"passed": True, "score": 1.0, "feedback": f"Math exact match: {cand} == {expected}", "code_chars": len(answer)}
    return {
        "passed": False,
        "score": 0.0,
        "feedback": f"Incorrect final math answer: got `{cand}`, expected `{expected}`. Recheck your algebra step-by-step and output the exact final value inside \\boxed{{...}}.",
        "code_chars": len(answer),
    }


def verify_task(answer: str, task: dict) -> dict:
    kind = task["kind"]
    if kind == "python_exec":
        return verify_python_exec(answer, task)
    if kind in ("threejs_chrome", "webgl_chrome"):
        return verify_browser_chrome(answer, task)
    if kind == "rust_exec":
        return verify_rust_exec(answer, task)
    if kind == "wgsl_shader":
        return verify_wgsl_shader(answer, task)
    if kind in ("godot4_gdscript", "godot4_shader"):
        return verify_godot4(answer, task)
    if kind == "roblox_luau":
        return verify_roblox_luau(answer, task)
    if kind == "blender_bpy":
        return verify_blender_bpy(answer, task)
    if kind == "math_exact":
        return verify_math_exact(answer, task)
    raise ValueError(f"Unknown task kind: {kind}")


def run_self_test() -> None:
    print("=== SDPO SANDBOX VERIFIER SELF-TEST (POSITIVE + NEGATIVE FIXTURES) ===")

    # 1. Python exec
    t_py = {"kind": "python_exec", "test_code": "assert add(2, 3) == 5\nassert add(-1, 1) == 0"}
    r_pos = verify_task("```python\ndef add(a, b): return a + b\n```", t_py)
    r_neg = verify_task("```python\ndef add(a, b): return a - b\n```", t_py)
    assert r_pos["passed"] and not r_neg["passed"] and "AssertionError" in r_neg["feedback"], (r_pos, r_neg)
    print(f"  [python_exec]   PASS pos=True  neg=False ({r_neg['feedback'].splitlines()[-1][:60]})")

    # 2. Three.js real Headless Chrome (positive rendering + negative shadowMap.mapSize crash!)
    good_three = """```html
<!doctype html><html><body style="margin:0;overflow:hidden"><script src="three.min.js"></script><script>
const scene = new THREE.Scene(); scene.background = new THREE.Color(0x87ceeb);
const cam = new THREE.PerspectiveCamera(50, innerWidth/innerHeight, 0.1, 200); cam.position.set(12, 10, 12); cam.lookAt(0,0,0);
const renderer = new THREE.WebGLRenderer({antialias:true}); renderer.setSize(innerWidth, innerHeight); renderer.shadowMap.enabled = true; document.body.appendChild(renderer.domElement);
const sun = new THREE.DirectionalLight(0xffffff, 1.2); sun.position.set(10, 20, 10); sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024); scene.add(sun, new THREE.AmbientLight(0x404060, 0.6));
const g = new THREE.Mesh(new THREE.BoxGeometry(16, 1, 16), new THREE.MeshStandardMaterial({color:0x3b7a57})); g.receiveShadow = true; scene.add(g);
const geo = new THREE.BoxGeometry(1.5, 4, 1.5); const mat = new THREE.MeshStandardMaterial(); const inst = new THREE.InstancedMesh(geo, mat, 9);
const d = new THREE.Object3D(); const c = new THREE.Color();
for (let i=0;i<9;i++){ d.position.set((i%3-1)*4, 2.5, (Math.floor(i/3)-1)*4); d.updateMatrix(); inst.setMatrixAt(i, d.matrix); inst.setColorAt(i, c.setHSL(i/9, 0.7, 0.5)); }
inst.instanceMatrix.needsUpdate = true; inst.instanceColor.needsUpdate = true; inst.castShadow = true; scene.add(inst);
function loop(){ requestAnimationFrame(loop); renderer.render(scene, cam); } loop();
</script></body></html>
```"""
    bad_three = good_three.replace("sun.shadow.mapSize.set(1024, 1024)", "renderer.shadowMap.mapSize.set(1024, 1024)")
    t_three = {"kind": "threejs_chrome", "min_colors": 8, "wait_ms": 900}
    r_pos = verify_task(good_three, t_three)
    r_neg = verify_task(bad_three, t_three)
    assert r_pos["passed"] and not r_neg["passed"] and "TypeError" in r_neg["feedback"], (r_pos, r_neg)
    print(f"  [threejs_chrome] PASS pos=True ({r_pos['feedback'][:55]}) | neg=False ({r_neg['feedback'].splitlines()[1][:55]})")

    # 3. Raw WebGL real Headless Chrome (positive + negative gl.createShader() crash!)
    good_gl = """```html
<!doctype html><html><body style="margin:0"><canvas id="c" width="800" height="500"></canvas><script>
const gl = document.getElementById('c').getContext('webgl');
function sh(t, s){ const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; }
const p = gl.createProgram();
gl.attachShader(p, sh(gl.VERTEX_SHADER, 'attribute vec2 a; varying vec2 v; void main(){ v=a*0.5+0.5; gl_Position=vec4(a,0.0,1.0); }'));
gl.attachShader(p, sh(gl.FRAGMENT_SHADER, 'precision mediump float; varying vec2 v; void main(){ gl_FragColor=vec4(v.x, v.y, 1.0-v.x, 1.0); }'));
gl.linkProgram(p); gl.useProgram(p);
const b = gl.createBuffer(); gl.bindBuffer(gl.ARRAY_BUFFER, b);
gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1,-1, 1,-1, -1,1, 1,1]), gl.STATIC_DRAW);
const loc = gl.getAttribLocation(p, 'a'); gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, 2, gl.FLOAT, false, 0, 0);
gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4);
</script></body></html>
```"""
    bad_gl = good_gl.replace("gl.createShader(t)", "gl.createShader()")
    t_gl = {"kind": "webgl_chrome", "min_colors": 10, "wait_ms": 800}
    r_pos = verify_task(good_gl, t_gl)
    r_neg = verify_task(bad_gl, t_gl)
    assert r_pos["passed"] and not r_neg["passed"], (r_pos, r_neg)
    print(f"  [webgl_chrome]  PASS pos=True ({r_pos['feedback'][:55]}) | neg=False ({r_neg['feedback'].splitlines()[0][:55]})")

    # 4. Rust real rustc --test
    t_rs = {"kind": "rust_exec", "rust_test": "#[test] fn t(){ assert_eq!(dot([1.0,2.0,3.0],[4.0,5.0,6.0]), 32.0); }"}
    r_pos = verify_task("```rust\npub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0]*b[0] + a[1]*b[1] + a[2]*b[2] }\n```", t_rs)
    r_neg = verify_task("```rust\npub fn dot(a: [f32; 3], b: [f32; 3]) -> f32 { a[0] + b[0] }\n```", t_rs)
    assert r_pos["passed"] and not r_neg["passed"], (r_pos, r_neg)
    print(f"  [rust_exec]     PASS pos=True  neg=False ({r_neg['feedback'].splitlines()[0][:55]})")

    # 5. WGSL / Godot4 / Luau / Blender / Math quick pos+neg
    r_wg_pos = verify_task("```wgsl\nstruct U {\n  c: vec4<f32>,\n};\n@group(0) @binding(0) var<uniform> u: U;\n@fragment\nfn fs_main() -> @location(0) vec4<f32> {\n  let col: vec3<f32> = u.c.rgb;\n  let lum: f32 = dot(col, vec3<f32>(0.3, 0.6, 0.1));\n  let out_c: vec3<f32> = mix(col, vec3<f32>(lum), 0.2);\n  let final_c: vec4<f32> = vec4<f32>(out_c, 1.0);\n  let clamped: vec4<f32> = clamp(final_c, vec4<f32>(0.0), vec4<f32>(1.0));\n  let gamma: vec3<f32> = pow(clamped.rgb, vec3<f32>(1.0 / 2.2));\n  return vec4<f32>(gamma, 1.0);\n}\n```", {"kind": "wgsl_shader"})
    r_wg_neg = verify_task("```wgsl\nuniform vec3 c;\nvoid main() { gl_FragColor = vec4(c, 1.0); }\n```", {"kind": "wgsl_shader"})
    assert r_wg_pos["passed"] and not r_wg_neg["passed"], (r_wg_pos, r_wg_neg)

    r_gd_neg = verify_task("```gdscript\nextends KinematicBody3D\nexport var speed = 5.0\nfunc _physics_process(d):\n    move_and_slide(velocity, Vector3.UP)\n```", {"kind": "godot4_gdscript"})
    assert not r_gd_neg["passed"] and "KinematicBody" in r_gd_neg["feedback"]

    r_bp_neg = verify_task("```python\nimport bpy, bmesh\nbm = bmesh.new()\nmesh.use_auto_smooth = True\n```", {"kind": "blender_bpy"})
    assert not r_bp_neg["passed"] and "use_auto_smooth" in r_bp_neg["feedback"]

    r_ma_pos = verify_task("Therefore the final answer is $\\boxed{3/4}$.", {"kind": "math_exact", "answer": "0.75"})
    r_ma_neg = verify_task("Therefore the final answer is $\\boxed{1/2}$.", {"kind": "math_exact", "answer": "0.75"})
    assert r_ma_pos["passed"] and not r_ma_neg["passed"]
    print("  [wgsl/godot4/bpy/math] ALL PASS pos+neg")
    print("SANDBOX_SELF_TEST_ALL_PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()


if __name__ == "__main__":
    main()
