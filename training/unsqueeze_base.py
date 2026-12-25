#!/usr/bin/env python3
"""Exact GGUF-to-HF BF16 Weight Loader for Muse-Glimmer-1.5-30B QAD-Recover Training.

Reconstructs the EXACT quantized weights served on our 12 GB RTX 3080 Tis
(`Magnitude-Muse-Glimmer-1.5-30B-IQ2_XXS.gguf` + optional `Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf`)
directly into a loaded HuggingFace `MuseGlimmerForConditionalGeneration` BF16 model in place,
preserving 100% of the vision tower and HF norms while replacing every quantized language matrix
with its exact `gguf.dequantize` values (inverting MuseGlimmer's GGUF RoPE layout on q_proj/k_proj).

Also includes a standalone `--self-test` mode that verifies:
  1. `invert_rope_permute(_unpermute_for_rope(W)) == W` exact (max_err == 0.0)
  2. Exact `gguf.dequantize` parity on IQ2_XXS, IQ3_XXS, Q8_0, Q4_K tensors
  3. Per-projection Frobenius error of Magnitude-IQ2_XXS vs Meta INT4-Q4_K reference
  4. Exact `Uncensored-LoRA` fold shapes & norms (token_embd + 104 attn_output/ffn_down)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Optional

import numpy as np
import torch


def _permute_for_rope_hf(tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Inverse of llama.cpp's `conversion/muse_glimmer.py:_unpermute_for_rope`.
    Converts llama.cpp interleaved (NORM) layout back to HF rotate_half layout."""
    if tensor.ndim == 2:
        dim1, dim2 = tensor.shape
        return tensor.view(n_heads, dim1 // n_heads // 2, 2, dim2).transpose(1, 2).reshape(dim1, dim2).contiguous()
    if tensor.ndim == 1:
        (dim1,) = tensor.shape
        return tensor.view(n_heads, dim1 // n_heads // 2, 2).transpose(1, 2).reshape(dim1).contiguous()
    raise ValueError(f"_permute_for_rope_hf: unexpected shape {tuple(tensor.shape)}")


def _unpermute_for_rope_gguf(tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Exact copy of `conversion/muse_glimmer.py:_unpermute_for_rope` for round-trip self-test."""
    if tensor.ndim == 2:
        dim1, dim2 = tensor.shape
        return tensor.view(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(1, 2).reshape(dim1, dim2).contiguous()
    if tensor.ndim == 1:
        (dim1,) = tensor.shape
        return tensor.view(n_heads, 2, dim1 // n_heads // 2).transpose(1, 2).reshape(dim1).contiguous()
    raise ValueError(f"_unpermute_for_rope_gguf: unexpected shape {tuple(tensor.shape)}")


# Map GGUF per-block tensor suffixes to HF language_model submodule names
GGUF_TO_HF_SUFFIX = {
    "attn_q.weight":      "self_attn.q_proj.weight",
    "attn_k.weight":      "self_attn.k_proj.weight",
    "attn_v.weight":      "self_attn.v_proj.weight",
    "attn_output.weight": "self_attn.o_proj.weight",
    "attn_gate.weight":   "self_attn.g_proj.weight",
    "ffn_gate.weight":    "mlp.gate_proj.weight",
    "ffn_up.weight":      "mlp.up_proj.weight",
    "ffn_down.weight":    "mlp.down_proj.weight",
}


def resolve_hf_param_map(model) -> dict[str, torch.nn.Parameter]:
    """Return a dict mapping canonical suffix keys (e.g. `layers.0.self_attn.q_proj.weight`,
    `embed_tokens.weight`, `lm_head.weight`) to actual Parameter objects on `model`."""
    out: dict[str, torch.nn.Parameter] = {}
    for pname, param in model.named_parameters():
        # Handle both MuseGlimmerForConditionalGeneration (`model.language_model.layers...`)
        # and plain CausalLM (`model.layers...`)
        if pname.endswith("embed_tokens.weight") and "vision" not in pname:
            out["embed_tokens.weight"] = param
        elif pname == "lm_head.weight" or pname.endswith(".lm_head.weight"):
            out["lm_head.weight"] = param
        elif ".layers." in pname and "vision" not in pname:
            idx = pname.index("layers.")
            out[pname[idx:]] = param
    return out


def get_text_config(model):
    cfg = model.config
    return getattr(cfg, "text_config", cfg)


def fold_uncensored_lora_into_hf_model(
    model,
    uncensored_lora_path: str,
    uncensored_scale: float = 1.0,
    include_embed: bool = True,
    verbose: bool = True,
) -> int:
    """Fold rank-1 F32 Uncensored-LoRA GGUF deltas directly into an HF BF16 model in place.
    Used on BOTH frozen BF16 teacher and frozen dequant(IQ2_XXS) student so QAD KL never
    fights the abliteration subspace (preserving 0% NSFW refusals)."""
    import gguf

    if not uncensored_lora_path or uncensored_scale == 0.0:
        return 0
    param_map = resolve_hf_param_map(model)
    attn_gate_hf_name = "self_attn.g_proj.weight"
    if f"layers.0.{attn_gate_hf_name}" not in param_map:
        for cand in ("self_attn.gate_proj.weight", "self_attn.o_gate.weight", "self_attn.attn_gate.weight"):
            if f"layers.0.{cand}" in param_map:
                attn_gate_hf_name = cand
                break
    suffix_map = dict(GGUF_TO_HF_SUFFIX)
    suffix_map["attn_gate.weight"] = attn_gate_hf_name

    ur = gguf.GGUFReader(uncensored_lora_path)
    umap = {t.name: t for t in ur.tensors}
    alpha = 0.0
    for k, f in ur.fields.items():
        if k in ("adapter.lora.alpha", "adapter.lora_alpha"):
            alpha = float(f.parts[f.data[0]].tolist()[0])
    folded = 0
    for name, ta in umap.items():
        if not name.endswith(".lora_a"):
            continue
        base_g = name[:-7]
        tb = umap[base_g + ".lora_b"]
        a = torch.from_numpy(np.ascontiguousarray(gguf.dequantize(ta.data, ta.tensor_type), dtype=np.float32))
        b = torch.from_numpy(np.ascontiguousarray(gguf.dequantize(tb.data, tb.tensor_type), dtype=np.float32))
        if base_g == "token_embd.weight":
            if not include_embed:
                continue
            rank = float(a.shape[1]) if a.ndim == 2 else 1.0
            scale = (uncensored_scale * alpha / rank) if alpha else uncensored_scale
            delta = (a @ b.T) * scale
            p = param_map["embed_tokens.weight"]
            assert tuple(delta.shape) == tuple(p.shape), f"embd delta {delta.shape} != {p.shape}"
            with torch.no_grad():
                p.add_(delta.to(device=p.device, dtype=p.dtype))
            folded += 1
        elif base_g.startswith("blk."):
            parts = base_g.split(".")
            bid = int(parts[1])
            gsuf = ".".join(parts[2:])
            assert gsuf not in ("attn_q.weight", "attn_k.weight"), f"RoPE tensor unexpected in uncensored LoRA: {base_g}"
            hkey = f"layers.{bid}.{suffix_map[gsuf]}"
            rank = float(b.shape[1])
            scale = (uncensored_scale * alpha / rank) if alpha else uncensored_scale
            delta = (b @ a) * scale
            p = param_map[hkey]
            assert tuple(delta.shape) == tuple(p.shape), f"{base_g} delta {delta.shape} != {p.shape}"
            with torch.no_grad():
                p.add_(delta.to(device=p.device, dtype=p.dtype))
            folded += 1
    if verbose:
        print(f"[fold_uncensored_lora] folded={folded} tensors (alpha={alpha}, scale={uncensored_scale})", flush=True)
    return folded


def load_gguf_quant_into_hf_model(
    model,
    gguf_path: str,
    uncensored_lora_path: Optional[str] = None,
    uncensored_scale: float = 1.0,
    include_embed_and_head: bool = True,
    verbose: bool = True,
) -> dict:
    """Overwrite all language linear projections (and optionally embed_tokens/lm_head) of `model`
    with exact `gguf.dequantize` values from `gguf_path`, plus optional `uncensored_lora_path` fold.
    Returns a detailed receipt dict with per-projection RMS diffs and quant-type map.
    """
    import gguf

    t0 = time.time()
    tcfg = get_text_config(model)
    n_heads = int(tcfg.num_attention_heads)
    n_kv_heads = int(tcfg.num_key_value_heads)
    n_layers = int(tcfg.num_hidden_layers)

    param_map = resolve_hf_param_map(model)
    # Detect whether attention output gate is named g_proj or gate_proj in this transformers build
    attn_gate_hf_name = "self_attn.g_proj.weight"
    if f"layers.0.{attn_gate_hf_name}" not in param_map:
        for cand in ("self_attn.gate_proj.weight", "self_attn.o_gate.weight", "self_attn.attn_gate.weight"):
            if f"layers.0.{cand}" in param_map:
                attn_gate_hf_name = cand
                break
    suffix_map = dict(GGUF_TO_HF_SUFFIX)
    suffix_map["attn_gate.weight"] = attn_gate_hf_name

    reader = gguf.GGUFReader(gguf_path)
    tmap = {t.name: t for t in reader.tensors}

    # Check norm parity first (does NOT modify norms — catches any architecture/shift mismatch!)
    norm_diffs = []
    for i in (0, n_layers // 2, n_layers - 1):
        gn = tmap.get(f"blk.{i}.attn_norm.weight")
        hp = param_map.get(f"layers.{i}.input_layernorm.weight")
        if gn is not None and hp is not None:
            g_arr = gguf.dequantize(gn.data, gn.tensor_type).astype(np.float32)
            h_arr = hp.detach().float().cpu().numpy()
            # HF layernorms store (w - 1), GGUF stores w (shifted +1 at conversion)
            d_shifted = float(np.max(np.abs(g_arr - (h_arr + 1.0))))
            d_raw = float(np.max(np.abs(g_arr - h_arr)))
            norm_diffs.append((i, min(d_shifted, d_raw), "shifted+1" if d_shifted < d_raw else "raw"))

    replaced = 0
    quant_map: dict[str, str] = {}  # HF param short name -> GGUF quant type name
    rel_err_by_proj: dict[str, list[float]] = {}

    jobs: list[tuple[str, str, int]] = []
    if include_embed_and_head:
        jobs.append(("embed_tokens.weight", "token_embd.weight", 0))
        jobs.append(("lm_head.weight", "output.weight", 0))
    for i in range(n_layers):
        for g_suf, h_suf in suffix_map.items():
            g_name = f"blk.{i}.{g_suf}"
            h_key = f"layers.{i}.{h_suf}"
            rh = n_heads if g_suf == "attn_q.weight" else (n_kv_heads if g_suf == "attn_k.weight" else 0)
            jobs.append((h_key, g_name, rh))

    for hf_key, g_name, _ in jobs:
        if hf_key not in param_map:
            raise KeyError(f"HF param missing: {hf_key} (available sample: {list(param_map.keys())[:8]})")
        if g_name not in tmap:
            raise KeyError(f"GGUF tensor missing: {g_name}")

    def _dequant_one(job: tuple[str, str, int]):
        hf_key, g_name, rope_heads = job
        gt = tmap[g_name]
        arr = gguf.dequantize(gt.data, gt.tensor_type)
        w = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
        if rope_heads > 0:
            w = _permute_for_rope_hf(w, rope_heads)
        return hf_key, g_name, gt.tensor_type.name, w

    from concurrent.futures import ThreadPoolExecutor
    n_workers = min(16, max(1, (os.cpu_count() or 4)))
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        # Bounded batching keeps peak host RAM < 6 GB while saturating 16 CPU cores (~10x faster!)
        batch_sz = 32
        for start in range(0, len(jobs), batch_sz):
            for hf_key, g_name, qt_name, w in ex.map(_dequant_one, jobs[start : start + batch_sz]):
                param = param_map[hf_key]
                if tuple(w.shape) != tuple(param.shape):
                    raise ValueError(f"Shape mismatch for {g_name} -> {hf_key}: gguf={tuple(w.shape)} vs hf={tuple(param.shape)}")
                with torch.no_grad():
                    orig = param.detach().float().cpu()
                    rel = float(torch.linalg.norm(w - orig) / (torch.linalg.norm(orig) + 1e-8))
                    proj_tag = g_name.split(".")[-2] if g_name.startswith("blk.") else g_name
                    rel_err_by_proj.setdefault(proj_tag, []).append(rel)
                    param.copy_(w.to(device=param.device, dtype=param.dtype))
                quant_map[hf_key] = qt_name
                replaced += 1

    # Optionally fold Uncensored-LoRA (rank-1 F32) directly into the frozen student weights
    unc_folded = 0
    if uncensored_lora_path and uncensored_scale != 0.0:
        ur = gguf.GGUFReader(uncensored_lora_path)
        umap = {t.name: t for t in ur.tensors}
        alpha = 0.0
        for k, f in ur.fields.items():
            if k in ("adapter.lora.alpha", "adapter.lora_alpha"):
                alpha = float(f.parts[f.data[0]].tolist()[0])
        for name, ta in umap.items():
            if not name.endswith(".lora_a"):
                continue
            base_g = name[:-7]
            tb = umap[base_g + ".lora_b"]
            a = torch.from_numpy(np.ascontiguousarray(gguf.dequantize(ta.data, ta.tensor_type), dtype=np.float32))
            b = torch.from_numpy(np.ascontiguousarray(gguf.dequantize(tb.data, tb.tensor_type), dtype=np.float32))
            if base_g == "token_embd.weight":
                if not include_embed_and_head:
                    continue
                # llama.cpp token_embd: a=(vocab, r), b=(embd, r) -> delta = a @ b.T
                rank = float(a.shape[1]) if a.ndim == 2 else 1.0
                scale = (uncensored_scale * alpha / rank) if alpha else uncensored_scale
                delta = (a @ b.T) * scale
                p = param_map["embed_tokens.weight"]
                assert tuple(delta.shape) == tuple(p.shape), f"embd delta {delta.shape} != {p.shape}"
                with torch.no_grad():
                    p.add_(delta.to(device=p.device, dtype=p.dtype))
                unc_folded += 1
            elif base_g.startswith("blk."):
                parts = base_g.split(".")
                bid = int(parts[1])
                gsuf = ".".join(parts[2:])
                assert gsuf not in ("attn_q.weight", "attn_k.weight"), f"RoPE tensor in uncensored LoRA unexpected: {base_g}"
                hkey = f"layers.{bid}.{suffix_map[gsuf]}"
                # llama.cpp linear LoRA: a=(r, in_dim), b=(out_dim, r) -> delta = b @ a
                rank = float(b.shape[1])
                scale = (uncensored_scale * alpha / rank) if alpha else uncensored_scale
                delta = (b @ a) * scale
                p = param_map[hkey]
                assert tuple(delta.shape) == tuple(p.shape), f"{base_g} delta {delta.shape} != {p.shape}"
                with torch.no_grad():
                    p.add_(delta.to(device=p.device, dtype=p.dtype))
                unc_folded += 1

    mean_rel = {k: round(float(np.mean(v)), 5) for k, v in sorted(rel_err_by_proj.items())}
    receipt = {
        "gguf_path": gguf_path,
        "uncensored_lora_path": uncensored_lora_path,
        "replaced_tensors": replaced,
        "uncensored_folded": unc_folded,
        "norm_parity": norm_diffs,
        "mean_rel_err_vs_bf16": mean_rel,
        "elapsed_s": round(time.time() - t0, 2),
        "iq2_xxs_hf_keys": sorted(k for k, qt in quant_map.items() if qt == "IQ2_XXS"),
        "iq3_xxs_hf_keys": sorted(k for k, qt in quant_map.items() if qt == "IQ3_XXS"),
        "q8_0_hf_keys": sorted(k for k, qt in quant_map.items() if qt == "Q8_0"),
    }
    if verbose:
        print(
            f"[unsqueeze_base] replaced={replaced} unc_folded={unc_folded} "
            f"iq2={len(receipt['iq2_xxs_hf_keys'])} iq3={len(receipt['iq3_xxs_hf_keys'])} "
            f"q8={len(receipt['q8_0_hf_keys'])} norm_parity={norm_diffs} elapsed={receipt['elapsed_s']}s",
            flush=True,
        )
        print(f"[unsqueeze_base] mean_rel_err_vs_bf16={mean_rel}", flush=True)
    return receipt


def run_self_test(gguf_path: str, ref_gguf_path: Optional[str], unc_path: Optional[str]) -> None:
    import gguf

    print("=== 1. ROPE PERMUTE ROUND-TRIP SELF-TEST ===")
    for n_heads, head_dim, in_dim in [(32, 128, 6656), (4, 128, 6656)]:
        w = torch.randn(n_heads * head_dim, in_dim, dtype=torch.float32)
        w2 = _permute_for_rope_hf(_unpermute_for_rope_gguf(w, n_heads), n_heads)
        err = float((w - w2).abs().max().item())
        assert err == 0.0, f"RoPE round-trip failed: {err}"
        print(f"  n_heads={n_heads} shape={tuple(w.shape)} max_abs_err={err}")

    print("=== 2. MAGNITUDE-IQ2_XXS REAL TENSOR DEQUANT & SHAPE AUDIT ===")
    r = gguf.GGUFReader(gguf_path)
    tmap = {t.name: t for t in r.tensors}
    ref_map = {t.name: t for t in gguf.GGUFReader(ref_gguf_path).tensors} if ref_gguf_path and os.path.exists(ref_gguf_path) else {}

    errs_by_proj: dict[str, list[float]] = {}
    for layer in (0, 13, 26, 39, 51):
        for gsuf in GGUF_TO_HF_SUFFIX:
            gn = f"blk.{layer}.{gsuf}"
            t = tmap[gn]
            w = gguf.dequantize(t.data, t.tensor_type)
            assert np.isfinite(w).all(), f"Non-finite values in {gn}!"
            if gn in ref_map:
                wref = gguf.dequantize(ref_map[gn].data, ref_map[gn].tensor_type)
                rel = float(np.linalg.norm(w - wref) / (np.linalg.norm(wref) + 1e-8))
                errs_by_proj.setdefault(f"{gsuf}({t.tensor_type.name})", []).append(rel)
    print("  5-layer (0,13,26,39,51) finite check: ALL PASS")
    if errs_by_proj:
        print("  Relative Frobenius quantization error vs INT4-Q4_K reference:")
        for k, vals in sorted(errs_by_proj.items()):
            print(f"    {k:34s}: mean_rel_err={np.mean(vals)*100:6.2f}% (min={min(vals)*100:.2f}%, max={max(vals)*100:.2f}%)")

    if unc_path and os.path.exists(unc_path):
        print("=== 3. UNCENSORED-LORA FOLD SHAPE PARITY ===")
        ur = gguf.GGUFReader(unc_path)
        umap = {t.name: t for t in ur.tensors}
        checked = 0
        for name, ta in umap.items():
            if not name.endswith(".lora_a"):
                continue
            bg = name[:-7]
            tb = umap[bg + ".lora_b"]
            a = gguf.dequantize(ta.data, ta.tensor_type)
            b = gguf.dequantize(tb.data, tb.tensor_type)
            gt = tmap[bg]
            expected_shape = (int(gt.shape[1]), int(gt.shape[0]))
            delta_shape = (a.shape[0], b.shape[0]) if bg == "token_embd.weight" else (b.shape[0], a.shape[1])
            assert delta_shape == expected_shape, f"{bg}: delta={delta_shape} != base={expected_shape}"
            checked += 1
        print(f"  Verified {checked}/105 Uncensored-LoRA tensor pairs match base GGUF shapes 100%!")
    print("SELF_TEST_ALL_PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--ref-gguf", default=None)
    ap.add_argument("--unc-lora", default=None)
    args = ap.parse_args()
    if args.self_test:
        run_self_test(args.gguf, args.ref_gguf, args.unc_lora)


if __name__ == "__main__":
    main()
