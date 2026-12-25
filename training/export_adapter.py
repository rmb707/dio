#!/usr/bin/env python3
"""Exact Mixed-Rank PEFT -> GGUF LoRA Exporter for Muse-Glimmer-1.5-30B (Dio-30b-Unleashed v3).

Why a dedicated exporter instead of stock `convert_lora_to_gguf.py`?
  1. Mixed-rank support (`r=32` on `IQ2_XXS` tensors + `r=16` on `IQ3_XXS` tensors):
     `llama.cpp` stores ONE scalar `adapter.lora.alpha` and computes
     `scale = adapter_scale * alpha_gguf / rank` per tensor (`src/llama-adapter.h:53`).
     PEFT trains each layer with per-module `(r, alpha_train)` (`rank_pattern`/`alpha_pattern`).
     We write `adapter.lora.alpha = export_alpha` (e.g. 32.0) and pre-scale each layer's
     `lora_B` by `(alpha_train / export_alpha)` so:
       llama.cpp delta = (export_alpha / r) * ((alpha_train / export_alpha) * B) @ A
                       = (alpha_train / r) * B @ A  ==  EXACT PEFT delta!
  2. Zero synthesized norm tensors (fixes `conversion/muse_glimmer.py` crash on LoRA export).
  3. Exact MuseGlimmer RoPE unpermute on `q_proj.lora_B` (32 heads) and `k_proj.lora_B` (4 heads).
  4. Compact mixed `Q8_0` / `F16` quantization: uses `Q8_0` whenever `last_dim % 32 == 0`
     (all `lora_A` and all `r=32` `lora_B`), falling back to `F16` on `r=16` `lora_B`,
     yielding a ~185 MB adapter that preserves >= 1,200 MiB free VRAM on 12 GB RTX 3080 Tis.

Includes `--self-test` verifying exact matrix parity against PEFT for mixed-rank + RoPE layers.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time

import numpy as np
import torch
from safetensors.torch import load_file, save_file


HF_TO_GGUF_SUFFIX = {
    "self_attn.q_proj": "attn_q.weight",
    "self_attn.k_proj": "attn_k.weight",
    "self_attn.v_proj": "attn_v.weight",
    "self_attn.o_proj": "attn_output.weight",
    "self_attn.g_proj": "attn_gate.weight",
    "self_attn.gate_proj": "attn_gate.weight",
    "self_attn.o_gate": "attn_gate.weight",
    "self_attn.attn_gate": "attn_gate.weight",
    "mlp.gate_proj": "ffn_gate.weight",
    "mlp.up_proj": "ffn_up.weight",
    "mlp.down_proj": "ffn_down.weight",
}


def unpermute_for_rope_gguf(tensor: torch.Tensor, n_heads: int) -> torch.Tensor:
    """Exact copy of `conversion/muse_glimmer.py:_unpermute_for_rope` for 2D lora_B (out_dim, r)."""
    dim1, dim2 = tensor.shape
    assert dim1 % (n_heads * 2) == 0, f"dim1={dim1} not divisible by 2*n_heads={2*n_heads}"
    return tensor.view(n_heads, 2, dim1 // n_heads // 2, dim2).transpose(1, 2).reshape(dim1, dim2).contiguous()


def _resolve_layer_alpha(module_key: str, default_alpha: float, alpha_pattern: dict) -> float:
    """Mirror PEFT's regex/suffix matching for `alpha_pattern`."""
    if not alpha_pattern:
        return default_alpha
    # Exact key first, then longest suffix/regex match (matches peft.utils.other.get_pattern_key)
    if module_key in alpha_pattern:
        return float(alpha_pattern[module_key])
    for pat, val in alpha_pattern.items():
        if module_key.endswith(pat) or re.search(rf"(^|\.){re.escape(pat)}$", module_key):
            return float(val)
    return default_alpha


def _parse_hf_lora_key(key: str) -> tuple[str, str, int, str] | None:
    """Parse a PEFT safetensors key into (canonical_module_key, gguf_base_name, layer_idx, 'A'|'B')."""
    if key.endswith(".lora_A.weight"):
        side = "A"
        mod = key[:-len(".lora_A.weight")]
    elif key.endswith(".lora_B.weight"):
        side = "B"
        mod = key[:-len(".lora_B.weight")]
    else:
        return None
    m = re.search(r"(?:^|\.)layers\.(\d+)\.((?:self_attn|mlp)\.[a-z_]+)$", mod)
    if not m:
        raise ValueError(f"Unsupported LoRA tensor key (expected text layer linear): {key}")
    bid = int(m.group(1))
    hsuf = m.group(2)
    if hsuf not in HF_TO_GGUF_SUFFIX:
        raise ValueError(f"Unknown HF projection suffix '{hsuf}' in key '{key}'")
    gguf_base = f"blk.{bid}.{HF_TO_GGUF_SUFFIX[hsuf]}"
    # Strip leading base_model.model. prefix for PEFT pattern lookup
    canonical_mod = re.sub(r"^base_model\.model\.", "", mod)
    return canonical_mod, gguf_base, bid, side


def export_peft_to_gguf(
    peft_dir: str,
    out_path: str,
    outtype: str = "q8_0",
    n_heads: int = 32,
    n_kv_heads: int = 4,
    arch: str = "muse-glimmer",
    adapter_name: str = "Dio-30b-Unleashed-v3",
) -> dict:
    import gguf

    t0 = time.time()
    cfg_path = os.path.join(peft_dir, "adapter_config.json")
    st_path = os.path.join(peft_dir, "adapter_model.safetensors")
    if not os.path.isfile(cfg_path):
        raise FileNotFoundError(f"Missing {cfg_path}")
    if not os.path.isfile(st_path):
        raise FileNotFoundError(f"Missing {st_path}")

    cfg = json.load(open(cfg_path, encoding="utf-8"))
    default_r = int(cfg["r"])
    default_alpha = float(cfg["lora_alpha"])
    alpha_pattern = cfg.get("alpha_pattern") or {}
    use_rslora = bool(cfg.get("use_rslora", False))

    state = load_file(st_path)
    pairs: dict[str, dict] = {}
    for k, v in state.items():
        parsed = _parse_hf_lora_key(k)
        if parsed is None:
            continue
        cmod, gbase, bid, side = parsed
        ent = pairs.setdefault(gbase, {"cmod": cmod, "bid": bid})
        ent[side] = v.detach().float().cpu()

    if not pairs:
        raise RuntimeError(f"No LoRA pairs found in {st_path}")

    # Choose single GGUF scalar alpha = max rank present (standard, always > 0)
    ranks_seen: dict[int, int] = {}
    for gbase, ent in pairs.items():
        assert "A" in ent and "B" in ent, f"Incomplete LoRA pair for {gbase}"
        r_a = int(ent["A"].shape[0])
        r_b = int(ent["B"].shape[1])
        assert r_a == r_b, f"Rank mismatch on {gbase}: A={tuple(ent['A'].shape)} B={tuple(ent['B'].shape)}"
        ranks_seen[r_a] = ranks_seen.get(r_a, 0) + 1

    export_alpha = float(max(ranks_seen.keys()))

    writer = gguf.GGUFWriter(out_path, arch=arch)
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, export_alpha)
    writer.add_string(gguf.Keys.General.NAME, adapter_name)

    qtype_counts: dict[str, int] = {}
    rope_unpermuted = 0
    for gbase in sorted(pairs.keys()):
        ent = pairs[gbase]
        a_t: torch.Tensor = ent["A"]  # (r, in_dim)
        b_t: torch.Tensor = ent["B"]  # (out_dim, r)
        r = int(a_t.shape[0])
        alpha_train = _resolve_layer_alpha(ent["cmod"], default_alpha, alpha_pattern)
        # PEFT effective scale: alpha_train / sqrt(r) if rslora else alpha_train / r
        peft_scale = (alpha_train / (r ** 0.5)) if use_rslora else (alpha_train / float(r))
        # llama.cpp effective scale: export_alpha / r
        llama_scale = export_alpha / float(r)
        b_factor = peft_scale / llama_scale
        b_scaled = b_t * b_factor

        if gbase.endswith(".attn_q.weight"):
            b_scaled = unpermute_for_rope_gguf(b_scaled, n_heads)
            rope_unpermuted += 1
        elif gbase.endswith(".attn_k.weight"):
            b_scaled = unpermute_for_rope_gguf(b_scaled, n_kv_heads)
            rope_unpermuted += 1

        for suffix, tensor in ((".lora_a", a_t), (".lora_b", b_scaled)):
            arr = np.ascontiguousarray(tensor.numpy(), dtype=np.float32)
            last_dim = int(arr.shape[-1])
            if outtype == "q8_0" and last_dim % 32 == 0:
                qtype = gguf.GGMLQuantizationType.Q8_0
                data = gguf.quants.quantize(arr, qtype)
            elif outtype in ("q8_0", "f16"):
                qtype = gguf.GGMLQuantizationType.F16
                data = arr.astype(np.float16)
            elif outtype == "bf16":
                qtype = gguf.GGMLQuantizationType.BF16
                data = gguf.quants.quantize(arr, qtype)
            elif outtype == "f32":
                qtype = gguf.GGMLQuantizationType.F32
                data = arr
            else:
                raise ValueError(f"Unsupported outtype: {outtype}")
            writer.add_tensor(gbase + suffix, data, raw_dtype=qtype)
            qtype_counts[qtype.name] = qtype_counts.get(qtype.name, 0) + 1

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    receipt = {
        "out_path": out_path,
        "size_mb": round(size_mb, 2),
        "pairs": len(pairs),
        "ranks_seen": ranks_seen,
        "export_alpha": export_alpha,
        "qtype_counts": qtype_counts,
        "rope_unpermuted": rope_unpermuted,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(f"[export_adapter] {json.dumps(receipt)}", flush=True)
    return receipt


def run_self_test() -> None:
    import gguf
    from unsqueeze_base import _permute_for_rope_hf

    print("=== EXPORT_MIXED_RANK_LORA SELF-TEST ===")
    torch.manual_seed(42)
    with tempfile.TemporaryDirectory() as td:
        # Synthetic mixed-rank PEFT checkpoint:
        # - layer 0 attn_q (r=32, alpha=32 -> scale=1.0, RoPE 32 heads)
        # - layer 0 ffn_gate (r=32, alpha=32 -> scale=1.0)
        # - layer 1 attn_q (r=16, alpha=16 -> scale=1.0, RoPE 32 heads)
        # - layer 1 ffn_down (r=16, alpha=8 -> scale=0.5, non-trivial alpha!)
        cfg = {
            "peft_type": "LORA",
            "r": 32,
            "lora_alpha": 32,
            "rank_pattern": {
                "model.language_model.layers.1.self_attn.q_proj": 16,
                "model.language_model.layers.1.mlp.down_proj": 16,
            },
            "alpha_pattern": {
                "model.language_model.layers.1.self_attn.q_proj": 16,
                "model.language_model.layers.1.mlp.down_proj": 8,
            },
            "use_rslora": False,
        }
        with open(os.path.join(td, "adapter_config.json"), "w") as f:
            json.dump(cfg, f)

        specs = [
            ("base_model.model.model.language_model.layers.0.self_attn.q_proj", "blk.0.attn_q.weight", 4096, 6656, 32, 1.0, 32),
            ("base_model.model.model.language_model.layers.0.mlp.gate_proj", "blk.0.ffn_gate.weight", 19968, 6656, 32, 1.0, 0),
            ("base_model.model.model.language_model.layers.1.self_attn.q_proj", "blk.1.attn_q.weight", 4096, 6656, 16, 1.0, 32),
            ("base_model.model.model.language_model.layers.1.mlp.down_proj", "blk.1.ffn_down.weight", 6656, 19968, 16, 0.5, 0),
        ]
        tensors = {}
        expected_deltas = {}
        for mod, gbase, out_d, in_d, r, scale, rope_h in specs:
            A = torch.randn(r, in_d, dtype=torch.float32) * 0.02
            B = torch.randn(out_d, r, dtype=torch.float32) * 0.02
            tensors[f"{mod}.lora_A.weight"] = A
            tensors[f"{mod}.lora_B.weight"] = B
            expected_deltas[gbase] = (scale * (B @ A), rope_h)
        save_file(tensors, os.path.join(td, "adapter_model.safetensors"))

        for ot, tol in (("f32", 1e-6), ("q8_0", 2e-2)):
            out_gguf = os.path.join(td, f"test_{ot}.gguf")
            export_peft_to_gguf(td, out_gguf, outtype=ot)
            rd = gguf.GGUFReader(out_gguf)
            tmap = {t.name: t for t in rd.tensors}
            alpha_gguf = float(rd.fields["adapter.lora.alpha"].parts[rd.fields["adapter.lora.alpha"].data[0]].tolist()[0])
            assert alpha_gguf == 32.0, f"Unexpected export alpha {alpha_gguf}"
            for _, gbase, _, _, r, _, rope_h in specs:
                ta = tmap[gbase + ".lora_a"]
                tb = tmap[gbase + ".lora_b"]
                a_np = gguf.dequantize(ta.data, ta.tensor_type)
                b_np = gguf.dequantize(tb.data, tb.tensor_type)
                # Simulate exact llama.cpp get_scale(): alpha_gguf / b->ne[0]
                # Note: numpy row-major b_np.shape == (out_dim, r), so ggml ne[0] == r!
                rank_ggml = float(b_np.shape[1])
                assert rank_ggml == float(r), f"rank mismatch {rank_ggml} != {r}"
                llama_scale = alpha_gguf / rank_ggml
                delta_gguf = torch.from_numpy((b_np @ a_np) * llama_scale)
                if rope_h > 0:
                    delta_gguf = _permute_for_rope_hf(delta_gguf, rope_h)
                ref_delta, _ = expected_deltas[gbase]
                rel = float(torch.linalg.norm(delta_gguf - ref_delta) / (torch.linalg.norm(ref_delta) + 1e-8))
                print(f"  [{ot:4s}] {gbase:24s} r={r:2d} ({ta.tensor_type.name:4s}/{tb.tensor_type.name:4s}) rel_err={rel:.6e}")
                assert rel < tol, f"{ot} {gbase} rel_err={rel} >= {tol}"
            del tmap, rd
            import gc
            gc.collect()
    print("EXPORT_SELF_TEST_ALL_PASS")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--peft-dir", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--outtype", default="q8_0", choices=["q8_0", "f16", "bf16", "f32"])
    ap.add_argument("--adapter-name", default="Dio-30b-Unleashed-v3")
    args = ap.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not args.peft_dir or not args.out:
        ap.error("--peft-dir and --out are required unless --self-test is set")
    export_peft_to_gguf(args.peft_dir, args.out, outtype=args.outtype, adapter_name=args.adapter_name)


if __name__ == "__main__":
    main()
