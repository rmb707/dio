"""Make the Dio 3.5 adapter from its parts.

Dio 3.5 keeps what the practice stage taught him and drops the repair that only fitted the older 2-bit base:

    skill = (adapter after practice) - (adapter before practice)     for every trained matrix
    out   = the strongest directions of `skill`, plus the rank-1 uncensored adapter

Each matrix gets rank 16: 16 skill directions, or 15 and the uncensored one where that adapter has a site.
All inputs are low rank, so nothing is ever multiplied out: a QR of the stacked factors and a small SVD are exact.

    python extract_skill_adapter.py --after FINAL.gguf --before QAD-only.gguf --uncensored UNC.gguf --out OUT.gguf [--compare SHIPPED.gguf]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import gguf
from gguf.quants import dequantize, quantize

RANK = 16


def load(path):
    reader = gguf.GGUFReader(path)
    alpha = reader.fields.get("adapter.lora.alpha")
    alpha = float(alpha.contents()) if alpha else 0.0
    raw = {t.name: t for t in reader.tensors}
    sites = sorted({n.rsplit(".lora_", 1)[0] for n in raw})

    def factors(site):
        a, b = (dequantize(raw[f"{site}.lora_{k}"].data, raw[f"{site}.lora_{k}"].tensor_type).astype(np.float64) for k in "ab")
        if a.shape[0] != b.shape[1]:  # the word list is stored on its side: one row for each word
            a = a.T
        assert a.shape[0] == b.shape[1] <= 64, f"{site}: {a.shape} and {b.shape} are no low-rank pair"
        # llama.cpp scales an adapter by alpha / rank, or by 1 when it has no alpha.
        return a, b * (alpha / b.shape[1] if alpha else 1.0)

    return sites, factors


def inner(x, y):
    """Sum of products of two low-rank matrices b @ a, without building them."""
    return float(np.sum((x[1].T @ y[1]) * (x[0] @ y[0].T)))


def main():
    p = argparse.ArgumentParser()
    for name in ("after", "before", "uncensored", "out"):
        p.add_argument(f"--{name}", required=True)
    p.add_argument("--compare")
    p.add_argument("--name", default="Dio 3.5 Unleashed")
    args = p.parse_args()
    sites, after = load(args.after)
    _, before = load(args.before)
    unc_sites, uncensored = load(args.uncensored)
    unc_sites = set(unc_sites)

    def one(site):
        fa, fb = after(site)
        qa, qb = before(site)
        a, b = np.vstack([fa, qa]), np.hstack([fb, -qb])
        qr_b, r_b = np.linalg.qr(b)
        qr_a, r_a = np.linalg.qr(a.T)
        u, s, vt = np.linalg.svd(r_b @ r_a.T)
        keep = RANK - (site in unc_sites)
        root = np.sqrt(s[:keep])
        out_a, out_b = (root[:, None] * vt[:keep]) @ qr_a.T, (qr_b @ u[:, :keep]) * root
        if site in unc_sites:
            ua, ub = uncensored(site)
            # Give both halves the same length, so the 8-bit rounding of `a` is shared fairly.
            even = np.sqrt(np.linalg.norm(ub) / np.linalg.norm(ua))
            out_a, out_b = np.vstack([out_a, ua * even]), np.hstack([out_b, ub / even])
        return site, out_a.astype(np.float32), out_b.astype(np.float32), float(np.sum(s**2)), float(np.sum(s[:keep] ** 2)), inner((fa, fb), (fa, fb))

    with ThreadPoolExecutor(2) as pool:
        made = list(pool.map(one, sites))
    skill, kept, whole = (sum(m[k] for m in made) for k in (3, 4, 5))
    print(f"{len(made)} matrices. Skill step: {100 * (skill / whole) ** .5:.1f}% of the norm of the trained adapter. Kept: {100 * kept / skill:.1f}% of its energy.")

    out = gguf.GGUFWriter(args.out, "muse-glimmer")
    out.add_type("adapter")
    out.add_name(args.name)
    out.add_string("adapter.type", "lora")
    for site in sorted(unc_sites - set(sites)):
        ua, ub = uncensored(site)
        made.append((site, ua, ub, 0, 0, 0))
    mine = {}
    for site, a, b, *_ in made:
        mine[site] = (a, b)
        small = a.shape[1] % 32 == 0 and a.shape[0] > 1
        kind = gguf.GGMLQuantizationType.Q8_0 if small else gguf.GGMLQuantizationType.F16
        if site == "token_embd.weight":
            a = a.T
        out.add_tensor(f"{site}.lora_a", quantize(a.astype(np.float32), kind), raw_dtype=kind)
        out.add_tensor(f"{site}.lora_b", b.astype(np.float16))
    out.write_header_to_file()
    out.write_kv_data_to_file()
    out.write_tensors_to_file()
    out.close()

    if args.compare:
        names, shipped = load(args.compare)
        assert set(names) == set(mine), "the two files change different matrices"
        _, fresh = load(args.out)
        off = [(inner(m, m) + inner(s, s) - 2 * inner(m, s), inner(s, s), n) for n in names for m, s in [(fresh(n), shipped(n))]]
        worst = max(off, key=lambda o: o[0] / o[1])
        print(f"Against the shipped file: {100 * (max(sum(o[0] for o in off), 0) / sum(o[1] for o in off)) ** .5:.3f}% apart overall, {100 * (max(worst[0], 0) / worst[1]) ** .5:.3f}% at worst ({worst[2]}).")


if __name__ == "__main__":
    main()
