#!/usr/bin/env python3
"""Rough GGUF / local-LLM memory planning estimates from parameter count and quant."""

from __future__ import annotations

import argparse
import sys

# Approximate bytes per parameter for common named quants.
# These are planning factors commonly cited in community docs — not measurements
# from a particular GPU or run. Overhead (metadata, alignment, runtime) is separate.
BYTES_PER_PARAM = {
    "Q2_K": 0.28,
    "Q3_K_M": 0.40,
    "Q4_0": 0.50,
    "Q4_K_M": 0.55,
    "Q5_K_M": 0.65,
    "Q6_K": 0.75,
    "Q8_0": 1.00,
    "FP16": 2.00,
    "BF16": 2.00,
    "FP32": 4.00,
}


def parse_param_count(text: str) -> float:
    """Parse '7B', '7b', '7000000000', or '7e9' into a float parameter count."""
    s = text.strip().replace("_", "").replace(",", "")
    if not s:
        raise ValueError("empty parameter count")
    upper = s.upper()
    if upper.endswith("B") and len(upper) > 1 and upper[:-1].replace(".", "", 1).isdigit():
        return float(upper[:-1]) * 1e9
    if upper.endswith("M") and len(upper) > 1 and upper[:-1].replace(".", "", 1).isdigit():
        return float(upper[:-1]) * 1e6
    return float(s)


def weight_bytes(params: float, quant: str) -> float:
    key = quant.upper()
    if key not in BYTES_PER_PARAM:
        known = ", ".join(sorted(BYTES_PER_PARAM))
        raise ValueError(f"unknown quant {quant!r}; known: {known}")
    return params * BYTES_PER_PARAM[key]


def kv_cache_bytes(
    layers: int,
    n_kv_heads: int,
    head_dim: int,
    seq_len: int,
    bytes_per_elem: float = 2.0,
) -> float:
    """
    Rough KV-cache size estimate:

        2 (K+V) * layers * n_kv_heads * head_dim * seq_len * bytes_per_elem

    Labeled as an estimate; real layouts (GQA packing, paged cache, etc.) vary.
    """
    if min(layers, n_kv_heads, head_dim, seq_len) <= 0:
        raise ValueError("layers, n_kv_heads, head_dim, seq_len must be positive")
    return 2.0 * layers * n_kv_heads * head_dim * seq_len * bytes_per_elem


def fmt_bytes(n: float) -> str:
    units = [("GiB", 1024**3), ("MiB", 1024**2), ("KiB", 1024)]
    for name, size in units:
        if abs(n) >= size:
            return f"{n / size:.3f} {name}"
    return f"{n:.0f} B"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gguf-memory-plan",
        description=(
            "Estimate packed weight size and optional KV-cache ballpark. "
            "Planning estimates only — not measured on a specific device."
        ),
    )
    p.add_argument(
        "--params",
        required=True,
        help="Parameter count, e.g. 7B, 13B, 7000000000",
    )
    p.add_argument(
        "--quant",
        required=True,
        help=f"Quant name: {', '.join(sorted(BYTES_PER_PARAM))}",
    )
    p.add_argument(
        "--overhead-gib",
        type=float,
        default=0.5,
        help="Extra runtime/overhead allowance in GiB (default 0.5)",
    )
    p.add_argument("--layers", type=int, help="Transformer layers (for KV estimate)")
    p.add_argument("--n-kv-heads", type=int, dest="n_kv_heads", help="KV heads")
    p.add_argument("--head-dim", type=int, dest="head_dim", help="Head dimension")
    p.add_argument("--seq-len", type=int, dest="seq_len", help="Context length")
    p.add_argument(
        "--kv-bytes",
        type=float,
        default=2.0,
        dest="kv_bytes",
        help="Bytes per KV element (default 2 = FP16-like)",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        params = parse_param_count(args.params)
        if params <= 0:
            raise ValueError("parameter count must be positive")
        quant = args.quant.upper()
        w = weight_bytes(params, quant)
        overhead = args.overhead_gib * (1024**3)
        total = w + overhead

        print("=== Planning estimate (not a device measurement) ===")
        print(f"params:          {params:.6g}")
        print(f"quant:           {quant} (~{BYTES_PER_PARAM[quant]} bytes/param)")
        print(f"weights:         {fmt_bytes(w)}")
        print(f"overhead allow.: {fmt_bytes(overhead)}")
        print(f"weights+oh:      {fmt_bytes(total)}")

        kv_args = (args.layers, args.n_kv_heads, args.head_dim, args.seq_len)
        if any(x is not None for x in kv_args):
            if not all(x is not None for x in kv_args):
                parser.error(
                    "KV estimate needs all of: --layers --n-kv-heads --head-dim --seq-len"
                )
            kv = kv_cache_bytes(
                args.layers,
                args.n_kv_heads,
                args.head_dim,
                args.seq_len,
                args.kv_bytes,
            )
            print()
            print("=== KV-cache estimate (formula ballpark) ===")
            print(
                "formula: 2 * layers * n_kv_heads * head_dim * seq_len * bytes_per_elem"
            )
            print(
                f"inputs:  L={args.layers}, n_kv={args.n_kv_heads}, "
                f"d={args.head_dim}, seq={args.seq_len}, bpe={args.kv_bytes}"
            )
            print(f"KV est.:  {fmt_bytes(kv)}")
            print(f"all-in:   {fmt_bytes(total + kv)} (weights+oh+KV)")
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
