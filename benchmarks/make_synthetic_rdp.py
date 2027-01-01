#!/usr/bin/env python3
"""Deterministic synthetic .dsrdp (DSRDP001) generator for public T4 RDP verification & benchmarking.

Matches `include/ds41_rdp.hpp` and `src/ds41_rdp.cpp` (`ds41::rdp::check`) byte-for-byte:
  - 128-byte header: magic "DSRDP001", version=1, dim=5120, layers=40, dtype=1 (f32),
    n_bases, n_entries, prov_bytes, zero padding to 128 bytes.
  - Bases: for each basis i in 0..n_bases-1: uint32 k (1..4) followed by k*5120 little-endian f32
    orthonormal unit vectors.
  - Hook entries: n_entries * 12 bytes: uint16 layer (0..39), uint8 part (1=attn, 2=ffn),
    uint8 pad=0, uint16 basis_idx, uint16 pad=0, float32 strength s.
  - Provenance JSON UTF-8 bytes (`prov_bytes`).
  - 32-byte SHA-256 tail over all preceding bytes.

SCOPE NOTE: A synthetic .dsrdp pack proves RDP zero-relaunch switching, KV/NVMe-KV namespace
isolation, startup agreement, and execution overhead. It does NOT measure model quality or alignment.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import struct
from typing import Sequence

MAGIC = b"DSRDP001"
DIM = 5120
LAYERS = 40
DTYPE_F32 = 1


def _orthonormal_basis(seed: int, k: int) -> list[float]:
    """Generate k deterministic linearly-independent orthonormal float32 vectors of length DIM=5120."""
    assert 1 <= k <= 4
    vecs: list[list[float]] = []
    for j in range(k):
        # Distinct integer frequencies per vector j guarantee full rank k for all k in 1..4
        # (a single shared frequency only spans {sin(w*i), cos(w*i)} of dimension 2).
        freq = 1 + j * 13 + (seed % 7)
        phase = (seed * 131 + j * 977 + 1) * 0.0137
        raw = [math.sin(freq * (i + 1) * 0.0137 + phase) for i in range(DIM)]
        # Two-pass Modified Gram-Schmidt for high numerical orthogonality
        for _ in range(2):
            for prev in vecs:
                dot = sum(a * b for a, b in zip(raw, prev))
                raw = [a - dot * b for a, b in zip(raw, prev)]
        norm = math.sqrt(sum(a * a for a in raw))
        assert norm > 1e-3, f"degenerate basis vector j={j}, norm={norm}"
        # Round-trip through IEEE-754 float32 so post-serialization norm/orthogonality is verified
        unit = [struct.unpack("<f", struct.pack("<f", a / norm))[0] for a in raw]
        f32_norm = math.sqrt(sum(a * a for a in unit))
        assert abs(f32_norm - 1.0) < 1e-5, f"f32 unit norm drift: {f32_norm}"
        for prev in vecs:
            f32_dot = abs(sum(a * b for a, b in zip(unit, prev)))
            assert f32_dot < 1e-5, f"f32 orthogonality drift: {f32_dot}"
        vecs.append(unit)
    flat: list[float] = []
    for v in vecs:
        flat.extend(v)
    return flat


def build_dsrdp_bytes(
    *,
    layers: Sequence[int] = tuple(range(8, 36)),
    parts: Sequence[int] = (1,),
    rank_k: int = 2,
    strength: float = 0.05,
    seed: int = 42,
    source_repo: str = "synthetic/ds41-fast-oss-test",
) -> bytes:
    """Build valid DSRDP001 payload bytes verified against all ds41::rdp::check invariants."""
    if not (1 <= rank_k <= 4):
        raise ValueError("rank_k must be in 1..4")
    if not math.isfinite(strength) or strength == 0.0:
        raise ValueError("strength must be finite non-zero")
    hooks: list[tuple[int, int, int, float]] = []
    bases_raw: list[bytes] = []
    basis_idx = 0
    for layer in sorted(set(layers)):
        if not (0 <= layer < LAYERS):
            raise ValueError(f"invalid layer {layer}")
        flat = _orthonormal_basis(seed + layer * 13, rank_k)
        bases_raw.append(struct.pack("<I", rank_k) + struct.pack(f"<{rank_k * DIM}f", *flat))
        for part in sorted(set(parts)):
            if part not in (1, 2):
                raise ValueError(f"part must be 1 (attn) or 2 (ffn), got {part}")
            hooks.append((layer, part, basis_idx, strength))
        basis_idx += 1

    prov = json.dumps(
        {
            "format": "DSRDP001",
            "synthetic": True,
            "source_repo": source_repo,
            "seed": seed,
            "rank_k": rank_k,
            "strength": strength,
            "note": "Deterministic synthetic RDP fixture for mechanism, KV isolation, and overhead tests only.",
        },
        separators=(",", ":"),
    ).encode("utf-8")

    header = struct.pack(
        "<8sIIIIIII",
        MAGIC,
        1,
        DIM,
        LAYERS,
        DTYPE_F32,
        len(bases_raw),
        len(hooks),
        len(prov),
    )
    assert len(header) == 36
    header += b"\x00" * (128 - len(header))

    hook_bytes = b"".join(struct.pack("<HBBHHf", lyr, pt, 0, bi, 0, s) for lyr, pt, bi, s in hooks)
    body = header + b"".join(bases_raw) + hook_bytes + prov
    tail = hashlib.sha256(body).digest()
    return body + tail


def verify_dsrdp_bytes(data: bytes) -> dict[str, object]:
    """Verify binary layout & SHA-256 tail matching src/ds41_rdp.cpp::check."""
    if len(data) < 160 or data[:8] != MAGIC:
        raise ValueError("invalid size or magic")
    body, tail = data[:-32], data[-32:]
    if hashlib.sha256(body).digest() != tail:
        raise ValueError("tail SHA-256 mismatch")
    ver, dim, layers, dtype, nb, ne, pb = struct.unpack("<IIIIIII", body[8:36])
    if (ver, dim, layers, dtype) != (1, DIM, LAYERS, DTYPE_F32):
        raise ValueError("invalid header constants")
    if any(b != 0 for b in body[36:128]):
        raise ValueError("non-zero header padding")
    pos = 128
    for _ in range(nb):
        (k,) = struct.unpack("<I", body[pos : pos + 4])
        pos += 4
        if not (1 <= k <= 4):
            raise ValueError(f"bad basis rank {k}")
        pos += k * DIM * 4
    if pos + ne * 12 + pb != len(body):
        raise ValueError("body length mismatch")
    return {
        "bytes": len(data),
        "n_bases": nb,
        "n_hooks": ne,
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate deterministic synthetic DSRDP001 pack")
    ap.add_argument("--out", type=pathlib.Path, help="Output .dsrdp path")
    ap.add_argument("--parts", choices=["attn", "attn+ffn"], default="attn")
    ap.add_argument("--rank-k", type=int, default=2)
    ap.add_argument("--strength", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    parts = (1,) if args.parts == "attn" else (1, 2)
    blob = build_dsrdp_bytes(parts=parts, rank_k=args.rank_k, strength=args.strength, seed=args.seed)
    meta = verify_dsrdp_bytes(blob)
    if args.self_test:
        # Exercise ALL supported ranks k=1..4 to guarantee full linear independence & f32 orthonormality.
        metas = {}
        for rk in (1, 2, 3, 4):
            b = build_dsrdp_bytes(layers=(8, 20), parts=(1, 2), rank_k=rk, strength=args.strength, seed=args.seed)
            metas[f"k{rk}"] = verify_dsrdp_bytes(b)
        print("SELF-TEST PASS:", json.dumps(metas))
        return 0
    if not args.out:
        ap.error("--out is required unless --self-test")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(blob)
    print(f"Wrote {args.out}:", json.dumps(meta))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
