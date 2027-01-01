#!/usr/bin/env python3
"""Deterministic conformance-only external vision encoder for ds41-fast.

SCOPE AND LIMITATIONS:
  This server implements the exact TCP wire protocol spoken by `front/src/external_vision.rs`
  (length-prefixed JSON request -> length-prefixed JSON header + u64 payload length + raw BF16
  feature tensor rows). It is strictly a CONFORMANCE AND TRANSPORT-TEST MOCK:
    - Validates end-to-end DiskImageSpool (ABI v6), RoCE feature broadcast, up to 128 images /
      131,072 visual tokens per request, identity probing/rekeying, and cancellation paths.
    - Does NOT run a real ViT neural network and MUST NOT be used to benchmark real ViT latency
      or multimodal semantic accuracy.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import socket
import socketserver
import struct
import sys
import threading
from typing import Any

VISION_PATCH_SIZE = 14
VISION_DOWNSAMPLE_RATIO = 3
VISION_MAX_IMAGE_TOKENS = 1024
VISION_MIN_PIXELS = 544 * 544
FEATURE_DIM = 5120
BF16_ROW_BYTES = FEATURE_DIM * 2  # 10,240 bytes per visual token
MAX_FRAME = 256 << 20


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def num_image_tokens(n_llm_h: int, n_llm_w: int) -> int:
    return n_llm_h * (n_llm_w + 1) + 2


def plan_image_grid_1214(orig_width: int, orig_height: int) -> tuple[int, int, int, int, int]:
    """Exact Python mirror of front/src/vision.rs::plan_image_grid_1214."""
    if orig_width <= 0 or orig_height <= 0:
        raise ValueError("image dimensions must be positive")
    p = VISION_PATCH_SIZE
    r_down = VISION_DOWNSAMPLE_RATIO
    max_n = VISION_MAX_IMAGE_TOKENS

    w = int(orig_width)
    h = int(orig_height)
    area = w * h
    if 0 < area < VISION_MIN_PIXELS:
        ratio = math.sqrt(float(VISION_MIN_PIXELS) / float(area))
        w = max(1, int(float(w) * ratio))
        h = max(1, int(float(h) * ratio))

    best_w = ceil_div(w, p) * p
    best_h = ceil_div(h, p) * p
    n_llm_h = ceil_div(best_h // p, r_down)
    n_llm_w = ceil_div(best_w // p, r_down)

    if num_image_tokens(n_llm_h, n_llm_w) > max_n:
        ratio = float(h) / float(w)
        max_w_float = math.sqrt(float(max_n - 2) / ratio + 0.25) - 0.5
        max_h_float = max_w_float * ratio
        cell = p * r_down
        if max_w_float < 1.0:
            best_h = ((max_n - 2) // 2) * cell
            best_w = cell
        elif max_h_float < 1.0:
            best_h = cell
            best_w = (max_n - 3) * cell
        else:
            bw_scale = (math.floor(max_w_float) * float(cell)) / float(w)
            bh_scale = (math.floor(max_h_float) * float(cell)) / float(h)
            beta = min(bw_scale, bh_scale)
            vh = max(1, int(math.floor(float(h) * beta / float(p))))
            vw = max(1, int(math.floor(float(w) * beta / float(p))))
            best_h = vh * p
            best_w = vw * p
        n_llm_h = ceil_div(best_h // p, r_down)
        n_llm_w = ceil_div(best_w // p, r_down)
        if num_image_tokens(n_llm_h, n_llm_w) > max_n:
            raise ValueError("computed image token grid exceeds max_image_tokens")

    n_vit_h = best_h // p
    n_vit_w = best_w // p
    span_tokens = num_image_tokens(n_llm_h, n_llm_w)
    return n_vit_h, n_vit_w, n_llm_h, n_llm_w, span_tokens


def parse_image_dimensions(raw: bytes) -> tuple[int, int]:
    """Extract (width, height) from PNG or JPEG headers without external dependencies."""
    if len(raw) >= 24 and raw[:8] == b"\x89PNG\r\n\x1a\n" and raw[12:16] == b"IHDR":
        w, h = struct.unpack(">II", raw[16:24])
        if w > 0 and h > 0:
            return w, h
        raise ValueError("invalid PNG IHDR dimensions")

    if len(raw) >= 4 and raw[:2] == b"\xff\xd8":
        pos = 2
        sof_markers = {
            0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7,
            0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF,
        }
        while pos + 4 <= len(raw):
            while pos < len(raw) and raw[pos] != 0xFF:
                pos += 1
            while pos < len(raw) and raw[pos] == 0xFF:
                pos += 1
            if pos >= len(raw):
                break
            marker = raw[pos]
            pos += 1
            if marker in (0xD8, 0xD9) or (0xD0 <= marker <= 0xD7):
                continue
            if pos + 2 > len(raw):
                break
            seg_len = struct.unpack(">H", raw[pos:pos + 2])[0]
            if seg_len < 2 or pos + seg_len > len(raw):
                break
            if marker in sof_markers:
                if seg_len < 7:
                    raise ValueError("truncated JPEG SOF segment")
                h, w = struct.unpack(">HH", raw[pos + 3:pos + 7])
                if w > 0 and h > 0:
                    return w, h
                raise ValueError("invalid JPEG SOF dimensions")
            pos += seg_len
        raise ValueError("JPEG missing SOF marker")

    raise ValueError("unsupported image format (expected PNG or JPEG)")


def source_hash_u64(raw: bytes) -> int:
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "little")


def synthesize_bf16_features(raw: bytes, span_tokens: int) -> bytes:
    """Generate deterministic finite BF16 features (span_tokens x 5120) from SHA-256(raw)."""
    digest = hashlib.sha256(raw).digest()
    # Map each byte to a bounded finite positive BF16 value in [2^-8, 2^-7) (~0.00390625..0.00778198)
    # via exponent bits 0x3B80 | (b & 0x7F) (zero NaNs, Infs, or subnormals).
    unit_vals = [0x3B80 | (b & 0x7F) for b in digest]
    unit_bytes = struct.pack(f"<{len(unit_vals)}H", *unit_vals)  # 64 bytes
    row = (unit_bytes * (BF16_ROW_BYTES // len(unit_bytes)))[:BF16_ROW_BYTES]
    return row * span_tokens


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise EOFError("unexpected EOF on external vision socket")
        buf.extend(chunk)
    return bytes(buf)


def send_frame(sock: socket.socket, header: dict[str, Any], payload: bytes = b"") -> None:
    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack("<I", len(hdr_bytes)))
    sock.sendall(hdr_bytes)
    sock.sendall(struct.pack("<Q", len(payload)))
    if payload:
        sock.sendall(payload)


class MockVisionServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int], model_id: str) -> None:
        self.model_id = model_id
        self.lock = threading.Lock()
        self.requests_handled = 0
        super().__init__(server_address, MockVisionHandler)


class MockVisionHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        srv: MockVisionServer = self.server  # type: ignore[assignment]
        sock: socket.socket = self.request
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            raw_len = struct.unpack("<I", recv_exact(sock, 4))[0]
            if raw_len == 0 or raw_len > MAX_FRAME:
                send_frame(sock, {"ok": False, "code": 400, "error": "invalid frame size"})
                return
            body = recv_exact(sock, raw_len)
            req = json.loads(body.decode("utf-8"))
        except Exception as exc:
            try:
                send_frame(sock, {"ok": False, "code": 400, "error": f"malformed request: {exc}"})
            except OSError:
                pass
            return

        with srv.lock:
            srv.requests_handled += 1
            model_id = srv.model_id

        if req.get("op") == "id":
            send_frame(sock, {"ok": True, "model_id": model_id}, b"")
            return

        images = req.get("images")
        if not isinstance(images, list) or not images:
            send_frame(sock, {"ok": False, "code": 400, "error": "missing images list"})
            return

        meta: list[dict[str, Any]] = []
        payload_chunks: list[bytes] = []
        try:
            for item in images:
                b64 = item.get("data")
                if not isinstance(b64, str):
                    raise ValueError("image entry missing base64 data")
                raw = base64.b64decode(b64, validate=True)
                w, h = parse_image_dimensions(raw)
                n_vit_h, n_vit_w, n_llm_h, n_llm_w, span_tokens = plan_image_grid_1214(w, h)
                meta.append({
                    "rows": span_tokens,
                    "grid": [n_vit_h, n_vit_w, n_llm_h, n_llm_w],
                    "bytes": len(raw),
                    "hash": source_hash_u64(raw),
                })
                payload_chunks.append(synthesize_bf16_features(raw, span_tokens))
        except Exception as exc:
            send_frame(sock, {"ok": False, "code": 400, "error": str(exc)})
            return

        payload = b"".join(payload_chunks)
        send_frame(sock, {"ok": True, "model_id": model_id, "images": meta}, payload)


def make_minimal_png(width: int, height: int) -> bytes:
    """Create a valid minimal RGB PNG with compressed IDAT data for protocol & image-header tests."""
    import zlib

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    # Small compressed scanline payload (valid zlib stream) for conformance fixtures
    row = bytes([0]) + bytes([127, 128, 129]) * width
    idat = zlib.compress(row * height, level=1)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", idat) + chunk(b"IEND", b"")


def run_self_test() -> int:
    srv = MockVisionServer(("127.0.0.1", 0), model_id="mock-conformance-vit-v1")
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        # 1. Identity probe
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            req = b'{"op":"id","touch_idle":true}'
            s.sendall(struct.pack("<I", len(req)) + req)
            hlen = struct.unpack("<I", recv_exact(s, 4))[0]
            hdr = json.loads(recv_exact(s, hlen))
            plen = struct.unpack("<Q", recv_exact(s, 8))[0]
            assert hdr["ok"] is True and hdr["model_id"] == "mock-conformance-vit-v1" and plen == 0

        # 2. Encode 2 synthetic PNGs (544x544 and 1920x1080)
        png1 = make_minimal_png(544, 544)
        png2 = make_minimal_png(1920, 1080)
        req_obj = {
            "images": [
                {"data": base64.b64encode(png1).decode("ascii")},
                {"data": base64.b64encode(png2).decode("ascii")},
            ]
        }
        req_bytes = json.dumps(req_obj).encode("utf-8")
        with socket.create_connection(("127.0.0.1", port), timeout=5) as s:
            s.sendall(struct.pack("<I", len(req_bytes)) + req_bytes)
            hlen = struct.unpack("<I", recv_exact(s, 4))[0]
            hdr = json.loads(recv_exact(s, hlen))
            plen = struct.unpack("<Q", recv_exact(s, 8))[0]
            payload = recv_exact(s, plen)

        assert hdr["ok"] is True and len(hdr["images"]) == 2
        assert hdr["images"][0]["rows"] == 184  # 544x544 -> 184 tokens
        assert hdr["images"][1]["rows"] == 968  # 1920x1080 -> 968 tokens
        assert hdr["images"][0]["hash"] == source_hash_u64(png1)
        assert hdr["images"][1]["hash"] == source_hash_u64(png2)
        assert plen == (184 + 968) * BF16_ROW_BYTES
        assert len(payload) == plen
    finally:
        srv.shutdown()
        srv.server_close()

    print("Self-test OK: external vision TCP protocol, 1214 grid planner (544x544=184, 1920x1080=968), and BF16 payload verified.")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Conformance-only external vision TCP mock encoder (NOT for real ViT quality/latency)."
    )
    ap.add_argument("--bind", default="127.0.0.1", help="Bind address (default 127.0.0.1)")
    ap.add_argument("--port", type=int, default=18950, help="TCP port (default 18950)")
    ap.add_argument("--model-id", default="mock-conformance-vit-v1", help="Advertised model_id")
    ap.add_argument("--self-test", action="store_true", help="Run loopback protocol self-test and exit")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    srv = MockVisionServer((args.bind, args.port), model_id=args.model_id)
    print(
        f"[mock_vision_encoder] CONFORMANCE-ONLY mock listening on tcp://{args.bind}:{args.port} "
        f"(model_id={args.model_id!r}; do NOT use for real ViT accuracy/latency claims)",
        file=sys.stderr,
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
