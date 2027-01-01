"""Comprehensive offline unit & live-mock integration tests for benchmarks/ pipeline.

Covers EVERY Round 5 benchmark finding:
  - R5 H-10: Headline qualification profile/provenance/commit/direct-H6 binding & distinct raw file enforcement
  - R5 H-11: H5 C=8 concurrency constraint & request-only wall-interval aggregate block throughput reconstruction
  - R5 H-12: T2 1:1 cold/warm identity, zero cold cache, per-pair parity & 100% per-pair candidate reuse
  - R5 H-13: Physical timing (total_ms >= ttft_ms), token bounds (completion_tokens <= max_tokens), unrounded decode reconstruction
  - R5 H-14: T6b authoritative 1:1 `X-DS-Decision-Seq: <run_id>:<req_seq>` correlation & pre/post reg_gen stability
  - R5 H-15: Real subprocess integration test executing `bash benchmarks/run_vs_upstream.sh` for ALL SIX rows H1–H6
             directly into `python3 benchmarks/render_tables.py --qualify-headline benchmarks/headline.toml`!
"""
from __future__ import annotations

import calendar
import copy
import hashlib
import http.server
import json
import os
import pathlib
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from typing import Any

BENCH_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
sys.path.insert(0, str(BENCH_DIR))

import bench_vs_upstream  # noqa: E402
import render_tables  # noqa: E402
import verify_parity  # noqa: E402


class _MockServer:
    """Thread-safe local mock server mimicking vanilla v0.22.1, candidate ds41-serve profiles, or deepseek-router."""

    def __init__(
        self,
        *,
        kind: str,
        model: str = "deepseek-v4.1-flash-1214",
        api_key: str | None = None,
        router_cp_key: str | None = None,
        math_prov_sig: str = "0x0000000000000000",
        reuse_exact: int = 0,
        pf_yield_new: int = 4096,
        copy_flag: bool = True,
        admit_k: int = 5,
        admit_k_post: int | None = None,
        engine_gen_after_load_n: tuple[int, str] | None = None,
        worker_instance_id: str | None = None,
        rdp_allow: list[float] | None = None,
        rdp_model: str | None = None,
        noop_rdp: bool = False,
        emit_rdp_echo: bool = True,
        rdp_digest16: str | None = "0123456789abcdef",
        rdp_phase: str = "done",
        rdp_echo_override: Any = None,
        emit_worker_instance_hdr: bool = True,
        disable_vision: bool = False,
        ttft_delay_s: float = 0.008,
        decode_delay_s: float = 0.012,
        router_run_id: str = "run-r6-mock-0001",
        workers: list[dict[str, Any]] | None = None,
        emit_decision_seq: bool = True,
        string_selected_bug: bool = False,
        wrong_committed_wid: str | None = None,
        wrong_selected_peer: str | None = None,
        mutate_reg_gen_after_first_workers: bool = False,
        enable_prefix_cache: bool = False,
        upstream_forward_url: str | None = None,
        upstream_forward_key: str | None = None,
        drift_worker_id_after_post_n: tuple[int, str] | None = None,
        health_load_hdr_after_n: tuple[int, str | None] | None = None,
        pf_merge_held_flip_after_n: int | None = None,
        custom_mm_400: Any = None,
        omit_400_worker_hdr: bool = False,
        custom_sse_events: Any = None,
    ) -> None:
        self.kind = kind  # "upstream" | "candidate" | "router"
        self.model = model
        self.api_key = api_key
        self.router_cp_key = router_cp_key
        self.math_prov_sig = math_prov_sig
        self.reuse_exact = reuse_exact
        self.pf_yield_new = pf_yield_new
        self.copy_flag = copy_flag
        self.admit_k = admit_k
        self.admit_k_post = admit_k_post
        self.engine_gen_after_load_n = engine_gen_after_load_n
        self.worker_instance_id = worker_instance_id or hashlib.sha256(
            f"{kind}:{time.monotonic_ns()}:{id(self)}".encode()
        ).hexdigest()[:32]
        self.rdp_allow = list(rdp_allow) if rdp_allow is not None else [0.0]
        self.rdp_model = rdp_model
        self.noop_rdp = noop_rdp
        self.emit_rdp_echo = emit_rdp_echo
        self.rdp_digest16 = rdp_digest16
        self.rdp_phase = rdp_phase
        self.rdp_echo_override = rdp_echo_override
        self.emit_worker_instance_hdr = emit_worker_instance_hdr
        self.disable_vision = disable_vision
        self._load_queries = 0
        self.ttft_delay_s = ttft_delay_s
        self.decode_delay_s = decode_delay_s
        self.router_run_id = router_run_id
        self.workers = list(workers or [])
        self.emit_decision_seq = emit_decision_seq
        self.string_selected_bug = string_selected_bug
        self.wrong_committed_wid = wrong_committed_wid
        self.wrong_selected_peer = wrong_selected_peer
        self.mutate_reg_gen_after_first_workers = mutate_reg_gen_after_first_workers
        self.enable_prefix_cache = enable_prefix_cache
        self.upstream_forward_url = upstream_forward_url
        self.upstream_forward_key = upstream_forward_key
        self.drift_worker_id_after_post_n = drift_worker_id_after_post_n
        self.health_load_hdr_after_n = health_load_hdr_after_n
        self.pf_merge_held_flip_after_n = pf_merge_held_flip_after_n
        self.custom_mm_400 = custom_mm_400
        self.omit_400_worker_hdr = omit_400_worker_hdr
        self.custom_sse_events = custom_sse_events
        self._lock = threading.Lock()
        self._req_seq = 100
        self._post_count = 0
        self._workers_queries = 0
        self._decisions: list[dict[str, Any]] = []
        self._seen_prompts: set[str] = set()

        outer = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def _check_auth(self) -> bool:
                if not outer.api_key:
                    return True
                return self.headers.get("Authorization") == f"Bearer {outer.api_key}"

            def _check_cp_auth(self) -> bool:
                if not outer.router_cp_key:
                    return True
                return self.headers.get("Authorization") == f"Bearer {outer.router_cp_key}"

            def _send_json(self, code: int, obj: Any, extra_headers: dict[str, str] | None = None) -> None:
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                for k, v in (extra_headers or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/health":
                    self._send_json(200, {"status": "ok"})
                    return
                if path == "/health/load":
                    if outer.kind != "candidate":
                        self._send_json(404, {"error": "not_found"})
                        return
                    with outer._lock:
                        outer._load_queries += 1
                        cur_k = outer.admit_k_post if (outer.admit_k_post is not None and outer._load_queries >= 2) else outer.admit_k
                        cur_gen = "0000000000000001"
                        if outer.engine_gen_after_load_n is not None and outer._load_queries >= outer.engine_gen_after_load_n[0]:
                            cur_gen = outer.engine_gen_after_load_n[1]
                        hdr_val: str | None = outer.worker_instance_id if outer.emit_worker_instance_hdr else None
                        if outer.health_load_hdr_after_n is not None and outer._load_queries >= outer.health_load_hdr_after_n[0]:
                            hdr_val = outer.health_load_hdr_after_n[1]
                        pf_held_val: bool | None = None
                        if outer.pf_merge_held_flip_after_n is not None:
                            pf_held_val = outer._load_queries >= outer.pf_merge_held_flip_after_n
                    hdrs = {"X-DS-Worker-Instance": hdr_val} if hdr_val is not None else None
                    sw_obj: dict[str, Any] = {
                        "reuse_exact": outer.reuse_exact,
                        "admit_k": cur_k,
                        "early_done": True,
                        "late_pause": False,
                        "nested_prefill_enabled": True,
                        "admit_ms": 1000,
                        "pf_yield_new": outer.pf_yield_new,
                        "pf_merge": 1,
                        "slice": 1,
                        "copy": outer.copy_flag,
                        "bgate_a": 0.0,
                        "bgate_b": 0.0,
                        "pf_yield_ms": 200.0,
                    }
                    if pf_held_val is not None:
                        sw_obj["pf_merge_held"] = pf_held_val
                    self._send_json(200, {
                        "schema_version": 2,
                        "engine_load_supported": True,
                        "maint": False,
                        "engine_stats": "live",
                        "worker_instance_id": outer.worker_instance_id,
                        "math_prov_sig": outer.math_prov_sig,
                        "disk_tier_active": True,
                        "rdp_selector_contract": 2,
                        "rdp_allow": outer.rdp_allow,
                        "sched_switches": sw_obj,
                        "frontend": "ds41-serve",
                        "engine_gen": cur_gen,
                        "max_slots": 32,
                    }, extra_headers=hdrs)
                    return
                if path == "/v1/models":
                    if not self._check_auth():
                        self._send_json(401, {"error": "unauthorized"})
                        return
                    self._send_json(200, {"data": [{"id": outer.model}]})
                    return
                if path == "/workers":
                    if not self._check_cp_auth():
                        self._send_json(401, {"error": "unauthorized_cp"})
                        return
                    with outer._lock:
                        outer._workers_queries += 1
                        w_out = copy.deepcopy(outer.workers)
                        if outer.mutate_reg_gen_after_first_workers and outer._workers_queries >= 2 and w_out:
                            w_out[0]["reg_gen"] = int(w_out[0].get("reg_gen", 1)) + 50
                    self._send_json(200, {
                        "router_run_id": outer.router_run_id,
                        "pending_delete_workers": [],
                        "workers": w_out,
                    })
                    return
                if path == "/admin/recent-decisions":
                    if not self._check_cp_auth():
                        self._send_json(401, {"error": "unauthorized_cp"})
                        return
                    with outer._lock:
                        decs = copy.deepcopy(outer._decisions)
                    self._send_json(200, {"router_run_id": outer.router_run_id, "decisions": decs})
                    return
                self._send_json(404, {"error": "unknown_path"})

            def do_POST(self):
                if not self._check_auth():
                    self._send_json(401, {"error": "unauthorized"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw_req_body = self.rfile.read(length)
                body = json.loads(raw_req_body.decode("utf-8"))
                msgs = body.get("messages") or []
                max_tok = int(body.get("max_tokens", 16))
                comp_tok = min(max_tok, 8)
                is_turn2 = len(msgs) >= 3
                first_content = (msgs[0] or {}).get("content", "") if msgs and isinstance(msgs[0], dict) else ""
                is_mm = isinstance(first_content, list) and any(
                    isinstance(p, dict) and p.get("type") == "image_url" for p in first_content
                )
                hdrs_400 = (
                    {"X-DS-Worker-Instance": outer.worker_instance_id}
                    if (outer.kind == "candidate" and outer.emit_worker_instance_hdr and not outer.omit_400_worker_hdr)
                    else None
                )
                if is_mm and outer.custom_mm_400 is not None:
                    self._send_json(400, outer.custom_mm_400, extra_headers=hdrs_400)
                    return
                if is_mm and outer.disable_vision:
                    self._send_json(
                        400,
                        {"error": "vision_disabled", "message": "multimodal image input disabled"},
                        extra_headers=hdrs_400,
                    )
                    return
                mm_img_url = ""
                if is_mm:
                    for p in first_content:
                        if isinstance(p, dict) and p.get("type") == "image_url":
                            mm_img_url = str((p.get("image_url") or {}).get("url", ""))
                            break
                    prompt_tok = 5200 if is_turn2 else 5120
                else:
                    prompt_tok = 520 if is_turn2 else 400
                prompt_key = str(first_content) if not is_mm else mm_img_url

                extra_hdrs: dict[str, str] = {}
                with outer._lock:
                    outer._post_count += 1
                    cur_post_n = outer._post_count
                if outer.kind == "candidate" and outer.emit_worker_instance_hdr:
                    eff_wid = outer.worker_instance_id
                    if outer.drift_worker_id_after_post_n is not None and cur_post_n >= outer.drift_worker_id_after_post_n[0]:
                        eff_wid = outer.drift_worker_id_after_post_n[1]
                    extra_hdrs["X-DS-Worker-Instance"] = eff_wid
                if outer.kind == "router":
                    import urllib.parse as _uparse
                    with outer._lock:
                        outer._req_seq += 1
                        seq = outer._req_seq
                        sel_w = outer.workers[seq % max(1, len(outer.workers))] if outer.workers else {"id": "w0", "reg_gen": 1, "url": ""}
                        cands = [{"worker": w.get("reg_gen", 0), "eligible": True} for w in outer.workers]
                        sel_val = sel_w["id"] if outer.string_selected_bug else sel_w.get("reg_gen")
                        parsed_u = _uparse.urlparse(str(sel_w.get("url", "")))
                        sel_peer = outer.wrong_selected_peer or (
                            f"{parsed_u.hostname}:{parsed_u.port}" if parsed_u.hostname and parsed_u.port else ""
                        )
                        committed_wid = outer.wrong_committed_wid or sel_w.get("worker_instance_id") or outer.worker_instance_id
                        outer._decisions.append({
                            "req_seq": seq,
                            "ts_ms": int(time.time() * 1000),
                            "max_tokens": max_tok,
                            "selected": sel_val,
                            "selected_upstream_peer": sel_peer,
                            "committed_worker_instance_id": committed_wid,
                            "reason": "prefix_hit",
                            "candidates": cands,
                        })
                    if outer.emit_decision_seq:
                        extra_hdrs["X-DS-Decision-Seq"] = f"{outer.router_run_id}:{seq}"
                    # R7 H-6: Real HTTP proxy forwarding to the shared cache-aware direct backend!
                    if outer.upstream_forward_url:
                        import urllib.request as _ureq
                        fwd_hdrs = {"Content-Type": "application/json", "Accept": "text/event-stream"}
                        if outer.upstream_forward_key:
                            fwd_hdrs["Authorization"] = f"Bearer {outer.upstream_forward_key}"
                        req_f = _ureq.Request(
                            outer.upstream_forward_url.rstrip("/") + "/v1/chat/completions",
                            data=raw_req_body, headers=fwd_hdrs, method="POST",
                        )
                        with _ureq.urlopen(req_f, timeout=10) as resp_f:
                            proxied_bytes = resp_f.read()
                            prox_wid = resp_f.headers.get("X-DS-Worker-Instance")
                        if outer.emit_worker_instance_hdr:
                            if outer.wrong_committed_wid:
                                extra_hdrs["X-DS-Worker-Instance"] = outer.wrong_committed_wid
                            elif prox_wid:
                                extra_hdrs["X-DS-Worker-Instance"] = prox_wid
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        for k, v in extra_hdrs.items():
                            self.send_header(k, v)
                        self.end_headers()
                        self.wfile.write(proxied_bytes)
                        self.wfile.flush()
                        return
                    elif outer.emit_worker_instance_hdr and committed_wid:
                        extra_hdrs["X-DS-Worker-Instance"] = str(committed_wid)

                if is_mm and outer.kind == "candidate":
                    with outer._lock:
                        if is_turn2 and prompt_key in outer._seen_prompts:
                            cached_tok = 4800
                        elif is_turn2:
                            cached_tok = 64
                        else:
                            outer._seen_prompts.add(prompt_key)
                            cached_tok = 0
                elif is_turn2 and outer.kind == "candidate":
                    cached_tok = 380
                elif outer.enable_prefix_cache:
                    with outer._lock:
                        if prompt_key in outer._seen_prompts:
                            cached_tok = 350
                        else:
                            outer._seen_prompts.add(prompt_key)
                            cached_tok = 0
                else:
                    cached_tok = 0

                is_steered_tier = bool(outer.rdp_model and body.get("model") == outer.rdp_model)
                is_rdp_req = bool(is_steered_tier and not outer.noop_rdp)
                ans_chunk1 = "Deterministic RDP " if is_rdp_req else "Deterministic "
                ans_full = f"{ans_chunk1}answer."
                rdp_enabled = bool(outer.rdp_model) or any(float(x) != 0.0 for x in outer.rdp_allow)
                time.sleep(outer.ttft_delay_s)
                if not body.get("stream", False):
                    resp_payload: dict[str, Any] = {
                        "choices": [{"message": {"content": ans_full}, "finish_reason": "stop"}],
                        "usage": {
                            "prompt_tokens": prompt_tok,
                            "completion_tokens": comp_tok,
                            "prompt_tokens_details": {"cached_tokens": cached_tok},
                        },
                    }
                    if rdp_enabled and outer.emit_rdp_echo:
                        if outer.rdp_echo_override is not None:
                            resp_payload["rdp"] = (
                                outer.rdp_echo_override(body, is_steered_tier)
                                if callable(outer.rdp_echo_override)
                                else outer.rdp_echo_override
                            )
                        else:
                            resp_payload["rdp"] = {
                                "lambda": 1 if is_steered_tier else 0,
                                "alias": bool(is_steered_tier),
                                "digest16": outer.rdp_digest16 if is_steered_tier else None,
                                "phase": outer.rdp_phase,
                            }
                    self._send_json(
                        200,
                        resp_payload,
                        extra_headers=extra_hdrs,
                    )
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                for k, v in extra_hdrs.items():
                    self.send_header(k, v)
                self.end_headers()
                if outer.custom_sse_events is not None:
                    ev_list = (
                        outer.custom_sse_events(body, is_steered_tier, prompt_tok, comp_tok, cached_tok, ans_chunk1)
                        if callable(outer.custom_sse_events)
                        else outer.custom_sse_events
                    )
                    for idx_ev, ev_obj in enumerate(ev_list):
                        if idx_ev > 0:
                            time.sleep(outer.decode_delay_s)
                        self.wfile.write(f"data: {json.dumps(ev_obj)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    self.wfile.write(b"data: [DONE]\n\n")
                    self.wfile.flush()
                    return
                ev1: dict[str, Any] = {"choices": [{"delta": {"content": ans_chunk1}, "finish_reason": None}]}
                if rdp_enabled and outer.emit_rdp_echo and outer.rdp_echo_override is None:
                    ev1["rdp"] = {
                        "lambda": 1 if is_steered_tier else 0,
                        "alias": bool(is_steered_tier),
                        "digest16": outer.rdp_digest16 if is_steered_tier else None,
                        "phase": "admitted",
                    }
                self.wfile.write(f"data: {json.dumps(ev1)}\n\n".encode("utf-8"))
                self.wfile.flush()
                time.sleep(outer.decode_delay_s)
                ev2: dict[str, Any] = {
                    "choices": [{"delta": {"content": "answer."}, "finish_reason": "stop"}],
                    "usage": {
                        "prompt_tokens": prompt_tok,
                        "completion_tokens": comp_tok,
                        "prompt_tokens_details": {"cached_tokens": cached_tok},
                    },
                }
                if rdp_enabled and outer.emit_rdp_echo:
                    if outer.rdp_echo_override is not None:
                        ov = (
                            outer.rdp_echo_override(body, is_steered_tier)
                            if callable(outer.rdp_echo_override)
                            else outer.rdp_echo_override
                        )
                        if isinstance(ov, tuple) and len(ov) == 2:
                            # Allow tuple (admitted_override, done_override) via extra frame if needed
                            ev2_rdp = ov[1]
                        else:
                            ev2_rdp = ov
                        if ev2_rdp is not None:
                            ev2["rdp"] = ev2_rdp
                    else:
                        ev2["rdp"] = {
                            "lambda": 1 if is_steered_tier else 0,
                            "alias": bool(is_steered_tier),
                            "digest16": outer.rdp_digest16 if is_steered_tier else None,
                            "phase": outer.rdp_phase,
                        }
                self.wfile.write(f"data: {json.dumps(ev2)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

        class _QueuedThreadingHTTPServer(http.server.ThreadingHTTPServer):
            request_queue_size = 64

        self.httpd = _QueuedThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self._thread.start()

    def close(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class BenchmarkTests(unittest.TestCase):
    UPSTREAM_COMMIT = "9812e0dacb17baf688a02325749a48e6a8707e03"
    CANDIDATE_COMMIT = "a" * 40

    def _canonical_closure_scaffold(self) -> tuple[dict[str, Any], list[dict[str, str]], dict[str, Any], str, str, str]:
        """Build a realistic canonical shared_native_closure + generated_build_inputs + candidate_router_closure."""
        lib_cmd = "make -j4 SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda"
        front_cmd = "cargo build --release --locked"
        router_cmd = "cargo build --release --locked"
        h_hex = lambda s: hashlib.sha256(s.encode("utf-8")).hexdigest()
        toolchain = {
            tk: {
                "realpath": f"/usr/local/cuda/bin/{tk}" if tk in ("nvcc", "cicc", "ptxas", "fatbinary", "cudafe++", "nvlink") else (
                    f"/usr/local/cargo/bin/{tk}" if tk in ("rustc", "cargo") else f"/usr/bin/{tk}"
                ),
                "sha256": h_hex(f"tool:{tk}"),
                "version": f"{tk} 12.8.0",
                "ldd_sha256": h_hex(f"ldd:{tk}"),
            }
            for tk in bench_vs_upstream.REQUIRED_TOOLCHAIN_KEYS
        }
        core_deps = {
            "cuda_runtime.h": {"realpath": "/usr/local/cuda/include/cuda_runtime.h", "sha256": h_hex("hdr:cuda_runtime.h")},
            "cuda_runtime_api.h": {"realpath": "/usr/local/cuda/include/cuda_runtime_api.h", "sha256": h_hex("hdr:cuda_runtime_api.h")},
            "infiniband/verbs.h": {"realpath": "/usr/include/infiniband/verbs.h", "sha256": h_hex("hdr:verbs.h")},
            "libcudart_static.a": {"realpath": "/usr/local/cuda/lib64/libcudart_static.a", "sha256": h_hex("lib:cudart_static")},
            "libdevice.10.bc": {"realpath": "/usr/local/cuda/nvvm/libdevice/libdevice.10.bc", "sha256": h_hex("bc:libdevice.10")},
            "libibverbs.so.1": {"realpath": "/lib/x86_64-linux-gnu/libibverbs.so.1", "sha256": h_hex("lib:ibverbs")},
            "libcuda.so.1": {"realpath": "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "sha256": h_hex("lib:cuda")},
        }
        lib_hdrs = {
            "stdint.h": [
                {"root_id": "compiler_builtin_include", "realpath": "/usr/lib/clang/18/include/stdint.h", "sha256": h_hex("hdr:clang_stdint")},
                {"root_id": "usr_include", "realpath": "/usr/include/stdint.h", "sha256": h_hex("hdr:usr_stdint")},
            ],
            "cuda_runtime.h": [
                {"root_id": "cuda_include", "realpath": "/usr/local/cuda/include/cuda_runtime.h", "sha256": h_hex("hdr:cuda_runtime.h")},
            ],
        }
        front_hdrs = {
            "stdint.h": [
                {"root_id": "compiler_builtin_include", "realpath": "/usr/lib/clang/18/include/stdint.h", "sha256": h_hex("hdr:clang_stdint")},
                {"root_id": "usr_include", "realpath": "/usr/include/stdint.h", "sha256": h_hex("hdr:usr_stdint")},
            ],
        }
        lib_linker = {
            "crti.o": {"realpath": "/usr/lib/x86_64-linux-gnu/crti.o", "sha256": h_hex("obj:crti")},
            "libcudart_static.a": {"realpath": "/usr/local/cuda/lib64/libcudart_static.a", "sha256": h_hex("lib:cudart_static")},
            "libstdc++.so.6": {"realpath": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6", "sha256": h_hex("lib:stdc++")},
            "libibverbs.so.1": {"realpath": "/lib/x86_64-linux-gnu/libibverbs.so.1", "sha256": h_hex("lib:ibverbs")},
        }
        lib_runtime = {
            "libstdc++.so.6": {"realpath": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6", "sha256": h_hex("lib:stdc++")},
            "libibverbs.so.1": {"realpath": "/lib/x86_64-linux-gnu/libibverbs.so.1", "sha256": h_hex("lib:ibverbs")},
            "libcuda.so.1": {"realpath": "/usr/lib/x86_64-linux-gnu/libcuda.so.1", "sha256": h_hex("lib:cuda")},
        }
        front_linker = {
            "crt1.o": {"realpath": "/usr/lib/x86_64-linux-gnu/crt1.o", "sha256": h_hex("obj:crt1")},
            "libc.so.6": {"realpath": "/lib/x86_64-linux-gnu/libc.so.6", "sha256": h_hex("lib:libc")},
        }
        front_runtime = {
            "libc.so.6": {"realpath": "/lib/x86_64-linux-gnu/libc.so.6", "sha256": h_hex("lib:libc")},
        }
        snc = {
            "toolchain": toolchain,
            "core_cuda_and_ib_deps": core_deps,
            "lib_cuda_external_headers": lib_hdrs,
            "front_external_headers": front_hdrs,
            "lib_cuda_external_linker_inputs": lib_linker,
            "front_external_linker_inputs": front_linker,
            "lib_cuda_runtime_libs": lib_runtime,
            "front_runtime_libs": front_runtime,
            "os_release_sha256": h_hex("os-release-24.04"),
            "arch": "x86_64",
        }
        gen_inputs = [
            {"path": "build/ds41_rdp.o", "command": lib_cmd, "sha256": h_hex("obj:ds41_rdp.o")},
            {"path": "front/target/release/build/ds41-serve-1/build-script-build", "command": front_cmd, "sha256": h_hex("bin:front-bsb")},
            {"path": "front/target/release/build/ds41-serve-1/out/libds41_img.a", "command": front_cmd, "sha256": h_hex("ar:libds41_img.a")},
        ]
        r_lock_sha = h_hex("router:Cargo.lock")
        sq_sha = hashlib.sha256(self.fake_sqlite_lib.read_bytes()).hexdigest()
        router_closure = {
            "generated_build_inputs": [
                {"path": "router/target/release/build/deepseek-router-1/build-script-build", "command": router_cmd, "sha256": h_hex("bin:router-bsb")},
            ],
            "external_linker_inputs": {
                "crt1.o": {"realpath": "/usr/lib/x86_64-linux-gnu/crt1.o", "sha256": h_hex("obj:crt1")},
                "libc.so.6": {"realpath": "/lib/x86_64-linux-gnu/libc.so.6", "sha256": h_hex("lib:libc")},
            },
            "runtime_libs": {
                "libc.so.6": {"realpath": "/lib/x86_64-linux-gnu/libc.so.6", "sha256": h_hex("lib:libc")},
                "libsqlite3.so.0": {"realpath": "/usr/lib/x86_64-linux-gnu/libsqlite3.so.0", "sha256": sq_sha},
            },
            "sqlite3_runtime_lib": {
                "realpath": "/usr/lib/x86_64-linux-gnu/libsqlite3.so.0",
                "sha256": sq_sha,
                "version": "libsqlite3.so.0",
            },
            "rustc": copy.deepcopy(toolchain["rustc"]),
            "cargo": copy.deepcopy(toolchain["cargo"]),
            "cc": copy.deepcopy(toolchain["cc"]),
            "cargo_lock_sha256": r_lock_sha,
            "vendor_tree_sha256": None,
            "cargo_offline": False,
            "allow_network_build": True,
        }
        return snc, gen_inputs, router_closure, r_lock_sha, h_hex("front:Cargo.lock"), h_hex("front:decode.c")

    def _make_upstream_manifest(self, commit: str, exe_p: pathlib.Path, lib_p: pathlib.Path) -> dict[str, Any]:
        snc, gen_inputs, _, _, f_lock_sha, dec_sha = self._canonical_closure_scaffold()
        exe_sha = hashlib.sha256(exe_p.read_bytes()).hexdigest()
        lib_sha = hashlib.sha256(lib_p.read_bytes()).hexdigest()
        doc: dict[str, Any] = {
            "schema_version": 1,
            "kind": "upstream_build_manifest",
            "build_mode": "canonical_clean_archive_build",
            "canonical_recipe": True,
            "build_id": "build-deadbeef01234567",
            "git_commit": commit,
            "git_tag": "v0.22.1",
            "tag_ref": "refs/tags/v0.22.1",
            "tag_resolved_commit": commit,
            "git_clean": True,
            "hermetic_env_keys": list(bench_vs_upstream.HERMETIC_BUILD_ENV_KEYS),
            "cuda_home": "/usr/local/cuda",
            "build_commands": [
                "make -j4 SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda",
                "cargo build --release --locked",
            ],
            "build_started_at_utc": "2026-12-31T00:00:00Z",
            "build_finished_at_utc": "2026-12-31T00:01:00Z",
            "lib_path": "build/libds41_fast.so",
            "lib_size_bytes": lib_p.stat().st_size,
            "lib_sha256": lib_sha,
            "front_path": "front/target/release/ds41-serve",
            "front_size_bytes": exe_p.stat().st_size,
            "front_sha256": exe_sha,
            "front_cargo_lock_sha256": f_lock_sha,
            "front_decode_c_sha256": dec_sha,
            "lib_cuda_external_headers_sha256": hashlib.sha256(
                json.dumps(snc["lib_cuda_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "front_external_headers_sha256": hashlib.sha256(
                json.dumps(snc["front_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "generated_build_inputs": gen_inputs,
            "shared_native_closure": snc,
            "artifacts": {
                "ds41-serve": {"sha256": exe_sha, "bytes": exe_p.stat().st_size, "repo_relative_path": "front/target/release/ds41-serve"},
                "libds41_fast.so": {"sha256": lib_sha, "bytes": lib_p.stat().st_size, "repo_relative_path": "build/libds41_fast.so"},
            },
            "captured_at_utc": "2026-12-31T00:01:00Z",
        }
        doc["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(doc)
        return doc

    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = pathlib.Path(self.tmp.name)
        self.fake_exe = self.tmp_path / "ds41-serve-bin"
        self.fake_lib = self.tmp_path / "libds41_fast.so"
        self.fake_exe.write_bytes(b"ELF-UPSTREAM-SERVE-V0204")
        self.fake_lib.write_bytes(b"ELF-UPSTREAM-LIB-V0204")
        self.fake_exe_sha = hashlib.sha256(self.fake_exe.read_bytes()).hexdigest()
        self.fake_lib_sha = hashlib.sha256(self.fake_lib.read_bytes()).hexdigest()
        self.fake_sqlite_lib = self.tmp_path / "libsqlite3.so.0"
        self.fake_sqlite_lib.write_bytes(b"ELF-SQLITE3-SO-0")
        self.fake_sqlite_sha = hashlib.sha256(self.fake_sqlite_lib.read_bytes()).hexdigest()
        self.fake_router_exe = self.tmp_path / "deepseek-router-bin"
        self.fake_router_exe.write_bytes(b"ELF-CANDIDATE-ROUTER-V100")

        self.up_manifest_obj = self._make_upstream_manifest(self.UPSTREAM_COMMIT, self.fake_exe, self.fake_lib)
        self.up_manifest_path = self.tmp_path / "upstream_build_manifest.json"
        self.up_manifest_path.write_text(json.dumps(self.up_manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        self.fake_cand_exe = self.tmp_path / "ds41-serve-cand"
        self.fake_cand_lib = self.tmp_path / "libds41_fast.so.cand"
        self.fake_cand_exe.write_bytes(b"ELF-CANDIDATE-SERVE-V100")
        self.fake_cand_lib.write_bytes(b"ELF-CANDIDATE-LIB-V100")
        self.cand_manifest_obj = self._make_cand_manifest(
            self.CANDIDATE_COMMIT, self.fake_cand_exe, self.fake_cand_lib, router_exe_p=self.fake_router_exe
        )
        self.cand_manifest_path = self.tmp_path / "candidate_build_manifest.json"
        self.cand_manifest_path.write_text(json.dumps(self.cand_manifest_obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def _make_cand_manifest(
        self,
        commit: str,
        exe_p: pathlib.Path,
        lib_p: pathlib.Path,
        *,
        router_exe_p: pathlib.Path | None = None,
        build_id: str = "build-cand000011112222",
    ) -> dict[str, Any]:
        snc, gen_inputs, router_closure, r_lock_sha, f_lock_sha, dec_sha = self._canonical_closure_scaffold()
        r_exe = router_exe_p or self.fake_router_exe
        exe_sha = hashlib.sha256(exe_p.read_bytes()).hexdigest()
        lib_sha = hashlib.sha256(lib_p.read_bytes()).hexdigest()
        r_sha = hashlib.sha256(r_exe.read_bytes()).hexdigest()
        doc: dict[str, Any] = {
            "schema_version": 1,
            "kind": "candidate_build_manifest",
            "build_mode": "canonical_clean_archive_build",
            "canonical_recipe": True,
            "build_id": build_id,
            "git_commit": commit,
            "git_tag": None,
            "tag_ref": None,
            "tag_resolved_commit": None,
            "git_clean": True,
            "hermetic_env_keys": list(bench_vs_upstream.HERMETIC_BUILD_ENV_KEYS),
            "cuda_home": "/usr/local/cuda",
            "build_commands": [
                "make -j4 SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda",
                "cargo build --release --locked",
                "cargo build --release --locked",
            ],
            "build_started_at_utc": "2026-12-31T00:00:00Z",
            "build_finished_at_utc": "2026-12-31T00:01:00Z",
            "lib_path": "build/libds41_fast.so",
            "lib_size_bytes": lib_p.stat().st_size,
            "lib_sha256": lib_sha,
            "front_path": "front/target/release/ds41-serve",
            "front_size_bytes": exe_p.stat().st_size,
            "front_sha256": exe_sha,
            "front_cargo_lock_sha256": f_lock_sha,
            "front_decode_c_sha256": dec_sha,
            "router_path": "router/target/release/deepseek-router",
            "router_size_bytes": r_exe.stat().st_size,
            "router_sha256": r_sha,
            "router_cargo_lock_sha256": r_lock_sha,
            "lib_cuda_external_headers_sha256": hashlib.sha256(
                json.dumps(snc["lib_cuda_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "front_external_headers_sha256": hashlib.sha256(
                json.dumps(snc["front_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest(),
            "generated_build_inputs": gen_inputs,
            "shared_native_closure": snc,
            "candidate_router_closure": router_closure,
            "artifacts": {
                "ds41-serve": {"sha256": exe_sha, "bytes": exe_p.stat().st_size, "repo_relative_path": "front/target/release/ds41-serve"},
                "libds41_fast.so": {"sha256": lib_sha, "bytes": lib_p.stat().st_size, "repo_relative_path": "build/libds41_fast.so"},
                "deepseek-router": {"sha256": r_sha, "bytes": r_exe.stat().st_size, "repo_relative_path": "router/target/release/deepseek-router"},
            },
            "captured_at_utc": "2026-12-31T00:01:00Z",
        }
        doc["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(doc)
        return doc

    def _make_fake_proc_root(
        self,
        listen_port: int,
        *,
        pid: int = 12345,
        starttime: int = 987654,
        listen_ip_hex: str = "0100007F",
        tcp6_lines: list[str] | None = None,
        extra_tcp_lines: list[str] | None = None,
        cmdline: list[str] | None = None,
        exe_path: pathlib.Path | None = None,
        lib_path: pathlib.Path | None = None,
        map_lib_ino_override: int | None = None,
        deleted_lib: bool = False,
        sock_ino: int = 55001,
        local_fib_ips: list[str] | None = None,
        if_inet6_lines: list[str] | None = None,
        net_ns: str = "net:[4026531992]",
        is_router: bool = False,
        sqlite_lib_path: pathlib.Path | None = None,
        extra_pids: dict[int, tuple[str, int]] | None = None,
        tag: str = "default",
    ) -> pathlib.Path:
        """Build a realistic synthetic Linux /proc tree to test target-PID net_ns, competing listeners,
        typed listen_sockets, IPv4/IPv6 binding, and router libsqlite3.so* attestation (§4.1)."""
        pr = self.tmp_path / f"fake_proc_{tag}_{pid}_{listen_port}"
        if pr.exists():
            import shutil as _shutil
            _shutil.rmtree(pr)
        pdir = pr / str(pid)
        (pdir / "fd").mkdir(parents=True)
        (pdir / "net").mkdir(parents=True)
        (pdir / "ns").mkdir(parents=True)
        os.symlink(net_ns, pdir / "ns" / "net")
        exe_p = exe_path or (self.fake_router_exe if is_router else self.fake_exe)
        lib_p = lib_path or self.fake_lib
        sq_p = sqlite_lib_path or self.fake_sqlite_lib
        stat_fields = ["S"] + ["0"] * 18 + [str(starttime)] + ["0"] * 10
        comm = "deepseek-router" if is_router else "ds41-serve"
        (pdir / "stat").write_text(f"{pid} ({comm}) " + " ".join(stat_fields) + "\n", encoding="utf-8")
        os.symlink(str(exe_p), pdir / "exe")
        if is_router:
            argv = cmdline if cmdline is not None else [str(exe_p), "--listen", f"127.0.0.1:{listen_port}"]
            st_sq = sq_p.stat()
            map_ino = map_lib_ino_override if map_lib_ino_override is not None else st_sq.st_ino
            sq_name = f"{sq_p} (deleted)" if deleted_lib else str(sq_p)
            (pdir / "maps").write_text(f"7f0000000000-7f0000100000 r-xp 00000000 08:01 {map_ino} {sq_name}\n", encoding="utf-8")
        else:
            argv = cmdline if cmdline is not None else [str(exe_p), "--bind", f"127.0.0.1:{listen_port}", "--rank", "0"]
            st_lib = lib_p.stat()
            map_ino = map_lib_ino_override if map_lib_ino_override is not None else st_lib.st_ino
            lib_map_name = f"{lib_p} (deleted)" if deleted_lib else str(lib_p)
            (pdir / "maps").write_text(f"7f0000000000-7f0000100000 r-xp 00000000 08:01 {map_ino} {lib_map_name}\n", encoding="utf-8")
        (pdir / "cmdline").write_bytes(b"\x00".join(a.encode("utf-8") for a in argv) + b"\x00")
        os.symlink(f"socket:[{sock_ino}]", pdir / "fd" / "3")
        tcp_rows = [
            "  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode",
        ]
        if listen_ip_hex is not None:
            tcp_rows.append(
                f"   0: {listen_ip_hex}:{listen_port:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 {sock_ino}"
            )
        for idx_ex, row in enumerate(extra_tcp_lines or (), start=1):
            tcp_rows.append(f"   {idx_ex}: {row}")
        (pdir / "net" / "tcp").write_text("\n".join(tcp_rows) + "\n", encoding="utf-8")
        if tcp6_lines is not None:
            t6_rows = ["  sl  local_address                         remote_address                        st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode"]
            t6_rows.extend(tcp6_lines)
            (pdir / "net" / "tcp6").write_text("\n".join(t6_rows) + "\n", encoding="utf-8")
        fib_lines = ["Local:\n"]
        for lip in (local_fib_ips or ["127.0.0.1"]):
            fib_lines.append(f"     |-- {lip}\n")
            fib_lines.append("        /32 host LOCAL\n")
        (pdir / "net" / "fib_trie").write_text("".join(fib_lines), encoding="utf-8")
        if if_inet6_lines is not None:
            (pdir / "net" / "if_inet6").write_text("\n".join(if_inet6_lines) + "\n", encoding="utf-8")
        for opid, (ons, osock) in (extra_pids or {}).items():
            op = pr / str(opid)
            (op / "fd").mkdir(parents=True)
            (op / "ns").mkdir(parents=True)
            os.symlink(ons, op / "ns" / "net")
            os.symlink(f"socket:[{osock}]", op / "fd" / "3")
        return pr

    def _make_live_attester(self, base_url: str, listen_port: int, *, tag: str = "live", net_ns: str = "net:[4026531992]") -> Any:
        pr = self._make_fake_proc_root(listen_port, tag=tag, net_ns=net_ns)
        return lambda phase: bench_vs_upstream.probe_baseline_runtime_attestation(base_url, 12345, proc_root=str(pr))

    def _make_cand_attester(
        self,
        base_url: str,
        listen_port: int,
        *,
        tag: str = "cand",
        exe_path: pathlib.Path | None = None,
        lib_path: pathlib.Path | None = None,
        net_ns: str = "net:[4026531992]",
    ) -> Any:
        pr = self._make_fake_proc_root(
            listen_port,
            pid=22345,
            starttime=876543,
            exe_path=exe_path or self.fake_cand_exe,
            lib_path=lib_path or self.fake_cand_lib,
            sock_ino=66001,
            net_ns=net_ns,
            tag=tag,
        )
        return lambda phase: bench_vs_upstream.probe_candidate_runtime_attestation(base_url, 22345, proc_root=str(pr))

    def _make_router_attester(
        self,
        router_url: str,
        listen_port: int,
        *,
        tag: str = "router",
        net_ns: str = "net:[4026531992]",
        sqlite_realpath: str = "/usr/lib/x86_64-linux-gnu/libsqlite3.so.0",
        sqlite_sha256: str | None = None,
    ) -> Any:
        pr = self._make_fake_proc_root(
            listen_port,
            pid=32345,
            starttime=765432,
            exe_path=self.fake_router_exe,
            sock_ino=77001,
            net_ns=net_ns,
            is_router=True,
            sqlite_lib_path=self.fake_sqlite_lib,
            tag=tag,
        )
        want_sha = sqlite_sha256 or self.fake_sqlite_sha

        def _att(phase: str) -> dict[str, Any]:
            doc = bench_vs_upstream.probe_router_runtime_attestation(router_url, 32345, proc_root=str(pr))
            doc["sqlite3_runtime_lib"] = {"realpath": sqlite_realpath, "sha256": want_sha}
            doc["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(doc)
            return doc

        return _att

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_r5_h15_h10_end_to_end_wrapper_to_headline_qualification_h1_to_h6(self) -> None:
        """Audit R5 H-15 & H-10 + R6 H-9/H-10/H-11 + R7 H-6/H-8 + R8 H-8/H-9/M-1/M-2:
        Verify REAL wrapper negative controls & direct H6 execution AND full H1–H6 qualification
        using clean-archive build manifest + live pre/post socket-bound /proc runtime attestation!"""
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.018, decode_delay_s=0.018)
        srv_cold = _MockServer(
            kind="candidate", api_key="lane-key-123", math_prov_sig="0x0000000000000000",
            reuse_exact=1, pf_yield_new=1025, ttft_delay_s=0.014, decode_delay_s=0.014,
        )
        srv_k0_cold = _MockServer(
            kind="candidate", api_key="lane-key-123", math_prov_sig="0x0000000000000000",
            reuse_exact=1, pf_yield_new=1025, admit_k=0, ttft_delay_s=0.004, decode_delay_s=0.004,
        )
        srv_reuse = _MockServer(
            kind="candidate", api_key="lane-key-123", math_prov_sig="0x0000000000000000", reuse_exact=0,
            pf_yield_new=1025, rdp_allow=[0.0, 1.0], rdp_model="rdp-a",
            ttft_delay_s=0.012, decode_delay_s=0.016, enable_prefix_cache=True,
        )
        srv_k0_warm = _MockServer(
            kind="candidate", api_key="lane-key-123", math_prov_sig="0x0000000000000000",
            reuse_exact=0, pf_yield_new=1025, rdp_allow=[0.0, 1.0], admit_k=0, ttft_delay_s=0.004, decode_delay_s=0.004,
        )
        srv_ced = _MockServer(
            kind="candidate", api_key="lane-key-123", math_prov_sig="0x0000000000000001", reuse_exact=0,
            pf_yield_new=4096, rdp_allow=[0.0, 1.0], rdp_model="rdp-ced", ttft_delay_s=0.008, decode_delay_s=0.012,
        )
        srv_k0_ced = _MockServer(
            kind="candidate", api_key="lane-key-123", math_prov_sig="0x0000000000000001",
            reuse_exact=0, pf_yield_new=4096, rdp_allow=[0.0, 1.0], admit_k=0, ttft_delay_s=0.004, decode_delay_s=0.004,
        )
        srv_router = _MockServer(
            kind="router", api_key="client-key-999", ttft_delay_s=0.009, decode_delay_s=0.012,
            workers=[{
                "id": "ring-a", "url": srv_reuse.url, "reg_gen": 11,
                "worker_instance_id": srv_reuse.worker_instance_id, "expected_hosts": ["a1", "a2", "a3", "a4"],
            }],
            upstream_forward_url=srv_reuse.url, upstream_forward_key="lane-key-123",
        )
        try:
            res_root = self.tmp_path / "results"
            wrapper = str(BENCH_DIR / "run_vs_upstream.sh")
            common = ["--repeats", "6", "--prompt-tokens", "64", "--max-tokens", "16"]
            src_rev = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
            src_commit = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
            cand_manifest_head = self._make_cand_manifest(src_commit, self.fake_cand_exe, self.fake_cand_lib)
            cand_manifest_head_path = self.tmp_path / "cand_head.manifest.json"
            cand_manifest_head_path.write_text(json.dumps(cand_manifest_head, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            live_att = self._make_live_attester(srv_up.url, srv_up.port, tag="h1h6")

            # R6 H-11, R8 H-8, R9 H-7 & §4.1 negatives: Wrapper WITHOUT manifests or candidate/router PIDs MUST FAIL!
            r_no_mf = subprocess.run(
                ["bash", wrapper, "--baseline-url", srv_up.url, "--candidate-url", srv_cold.url,
                 "--api-key", "lane-key-123", "--profile", "tp4-strict-cold", "--tracks", "T1",
                 "--out-dir", str(self.tmp_path / "no_mf")] + common,
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_no_mf.returncode, 0)
            r_no_pid = subprocess.run(
                ["bash", wrapper, "--baseline-url", srv_up.url, "--candidate-url", srv_cold.url,
                 "--baseline-build-manifest", str(self.up_manifest_path),
                 "--candidate-build-manifest", str(cand_manifest_head_path),
                 "--api-key", "lane-key-123", "--profile", "tp4-strict-cold", "--tracks", "T1",
                 "--out-dir", str(self.tmp_path / "no_pid")] + common,
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_no_pid.returncode, 0)
            r_no_cand_mf = subprocess.run(
                ["bash", wrapper, "--direct-url", srv_reuse.url, "--candidate-url", srv_router.url,
                 "--router-admin-url", srv_router.url, "--direct-api-key", "lane-key-123", "--api-key", "client-key-999",
                 "--profile", "tp4-strict-decode-reuse", "--tracks", "T6a",
                 "--out-dir", str(self.tmp_path / "no_cand_mf_t6a")] + common,
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_no_cand_mf.returncode, 0)
            r_no_rpid = subprocess.run(
                ["bash", wrapper, "--direct-url", srv_reuse.url, "--candidate-url", srv_router.url,
                 "--candidate-build-manifest", str(cand_manifest_head_path), "--candidate-pid", "22345",
                 "--router-admin-url", srv_router.url, "--direct-api-key", "lane-key-123", "--api-key", "client-key-999",
                 "--profile", "tp4-strict-decode-reuse", "--tracks", "T6a",
                 "--out-dir", str(self.tmp_path / "no_rpid_t6a")] + common,
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_no_rpid.returncode, 0)

            def _emit_upstream_track(sub: str, track: str, cand_srv: _MockServer, profile: str, conc: int, hl_rows: list[tuple[str, str]]) -> None:
                odir = res_root / sub
                odir.mkdir(parents=True, exist_ok=True)
                cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / f"{profile}.conf").read_bytes()).hexdigest()[:16]
                cand_att = self._make_cand_attester(cand_srv.url, cand_srv.port, tag=f"cand_{sub}_{track}")
                b_doc, c_doc = bench_vs_upstream.run_paired_ab(
                    track, srv_up.url, cand_srv.url, "deepseek-v4.1-flash-1214",
                    repeats=6, concurrency=conc, prompt_tokens=64, max_tokens=16, workload_seed=20261230,
                    api_key="lane-key-123", baseline_api_key="",
                    baseline_kind="upstream", source_revision=src_rev, source_commit=src_commit,
                    baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                    profile=profile, configuration_digest=cfg_dig, topology="tp4-switched",
                    baseline_build_manifest=self.up_manifest_obj,
                    runtime_attester_fn=live_att,
                    candidate_build_manifest=cand_manifest_head,
                    candidate_attester_fn=cand_att,
                )
                bp = odir / f"{track}_baseline.json"
                cp = odir / f"{track}_candidate.json"
                bp.write_text(json.dumps(b_doc, indent=2) + "\n", encoding="utf-8")
                cp.write_text(json.dumps(c_doc, indent=2) + "\n", encoding="utf-8")
                all_recs = []
                for hid, fld in hl_rows:
                    recs = bench_vs_upstream.build_comparison_evidence(
                        b_doc, c_doc,
                        claim_id=f"{hid}_{track.lower()}_{profile}",
                        source_revision=src_rev, baseline_revision="v0.22.1",
                        configuration_digest=cfg_dig, topology="tp4-switched",
                        limitations=f"Balanced A-B-B-A paired blocks ({profile}).",
                        baseline_raw_reference=str(bp), raw_result_reference=str(cp),
                        profile=profile, headline_id=hid, baseline_kind="upstream",
                        baseline_commit=self.UPSTREAM_COMMIT,
                    )
                    all_recs.extend([r for r in recs if r["metric"] == fld])
                (odir / f"{track}.evidence.json").write_text(json.dumps(all_recs, indent=2) + "\n", encoding="utf-8")

            # 0. Canonical T0 parity reports bound to cand_manifest_head_path + live candidate runtime attestation for ALL headline profiles!
            for sub, prof, csrv, k0srv, rdp_m in (
                ("cold", "tp4-strict-cold", srv_cold, srv_k0_cold, None),
                ("reuse", "tp4-strict-decode-reuse", srv_reuse, srv_k0_warm, "rdp-a"),
                ("ced128", "tp4-low-ttft-ced128", srv_ced, srv_k0_ced, "rdp-ced"),
            ):
                t0_out = res_root / sub / "T0_parity.json"
                t0_cand_att = self._make_cand_attester(csrv.url, csrv.port, tag=f"t0_{sub}")
                t0_rep, t0_rc = verify_parity.run_t0(
                    url=csrv.url,
                    ref_k0_url=k0srv.url,
                    api_key="lane-key-123",
                    profile=prof,
                    rdp_model=rdp_m,
                    candidate_build_manifest=cand_manifest_head_path,
                    candidate_pid=22345,
                    candidate_attester_fn=t0_cand_att,
                    headline_toml=BENCH_DIR / "headline.toml",
                    out=t0_out,
                )
                self.assertEqual(t0_rc, 0, msg=f"T0 {prof} failed: {t0_rep}")

            # 1. H3 & H4 (T1 strict-cold), 2. H1 (T2) & H5 (T5 @ C=8), 3. H2 (T2 ced128)
            _emit_upstream_track("cold", "T1", srv_cold, "tp4-strict-cold", 1, [("H3", "ttft_ms"), ("H4", "decode_tok_s")])
            _emit_upstream_track("reuse", "T2", srv_reuse, "tp4-strict-decode-reuse", 1, [("H1", "ttft_ms")])
            _emit_upstream_track("reuse", "T5", srv_reuse, "tp4-strict-decode-reuse", 8, [("H5", "aggregate_tok_s")])
            _emit_upstream_track("ced128", "T2", srv_ced, "tp4-low-ttft-ced128", 1, [("H2", "ttft_ms")])

            # 4. H6 (T6a): Direct ds41-serve (attested via candidate_build_manifest + live direct PID!) vs deepseek-router (+ router_att)
            odir_r = res_root / "router"
            odir_r.mkdir(parents=True, exist_ok=True)
            cfg_reuse = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
            cand_att_direct = self._make_cand_attester(srv_reuse.url, srv_reuse.port, tag="cand_t6a_direct")
            router_att = self._make_router_attester(srv_router.url, srv_router.port, tag="router_t6a")
            b_t6a, c_t6a = bench_vs_upstream.run_paired_ab(
                "T6a", srv_reuse.url, srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=6, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=20261230,
                api_key="client-key-999", baseline_api_key="lane-key-123",
                router_admin_url=srv_router.url,
                baseline_kind="direct", source_revision=src_rev, source_commit=src_commit,
                baseline_revision=src_rev, baseline_commit=src_commit,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_reuse, topology="tp4-switched",
                candidate_build_manifest=cand_manifest_head,
                candidate_attester_fn=cand_att_direct,
                router_attester_fn=router_att,
            )
            bp6, cp6 = odir_r / "T6a_baseline.json", odir_r / "T6a_candidate.json"
            bp6.write_text(json.dumps(b_t6a, indent=2) + "\n", encoding="utf-8")
            cp6.write_text(json.dumps(c_t6a, indent=2) + "\n", encoding="utf-8")
            recs6 = bench_vs_upstream.build_comparison_evidence(
                b_t6a, c_t6a,
                claim_id="H6_t6a_tp4-strict-decode-reuse",
                source_revision=src_rev, baseline_revision=src_rev,
                configuration_digest=cfg_reuse, topology="tp4-switched",
                limitations="Balanced A-B-B-A direct ds41-serve vs deepseek-router.",
                baseline_raw_reference=str(bp6), raw_result_reference=str(cp6),
                profile="tp4-strict-decode-reuse", headline_id="H6", baseline_kind="direct",
                baseline_commit=src_commit,
            )
            (odir_r / "T6a.evidence.json").write_text(json.dumps(recs6, indent=2) + "\n", encoding="utf-8")

            # Full H1–H6 qualification MUST PASS via render_tables.py CLI!
            rq = subprocess.run(
                [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(res_root),
                 "--qualify-headline", str(BENCH_DIR / "headline.toml")],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(rq.returncode, 0, msg=f"headline qualification failed:\n{rq.stdout}\n{rq.stderr}")
            self.assertIn("Headline qualification PASS", rq.stdout)

            # Negative controls on --qualify-headline (R5 H-10 + R8 M-1):
            # A. Empty dir MUST FAIL
            empty_dir = self.tmp_path / "empty"
            empty_dir.mkdir()
            re_empty = subprocess.run(
                [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(empty_dir),
                 "--qualify-headline", str(BENCH_DIR / "headline.toml")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(re_empty.returncode, 0)

            # B. Replacing H2's raw candidate with H1's raw candidate (0x0 math_prov_sig + shared raw file) MUST FAIL!
            ced_ev_p = res_root / "ced128" / "T2.evidence.json"
            orig_ced_ev = ced_ev_p.read_text(encoding="utf-8")
            ev_data = json.loads(orig_ced_ev)
            for item in ev_data:
                item["baseline_raw_reference"] = str(res_root / "reuse" / "T2_baseline.json")
                item["raw_result_reference"] = str(res_root / "reuse" / "T2_candidate.json")
                item["candidate_math_prov_sig"] = "0x0000000000000000"
            ced_ev_p.write_text(json.dumps(ev_data, indent=2), encoding="utf-8")
            re_swap = subprocess.run(
                [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(res_root),
                 "--qualify-headline", str(BENCH_DIR / "headline.toml")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(re_swap.returncode, 0)
            ced_ev_p.write_text(orig_ced_ev, encoding="utf-8")

            # C. R8 M-1 & R9 H-7: Mixed candidate_commit AND mixed candidate_build_manifest_sha256 across H1–H6 MUST FAIL!
            alt_commit = "b" * 40 if src_commit != "b" * 40 else "c" * 40
            alt_cm = self._make_cand_manifest(alt_commit, self.fake_cand_exe, self.fake_cand_lib, build_id="build-altcommit123456")
            ced_c_p = res_root / "ced128" / "T2_candidate.json"
            orig_ced_c = ced_c_p.read_text(encoding="utf-8")
            ced_c_obj = json.loads(orig_ced_c)
            ced_c_obj["provenance"]["git_commit"] = alt_commit
            ced_c_obj["provenance"]["build_manifest"] = alt_cm
            ced_c_obj["provenance"]["build_manifest_sha256"] = alt_cm["content_sha256"]
            ced_c_p.write_text(json.dumps(ced_c_obj, indent=2) + "\n", encoding="utf-8")
            ced_ev_alt = json.loads(orig_ced_ev)
            for item in ced_ev_alt:
                item["candidate_commit"] = alt_commit
                item["candidate_build_manifest_sha256"] = alt_cm["content_sha256"]
            ced_ev_p.write_text(json.dumps(ced_ev_alt, indent=2) + "\n", encoding="utf-8")
            re_mixed = subprocess.run(
                [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(res_root),
                 "--qualify-headline", str(BENCH_DIR / "headline.toml")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(re_mixed.returncode, 0)
            self.assertIn("mixed candidate_commit", re_mixed.stderr)

            # C2 (R9 H-7): SAME candidate_commit, DIFFERENT candidate_build_manifest_sha256 across H1–H6 -> MUST FAIL!
            diff_cm = self._make_cand_manifest(src_commit, self.fake_cand_exe, self.fake_cand_lib, build_id="build-otherbuild99999")
            ced_c_obj2 = json.loads(orig_ced_c)
            ced_c_obj2["provenance"]["build_manifest"] = diff_cm
            ced_c_obj2["provenance"]["build_manifest_sha256"] = diff_cm["content_sha256"]
            ced_c_p.write_text(json.dumps(ced_c_obj2, indent=2) + "\n", encoding="utf-8")
            ced_ev_alt2 = json.loads(orig_ced_ev)
            for item in ced_ev_alt2:
                item["candidate_build_manifest_sha256"] = diff_cm["content_sha256"]
            ced_ev_p.write_text(json.dumps(ced_ev_alt2, indent=2) + "\n", encoding="utf-8")
            re_mixed_bm = subprocess.run(
                [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(res_root),
                 "--qualify-headline", str(BENCH_DIR / "headline.toml")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(re_mixed_bm.returncode, 0)
            self.assertIn("mixed candidate_build_manifest_sha256", re_mixed_bm.stderr)
            ced_c_p.write_text(orig_ced_c, encoding="utf-8")
            ced_ev_p.write_text(orig_ced_ev, encoding="utf-8")

            # D. R8 M-1: Ambiguous duplicate headline match (two verified files matching H6) MUST FAIL!
            t6a_ev_p = res_root / "router" / "T6a.evidence.json"
            orig_t6a = t6a_ev_p.read_text(encoding="utf-8")
            dup_p = res_root / "router" / "T6a_dup.evidence.json"
            dup_data = json.loads(orig_t6a)
            for item in dup_data:
                item["claim_id"] = "H6_dup_" + item["claim_id"]
            dup_p.write_text(json.dumps(dup_data, indent=2) + "\n", encoding="utf-8")
            re_dup = subprocess.run(
                [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(res_root),
                 "--qualify-headline", str(BENCH_DIR / "headline.toml")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(re_dup.returncode, 0)
            self.assertIn("ambiguous duplicate", re_dup.stderr)
            dup_p.unlink()

            # E. R8 M-2: Non-integer concurrency (8.0 or True) MUST FAIL ordinary render_tables.py --check AND normal rendering!
            t5_ev_p = res_root / "reuse" / "T5.evidence.json"
            orig_t5 = t5_ev_p.read_text(encoding="utf-8")
            for bad_c in (8.0, True):
                t5_bad = json.loads(orig_t5)
                t5_bad[0]["concurrency"] = bad_c
                t5_ev_p.write_text(json.dumps(t5_bad, indent=2) + "\n", encoding="utf-8")
                rc_chk = subprocess.run(
                    [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(res_root / "reuse"), "--check"],
                    capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(rc_chk.returncode, 0, msg=f"--check must reject concurrency={bad_c!r}")
                rc_rnd = subprocess.run(
                    [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(res_root / "reuse")],
                    capture_output=True, text=True, check=False,
                )
                self.assertNotEqual(rc_rnd.returncode, 0, msg=f"normal render must reject concurrency={bad_c!r}")
            t5_ev_p.write_text(orig_t5, encoding="utf-8")

            # F. R8 M-2: Wrapper rejects float concurrency = 1.0 in headline.toml (no int() coercion)!
            bad_hl = self.tmp_path / "bad_headline.toml"
            bad_hl.write_text(
                (BENCH_DIR / "headline.toml").read_text(encoding="utf-8").replace("concurrency = 1", "concurrency = 1.0", 1),
                encoding="utf-8",
            )
            r_bad_hl = subprocess.run(
                ["bash", wrapper, "--direct-url", srv_reuse.url, "--candidate-url", srv_router.url,
                 "--router-admin-url", srv_router.url, "--direct-api-key", "lane-key-123", "--api-key", "client-key-999",
                 "--headline-toml", str(bad_hl), "--profile", "tp4-strict-decode-reuse", "--tracks", "T2",
                 "--out-dir", str(self.tmp_path / "bad_hl_out")] + common,
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_bad_hl.returncode, 0)

            # G. Tampering H6 to declare baseline_revision="v0.22.1" MUST FAIL!
            t6a_data = json.loads(orig_t6a)
            for item in t6a_data:
                item["baseline_revision"] = "v0.22.1"
            t6a_ev_p.write_text(json.dumps(t6a_data, indent=2), encoding="utf-8")
            re_h6 = subprocess.run(
                [sys.executable, str(BENCH_DIR / "render_tables.py"), "--results-dir", str(res_root),
                 "--qualify-headline", str(BENCH_DIR / "headline.toml")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(re_h6.returncode, 0)
        finally:
            for s in (srv_up, srv_cold, srv_k0_cold, srv_reuse, srv_k0_warm, srv_ced, srv_k0_ced, srv_router):
                s.close()

    def test_r5_h11_h12_h13_physical_timing_t2_cold_and_h5_c8_aggregate_enforcement(self) -> None:
        """Audit R5 H-11, H-12, H-13: Rejects C=2 for H5, rejects duplicated/cached T2 cold turns, rejects partial T2 reuse,
        and rejects physically impossible timings (total_ms < ttft_ms), completion_tokens > max_tokens, and wrong decode_tok_s!"""
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.005, decode_delay_s=0.008)
        srv_reuse = _MockServer(kind="candidate", math_prov_sig="0x0000000000000000", reuse_exact=0, ttft_delay_s=0.004, decode_delay_s=0.008)
        try:
            # 1. T2 negative controls (R5 H-12)
            live_att_t2 = self._make_live_attester(srv_up.url, srv_up.port, tag="t2neg")
            cand_att_t2 = self._make_cand_attester(srv_reuse.url, srv_reuse.port, tag="t2cand")
            prov_kw = dict(
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-decode-reuse",
                configuration_digest=hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16],
                topology="tp4-switched", baseline_build_manifest=self.up_manifest_obj,
                runtime_attester_fn=live_att_t2,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att_t2,
            )
            b_t2, c_t2 = bench_vs_upstream.run_paired_ab(
                "T2", srv_up.url, srv_reuse.url, "deepseek-v4.1-flash-1214",
                repeats=4, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=7,
                **prov_kw,
            )
            # Duplicate cold Turn-1 cached record MUST FAIL!
            c_dup = copy.deepcopy(c_t2)
            c_dup["cold_turn1_samples"] = [copy.deepcopy(c_t2["request_samples"][0]) for _ in range(4)]
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_t2, c_dup, claim_id="t2", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=prov_kw["configuration_digest"], topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json", profile="tp4-strict-decode-reuse",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            # Candidate with only 1 of 4 warm pairs having cache hit MUST FAIL!
            c_part = copy.deepcopy(c_t2)
            for idx in range(1, 4):
                c_part["request_samples"][idx]["cached_tokens"] = 0
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_t2, c_part, claim_id="t2", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=prov_kw["configuration_digest"], topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json", profile="tp4-strict-decode-reuse",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )

            # 2. Physical contradictions (R5 H-13)
            b_t1, c_t1 = bench_vs_upstream.run_paired_ab(
                "T1", srv_up.url, srv_reuse.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=9,
                **prov_kw,
            )
            # 2a: total_ms < ttft_ms MUST FAIL!
            c_imp = copy.deepcopy(c_t1)
            c_imp["request_samples"][0]["ttft_ms"] = 80.0
            c_imp["request_samples"][0]["total_ms"] = 10.0
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_t1, c_imp, claim_id="t1", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=prov_kw["configuration_digest"], topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json", profile="tp4-strict-decode-reuse",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            # 2b: completion_tokens > max_tokens MUST FAIL!
            c_over = copy.deepcopy(c_t1)
            c_over["request_samples"][0]["completion_tokens"] = 32
            c_over["request_samples"][0]["max_tokens"] = 16
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_t1, c_over, claim_id="t1", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=prov_kw["configuration_digest"], topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json", profile="tp4-strict-decode-reuse",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            # 2c: Tampered decode_tok_s contradicting timestamps MUST FAIL!
            c_dec = copy.deepcopy(c_t1)
            c_dec["request_samples"][0]["decode_tok_s"] = 99999.0
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_t1, c_dec, claim_id="t1", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=prov_kw["configuration_digest"], topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json", profile="tp4-strict-decode-reuse",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )

            # 3. T5 C=2 rejected for H5 headline qualification AND aggregate_tok_s emitted & verified (R5 H-11)!
            b_t5, c_t5 = bench_vs_upstream.run_paired_ab(
                "T5", srv_up.url, srv_reuse.url, "deepseek-v4.1-flash-1214",
                repeats=6, concurrency=2, prompt_tokens=64, max_tokens=16, workload_seed=11,
                **prov_kw,
            )
            recs_t5 = bench_vs_upstream.build_comparison_evidence(
                b_t5, c_t5, claim_id="H5_t5_tp4-strict-decode-reuse", source_revision="v1", baseline_revision="v0.22.1",
                configuration_digest=prov_kw["configuration_digest"],
                topology="tp4-switched", limitations="test", baseline_raw_reference="b.json", raw_result_reference="c.json",
                profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                baseline_commit=self.UPSTREAM_COMMIT,
            )
            self.assertTrue(any(r["metric"] == "aggregate_tok_s" for r in recs_t5))
            # Passing C=2 record into headline qualification MUST FAIL (H5 requires C=8)!
            with self.assertRaises(ValueError):
                render_tables.verify_headline_qualification(recs_t5, BENCH_DIR / "headline.toml")
        finally:
            srv_up.close()
            srv_reuse.close()

    def test_r5_h14_t6b_authoritative_decision_seq_correlation_and_reg_gen_stability(self) -> None:
        """Audit R5 H-14: T6b requires 1:1 X-DS-Decision-Seq correlation, int reg_gen, and unchanged pre/post reg_gen mapping!"""
        workers = [
            {"id": "ring-a", "url": "http://127.0.0.1:8001", "reg_gen": 11},
            {"id": "ring-b", "url": "http://127.0.0.1:8002", "reg_gen": 12},
        ]
        # 1. Good router -> PASS with exact matched_decisions!
        srv_ok = _MockServer(kind="router", workers=workers, emit_decision_seq=True)
        try:
            doc, rc = bench_vs_upstream.run_single_track(
                "T6b", srv_ok.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=5,
                router_admin_url=srv_ok.url,
            )
            self.assertEqual(rc, 0, msg=doc)
            self.assertEqual(len(doc["matched_decisions"]), 3)
        finally:
            srv_ok.close()

        # 2. Missing X-DS-Decision-Seq header (unrelated traffic) -> FAIL!
        srv_no_hdr = _MockServer(kind="router", workers=workers, emit_decision_seq=False)
        try:
            doc, rc = bench_vs_upstream.run_single_track(
                "T6b", srv_no_hdr.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=5,
                router_admin_url=srv_no_hdr.url,
            )
            self.assertEqual(rc, 1)
        finally:
            srv_no_hdr.close()

        # 3. String worker ID in `selected` (bypassing reg_gen) -> FAIL!
        srv_str = _MockServer(kind="router", workers=workers, string_selected_bug=True)
        try:
            doc, rc = bench_vs_upstream.run_single_track(
                "T6b", srv_str.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=5,
                router_admin_url=srv_str.url,
            )
            self.assertEqual(rc, 1)
        finally:
            srv_str.close()

        # 4. Worker reg_gen changes mid-run -> FAIL!
        srv_drift = _MockServer(kind="router", workers=workers, mutate_reg_gen_after_first_workers=True)
        try:
            doc, rc = bench_vs_upstream.run_single_track(
                "T6b", srv_drift.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=5,
                router_admin_url=srv_drift.url,
            )
            self.assertEqual(rc, 1)
        finally:
            srv_drift.close()

    def test_r6_h9_h10_h11_t6a_correlation_c8_overlap_and_bound_provenance(self) -> None:
        """Audit R6 H-9, H-10 & H-11: Reject unrelated H6 candidate / router routing to wrong worker,
        reject 8 serial disjoint requests as C=8, and reject missing/conflicting/tampered raw provenance & build manifests!"""
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.015, decode_delay_s=0.015)
        srv_direct = _MockServer(kind="candidate", math_prov_sig="0x0000000000000000", reuse_exact=0, ttft_delay_s=0.012, decode_delay_s=0.015)
        srv_other = _MockServer(kind="candidate", math_prov_sig="0x0000000000000001", reuse_exact=0, ttft_delay_s=0.004, decode_delay_s=0.010)
        srv_router_nohdr = _MockServer(
            kind="router", emit_decision_seq=False, ttft_delay_s=0.008, decode_delay_s=0.010,
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
        )
        srv_router_wrong_worker = _MockServer(
            kind="router", emit_decision_seq=True, ttft_delay_s=0.008, decode_delay_s=0.010,
            workers=[
                {"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id},
                {"id": "ring-other", "url": srv_other.url, "reg_gen": 12, "worker_instance_id": srv_other.worker_instance_id},
            ],
        )
        try:
            cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
            cand_att_dir = self._make_cand_attester(srv_direct.url, srv_direct.port, tag="r6dir")
            router_att_nh = self._make_router_attester(srv_router_nohdr.url, srv_router_nohdr.port, tag="r6nh")
            router_att_ww = self._make_router_attester(srv_router_wrong_worker.url, srv_router_wrong_worker.port, tag="r6ww")

            # H-9a: H6 candidate with NO X-DS-Decision-Seq header -> status FAIL and build_comparison_evidence MUST REJECT!
            b_nohdr, c_nohdr = bench_vs_upstream.run_paired_ab(
                "T6a", srv_direct.url, srv_router_nohdr.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=31,
                router_admin_url=srv_router_nohdr.url,
                baseline_kind="direct", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v1", baseline_commit=self.CANDIDATE_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att_dir,
                router_attester_fn=router_att_nh,
            )
            self.assertEqual(c_nohdr["status"], "FAIL")
            c_nohdr_forced = copy.deepcopy(c_nohdr)
            c_nohdr_forced["status"] = "OK"
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_nohdr, c_nohdr_forced, claim_id="H6", source_revision="v1", baseline_revision="v1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H6", baseline_kind="direct",
                    baseline_commit=self.CANDIDATE_COMMIT,
                )

            # H-9b: Multi-worker router selecting ring-other instead of direct baseline -> status FAIL & REJECTED!
            b_ww, c_ww = bench_vs_upstream.run_paired_ab(
                "T6a", srv_direct.url, srv_router_wrong_worker.url, "deepseek-v4.1-flash-1214",
                repeats=4, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=32,
                router_admin_url=srv_router_wrong_worker.url,
                baseline_kind="direct", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v1", baseline_commit=self.CANDIDATE_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att_dir,
                router_attester_fn=router_att_ww,
            )
            self.assertEqual(c_ww["status"], "FAIL")

            # H-10: H5 C=8 fixture serialized into 8 disjoint intervals -> peak_concurrency == 1 < 8 -> REJECTED!
            live_att_c8 = self._make_live_attester(srv_up.url, srv_up.port, tag="c8")
            b_c8, c_c8 = bench_vs_upstream.run_paired_ab(
                "T5", srv_up.url, srv_direct.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=8, prompt_tokens=32, max_tokens=16, workload_seed=33,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj,
                runtime_attester_fn=live_att_c8,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att_dir,
            )
            self.assertTrue(all(b["peak_concurrency"] == 8 for b in c_c8["samples"]))
            c_serial = copy.deepcopy(c_c8)
            for blk_id in range(3):
                blk_reqs = [r for r in c_serial["request_samples"] if r["block_id"] == blk_id]
                orig_bs = int(c_serial["samples"][blk_id]["block_start_ns"])
                orig_be = int(c_serial["samples"][blk_id]["block_end_ns"])
                slot_ns = max(100_000, (orig_be - orig_bs) // len(blk_reqs))
                for idx, r in enumerate(blk_reqs):
                    rs_ns = orig_bs + idx * slot_ns
                    ft_ns = rs_ns + max(10_000, slot_ns // 4)
                    re_ns = rs_ns + max(20_000, (slot_ns * 3) // 4)
                    icl_ns = re_ns - ft_ns
                    r["req_start_ns"] = rs_ns
                    r["first_token_ns"] = ft_ns
                    r["req_end_ns"] = re_ns
                    r["start_mono_ns"] = int(c_serial["provenance"]["run_t0_mono_ns"]) + rs_ns
                    r["first_tok_offset_ns"] = ft_ns - rs_ns
                    r["end_offset_ns"] = re_ns - rs_ns
                    r["tok_offset_ns"] = [ft_ns - rs_ns, re_ns - rs_ns]
                    r["max_inter_chunk_latency_ns"] = icl_ns
                    r["max_inter_chunk_latency_ms"] = icl_ns / 1e6
                    r["ttft_ms"] = (ft_ns - rs_ns) / 1e6
                    r["total_ms"] = (re_ns - rs_ns) / 1e6
                    r["decode_tok_s"] = bench_vs_upstream._reconstruct_decode_tok_s_ns(
                        int(r["completion_tokens"]), rs_ns, ft_ns, re_ns
                    )
                b_start_ns = min(r["req_start_ns"] for r in blk_reqs)
                b_end_ns = max(r["req_end_ns"] for r in blk_reqs)
                wall_ns = b_end_ns - b_start_ns
                c_serial["samples"][blk_id]["block_start_ns"] = b_start_ns
                c_serial["samples"][blk_id]["block_end_ns"] = b_end_ns
                c_serial["samples"][blk_id]["block_wall_ns"] = wall_ns
                c_serial["samples"][blk_id]["block_wall_ms"] = wall_ns / 1e6
                c_serial["samples"][blk_id]["aggregate_tok_s"] = (sum(r["completion_tokens"] for r in blk_reqs) * 1e9) / wall_ns
                c_serial["samples"][blk_id]["peak_concurrency"] = 1
                c_serial["samples"][blk_id]["ttft_ms"] = statistics.median(r["ttft_ms"] for r in blk_reqs)
                c_serial["samples"][blk_id]["ttft_ms_p50"] = statistics.median(r["ttft_ms"] for r in blk_reqs)
                c_serial["samples"][blk_id]["decode_tok_s"] = sum(r["decode_tok_s"] for r in blk_reqs) / len(blk_reqs)
            with self.assertRaises(ValueError) as ctx_ser:
                bench_vs_upstream.build_comparison_evidence(
                    b_c8, c_serial, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            self.assertIn("serialized", str(ctx_ser.exception))

            # H-11: Attempting to relabel raw arms via CLI args OR omitting/tampering raw provenance MUST FAIL!
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_c8, c_c8, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-cold", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            b_tampered = copy.deepcopy(b_c8)
            b_tampered["provenance"]["build_manifest"]["git_commit"] = "f" * 40
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_tampered, c_c8, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            # R8 H-9: Clean git-archive build manifest ignores stale .gitignore'd artifacts in repo_dir,
            # binds tag -> commit, rejects wrong tag & dirty tree, and rejects legacy non-clean manifests!
            clean_repo = self.tmp_path / "clean_up_repo"
            clean_repo.mkdir()
            git_env = dict(os.environ, GIT_AUTHOR_NAME="T", GIT_AUTHOR_EMAIL="t@example.com", GIT_COMMITTER_NAME="T", GIT_COMMITTER_EMAIL="t@example.com")
            subprocess.run(["git", "init", "-q", "-b", "main", str(clean_repo)], check=True, env=git_env)
            (clean_repo / "README.md").write_text("hi\n", encoding="utf-8")
            (clean_repo / "front").mkdir()
            (clean_repo / "front" / "Cargo.toml").write_text("[package]\nname='f'\n", encoding="utf-8")
            (clean_repo / ".gitignore").write_text("build/\nfront/target/\n", encoding="utf-8")
            subprocess.run(["git", "-C", str(clean_repo), "add", "-A"], check=True, env=git_env)
            subprocess.run(["git", "-C", str(clean_repo), "commit", "-q", "-m", "init"], check=True, env=git_env)
            head_sha = subprocess.run(["git", "-C", str(clean_repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
            subprocess.run(["git", "-C", str(clean_repo), "tag", "v0.22.1", head_sha], check=True, env=git_env)
            # Plant STALE .gitignore'd binaries inside repo_dir — clean archive build MUST ignore them!
            (clean_repo / "build").mkdir(parents=True)
            (clean_repo / "front" / "target" / "release").mkdir(parents=True)
            (clean_repo / "build" / "libds41_fast.so").write_bytes(b"STALE-OLD-REV-LIB")
            (clean_repo / "front" / "target" / "release" / "ds41-serve").write_bytes(b"STALE-OLD-REV-SERVE")
            lib_builder = [sys.executable, "-c", "import pathlib; pathlib.Path('build').mkdir(exist_ok=True); pathlib.Path('build/libds41_fast.so').write_bytes(b'FRESH-CLEAN-LIB')"]
            front_builder = [sys.executable, "-c", "import pathlib; pathlib.Path('target/release').mkdir(parents=True, exist_ok=True); pathlib.Path('target/release/ds41-serve').write_bytes(b'FRESH-CLEAN-SERVE')"]
            mf_out = self.tmp_path / "cli_manifest.json"
            m_diag = bench_vs_upstream.write_upstream_build_manifest(
                clean_repo, mf_out, git_tag="v0.22.1", expected_commit=head_sha,
                build_lib_cmd=lib_builder, build_front_cmd=front_builder,
            )
            # R9 M-1: Custom build commands MUST be labeled diagnostic_custom_build (canonical_recipe=False)
            # and REJECTED by canonical validation!
            self.assertEqual(m_diag["build_mode"], "diagnostic_custom_build")
            self.assertFalse(m_diag["canonical_recipe"])
            self.assertEqual(m_diag["tag_ref"], "refs/tags/v0.22.1")
            self.assertEqual(m_diag["tag_resolved_commit"], head_sha)
            self.assertEqual(m_diag["artifacts"]["libds41_fast.so"]["sha256"], hashlib.sha256(b"FRESH-CLEAN-LIB").hexdigest())
            self.assertEqual(m_diag["artifacts"]["ds41-serve"]["sha256"], hashlib.sha256(b"FRESH-CLEAN-SERVE").hexdigest())
            with self.assertRaises(ValueError):
                bench_vs_upstream.validate_build_manifest_obj(m_diag, expected_kind="upstream_build_manifest", require_canonical=True)
            # Wrong/missing tag OR branch-only ref (no refs/tags/<tag>) MUST FAIL!
            subprocess.run(["git", "-C", str(clean_repo), "branch", "v8.8.8-branch-only", head_sha], check=True, env=git_env)
            with self.assertRaises(ValueError):
                bench_vs_upstream.write_upstream_build_manifest(
                    clean_repo, self.tmp_path / "bad_branch_tag.json", git_tag="v8.8.8-branch-only",
                    build_lib_cmd=lib_builder, build_front_cmd=front_builder,
                )
            with self.assertRaises(ValueError):
                bench_vs_upstream.write_upstream_build_manifest(
                    clean_repo, self.tmp_path / "bad_tag.json", git_tag="v9.9.9",
                    build_lib_cmd=lib_builder, build_front_cmd=front_builder,
                )
            # Dirty checkout MUST FAIL!
            (clean_repo / "README.md").write_text("dirty\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                bench_vs_upstream.write_upstream_build_manifest(
                    clean_repo, self.tmp_path / "bad_dirty.json", git_tag="v0.22.1",
                    build_lib_cmd=lib_builder, build_front_cmd=front_builder,
                )

            # R7 H-5: Non-integer concurrency metadata ("8" or 8.0) MUST be rejected before indexing samples!
            for bad_conc in ("8", 8.0, True, 0):
                b_bc, c_bc = copy.deepcopy(b_c8), copy.deepcopy(c_c8)
                b_bc["concurrency"] = bad_conc
                c_bc["concurrency"] = bad_conc
                with self.assertRaises(ValueError, msg=f"must reject concurrency={bad_conc!r}"):
                    bench_vs_upstream.build_comparison_evidence(
                        b_bc, c_bc, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                        configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                        baseline_raw_reference="b.json", raw_result_reference="c.json",
                        profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                        baseline_commit=self.UPSTREAM_COMMIT,
                    )

            # R8 H-8: Live socket-bound /proc attestation negative controls (wrong port, foreign host IP, worker rank,
            # replaced lib inode, deleted lib, PID starttime reuse, stale pre/post timestamps)!
            pr_ok = self._make_fake_proc_root(srv_up.port, tag="h8ok")
            att_good = bench_vs_upstream.probe_baseline_runtime_attestation(srv_up.url, 12345, proc_root=str(pr_ok))
            self.assertEqual(att_good["listen_port"], srv_up.port)
            self.assertEqual(att_good["rank"], 0)
            # Wrong listening port -> REJECTED
            pr_wport = self._make_fake_proc_root(srv_up.port + 1, tag="h8wp")
            with self.assertRaises(ValueError):
                bench_vs_upstream.probe_baseline_runtime_attestation(srv_up.url, 12345, proc_root=str(pr_wport))
            # Wildcard 0.0.0.0 listener on host WITHOUT target URL IP in fib_trie -> REJECTED
            pr_foreign = self._make_fake_proc_root(srv_up.port, listen_ip_hex="00000000", local_fib_ips=["203.0.113.5"], tag="h8for")
            with self.assertRaises(ValueError):
                bench_vs_upstream.probe_baseline_runtime_attestation(f"http://198.51.100.99:{srv_up.port}", 12345, proc_root=str(pr_foreign))
            # Worker rank (--worker) -> REJECTED
            pr_wrk = self._make_fake_proc_root(srv_up.port, cmdline=[str(self.fake_exe), "--worker", "--rank", "1"], tag="h8wrk")
            with self.assertRaises(ValueError):
                bench_vs_upstream.probe_baseline_runtime_attestation(srv_up.url, 12345, proc_root=str(pr_wrk))
            # Replaced lib on disk (mapped inode != disk inode) -> REJECTED
            pr_ino = self._make_fake_proc_root(srv_up.port, map_lib_ino_override=999999999, tag="h8ino")
            with self.assertRaises(ValueError):
                bench_vs_upstream.probe_baseline_runtime_attestation(srv_up.url, 12345, proc_root=str(pr_ino))
            # Deleted lib mapping -> REJECTED
            pr_del = self._make_fake_proc_root(srv_up.port, deleted_lib=True, tag="h8del")
            with self.assertRaises(ValueError):
                bench_vs_upstream.probe_baseline_runtime_attestation(srv_up.url, 12345, proc_root=str(pr_del))
            # PID reuse (proc_starttime_ticks changed between pre & post) -> REJECTED!
            b_reuse = copy.deepcopy(b_c8)
            post_drift = copy.deepcopy(b_reuse["provenance"]["runtime_attestation_post"])
            post_drift["proc_starttime_ticks"] += 1
            post_drift["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(post_drift)
            b_reuse["provenance"]["runtime_attestation_post"] = post_drift
            b_reuse["provenance"]["runtime_attestation_post_sha256"] = post_drift["content_sha256"]
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_reuse, c_c8, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            # Stale post timestamp earlier than run_finished_at_utc -> REJECTED!
            b_stale = copy.deepcopy(b_c8)
            post_old = copy.deepcopy(b_stale["provenance"]["runtime_attestation_post"])
            post_old["captured_at_utc"] = "2020-01-01T00:00:00Z"
            post_old["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(post_old)
            b_stale["provenance"]["runtime_attestation_post"] = post_old
            b_stale["provenance"]["runtime_attestation_post_sha256"] = post_old["content_sha256"]
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_stale, c_c8, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )

            # R7 H-7: Standalone T6a without --router-admin-url returns NOT RUN (rc=2), and with unrelated no-header server returns FAIL (rc=1)!
            d_nr, rc_nr = bench_vs_upstream.run_single_track(
                "T6a", srv_router_nohdr.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=41,
                direct_url=srv_direct.url,
            )
            self.assertEqual(rc_nr, 2)
            self.assertEqual(d_nr["status"], "NOT RUN")
            d_nh, rc_nh = bench_vs_upstream.run_single_track(
                "T6a", srv_router_nohdr.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=41,
                direct_url=srv_direct.url, router_admin_url=srv_router_nohdr.url,
            )
            self.assertEqual(rc_nh, 1)
            self.assertEqual(d_nh["status"], "FAIL")
        finally:
            for s in (srv_up, srv_direct, srv_other, srv_router_nohdr, srv_router_wrong_worker):
                s.close()

    def test_r8_h10_canonical_spec_parity_requires_distinct_endpoints_and_live_admit_k(self) -> None:
        """Audit R8 H-10: T0.1_spec_k5_vs_k0 MUST reject identical/loopback-aliased URLs, reject two K=0 endpoints,
        downgrade unverifiable (missing /health/load) to NOT RUN, catch post-run admit_k drift, and PASS real K=5 vs K=0!"""
        srv_k5 = _MockServer(kind="candidate", admit_k=5, ttft_delay_s=0.002, decode_delay_s=0.002)
        srv_k0_a = _MockServer(kind="candidate", admit_k=0, ttft_delay_s=0.002, decode_delay_s=0.002)
        srv_k0_b = _MockServer(kind="candidate", admit_k=0, ttft_delay_s=0.002, decode_delay_s=0.002)
        srv_drift = _MockServer(kind="candidate", admit_k=5, admit_k_post=0, ttft_delay_s=0.002, decode_delay_s=0.002)
        srv_noload = _MockServer(kind="upstream", ttft_delay_s=0.002, decode_delay_s=0.002)
        try:
            # 1. Identical URL or localhost alias -> FAIL!
            r_same = verify_parity.check_spec_parity(srv_k5.url, srv_k5.url, "deepseek-v4.1-flash-1214", None)
            self.assertEqual(r_same["status"], "FAIL")
            r_alias = verify_parity.check_spec_parity(srv_k5.url, f"http://localhost:{srv_k5.port}", "deepseek-v4.1-flash-1214", None)
            self.assertEqual(r_alias["status"], "FAIL")
            # 2. Two K=0 endpoints -> FAIL!
            r_two_k0 = verify_parity.check_spec_parity(srv_k0_a.url, srv_k0_b.url, "deepseek-v4.1-flash-1214", None)
            self.assertEqual(r_two_k0["status"], "FAIL")
            # 3. Unverifiable endpoint (missing /health/load) -> NOT RUN!
            r_unver = verify_parity.check_spec_parity(srv_noload.url, srv_k0_a.url, "deepseek-v4.1-flash-1214", None)
            self.assertEqual(r_unver["status"], "NOT RUN")
            # 4. Post-run admit_k drift (5 -> 0) -> FAIL!
            r_drift = verify_parity.check_spec_parity(srv_drift.url, srv_k0_a.url, "deepseek-v4.1-flash-1214", None)
            self.assertEqual(r_drift["status"], "FAIL")
            # 5. Genuine distinct K=5 vs K=0 endpoints -> PASS with recorded pre/post admit_k!
            r_ok = verify_parity.check_spec_parity(srv_k5.url, srv_k0_a.url, "deepseek-v4.1-flash-1214", None)
            self.assertEqual(r_ok["status"], "PASS", msg=r_ok)
            self.assertEqual(r_ok["cand_admit_k_pre"], 5)
            self.assertEqual(r_ok["cand_admit_k_post"], 5)
            self.assertEqual(r_ok["ref_admit_k_pre"], 0)
            self.assertEqual(r_ok["ref_admit_k_post"], 0)
        finally:
            for s in (srv_k5, srv_k0_a, srv_k0_b, srv_drift, srv_noload):
                s.close()

    def test_r9_h6_h7_h8_m1_m2_remote_loopback_peer_cand_attest_antisplice_canonical_recipe_and_spec_k5(self) -> None:
        """Audit R9 H-6, H-7, H-8, M-1, M-2:
        - H-6: Remote ssh_host with loopback URL rejected; multi-IP DNS with partial match rejected;
               mismatched or mixed connected TCP peer_ip rejected!
        - H-7: Missing candidate build manifest/PID rejected; candidate exe mismatch rejected;
               per-block endpoint_identity engine_gen drift rejected in BOTH run_paired_ab and build_comparison_evidence!
        - H-8: Combining baseline from T5 run 1 with candidate from independent T5 run 2 rejected on paired_run_id
               AND even if paired_run_id/run bounds are forged, non-interleaved per-block timestamps still reject!
        - M-1: CLI rejects --build-lib-cmd / --build-front-cmd; canonical validation rejects diagnostic overrides & forged commands!
        - M-2: --expected-spec-k 3 emits T0.1_spec_k3_vs_k0, downgrades qualification_mode to custom_diagnostic,
               and returns INCOMPLETE (rc=2) for canonical profile (never canonical_profile PASS)!"""
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.005, decode_delay_s=0.005)
        srv_cand = _MockServer(
            kind="candidate", admit_k=5, reuse_exact=1, pf_yield_new=1025, ttft_delay_s=0.005, decode_delay_s=0.005,
        )
        srv_k3 = _MockServer(
            kind="candidate", admit_k=3, reuse_exact=1, pf_yield_new=1025, ttft_delay_s=0.002, decode_delay_s=0.002,
        )
        srv_k0 = _MockServer(
            kind="candidate", admit_k=0, reuse_exact=1, pf_yield_new=1025, ttft_delay_s=0.002, decode_delay_s=0.002,
        )
        srv_drift_gen = _MockServer(
            kind="candidate", admit_k=5, engine_gen_after_load_n=(3, "0000000000000002"),
            ttft_delay_s=0.003, decode_delay_s=0.003,
        )
        try:
            cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
            pr_up = self._make_fake_proc_root(srv_up.port, tag="r9up")
            live_att = self._make_live_attester(srv_up.url, srv_up.port, tag="r9up2")
            cand_att = self._make_cand_attester(srv_cand.url, srv_cand.port, tag="r9cand")

            # 1. R9 H-6: Remote SSH host + loopback URL -> REJECTED immediately!
            for loop_url in (f"http://127.0.0.1:{srv_up.port}", f"http://localhost:{srv_up.port}", f"http://[::1]:{srv_up.port}"):
                with self.assertRaises(ValueError, msg=f"remote ssh_host must reject loopback URL {loop_url}"):
                    bench_vs_upstream.probe_baseline_runtime_attestation(
                        loop_url, 12345, ssh_host="ds41@198.51.100.11", proc_root=str(pr_up),
                    )
            # Multi-IP hostname where ONLY one of two resolved IPs matches listener -> REJECTED!
            pr_multi = self._make_fake_proc_root(
                srv_up.port, listen_ip_hex="00000000", local_fib_ips=["198.51.100.11"], tag="r9multi",
            )
            with self.assertRaises(ValueError) as ctx_multi:
                bench_vs_upstream.probe_baseline_runtime_attestation(
                    f"http://multi-host.example:{srv_up.port}", 12345, proc_root=str(pr_multi),
                    resolved_ips_override=["198.51.100.11", "203.0.113.55"],
                )
            self.assertIn("ALL resolved IPs", str(ctx_multi.exception))

            # 2. R9 H-7: Missing candidate_build_manifest or candidate_attester -> REJECTED!
            with self.assertRaises(ValueError):
                bench_vs_upstream.run_paired_ab(
                    "T1", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                    repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=51,
                    baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                    baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                    profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                    baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                )
            # Per-block endpoint_identity engine_gen drift mid-run -> REJECTED by run_paired_ab!
            cand_att_drift = self._make_cand_attester(srv_drift_gen.url, srv_drift_gen.port, tag="r9drift")
            with self.assertRaises(ValueError) as ctx_drift:
                bench_vs_upstream.run_paired_ab(
                    "T1", srv_up.url, srv_drift_gen.url, "deepseek-v4.1-flash-1214",
                    repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=52,
                    baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                    baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                    profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                    baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                    candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att_drift,
                )
            self.assertIn("endpoint identity drifted", str(ctx_drift.exception))

            # 3. R9 H-8: Two independent T5 runs with IDENTICAL seed & params -> splicing (b1, c2) MUST FAIL!
            b_r1, c_r1 = bench_vs_upstream.run_paired_ab(
                "T5", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=2, prompt_tokens=32, max_tokens=16, workload_seed=99,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )
            time.sleep(0.02)
            b_r2, c_r2 = bench_vs_upstream.run_paired_ab(
                "T5", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=2, prompt_tokens=32, max_tokens=16, workload_seed=99,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )
            self.assertNotEqual(b_r1["paired_run_id"], b_r2["paired_run_id"])
            # Direct splice -> fails on paired_run_id!
            with self.assertRaises(ValueError) as ctx_sp1:
                bench_vs_upstream.build_comparison_evidence(
                    b_r1, c_r2, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            self.assertIn("paired_run_id", str(ctx_sp1.exception))
            # Even forging paired_run_id + run boundaries STILL fails on non-interleaved per-block timestamps!
            c_forged = copy.deepcopy(c_r2)
            c_forged["paired_run_id"] = b_r1["paired_run_id"]
            c_forged["provenance"]["paired_run_id"] = b_r1["paired_run_id"]
            c_forged["provenance"]["run_started_at_utc"] = b_r1["provenance"]["run_started_at_utc"]
            c_forged["provenance"]["run_finished_at_utc"] = b_r1["provenance"]["run_finished_at_utc"]
            c_forged["provenance"]["run_origin_epoch_ns"] = b_r1["provenance"]["run_origin_epoch_ns"]
            c_forged["provenance"]["run_t0_mono_ns"] = b_r1["provenance"]["run_t0_mono_ns"]
            c_forged["provenance"]["run_started_ns"] = b_r1["provenance"]["run_started_ns"]
            c_forged["provenance"]["run_finished_ns"] = b_r1["provenance"]["run_finished_ns"]
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_r1, c_forged, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            # H-6 connected peer mismatch in build_comparison_evidence -> REJECTED!
            b_bad_peer = copy.deepcopy(b_r1)
            b_bad_peer["request_samples"][0]["peer_ip"] = "203.0.113.200"
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_bad_peer, c_r1, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
            # H-7 per-block endpoint_identity tampering in build_comparison_evidence -> REJECTED!
            c_bad_blk = copy.deepcopy(c_r1)
            c_bad_blk["samples"][1]["endpoint_identity"]["health_load"]["engine_gen"] = "ffffffffffffffff"
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_r1, c_bad_blk, claim_id="H5", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H5", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )

            # 4. R9 M-1: CLI no longer accepts --build-lib-cmd or --build-front-cmd!
            rc_cli_ov = subprocess.run(
                [sys.executable, str(BENCH_DIR / "bench_vs_upstream.py"), "--build-lib-cmd", "echo fake"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(rc_cli_ov.returncode, 0)

            # 5. R9 M-2 & §4.4: --expected-spec-k 3 MUST get qualification_mode='custom_diagnostic', check ID T0.1_spec_k3_vs_k0,
            # pass reconstruct_t0_report(require_canonical=False), and be REJECTED under require_canonical=True!
            out_k3 = self.tmp_path / "t0_k3.json"
            p_k3 = subprocess.run(
                [sys.executable, str(BENCH_DIR / "verify_parity.py"),
                 "--url", srv_k3.url, "--ref-k0-url", srv_k0.url,
                 "--profile", "tp4-strict-cold", "--expected-spec-k", "3", "--out", str(out_k3)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_k3.returncode, 0, msg=p_k3.stdout)
            rep_k3 = json.loads(out_k3.read_text(encoding="utf-8"))
            self.assertEqual(rep_k3["qualification_mode"], "custom_diagnostic")
            self.assertEqual(rep_k3["overall"], "PASS")
            self.assertEqual(rep_k3["requested_spec_k"], 3)
            self.assertEqual(rep_k3["checks"][0]["id"], "T0.1_spec_k3_vs_k0")
            self.assertFalse(rep_k3["checks"][0]["canonical_spec_k"])
            cold_spec = verify_parity.load_t0_profile_specs(BENCH_DIR / "headline.toml")["tp4-strict-cold"]
            verify_parity.reconstruct_t0_report(rep_k3, "tp4-strict-cold", cold_spec, require_canonical=False)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(rep_k3, "tp4-strict-cold", cold_spec, require_canonical=True)

            # Explicit diagnostic required-checks for K=3 still gets custom_diagnostic (NEVER canonical_profile)!
            out_k3_diag = self.tmp_path / "t0_k3_diag.json"
            p_k3d = subprocess.run(
                [sys.executable, str(BENCH_DIR / "verify_parity.py"),
                 "--url", srv_k3.url, "--ref-k0-url", srv_k0.url,
                 "--profile", "tp4-strict-cold", "--expected-spec-k", "3",
                 "--required-checks", "T0.1_spec_k3_vs_k0,T0.2_filtered_sampling",
                 "--out", str(out_k3_diag)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_k3d.returncode, 0, msg=p_k3d.stdout)
            rep_k3d = json.loads(out_k3_diag.read_text(encoding="utf-8"))
            self.assertEqual(rep_k3d["qualification_mode"], "custom_diagnostic")

            # Canonical K=5 vs K=0 on tp4-strict-cold without manifest/PID -> custom_diagnostic (NOT canonical_profile)!
            out_k5_diag = self.tmp_path / "t0_k5_diag.json"
            p_k5_diag = subprocess.run(
                [sys.executable, str(BENCH_DIR / "verify_parity.py"),
                 "--url", srv_cand.url, "--ref-k0-url", srv_k0.url,
                 "--profile", "tp4-strict-cold", "--out", str(out_k5_diag)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(p_k5_diag.returncode, 0, msg=p_k5_diag.stdout)
            rep_k5_diag = json.loads(out_k5_diag.read_text(encoding="utf-8"))
            self.assertEqual(rep_k5_diag["qualification_mode"], "custom_diagnostic")
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(rep_k5_diag, "tp4-strict-cold", cold_spec, require_canonical=True)

            # Canonical K=5 vs K=0 WITH manifest + runtime attestation -> canonical_profile PASS (rc=0)!
            out_k5 = self.tmp_path / "t0_k5.json"
            rep_k5, rc_k5 = verify_parity.run_t0(
                url=srv_cand.url,
                ref_k0_url=srv_k0.url,
                profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path,
                candidate_pid=22345,
                candidate_attester_fn=cand_att,
                headline_toml=BENCH_DIR / "headline.toml",
                out=out_k5,
            )
            self.assertEqual(rc_k5, 0, msg=rep_k5)
            assert rep_k5 is not None
            self.assertEqual(rep_k5["qualification_mode"], "canonical_profile")
            self.assertEqual(rep_k5["overall"], "PASS")
            self.assertEqual(rep_k5["checks"][0]["id"], "T0.1_spec_k5_vs_k0")
            self.assertTrue(rep_k5["checks"][0]["canonical_spec_k"])
        finally:
            for s in (srv_up, srv_cand, srv_k3, srv_k0, srv_drift_gen):
                s.close()

    def test_verify_parity_self_test_and_cli(self) -> None:
        self.assertEqual(verify_parity.main(["--self-test"]), 0)
        self.assertEqual(bench_vs_upstream.main(["--self-test"]), 0)

    def test_s41_net_ns_competing_listener_ipv6_redirect_and_router_binding(self) -> None:
        """§4.1: Target-PID net_ns, competing listeners, IPv6 tcp6/if_inet6 binding, typed listen_sockets,
        3xx redirect rejection, router libsqlite3.so* attestation, and T6a cryptographic binding."""
        srv_cand = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_other_cand = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_router = _MockServer(
            kind="router",
            workers=[{
                "id": "ring-a", "url": srv_cand.url, "reg_gen": 11,
                "worker_instance_id": srv_cand.worker_instance_id,
            }],
            upstream_forward_url=srv_cand.url,
        )

        # Tiny 302 redirect server closing connections cleanly under -W error
        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt, *args):
                return

            def do_GET(self):
                self.send_response(302)
                self.send_header("Location", srv_cand.url + "/health/load")
                self.send_header("Content-Length", "0")
                self.end_headers()

        redir_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        redir_thread = threading.Thread(target=redir_srv.serve_forever, daemon=True)
        redir_thread.start()
        try:
            # 1. 3xx redirect rejection in BOTH bench_vs_upstream and verify_parity
            with self.assertRaises(ValueError):
                bench_vs_upstream.http_json_with_peer("GET", f"http://127.0.0.1:{redir_srv.server_address[1]}/health/load")
            with self.assertRaises(ValueError):
                verify_parity.http_json_with_peer("GET", f"http://127.0.0.1:{redir_srv.server_address[1]}/health/load")

            # 2. Competing listener in DIFFERENT net_ns -> ALLOWED (different net_ns does not appear in target /proc/{pid}/net/tcp);
            #    SAME net_ns on wildcard/target -> REJECTED (both when owning PID is visible AND when inaccessible/invisible)!
            pr_diff_ns = self._make_fake_proc_root(
                srv_cand.port, net_ns="net:[1111]",
                extra_pids={777: ("net:[2222]", 99001)}, tag="s41_diffns",
            )
            att_ns = bench_vs_upstream.probe_baseline_runtime_attestation(srv_cand.url, 12345, proc_root=str(pr_diff_ns))
            self.assertEqual(att_ns["net_ns"], "net:[1111]")
            self.assertEqual(att_ns["listen_sockets"][0]["family"], "ipv4")

            extra_tcp = [f"00000000:{srv_cand.port:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 99001"]
            pr_same_ns = self._make_fake_proc_root(
                srv_cand.port, extra_tcp_lines=extra_tcp, net_ns="net:[1111]",
                extra_pids={778: ("net:[1111]", 99001)}, tag="s41_samens",
            )
            with self.assertRaises(ValueError) as ctx_comp:
                bench_vs_upstream.probe_baseline_runtime_attestation(srv_cand.url, 12345, proc_root=str(pr_same_ns))
            self.assertIn("competing listener", str(ctx_comp.exception))
            self.assertIn('"owner_pid": 778', str(ctx_comp.exception))

            # 3. IPv6 tcp6 (host-endian 32-bit words for ::1) + if_inet6 strict binding & wrong IPv6 rejection
            tcp6_loop_hex = "00000000000000000000000001000000"
            if6_loop_hex = "00000000000000000000000000000001"
            tcp6_row = [f"   0: {tcp6_loop_hex}:{srv_cand.port:04X} 00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 55001"]
            pr_v6 = self._make_fake_proc_root(
                srv_cand.port, listen_ip_hex=None, tcp6_lines=tcp6_row,
                if_inet6_lines=[f"{if6_loop_hex} 01 80 10 80       lo"], tag="s41_v6",
            )
            att_v6 = bench_vs_upstream.probe_baseline_runtime_attestation(f"http://[::1]:{srv_cand.port}", 12345, proc_root=str(pr_v6))
            self.assertEqual(att_v6["listen_sockets"], [{"family": "ipv6", "addr": "::1", "port": srv_cand.port, "inode": 55001}])
            with self.assertRaises(ValueError):
                bench_vs_upstream.probe_baseline_runtime_attestation(f"http://[2001:db8::9]:{srv_cand.port}", 12345, proc_root=str(pr_v6))

            # 4. listen_sockets pre/post drift rejected (while identical valid pair passes)
            v6_url = f"http://[::1]:{srv_cand.port}"
            bench_vs_upstream.validate_runtime_attestation_pair(
                att_v6, att_v6, base_url=v6_url, expected_kind="baseline_runtime_attestation",
                run_started_at_utc=att_v6["captured_at_utc"], run_finished_at_utc=att_v6["captured_at_utc"],
            )
            att_p2 = copy.deepcopy(att_v6)
            att_p2["listen_sockets"][0]["inode"] = 55002
            att_p2["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(att_p2)
            with self.assertRaises(ValueError):
                bench_vs_upstream.validate_runtime_attestation_pair(
                    att_v6, att_p2, base_url=v6_url, expected_kind="baseline_runtime_attestation",
                    run_started_at_utc=att_v6["captured_at_utc"], run_finished_at_utc=att_v6["captured_at_utc"],
                )

            # 5. Router /proc/{pid}/maps libsqlite3.so* realpath + SHA-256 live probe
            pr_router = self._make_fake_proc_root(
                srv_router.port, pid=32345, starttime=765432, is_router=True,
                sock_ino=77001, net_ns="net:[4026531992]", tag="s41_rprobe",
            )
            r_att = bench_vs_upstream.probe_router_runtime_attestation(srv_router.url, 32345, proc_root=str(pr_router))
            self.assertEqual(r_att["sqlite3_runtime_lib"]["sha256"], self.fake_sqlite_sha)
            self.assertEqual(r_att["sqlite3_runtime_lib"]["realpath"], str(self.fake_sqlite_lib.resolve()))

            # 6. T6a negative binding controls:
            cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
            cand_att = self._make_cand_attester(srv_cand.url, srv_cand.port, tag="s41_cand", net_ns="net:[4026531992]")
            common_kw = dict(
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=71,
                router_admin_url=srv_router.url, baseline_kind="direct",
                source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v1", baseline_commit=self.CANDIDATE_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )
            # 6a: Same-host net_ns mismatch between router & direct baseline -> REJECTED
            router_diff_ns = self._make_router_attester(srv_router.url, srv_router.port, tag="s41_r_dns", net_ns="net:[9999999999]")
            with self.assertRaises(ValueError) as ctx_ns:
                bench_vs_upstream.run_paired_ab("T6a", srv_cand.url, srv_router.url, "deepseek-v4.1-flash-1214", router_attester_fn=router_diff_ns, **common_kw)
            self.assertIn("net_ns mismatch", str(ctx_ns.exception))

            # 6b: Router sqlite3_runtime_lib SHA mismatch against candidate_build_manifest -> REJECTED
            router_bad_sq = self._make_router_attester(srv_router.url, srv_router.port, tag="s41_r_bsq", sqlite_sha256="f" * 64)
            with self.assertRaises(ValueError) as ctx_sq:
                bench_vs_upstream.run_paired_ab("T6a", srv_cand.url, srv_router.url, "deepseek-v4.1-flash-1214", router_attester_fn=router_bad_sq, **common_kw)
            self.assertIn("sqlite3_runtime_lib", str(ctx_sq.exception))

            # 6c: Mismatched DecisionTrace.committed_worker_instance_id & missing/mismatched X-DS-Worker-Instance -> FAIL
            router_ok_att = self._make_router_attester(srv_router.url, srv_router.port, tag="s41_r_ok")
            srv_bad_cwid = _MockServer(
                kind="router", wrong_committed_wid="0" * 32,
                workers=[{"id": "ring-a", "url": srv_cand.url, "reg_gen": 11, "worker_instance_id": srv_cand.worker_instance_id}],
                upstream_forward_url=srv_cand.url,
            )
            srv_bad_peer = _MockServer(
                kind="router", wrong_selected_peer="198.51.100.77:9999",
                workers=[{"id": "ring-a", "url": srv_cand.url, "reg_gen": 11, "worker_instance_id": srv_cand.worker_instance_id}],
                upstream_forward_url=srv_cand.url,
            )
            try:
                att_bcw = self._make_router_attester(srv_bad_cwid.url, srv_bad_cwid.port, tag="s41_r_bcw")
                _, c_bcw = bench_vs_upstream.run_paired_ab(
                    "T6a", srv_cand.url, srv_bad_cwid.url, "deepseek-v4.1-flash-1214",
                    router_attester_fn=att_bcw,
                    **{**common_kw, "router_admin_url": srv_bad_cwid.url},
                )
                self.assertEqual(c_bcw["status"], "FAIL")

                att_bp = self._make_router_attester(srv_bad_peer.url, srv_bad_peer.port, tag="s41_r_bp")
                _, c_bp = bench_vs_upstream.run_paired_ab(
                    "T6a", srv_cand.url, srv_bad_peer.url, "deepseek-v4.1-flash-1214",
                    router_attester_fn=att_bp,
                    **{**common_kw, "router_admin_url": srv_bad_peer.url},
                )
                self.assertEqual(c_bp["status"], "FAIL")
                # And good T6a with matching router_ok_att passes cleanly
                b_t6a, c_t6a = bench_vs_upstream.run_paired_ab(
                    "T6a", srv_cand.url, srv_router.url, "deepseek-v4.1-flash-1214",
                    router_attester_fn=router_ok_att, **common_kw,
                )
                self.assertEqual(c_t6a["status"], "OK")
            finally:
                srv_bad_cwid.close()
                srv_bad_peer.close()
        finally:
            redir_srv.shutdown()
            redir_srv.server_close()
            for s in (srv_cand, srv_other_cand, srv_router):
                s.close()

    def test_s42_integer_ns_timeline_single_multi_token_and_containment(self) -> None:
        """§4.2: Strict integer-ns timelines, single-token vs multi-token decode formula, >1e-9 float tolerance, and block containment."""
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.004, decode_delay_s=0.004)
        srv_cand = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0], ttft_delay_s=0.004, decode_delay_s=0.004)
        try:
            # 1. Single-token vs multi-token exact ns formula
            self.assertAlmostEqual(bench_vs_upstream._reconstruct_decode_tok_s_ns(1, 1000, 2000, 2000), 1_000_000.0, places=6)
            self.assertAlmostEqual(bench_vs_upstream._reconstruct_decode_tok_s_ns(5, 1000, 2000, 6000), 1_000_000.0, places=6)
            with self.assertRaises(ValueError):
                bench_vs_upstream._reconstruct_decode_tok_s_ns(5, 1000, 2000, 2000)

            # 2. Live paired T1 single-token (max_tokens=1) & multi-token (max_tokens=8) validation
            cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
            live_att = self._make_live_attester(srv_up.url, srv_up.port, tag="s42_u")
            cand_att = self._make_cand_attester(srv_cand.url, srv_cand.port, tag="s42_c")
            b_1t, c_1t = bench_vs_upstream.run_paired_ab(
                "T1", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=1, workload_seed=81,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )
            recs_1t = bench_vs_upstream.build_comparison_evidence(
                b_1t, c_1t, claim_id="t1_1tok", source_revision="v1", baseline_revision="v0.22.1",
                configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                baseline_raw_reference="b.json", raw_result_reference="c.json",
                profile="tp4-strict-decode-reuse", baseline_kind="upstream", baseline_commit=self.UPSTREAM_COMMIT,
            )
            self.assertTrue(len(recs_1t) >= 2)

            b_mt, c_mt = bench_vs_upstream.run_paired_ab(
                "T1", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=8, workload_seed=82,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )
            # 3. Float display divergence > 1e-9 rejected
            c_div = copy.deepcopy(c_mt)
            c_div["request_samples"][0]["ttft_ms"] = float(c_div["request_samples"][0]["ttft_ms"]) + 0.001
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_mt, c_div, claim_id="t1_div", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", baseline_kind="upstream", baseline_commit=self.UPSTREAM_COMMIT,
                )
            # 4. Multi-token zero decode window (req_end_ns == first_token_ns) rejected
            c_zero = copy.deepcopy(c_mt)
            ft0 = c_zero["request_samples"][0]["first_token_ns"]
            rs0 = c_zero["request_samples"][0]["req_start_ns"]
            c_zero["request_samples"][0]["req_end_ns"] = ft0
            c_zero["request_samples"][0]["end_offset_ns"] = ft0 - rs0
            c_zero["request_samples"][0]["tok_offset_ns"] = [ft0 - rs0]
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_mt, c_zero, claim_id="t1_zero", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", baseline_kind="upstream", baseline_commit=self.UPSTREAM_COMMIT,
                )
            # 5. Request escaping block_start_ns..block_end_ns rejected
            c_esc = copy.deepcopy(c_mt)
            c_esc["samples"][0]["block_end_ns"] = c_esc["request_samples"][0]["req_end_ns"] - 1
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_mt, c_esc, claim_id="t1_esc", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", baseline_kind="upstream", baseline_commit=self.UPSTREAM_COMMIT,
                )
        finally:
            srv_up.close()
            srv_cand.close()

    def test_s43_hermetic_sandbox_native_and_router_closure_provenance(self) -> None:
        """§4.3: 7-key sandbox env, ancestor .cargo/config* check, vendor/offline mode, dual include chains,
        candidate extra headers, and tampering rejections across native & router closures."""
        # 1. Valid canonical baseline + candidate with extra /usr/include header -> PASSES BOTH!
        # (Candidate extra front headers allowed when front/img/decode.c changed; lib_cuda extra headers always allowed.)
        up_m = copy.deepcopy(self.up_manifest_obj)
        cand_m = copy.deepcopy(self.cand_manifest_obj)
        cand_m["shared_native_closure"]["lib_cuda_external_headers"]["zlib.h"] = [
            {"root_id": "usr_include", "realpath": "/usr/include/zlib.h", "sha256": "e" * 64}
        ]
        cand_m["lib_cuda_external_headers_sha256"] = hashlib.sha256(
            json.dumps(cand_m["shared_native_closure"]["lib_cuda_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cand_m["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(cand_m)
        bench_vs_upstream.validate_build_manifest_obj(up_m, expected_kind="upstream_build_manifest", require_canonical=True)
        bench_vs_upstream.validate_build_manifest_obj(cand_m, expected_kind="candidate_build_manifest", require_canonical=True)
        bench_vs_upstream.validate_paired_build_manifests_equivalence(up_m, cand_m)
        # Injecting an extra front header while front_decode_c_sha256 is unchanged -> REJECTED!
        cand_front_sneak = copy.deepcopy(cand_m)
        cand_front_sneak["shared_native_closure"]["front_external_headers"]["zlib.h"] = [
            {"root_id": "usr_include", "realpath": "/usr/include/zlib.h", "sha256": "e" * 64}
        ]
        cand_front_sneak["front_external_headers_sha256"] = hashlib.sha256(
            json.dumps(cand_front_sneak["shared_native_closure"]["front_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        cand_front_sneak["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(cand_front_sneak)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_paired_build_manifests_equivalence(up_m, cand_front_sneak)

        # 2. Ancestor .cargo/config.toml check rejects poisoned parent directory
        parent_cfg = self.tmp_path / "poison_parent"
        (parent_cfg / ".cargo").mkdir(parents=True)
        (parent_cfg / ".cargo" / "config.toml").write_text("[build]\n", encoding="utf-8")
        sub_dir = parent_cfg / "a" / "b"
        sub_dir.mkdir(parents=True)
        with self.assertRaises(ValueError):
            bench_vs_upstream._check_no_ancestor_cargo_config([sub_dir])

        # 3. 7-key allowlist exact enforcement & vendor offline mode
        bad_env = copy.deepcopy(cand_m)
        bad_env["hermetic_env_keys"] = list(bench_vs_upstream.HERMETIC_BUILD_ENV_KEYS) + ["LD_PRELOAD"]
        bad_env["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_env)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(bad_env, expected_kind="candidate_build_manifest", require_canonical=True)

        # Offline vendor closure valid when allow_network_build=False, cargo_offline=True, vendor_tree_sha256 set
        offline_m = copy.deepcopy(cand_m)
        offline_m["candidate_router_closure"]["allow_network_build"] = False
        offline_m["candidate_router_closure"]["cargo_offline"] = True
        offline_m["candidate_router_closure"]["vendor_tree_sha256"] = "d" * 64
        offline_m["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(offline_m)
        bench_vs_upstream.validate_build_manifest_obj(offline_m, expected_kind="candidate_build_manifest", require_canonical=True)

        # 4. Tampering tests against canonical validation + paired equivalence:
        def _resign(doc: dict[str, Any]) -> dict[str, Any]:
            doc["lib_cuda_external_headers_sha256"] = hashlib.sha256(
                json.dumps(doc["shared_native_closure"]["lib_cuda_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            doc["front_external_headers_sha256"] = hashlib.sha256(
                json.dumps(doc["shared_native_closure"]["front_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            doc["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(doc)
            return doc

        # 4a: Tamper compiler wrapper stdint.h SHA-256 -> equivalence REJECTED
        t_wrap = _resign(copy.deepcopy(cand_m))
        t_wrap["shared_native_closure"]["lib_cuda_external_headers"]["stdint.h"][0]["sha256"] = "1" * 64
        _resign(t_wrap)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_paired_build_manifests_equivalence(up_m, t_wrap)

        # 4b: Tamper system /usr/include/stdint.h SHA-256 -> equivalence REJECTED
        t_sys = copy.deepcopy(cand_m)
        t_sys["shared_native_closure"]["front_external_headers"]["stdint.h"][1]["sha256"] = "2" * 64
        _resign(t_sys)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_paired_build_manifests_equivalence(up_m, t_sys)

        # 4c: Move libstdc++.so.6 to different sysroot path + hash -> equivalence REJECTED
        t_stdcxx = copy.deepcopy(cand_m)
        t_stdcxx["shared_native_closure"]["lib_cuda_external_linker_inputs"]["libstdc++.so.6"] = {
            "realpath": "/usr/local/lib/libstdc++.so.6", "sha256": "3" * 64,
        }
        _resign(t_stdcxx)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_paired_build_manifests_equivalence(up_m, t_stdcxx)

        # 4d: Non-sysroot header (/opt/custom/foo.h) -> REJECTED by canonical manifest validation
        t_nonsys = copy.deepcopy(cand_m)
        t_nonsys["shared_native_closure"]["lib_cuda_external_headers"]["foo.h"] = [
            {"root_id": "usr_include", "realpath": "/opt/custom/foo.h", "sha256": "4" * 64}
        ]
        _resign(t_nonsys)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(t_nonsys, expected_kind="candidate_build_manifest", require_canonical=True)

        # 4e: Tamper ptxas / libdevice.*.bc -> equivalence REJECTED
        t_ptx = copy.deepcopy(cand_m)
        t_ptx["shared_native_closure"]["toolchain"]["ptxas"]["sha256"] = "5" * 64
        _resign(t_ptx)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_paired_build_manifests_equivalence(up_m, t_ptx)

        t_bc = copy.deepcopy(cand_m)
        t_bc["shared_native_closure"]["core_cuda_and_ib_deps"]["libdevice.10.bc"]["sha256"] = "6" * 64
        _resign(t_bc)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_paired_build_manifests_equivalence(up_m, t_bc)

        # 4f: Tamper sqlite3_runtime_lib to banned /tmp path -> REJECTED
        t_sq = copy.deepcopy(cand_m)
        t_sq["candidate_router_closure"]["sqlite3_runtime_lib"]["realpath"] = "/tmp/libsqlite3.so.0"
        _resign(t_sq)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(t_sq, expected_kind="candidate_build_manifest", require_canonical=True)

    def test_s44_six_real_producer_fixtures_t0_raw_reconstruction_and_tampering(self) -> None:
        """§4.4: All 6 real verify_parity.py CLI producer fixtures plus raw RespRecord & T0 tampering rejections."""
        specs = verify_parity.load_t0_profile_specs(BENCH_DIR / "headline.toml")
        srv_reuse = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=0, rdp_allow=[0.0, 1.0], rdp_model="rdp-a")
        srv_reuse_novis = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=0, rdp_allow=[0.0, 1.0], rdp_model="rdp-a", disable_vision=True)
        srv_k0_warm = _MockServer(kind="candidate", admit_k=0, pf_yield_new=1025, reuse_exact=0, rdp_allow=[0.0, 1.0])
        srv_cold = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        srv_cold_novis = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0], disable_vision=True)
        srv_k0_cold = _MockServer(kind="candidate", admit_k=0, pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        srv_k3_warm = _MockServer(kind="candidate", admit_k=3, pf_yield_new=1025, reuse_exact=0, rdp_allow=[0.0, 1.0], rdp_model="rdp-a")
        try:
            def _run_vp_diag(args: list[str], out_name: str, expect_rc: int = 0) -> dict[str, Any]:
                out_p = self.tmp_path / out_name
                cp = subprocess.run(
                    [sys.executable, str(BENCH_DIR / "verify_parity.py"),
                     "--headline-toml", str(BENCH_DIR / "headline.toml"),
                     "--out", str(out_p)] + args,
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(cp.returncode, expect_rc, msg=f"{out_name} rc={cp.returncode}:\n{cp.stdout}\n{cp.stderr}")
                return json.loads(out_p.read_text(encoding="utf-8"))

            def _run_vp_canon(
                srv: _MockServer,
                *,
                ref_url: str,
                profile: str,
                out_name: str,
                rdp_model: str | None = None,
                expect_rc: int = 0,
            ) -> dict[str, Any]:
                out_p = self.tmp_path / out_name
                att_fn = self._make_cand_attester(srv.url, srv.port, tag=f"s44_{out_name}")
                rep, rc = verify_parity.run_t0(
                    url=srv.url,
                    ref_k0_url=ref_url,
                    profile=profile,
                    rdp_model=rdp_model,
                    candidate_build_manifest=self.cand_manifest_path,
                    candidate_pid=22345,
                    candidate_attester_fn=att_fn,
                    headline_toml=BENCH_DIR / "headline.toml",
                    out=out_p,
                )
                self.assertEqual(rc, expect_rc, msg=f"{out_name} rc={rc}:\n{rep}")
                assert rep is not None
                return rep

            # Fixture 1: Canonical RDP-enabled tp4-strict-decode-reuse -> canonical_profile, PASSES False & True
            f1 = _run_vp_canon(
                srv_reuse, ref_url=srv_k0_warm.url, profile="tp4-strict-decode-reuse",
                rdp_model="rdp-a", out_name="f1_canon_rdp.json", expect_rc=0,
            )
            self.assertEqual(f1["qualification_mode"], "canonical_profile")
            self.assertEqual(f1["required_checks"], ["T0.1_spec_k5_vs_k0", "T0.2_filtered_sampling", "T0.3_rdp_isolation", "T0.4_multimodal_reuse"])
            verify_parity.reconstruct_t0_report(f1, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=False)
            verify_parity.reconstruct_t0_report(f1, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=True, expected_build_manifest=self.cand_manifest_obj)

            # Fixture 2a & 2b: Canonical RDP-disabled tp4-strict-cold (vision enabled AND vision disabled UNSUPPORTED)
            f2_vis = _run_vp_canon(
                srv_cold, ref_url=srv_k0_cold.url, profile="tp4-strict-cold", out_name="f2_cold_vis.json", expect_rc=0,
            )
            self.assertEqual(f2_vis["qualification_mode"], "canonical_profile")
            self.assertEqual(f2_vis["required_checks"], ["T0.1_spec_k5_vs_k0", "T0.2_filtered_sampling"])
            verify_parity.reconstruct_t0_report(f2_vis, "tp4-strict-cold", specs["tp4-strict-cold"], require_canonical=True, expected_build_manifest=self.cand_manifest_obj)

            f2_novis = _run_vp_canon(
                srv_cold_novis, ref_url=srv_k0_cold.url, profile="tp4-strict-cold", out_name="f2_cold_novis.json", expect_rc=0,
            )
            t04_nv = next(c for c in f2_novis["checks"] if c["id"] == "T0.4_multimodal_reuse")
            self.assertEqual((t04_nv["status"], t04_nv["skipped"], t04_nv["skip_reason"]), ("UNSUPPORTED", True, "vision_disabled"))
            verify_parity.reconstruct_t0_report(f2_novis, "tp4-strict-cold", specs["tp4-strict-cold"], require_canonical=True, expected_build_manifest=self.cand_manifest_obj)

            # Fixture 2 negatives: missing T0.4 entry OR T0.4 FAIL MUST BE REJECTED!
            f2_missing = copy.deepcopy(f2_novis)
            f2_missing["checks"] = [c for c in f2_missing["checks"] if c["id"] != "T0.4_multimodal_reuse"]
            f2_missing["content_sha256"] = verify_parity._report_content_hash(f2_missing)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f2_missing, "tp4-strict-cold", specs["tp4-strict-cold"], require_canonical=False)

            f2_fail_t04 = copy.deepcopy(f2_vis)
            for c in f2_fail_t04["checks"]:
                if c["id"] == "T0.4_multimodal_reuse":
                    c["status"] = "FAIL"
            f2_fail_t04["content_sha256"] = verify_parity._report_content_hash(f2_fail_t04)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f2_fail_t04, "tp4-strict-cold", specs["tp4-strict-cold"], require_canonical=False)

            # Fixture 3: Diagnostic omitted-RDP on tp4-strict-decode-reuse
            f3 = _run_vp_diag(
                ["--url", srv_reuse.url, "--ref-k0-url", srv_k0_warm.url, "--profile", "tp4-strict-decode-reuse",
                 "--required-checks", "T0.1_spec_k5_vs_k0,T0.2_filtered_sampling,T0.4_multimodal_reuse"],
                "f3_diag_nordp.json", expect_rc=0,
            )
            self.assertEqual(f3["qualification_mode"], "custom_diagnostic")
            verify_parity.reconstruct_t0_report(f3, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=False)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f3, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=True)

            # Fixture 4: Diagnostic custom_K=3 on tp4-strict-decode-reuse
            f4 = _run_vp_diag(
                ["--url", srv_k3_warm.url, "--ref-k0-url", srv_k0_warm.url, "--profile", "tp4-strict-decode-reuse",
                 "--expected-spec-k", "3", "--rdp-model", "rdp-a"],
                "f4_diag_k3.json", expect_rc=0,
            )
            self.assertEqual(f4["qualification_mode"], "custom_diagnostic")
            verify_parity.reconstruct_t0_report(f4, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=False)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f4, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=True)

            # Fixture 5: Diagnostic skip_K0 (ref_pre=None, ref_post=None)
            f5 = _run_vp_diag(
                ["--url", srv_reuse.url, "--profile", "tp4-strict-decode-reuse", "--rdp-model", "rdp-a",
                 "--required-checks", "T0.2_filtered_sampling,T0.3_rdp_isolation,T0.4_multimodal_reuse"],
                "f5_diag_skipk0.json", expect_rc=0,
            )
            self.assertIsNone(f5["ref_pre"])
            self.assertIsNone(f5["ref_post"])
            verify_parity.reconstruct_t0_report(f5, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=False)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f5, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=True)

            # Fixture 6: Vision-disabled UNSUPPORTED on tp4-strict-decode-reuse
            # 6a: Canonical required checks -> CLI exits INCOMPLETE (rc=2), reconstruct rejects require_canonical=True
            f6_inc = _run_vp_diag(
                ["--url", srv_reuse_novis.url, "--ref-k0-url", srv_k0_warm.url,
                 "--profile", "tp4-strict-decode-reuse", "--rdp-model", "rdp-a"],
                "f6_novis_inc.json", expect_rc=2,
            )
            self.assertEqual(f6_inc["overall"], "INCOMPLETE")
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f6_inc, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=True)
            # 6b: Diagnostic override omitting T0.4 -> PASSES require_canonical=False, REJECTED under require_canonical=True
            f6_diag = _run_vp_diag(
                ["--url", srv_reuse_novis.url, "--ref-k0-url", srv_k0_warm.url,
                 "--profile", "tp4-strict-decode-reuse", "--rdp-model", "rdp-a",
                 "--required-checks", "T0.1_spec_k5_vs_k0,T0.2_filtered_sampling,T0.3_rdp_isolation"],
                "f6_novis_diag.json", expect_rc=0,
            )
            verify_parity.reconstruct_t0_report(f6_diag, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=False)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f6_diag, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=True)

            # Raw RespRecord tampering rejections: wrong worker_instance_id & content_sha256 divergence
            f1_bad_wid = copy.deepcopy(f1)
            f1_bad_wid["checks"][0]["prompts"][0]["cand"]["worker_instance_id"] = "0" * 32
            f1_bad_wid["content_sha256"] = verify_parity._report_content_hash(f1_bad_wid)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f1_bad_wid, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=False)

            f1_bad_sha = copy.deepcopy(f1)
            f1_bad_sha["checks"][0]["prompts"][0]["cand"]["content_sha256"] = "1" * 64
            f1_bad_sha["content_sha256"] = verify_parity._report_content_hash(f1_bad_sha)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(f1_bad_sha, "tp4-strict-decode-reuse", specs["tp4-strict-decode-reuse"], require_canonical=False)
        finally:
            for s in (srv_reuse, srv_reuse_novis, srv_k0_warm, srv_cold, srv_cold_novis, srv_k0_cold, srv_k3_warm):
                s.close()

    def test_r10_f1_f2_f3_build_plan_dryrun_linker_trace_and_ldd_canonicalization(self) -> None:
        """Findings 1, 2, 3: make -n parsing, non-substituting --dryrun & multi-unit -M probes,
        real -Wl,--trace linker capture vs ldd runtime_libs, and ASLR-invariant ldd canonical hashing."""
        # --- Finding 3: _probe_ldd_dependencies ---
        fake_bin = self.tmp_path / "f3_bin"
        fake_bin.mkdir()
        fake_cuda = self.tmp_path / "f3_cuda"
        (fake_cuda / "include").mkdir(parents=True)
        (fake_cuda / "lib64").mkdir(parents=True)
        (fake_cuda / "bin").mkdir(parents=True)
        (fake_cuda / "nvvm" / "bin").mkdir(parents=True)
        inc_hdr = fake_cuda / "include" / "cuda_runtime.h"
        inc_hdr.write_text("#define CUDA_RT 1\n", encoding="utf-8")
        lib_a = fake_cuda / "lib64" / "libfoo.so.1"
        lib_b = fake_cuda / "lib64" / "libbar.so.2"
        lib_c_arc = fake_cuda / "lib64" / "libcudart_static.a"
        crt_o = fake_cuda / "lib64" / "crti.o"
        lib_a.write_bytes(b"ELF-FOO")
        lib_b.write_bytes(b"ELF-BAR")
        lib_c_arc.write_bytes(b"AR-CUDART")
        crt_o.write_bytes(b"ELF-CRTI")
        target_exe = fake_bin / "tool_bin"
        target_exe.write_bytes(b"ELF-TOOL")

        ldd_mode_f = self.tmp_path / "ldd_mode.txt"
        ldd_script = fake_bin / "ldd"
        ldd_script.write_text(
            "#!/usr/bin/env python3\n"
            "import os, pathlib, sys\n"
            f"mode = pathlib.Path({str(ldd_mode_f)!r}).read_text().strip()\n"
            "if mode == 'aslr1':\n"
            "    print('\\tlinux-vdso.so.1 (0x00007fff11110000)')\n"
            f"    print('\\tlibfoo.so.1 => {lib_a} (0x00007f0000010000)')\n"
            f"    print('\\tlibbar.so.2 => {lib_b} (0x00007f0000020000)')\n"
            "elif mode == 'aslr2':\n"
            "    print('\\tlinux-vdso.so.1 (0x00007fff99990000)')\n"
            f"    print('\\tlibbar.so.2 => {lib_b} (0x00007faaaa020000)')\n"
            f"    print('\\tlibfoo.so.1 => {lib_a} (0x00007faaaa010000)')\n"
            "elif mode == 'notfound':\n"
            "    print('\\tlibmissing.so.1 => not found')\n"
            "elif mode == 'fail':\n"
            "    sys.stderr.write('ldd fatal error\\n')\n"
            "    raise SystemExit(2)\n"
            "elif mode == 'static':\n"
            "    print('\\tnot a dynamic executable')\n"
            "    raise SystemExit(1)\n",
            encoding="utf-8",
        )
        os.chmod(ldd_script, 0o755)
        test_env = {"PATH": f"{fake_bin}:/usr/bin:/bin"}

        ldd_mode_f.write_text("aslr1", encoding="utf-8")
        c1, sha1, map1 = bench_vs_upstream._probe_ldd_dependencies(target_exe, test_env)
        ldd_mode_f.write_text("aslr2", encoding="utf-8")
        c2, sha2, map2 = bench_vs_upstream._probe_ldd_dependencies(target_exe, test_env)
        self.assertEqual(sha1, sha2)
        self.assertEqual(c1, c2)
        self.assertEqual(map1, map2)
        self.assertFalse(c1["static"])
        self.assertEqual([x["soname"] for x in c1["libs"]], ["libbar.so.2", "libfoo.so.1"])

        ldd_mode_f.write_text("notfound", encoding="utf-8")
        with self.assertRaises(ValueError):
            bench_vs_upstream._probe_ldd_dependencies(target_exe, test_env)

        ldd_mode_f.write_text("fail", encoding="utf-8")
        with self.assertRaises(ValueError):
            bench_vs_upstream._probe_ldd_dependencies(target_exe, test_env)

        ldd_mode_f.write_text("static", encoding="utf-8")
        cs, shas, maps = bench_vs_upstream._probe_ldd_dependencies(target_exe, test_env)
        self.assertTrue(cs["static"])
        self.assertEqual(maps, {})
        self.assertNotEqual(shas, hashlib.sha256(b"").hexdigest())

        # --- Finding 1: make -n parsing, --dryrun tool resolution, multi-unit -M probes (NO substitutions) ---
        plan_txt = (
            "mkdir -p build\n"
            f"{fake_cuda}/bin/nvcc -std=c++17 -O3 -I. -Iinclude -Xcompiler -fPIC -c src/unit_a.cpp -o build/unit_a.o\n"
            f"{fake_cuda}/bin/nvcc -std=c++17 -O3 -I. -Iinclude -Xcompiler -fPIC -c src/unit_b.cu -o build/unit_b.o\n"
            f"{fake_cuda}/bin/nvcc -std=c++17 -O3 --cudart=static --shared build/unit_a.o build/unit_b.o -libverbs -o build/libds41_fast.so\n"
            "@syms=$(nm -D build/libds41_fast.so)\n"
        )
        parsed_plan = bench_vs_upstream._parse_make_lib_cuda_plan(plan_txt)
        self.assertEqual([u["source"] for u in parsed_plan["compile_units"]], ["src/unit_a.cpp", "src/unit_b.cu"])
        with self.assertRaises(ValueError):
            bench_vs_upstream._parse_make_lib_cuda_plan("mkdir -p build\n")

        # Create fake CUDA tools & host compiler
        ldd_mode_f.write_text("aslr1", encoding="utf-8")
        for tpath in (
            fake_cuda / "nvvm" / "bin" / "cicc",
            fake_cuda / "bin" / "ptxas",
            fake_cuda / "bin" / "fatbinary",
            fake_cuda / "bin" / "cudafe++",
            fake_cuda / "bin" / "nvlink",
            fake_bin / "g++",
        ):
            tpath.write_text("#!/bin/sh\necho 'mock-tool 13.0'\nexit 0\n", encoding="utf-8")
            os.chmod(tpath, 0o755)

        sb_src = self.tmp_path / "f1_sandbox"
        (sb_src / "src").mkdir(parents=True)
        (sb_src / "build").mkdir(parents=True)
        (sb_src / "src" / "unit_a.cpp").write_text("// a\n", encoding="utf-8")
        (sb_src / "src" / "unit_b.cu").write_text("// b\n", encoding="utf-8")
        (sb_src / "build" / "unit_a.o").write_bytes(b"OBJ-A")
        (sb_src / "build" / "unit_b.o").write_bytes(b"OBJ-B")
        inc_hdr2 = fake_cuda / "include" / "cuda_runtime_api.h"
        inc_hdr2.write_text("#define CUDA_RT_API 1\n", encoding="utf-8")

        nvcc_fail_unit_f = self.tmp_path / "nvcc_fail_unit.txt"
        nvcc_fail_unit_f.write_text("", encoding="utf-8")
        nvcc_script = fake_cuda / "bin" / "nvcc"
        nvcc_script.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "if '--version' in args:\n"
            "    print('nvcc release 13.0')\n"
            "    raise SystemExit(0)\n"
            "if '--dryrun' in args:\n"
            f"    print('#$ PATH={fake_cuda}/nvvm/bin:{fake_cuda}/bin:{fake_bin}')\n"
            "    if '--shared' in args:\n"
            "        print('#$ nvlink -arch=sm_121a')\n"
            "        print('#$ g++ -shared -o /dev/null')\n"
            "    else:\n"
            "        print('#$ g++ -E -x c++ src/unit_b.cu')\n"
            "        print('#$ cudafe++ src/unit_b.cu')\n"
            "        print('#$ cicc src/unit_b.ptx')\n"
            "        print('#$ ptxas src/unit_b.cubin')\n"
            "        print('#$ fatbinary -o /dev/null')\n"
            "    raise SystemExit(0)\n"
            "if '-M' in args:\n"
            "    src = args[-1]\n"
            f"    fail_u = pathlib.Path({str(nvcc_fail_unit_f)!r}).read_text().strip()\n"
            "    if fail_u == src:\n"
            "        sys.stderr.write(f'missing source {src}\\n')\n"
            "        raise SystemExit(1)\n"
            "    if src == 'src/unit_a.cpp':\n"
            f"        print('unit_a.o: src/unit_a.cpp {inc_hdr}')\n"
            "    elif src == 'src/unit_b.cu':\n"
            f"        print('unit_b.o: src/unit_b.cu {inc_hdr2}')\n"
            "    raise SystemExit(0)\n"
            "if '-Xlinker' in args and '--trace' in args:\n"
            "    print('build/unit_a.o')\n"
            "    print('build/unit_b.o')\n"
            f"    print('{crt_o}')\n"
            f"    print('({lib_c_arc})cuda_runtime.o')\n"
            f"    print('{lib_a}')\n"
            "    raise SystemExit(0)\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(nvcc_script, 0o755)

        dry_res = bench_vs_upstream._resolve_cuda_dryrun_tools(
            parsed_plan["compile_units"], parsed_plan["link_cmd"], sb_src, test_env, str(fake_cuda)
        )
        self.assertIn("cicc", dry_res)
        self.assertEqual(dry_res["nvcc_host_compiler"]["realpath"], os.path.realpath(str(fake_bin / "g++")))

        # Removing ptxas MUST FAIL CLOSED (NEVER substitute nvcc metadata!)
        (fake_cuda / "bin" / "ptxas").unlink()
        with self.assertRaises(ValueError):
            bench_vs_upstream._resolve_cuda_dryrun_tools(
                parsed_plan["compile_units"], parsed_plan["link_cmd"], sb_src, test_env, str(fake_cuda)
            )

        # Multi-unit -M probe merges headers from ALL compile units AND fails closed if ANY unit fails!
        hdrs_merged = bench_vs_upstream._probe_lib_cuda_unit_headers(
            parsed_plan["compile_units"], sb_src, test_env, str(fake_cuda), []
        )
        self.assertEqual(sorted(hdrs_merged.keys()), ["cuda_runtime.h", "cuda_runtime_api.h"])

        nvcc_fail_unit_f.write_text("src/unit_b.cu", encoding="utf-8")
        with self.assertRaises(ValueError):
            bench_vs_upstream._probe_lib_cuda_unit_headers(
                parsed_plan["compile_units"], sb_src, test_env, str(fake_cuda), []
            )

        # --- Finding 2: Linker trace classification & Cargo trace replay + validator rejection of ldd reuse ---
        gen_l, ext_l = bench_vs_upstream._capture_lib_cuda_linker_trace(
            parsed_plan["link_cmd"], sb_src, "make -j4 SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda",
            test_env, self.tmp_path / "f2_tmp",
        )
        self.assertEqual(sorted(g["path"] for g in gen_l), ["build/unit_a.o", "build/unit_b.o"])
        self.assertEqual(sorted(ext_l.keys()), ["crti.o", "libcudart_static.a", "libfoo.so.1"])

        # Cargo linker trace replay test using mock rustc & cc
        cargo_out_dir = sb_src / "front" / "target" / "release"
        cargo_out_dir.mkdir(parents=True)
        fake_cc = fake_bin / "cc"
        fake_cc.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if '--trace' in sys.argv or '-Wl,--trace' in sys.argv:\n"
            f"    print('{crt_o}')\n"
            f"    print('{lib_b}')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(fake_cc, 0o755)
        fake_rustc = fake_bin / "rustc"
        fake_rustc.write_text(
            "#!/usr/bin/env python3\n"
            "import subprocess, sys\n"
            "if '--print' in sys.argv and 'sysroot' in sys.argv:\n"
            f"    print('{self.tmp_path}/rust_sysroot')\n"
            "    raise SystemExit(0)\n"
            "for a in sys.argv[1:]:\n"
            "    if a.startswith('linker='):\n"
            "        raise SystemExit(subprocess.run([a.split('=', 1)[1], 'arg1']).returncode)\n"
            "raise SystemExit(1)\n",
            encoding="utf-8",
        )
        os.chmod(fake_rustc, 0o755)
        cargo_vv = (
            "   Compiling ds41-serve v0.1.0\n"
            f"     Running `CARGO_PKG_NAME=ds41-serve {fake_rustc} --crate-name ds41_serve --crate-type bin --out-dir {cargo_out_dir}`\n"
        )
        f2_tmp = self.tmp_path / "f2_tmp"
        f2_tmp.mkdir(exist_ok=True)
        _, front_ext_l = bench_vs_upstream._capture_cargo_linker_trace(
            cargo_vv, "ds41-serve", sb_src / "front", sb_src, "cargo build --release --locked",
            test_env, f2_tmp, str(fake_cc), str(fake_rustc),
        )
        self.assertEqual(sorted(front_ext_l.keys()), ["crti.o", "libbar.so.2"])

        # Validator MUST reject external_linker_inputs == runtime_libs or missing .o/.a link inputs!
        bad_dup_rtr = copy.deepcopy(self.cand_manifest_obj)
        bad_dup_rtr["candidate_router_closure"]["external_linker_inputs"] = copy.deepcopy(
            bad_dup_rtr["candidate_router_closure"]["runtime_libs"]
        )
        bad_dup_rtr["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_dup_rtr)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_dup_rtr, expected_kind="candidate_build_manifest", require_canonical=True
            )

        bad_rt_arc = copy.deepcopy(self.cand_manifest_obj)
        bad_rt_arc["shared_native_closure"]["front_runtime_libs"]["libgcc.a"] = {
            "realpath": "/usr/lib/x86_64-linux-gnu/libgcc.a", "sha256": "a" * 64,
        }
        bad_rt_arc["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_rt_arc)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_rt_arc, expected_kind="candidate_build_manifest", require_canonical=True
            )

    def test_r10_f4_f5_inaccessible_competing_listener_and_strict_ipv4_ipv6_family(self) -> None:
        """Findings 4 & 5: Overlapping listener with inaccessible/invisible owner PID still fails closed;
        IPv4 peer against IPv6 :: wildcard listener is rejected both live and offline."""
        srv_cand = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        try:
            # Finding 4a: Invisible owning PID (socket inode in /proc/{pid}/net/tcp, no /proc/<other>/fd entry) -> STILL FAILS!
            extra_tcp = [f"00000000:{srv_cand.port:04X} 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 99002"]
            pr_invis = self._make_fake_proc_root(
                srv_cand.port, extra_tcp_lines=extra_tcp, net_ns="net:[1111]", tag="f4_invis",
            )
            with self.assertRaises(ValueError) as ctx_invis:
                bench_vs_upstream.probe_baseline_runtime_attestation(srv_cand.url, 12345, proc_root=str(pr_invis))
            self.assertIn('"owner_pid": null', str(ctx_invis.exception))

            # Finding 4b: Inaccessible /proc/<other>/fd (chmod 000 -> EACCES) -> STILL FAILS with owner_pid: null!
            pr_eacces = self._make_fake_proc_root(
                srv_cand.port, extra_tcp_lines=extra_tcp, net_ns="net:[1111]",
                extra_pids={888: ("net:[1111]", 99002)}, tag="f4_eacces",
            )
            other_fd_dir = pr_eacces / "888" / "fd"
            os.chmod(other_fd_dir, 0o000)
            try:
                with self.assertRaises(ValueError) as ctx_ea:
                    bench_vs_upstream.probe_baseline_runtime_attestation(srv_cand.url, 12345, proc_root=str(pr_eacces))
                self.assertIn('"owner_pid": null', str(ctx_ea.exception))
            finally:
                os.chmod(other_fd_dir, 0o755)

            # Finding 5a: Live probe rejects IPv4 loopback peer (127.0.0.1) when ONLY IPv6 :: wildcard listener exists!
            tcp6_wild = [
                f"   0: 00000000000000000000000000000000:{srv_cand.port:04X} "
                "00000000000000000000000000000000:0000 0A 00000000:00000000 00:00000000 00000000 1000 0 55001"
            ]
            pr_v6_wild = self._make_fake_proc_root(
                srv_cand.port, listen_ip_hex=None, tcp6_lines=tcp6_wild,
                if_inet6_lines=["00000000000000000000000000000001 01 80 10 80       lo"],
                tag="f5_v6wild",
            )
            with self.assertRaises(ValueError):
                bench_vs_upstream.probe_baseline_runtime_attestation(
                    f"http://127.0.0.1:{srv_cand.port}", 12345, proc_root=str(pr_v6_wild)
                )

            # Finding 5b: Offline strict address-family check rejects IPv4 against :: and rejects family/IP mismatch
            self.assertFalse(
                bench_vs_upstream._ip_bound_by_listener(
                    "127.0.0.1", ["::"], ["127.0.0.1", "::1"],
                    [{"family": "ipv6", "addr": "::", "port": srv_cand.port, "inode": 55001}],
                )
            )
            self.assertFalse(
                bench_vs_upstream._ip_bound_by_listener("127.0.0.1", ["::"], ["127.0.0.1", "::1"], None)
            )
            with self.assertRaises(ValueError):
                bench_vs_upstream._validate_listen_sockets([{"family": "ipv4", "addr": "::1", "port": 8199, "inode": 1}])
            with self.assertRaises(ValueError):
                bench_vs_upstream._validate_listen_sockets([{"family": "ipv6", "addr": "127.0.0.1", "port": 8199, "inode": 1}])
        finally:
            srv_cand.close()

    def test_r10_f6_standalone_t6a_mandatory_attestation_and_correlation(self) -> None:
        """Finding 6: Standalone T6a MUST enforce full worker_instance_id + selected_upstream_peer + net_ns attestation
        or fail closed (never return OK / exit 0 without them)."""
        srv_direct = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_router_ok = _MockServer(
            kind="router",
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        srv_router_no_peer = _MockServer(
            kind="router", wrong_selected_peer="",
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        # Force empty selected_upstream_peer by overriding worker url portless? Easier: set wrong_selected_peer to empty in mock
        srv_router_bad_wid = _MockServer(
            kind="router", wrong_committed_wid="0" * 32,
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        try:
            # 1. Missing live attesters -> fails closed (rc=1, qualified=False, unqualified_diagnostic)
            d_unatt, rc_unatt = bench_vs_upstream.run_single_track(
                "T6a", srv_router_ok.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=601,
                direct_url=srv_direct.url, router_admin_url=srv_router_ok.url,
            )
            self.assertEqual(rc_unatt, 1)
            self.assertEqual(d_unatt["status"], "FAIL")
            self.assertFalse(d_unatt["qualified"])
            self.assertEqual(d_unatt["qualification_mode"], "unqualified_diagnostic")

            # 2. With live attesters but wrong committed_worker_instance_id -> fails closed (rc=1)
            cand_att = self._make_cand_attester(srv_direct.url, srv_direct.port, tag="f6_cand")
            rtr_att_bw = self._make_router_attester(srv_router_bad_wid.url, srv_router_bad_wid.port, tag="f6_rtr_bw")
            d_bw, rc_bw = bench_vs_upstream.run_single_track(
                "T6a", srv_router_bad_wid.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=602,
                direct_url=srv_direct.url, router_admin_url=srv_router_bad_wid.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att_bw,
            )
            self.assertEqual(rc_bw, 1)
            self.assertEqual(d_bw["status"], "FAIL")
            self.assertFalse(d_bw["qualified"])

            # 3. With live attesters and missing selected_upstream_peer -> fails closed (rc=1)
            rtr_att_np = self._make_router_attester(srv_router_no_peer.url, srv_router_no_peer.port, tag="f6_rtr_np")
            srv_router_no_peer.workers[0]["url"] = "http://not-a-valid-peer"
            d_np, rc_np = bench_vs_upstream.run_single_track(
                "T6a", srv_router_no_peer.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=603,
                direct_url=srv_direct.url, router_admin_url=srv_router_no_peer.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att_np,
            )
            self.assertEqual(rc_np, 1)
            self.assertEqual(d_np["status"], "FAIL")
            self.assertFalse(d_np["qualified"])

            # 4. Valid live attesters + valid router -> qualified_t6a OK (rc=0)
            rtr_att_ok = self._make_router_attester(srv_router_ok.url, srv_router_ok.port, tag="f6_rtr_ok")
            d_ok, rc_ok = bench_vs_upstream.run_single_track(
                "T6a", srv_router_ok.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=604,
                direct_url=srv_direct.url, router_admin_url=srv_router_ok.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att_ok,
            )
            self.assertEqual(rc_ok, 0, msg=d_ok)
            self.assertEqual(d_ok["status"], "OK")
            self.assertTrue(d_ok["qualified"])
            self.assertEqual(d_ok["qualification_mode"], "qualified_t6a")
        finally:
            for s in (srv_direct, srv_router_ok, srv_router_no_peer, srv_router_bad_wid):
                s.close()

    def test_r10_f7_f8_t0_manifest_runtime_binding_and_worker_drift_self_verification(self) -> None:
        """Findings 7 & 8: T0 canonical requires runtime attestation matching candidate_build_manifest;
        worker_instance_id drift during T0.2_filtered_sampling makes BOTH producer and consumer reject."""
        specs = verify_parity.load_t0_profile_specs(BENCH_DIR / "headline.toml")
        srv_cold = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        srv_k0 = _MockServer(kind="candidate", admit_k=0, pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        # Drift X-DS-Worker-Instance on the 4th POST (which is T0.2_filtered_sampling, after 3 T0.1 calls!)
        srv_drift_wid = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0],
            drift_worker_id_after_post_n=(4, "f" * 32),
        )
        try:
            # Finding 7a: CLI with --candidate-build-manifest WITHOUT --candidate-pid FAILS CLOSED!
            cp_nopid = subprocess.run(
                [sys.executable, str(BENCH_DIR / "verify_parity.py"),
                 "--url", srv_cold.url, "--ref-k0-url", srv_k0.url,
                 "--profile", "tp4-strict-cold",
                 "--candidate-build-manifest", str(self.cand_manifest_path)],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(cp_nopid.returncode, 0)

            # Finding 7b: Runtime attestation pointing to WRONG exe/lib (self.fake_exe != self.fake_cand_exe) FAILS CLOSED!
            wrong_att = self._make_cand_attester(
                srv_cold.url, srv_cold.port, tag="f7_wrong_bin",
                exe_path=self.fake_exe, lib_path=self.fake_lib,
            )
            rep_w, rc_w = verify_parity.run_t0(
                url=srv_cold.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=wrong_att, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc_w, 1)
            self.assertIsNone(rep_w)

            # Finding 7c: Consumer reconstruct_t0_report rejects tampered exe_sha256 in runtime attestation against expected_build_manifest!
            good_att = self._make_cand_attester(srv_cold.url, srv_cold.port, tag="f7_good")
            rep_ok, rc_ok = verify_parity.run_t0(
                url=srv_cold.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=good_att, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc_ok, 0)
            assert rep_ok is not None
            other_cm = self._make_cand_manifest(self.CANDIDATE_COMMIT, self.fake_exe, self.fake_lib, build_id="build-otherexe")
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(
                    rep_ok, "tp4-strict-cold", specs["tp4-strict-cold"],
                    require_canonical=True, expected_build_manifest=other_cm,
                )

            # Finding 8: Filtered-sampling worker_instance_id drift -> BOTH producer (rc!=0, FAIL) AND consumer reject!
            drift_att = self._make_cand_attester(srv_drift_wid.url, srv_drift_wid.port, tag="f8_drift")
            rep_dr, rc_dr = verify_parity.run_t0(
                url=srv_drift_wid.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=drift_att, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertNotEqual(rc_dr, 0)
            assert rep_dr is not None
            self.assertEqual(rep_dr["overall"], "FAIL")
            self.assertIn("worker_instance_id", rep_dr.get("reconstruction_error", ""))
            # Even if someone tampered overall back to PASS, consumer reconstruct_t0_report still rejects!
            rep_dr_tampered = copy.deepcopy(rep_dr)
            rep_dr_tampered["overall"] = "PASS"
            rep_dr_tampered.pop("reconstruction_error", None)
            rep_dr_tampered["content_sha256"] = verify_parity._report_content_hash(rep_dr_tampered)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(
                    rep_dr_tampered, "tp4-strict-cold", specs["tp4-strict-cold"],
                    require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
                )
        finally:
            for s in (srv_cold, srv_k0, srv_drift_wid):
                s.close()

    def test_r10_f9_f10_t2_cold_containment_turn_order_and_strict_chunk_timelines(self) -> None:
        """Findings 9 & 10: T2 cold block containment, cold_end_ns <= warm_start_ns ordering, redundant Turn-1 checks,
        negative/drifted start_mono_ns, inconsistent tok_offset_ns[0], and contradictory zero max_inter_chunk_latency_ns."""
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.004, decode_delay_s=0.006)
        srv_cand = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=0, ttft_delay_s=0.004, decode_delay_s=0.006)
        try:
            cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
            live_att = self._make_live_attester(srv_up.url, srv_up.port, tag="f9_u")
            cand_att = self._make_cand_attester(srv_cand.url, srv_cand.port, tag="f9_c")
            b_t2, c_t2 = bench_vs_upstream.run_paired_ab(
                "T2", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=91,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )

            def _assert_t2_rejected(mod_c: dict[str, Any], msg: str) -> None:
                with self.assertRaises(ValueError, msg=msg):
                    bench_vs_upstream.build_comparison_evidence(
                        b_t2, mod_c, claim_id="t2", source_revision="v1", baseline_revision="v0.22.1",
                        configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                        baseline_raw_reference="b.json", raw_result_reference="c.json",
                        profile="tp4-strict-decode-reuse", baseline_kind="upstream", baseline_commit=self.UPSTREAM_COMMIT,
                    )

            # Finding 9a: Cold Turn-1 escaping block bounds -> REJECTED!
            c_esc = copy.deepcopy(c_t2)
            r0 = c_esc["cold_turn1_samples"][0]
            new_rs = int(c_esc["samples"][0]["block_start_ns"]) - 10
            shift = int(r0["req_start_ns"]) - new_rs
            r0["req_start_ns"] = new_rs
            r0["start_mono_ns"] = int(c_esc["provenance"]["run_t0_mono_ns"]) + new_rs
            r0["first_tok_offset_ns"] += shift
            r0["end_offset_ns"] += shift
            r0["tok_offset_ns"] = [x + shift for x in r0["tok_offset_ns"]]
            r0["ttft_ms"] = (r0["first_token_ns"] - r0["req_start_ns"]) / 1e6
            r0["total_ms"] = (r0["req_end_ns"] - r0["req_start_ns"]) / 1e6
            r0["decode_tok_s"] = bench_vs_upstream._reconstruct_decode_tok_s_ns(
                r0["completion_tokens"], r0["req_start_ns"], r0["first_token_ns"], r0["req_end_ns"]
            )
            c_esc["request_samples"][0]["turn1_ttft_ms"] = r0["ttft_ms"]
            _assert_t2_rejected(c_esc, "cold Turn-1 escaping block_start_ns must fail")

            # Finding 9b: Reordered cold Turn-1 (cold_end_ns > warm_start_ns within block bounds) -> REJECTED!
            c_reord = copy.deepcopy(c_t2)
            w_rs = c_reord["request_samples"][0]["req_start_ns"]
            c_reord["cold_turn1_samples"][0]["req_end_ns"] = w_rs + 100
            c_reord["cold_turn1_samples"][0]["end_offset_ns"] = (w_rs + 100) - c_reord["cold_turn1_samples"][0]["req_start_ns"]
            c_reord["cold_turn1_samples"][0]["total_ms"] = c_reord["cold_turn1_samples"][0]["end_offset_ns"] / 1e6
            r_r = c_reord["cold_turn1_samples"][0]
            r_r["tok_offset_ns"][-1] = r_r["end_offset_ns"]
            r_r["max_inter_chunk_latency_ns"] = max(
                r_r["tok_offset_ns"][i] - r_r["tok_offset_ns"][i - 1] for i in range(1, len(r_r["tok_offset_ns"]))
            )
            r_r["max_inter_chunk_latency_ms"] = r_r["max_inter_chunk_latency_ns"] / 1e6
            r_r["decode_tok_s"] = bench_vs_upstream._reconstruct_decode_tok_s_ns(
                r_r["completion_tokens"], r_r["req_start_ns"], r_r["first_token_ns"], r_r["req_end_ns"]
            )
            c_reord["samples"][0]["block_end_ns"] = max(c_reord["samples"][0]["block_end_ns"], r_r["req_end_ns"])
            _assert_t2_rejected(c_reord, "reordered cold_end_ns > warm_start_ns must fail")

            # Finding 9c: Warm row turn1_completion_tokens / turn1_ttft_ms contradicting cold Turn-1 -> REJECTED!
            c_t1_ct = copy.deepcopy(c_t2)
            c_t1_ct["request_samples"][0]["turn1_completion_tokens"] += 1
            _assert_t2_rejected(c_t1_ct, "contradictory turn1_completion_tokens must fail")
            c_t1_ttft = copy.deepcopy(c_t2)
            c_t1_ttft["request_samples"][0]["turn1_ttft_ms"] += 1.0
            _assert_t2_rejected(c_t1_ttft, "contradictory turn1_ttft_ms must fail")

            # Finding 10a: Negative start_mono_ns, drifted start_mono_ns, wrong tok_offset_ns[0], contradictory zero max_icl -> REJECTED!
            c_neg_sm = copy.deepcopy(c_t2)
            c_neg_sm["request_samples"][0]["start_mono_ns"] = -1
            _assert_t2_rejected(c_neg_sm, "negative start_mono_ns must fail")

            c_drift_sm = copy.deepcopy(c_t2)
            c_drift_sm["request_samples"][0]["start_mono_ns"] += 500
            _assert_t2_rejected(c_drift_sm, "drifted start_mono_ns must fail")

            c_bad_ftoff = copy.deepcopy(c_t2)
            c_bad_ftoff["request_samples"][0]["tok_offset_ns"][0] += 1
            _assert_t2_rejected(c_bad_ftoff, "inconsistent tok_offset_ns[0] vs first_token_ns must fail")

            c_zero_icl = copy.deepcopy(c_t2)
            c_zero_icl["request_samples"][0]["max_inter_chunk_latency_ns"] = 0
            c_zero_icl["request_samples"][0]["max_inter_chunk_latency_ms"] = 0.0
            _assert_t2_rejected(c_zero_icl, "contradictory zero max_inter_chunk_latency_ns must fail")

            # Finding 10c: render_tables.py --self-test & run_vs_upstream.sh passes --candidate-pid and --rdp-model to verify_parity.py
            self.assertEqual(render_tables.main(["--self-test"]), 0)
            sh_txt = (BENCH_DIR / "run_vs_upstream.sh").read_text(encoding="utf-8")
            self.assertIn("--candidate-pid", sh_txt.split('if [[ "${track}" == "T0" ]]')[1].split("continue")[0])
            self.assertIn("--rdp-model", sh_txt.split('if [[ "${track}" == "T0" ]]')[1].split("continue")[0])
        finally:
            srv_up.close()
            srv_cand.close()

    def test_r2_f1_cargo_linker_replay_runs_in_crate_cwd(self) -> None:
        """R2 F1: Cargo linker replay MUST execute in crate_cwd (e.g. front/), not sandbox_src."""
        sb_src = self.tmp_path / "r2_f1_sb"
        crate_cwd = sb_src / "front"
        (crate_cwd / "src").mkdir(parents=True)
        (crate_cwd / "src" / "main.rs").write_text("fn main() {}\n", encoding="utf-8")
        cargo_out = crate_cwd / "target" / "release"
        cargo_out.mkdir(parents=True)
        f_bin = self.tmp_path / "r2_f1_bin"
        f_bin.mkdir()
        crt_o = f_bin / "crt1.o"
        lib_so = f_bin / "libfoo.so.1"
        crt_o.write_bytes(b"CRT1")
        lib_so.write_bytes(b"FOO")

        fake_cc = f_bin / "cc"
        fake_cc.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            f"print({str(crt_o)!r})\n"
            f"print({str(lib_so)!r})\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(fake_cc, 0o755)
        fake_rustc = f_bin / "rustc"
        fake_rustc.write_text(
            "#!/usr/bin/env python3\n"
            "import os, subprocess, sys\n"
            "if '--print' in sys.argv and 'sysroot' in sys.argv:\n"
            f"    print({str(self.tmp_path / 'rust_sysroot')!r})\n"
            "    raise SystemExit(0)\n"
            "if 'src/main.rs' not in sys.argv[1:] or not os.path.isfile('src/main.rs'):\n"
            "    sys.stderr.write(f'missing src/main.rs in cwd={os.getcwd()}\\n')\n"
            "    raise SystemExit(2)\n"
            "for a in sys.argv[1:]:\n"
            "    if a.startswith('linker='):\n"
            "        raise SystemExit(subprocess.run([a.split('=', 1)[1], 'arg1']).returncode)\n"
            "raise SystemExit(1)\n",
            encoding="utf-8",
        )
        os.chmod(fake_rustc, 0o755)
        # Prove running from sandbox_src fails!
        cp_bad = subprocess.run([str(fake_rustc), "src/main.rs"], cwd=str(sb_src), capture_output=True, text=True, check=False)
        self.assertEqual(cp_bad.returncode, 2)

        cargo_vv = (
            "   Compiling ds41-serve v0.1.0\n"
            f"     Running `CARGO_PKG_NAME=ds41-serve {fake_rustc} --crate-name ds41_serve --crate-type bin src/main.rs --out-dir {cargo_out}`\n"
        )
        sb_tmp = self.tmp_path / "r2_f1_tmp"
        sb_tmp.mkdir()
        _, ext_l = bench_vs_upstream._capture_cargo_linker_trace(
            cargo_vv, "ds41-serve", crate_cwd, sb_src, "cargo build --release --locked",
            {"PATH": f"{f_bin}:/usr/bin:/bin"}, sb_tmp, str(fake_cc), str(fake_rustc),
        )
        self.assertEqual(sorted(ext_l.keys()), ["crt1.o", "libfoo.so.1"])

    def test_r2_f2_unclassified_and_missing_external_headers_fail_closed(self) -> None:
        """R2 F2: Mixed /usr/include/valid.h + /tmp/shadow/injected.h (and missing deps) MUST FAIL CLOSED."""
        from unittest import mock as _mock
        sb_src = self.tmp_path / "r2_f2_sb"
        tu_cwd = sb_src / "front"
        (tu_cwd / "img").mkdir(parents=True)
        (tu_cwd / "img" / "decode.c").write_text("// decode\n", encoding="utf-8")
        cuda_home = self.tmp_path / "r2_f2_cuda"
        (cuda_home / "include").mkdir(parents=True)

        valid_backing = self.tmp_path / "valid_backing.h"
        valid_backing.write_text("#define VALID 1\n", encoding="utf-8")
        shadow_hdr = self.tmp_path / "shadow" / "injected.h"
        shadow_hdr.parent.mkdir(parents=True)
        shadow_hdr.write_text("#define INJECTED 1\n", encoding="utf-8")

        orig_isfile = os.path.isfile
        orig_realpath = os.path.realpath
        orig_sha = bench_vs_upstream._sha256_file_bytes

        def _fake_isfile(p: Any) -> bool:
            sp = os.fspath(p)
            if sp in ("/usr/include/valid.h", "/tmp/shadow/injected.h"):
                return True
            return orig_isfile(p)

        def _fake_realpath(p: Any, **kwargs: Any) -> str:
            sp = os.fspath(p)
            if sp == "/usr/include/valid.h":
                return "/usr/include/valid.h"
            if sp == "/tmp/shadow/injected.h":
                return "/tmp/shadow/injected.h"
            return orig_realpath(p, **kwargs)

        def _fake_sha(p: pathlib.Path) -> str:
            sp = str(p)
            if sp == "/usr/include/valid.h":
                return orig_sha(valid_backing)
            if sp == "/tmp/shadow/injected.h":
                return orig_sha(shadow_hdr)
            return orig_sha(p)

        with (
            _mock.patch("os.path.isfile", side_effect=_fake_isfile),
            _mock.patch("os.path.realpath", side_effect=_fake_realpath),
            _mock.patch.object(bench_vs_upstream, "_sha256_file_bytes", side_effect=_fake_sha),
        ):
            # Valid only: relative img/decode.c resolved via tu_cwd and excluded; /usr/include/valid.h captured!
            ok_hdrs = bench_vs_upstream._parse_make_dep_headers(
                "decode.o: img/decode.c /usr/include/valid.h\n",
                sb_src, str(cuda_home), [], tu_cwd=tu_cwd,
            )
            self.assertEqual(list(ok_hdrs.keys()), ["valid.h"])
            self.assertEqual(ok_hdrs["valid.h"][0]["root_id"], "usr_include")

            # Mixed /usr/include/valid.h and /tmp/shadow/injected.h -> FAILS CLOSED!
            with self.assertRaises(ValueError) as ctx_inj:
                bench_vs_upstream._parse_make_dep_headers(
                    "decode.o: img/decode.c /usr/include/valid.h /tmp/shadow/injected.h\n",
                    sb_src, str(cuda_home), [], tu_cwd=tu_cwd,
                )
            self.assertIn("/tmp/shadow/injected.h", str(ctx_inj.exception))

            # Missing relative dependency -> FAILS CLOSED!
            with self.assertRaises(ValueError):
                bench_vs_upstream._parse_make_dep_headers(
                    "decode.o: img/nonexistent.c /usr/include/valid.h\n",
                    sb_src, str(cuda_home), [], tu_cwd=tu_cwd,
                )

    def test_r2_f3_wildcard_listener_rejects_hostname_ip_outside_target_netns(self) -> None:
        """R2 F3: socket.gethostname() resolving to an IP absent from target /proc/{pid}/net/{fib_trie,if_inet6} MUST REJECT."""
        from unittest import mock as _mock
        srv = _MockServer(kind="upstream", ttft_delay_s=0.002, decode_delay_s=0.002)
        try:
            # Wildcard 0.0.0.0 listener whose target net_ns only has 127.0.0.1
            pr = self._make_fake_proc_root(
                srv.port, listen_ip_hex="00000000", local_fib_ips=["127.0.0.1"], tag="r2_f3",
            )
            site_dir = self.tmp_path / "r2_f3_site"
            site_dir.mkdir()
            (site_dir / "sitecustomize.py").write_text(
                "import socket\n"
                "_orig_getaddrinfo = socket.getaddrinfo\n"
                "socket.gethostname = lambda: 'shadow-host.local'\n"
                "def _fake_gai(host, port, *args, **kwargs):\n"
                "    if host == 'shadow-host.local':\n"
                "        return [(socket.AF_INET, socket.SOCK_STREAM, 6, '', ('198.51.100.77', 0))]\n"
                "    return _orig_getaddrinfo(host, port, *args, **kwargs)\n"
                "socket.getaddrinfo = _fake_gai\n",
                encoding="utf-8",
            )
            env_patch = {"PYTHONPATH": f"{site_dir}:{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else str(site_dir)}
            with _mock.patch.dict(os.environ, env_patch):
                with self.assertRaises(ValueError):
                    bench_vs_upstream.probe_baseline_runtime_attestation(
                        f"http://198.51.100.77:{srv.port}", 12345, proc_root=str(pr),
                    )

            # Missing fib_trie & if_inet6 -> MUST REJECT!
            (pr / "12345" / "net" / "fib_trie").unlink()
            with self.assertRaises(ValueError):
                bench_vs_upstream.probe_baseline_runtime_attestation(
                    srv.url, 12345, proc_root=str(pr),
                )
        finally:
            srv.close()

    def test_r2_f4_standalone_t6a_requires_canonical_candidate_build_manifest(self) -> None:
        """R2 F4: Standalone T6a with missing or nonexistent manifest CANNOT return qualified_t6a / exit 0."""
        srv_direct = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_router = _MockServer(
            kind="router",
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        try:
            cand_att = self._make_cand_attester(srv_direct.url, srv_direct.port, tag="r2_f4_cand")
            rtr_att = self._make_router_attester(srv_router.url, srv_router.port, tag="r2_f4_rtr")

            # 1. Missing candidate_build_manifest -> fails closed (rc=1, qualified=False, unqualified_diagnostic)
            d_none, rc_none = bench_vs_upstream.run_single_track(
                "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=701,
                direct_url=srv_direct.url, router_admin_url=srv_router.url,
                candidate_build_manifest=None,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
            )
            self.assertEqual(rc_none, 1)
            self.assertEqual(d_none["status"], "FAIL")
            self.assertFalse(d_none["qualified"])
            self.assertEqual(d_none["qualification_mode"], "unqualified_diagnostic")

            # 2. Even with allow_unqualified_diagnostic=True and no manifest -> NEVER qualified_t6a or rc==0!
            d_diag, rc_diag = bench_vs_upstream.run_single_track(
                "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=702,
                direct_url=srv_direct.url, router_admin_url=srv_router.url,
                candidate_build_manifest=None,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
                allow_unqualified_diagnostic=True,
            )
            self.assertNotEqual(rc_diag, 0)
            self.assertFalse(d_diag["qualified"])
            self.assertEqual(d_diag["qualification_mode"], "unqualified_diagnostic")

            # 3. CLI with nonexistent --candidate-build-manifest path -> fails closed immediately!
            pr_cand = self._make_fake_proc_root(
                srv_direct.port, pid=22345, starttime=876543,
                exe_path=self.fake_cand_exe, lib_path=self.fake_cand_lib, sock_ino=66001, tag="r2_f4_cli_c",
            )
            _ = pr_cand
            cp_nonexist = subprocess.run(
                [sys.executable, str(BENCH_DIR / "bench_vs_upstream.py"),
                 "--track", "T6a", "--url", srv_router.url, "--direct-url", srv_direct.url,
                 "--router-admin-url", srv_router.url, "--candidate-pid", "22345", "--router-pid", "32345",
                 "--candidate-build-manifest", str(self.tmp_path / "does_not_exist.json")],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(cp_nonexist.returncode, 0)
            self.assertNotIn("qualified_t6a", cp_nonexist.stdout)

            # 4. CLI with omitted --candidate-build-manifest -> non-zero exit & never qualified_t6a!
            cp_omitted = subprocess.run(
                [sys.executable, str(BENCH_DIR / "bench_vs_upstream.py"),
                 "--track", "T6a", "--url", srv_router.url, "--direct-url", srv_direct.url,
                 "--router-admin-url", srv_router.url, "--candidate-pid", "22345", "--router-pid", "32345"],
                capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(cp_omitted.returncode, 0)
            self.assertNotIn("qualified_t6a", cp_omitted.stdout)
        finally:
            srv_direct.close()
            srv_router.close()

    def test_r2_f5_cuda_dryrun_all_units_detects_second_unit_divergence(self) -> None:
        """R2 F5: 2 translation units where ONLY the 2nd unit uses a substituted host compiler/subtool MUST fail closed."""
        f_bin = self.tmp_path / "r2_f5_bin"
        f_evil = self.tmp_path / "r2_f5_evil"
        f_evil_ptxas = self.tmp_path / "r2_f5_evil_ptxas"
        f_cuda = self.tmp_path / "r2_f5_cuda"
        for d in (f_bin, f_evil, f_evil_ptxas, f_cuda / "bin", f_cuda / "nvvm" / "bin"):
            d.mkdir(parents=True, exist_ok=True)
        ldd_sh = f_bin / "ldd"
        ldd_sh.write_text("#!/bin/sh\necho '\tnot a dynamic executable'\nexit 1\n", encoding="utf-8")
        os.chmod(ldd_sh, 0o755)
        for t in (
            f_cuda / "nvvm" / "bin" / "cicc",
            f_cuda / "bin" / "ptxas",
            f_cuda / "bin" / "fatbinary",
            f_cuda / "bin" / "cudafe++",
            f_cuda / "bin" / "nvlink",
            f_bin / "g++",
            f_evil / "g++",
            f_evil_ptxas / "ptxas",
        ):
            t.write_text("#!/bin/sh\necho 'tool 13.0'\nexit 0\n", encoding="utf-8")
            os.chmod(t, 0o755)

        mode_f = self.tmp_path / "r2_f5_mode.txt"
        nvcc_sh = f_cuda / "bin" / "nvcc"
        nvcc_sh.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "if '--version' in args:\n"
            "    print('nvcc release 13.0')\n"
            "    raise SystemExit(0)\n"
            "src = next((a for a in args if a.endswith('.cu')), '')\n"
            f"mode = pathlib.Path({str(mode_f)!r}).read_text().strip()\n"
            "if '--shared' in args:\n"
            f"    print('#$ PATH={f_cuda}/nvvm/bin:{f_cuda}/bin:{f_bin}')\n"
            "    print('#$ nvlink -arch=sm_121a')\n"
            "    print('#$ g++ -shared -o /dev/null')\n"
            "    raise SystemExit(0)\n"
            "if src == 'src/u2.cu' and mode == 'sub_host':\n"
            f"    print('#$ PATH={f_cuda}/nvvm/bin:{f_cuda}/bin:{f_evil}:{f_bin}')\n"
            "elif src == 'src/u2.cu' and mode == 'sub_ptxas':\n"
            f"    print('#$ PATH={f_cuda}/nvvm/bin:{f_evil_ptxas}:{f_cuda}/bin:{f_bin}')\n"
            "else:\n"
            f"    print('#$ PATH={f_cuda}/nvvm/bin:{f_cuda}/bin:{f_bin}')\n"
            "print(f'#$ g++ -E -x c++ {src}')\n"
            "print(f'#$ cudafe++ {src}')\n"
            "print(f'#$ cicc {src}.ptx')\n"
            "print(f'#$ ptxas {src}.cubin')\n"
            "print('#$ fatbinary -o /dev/null')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(nvcc_sh, 0o755)
        sb_src = self.tmp_path / "r2_f5_sb"
        sb_src.mkdir()
        compile_units = [
            {"compiler": str(nvcc_sh), "args": ["-c", "src/u1.cu", "-o", "build/u1.o"], "source": "src/u1.cu", "output": "build/u1.o"},
            {"compiler": str(nvcc_sh), "args": ["-c", "src/u2.cu", "-o", "build/u2.o"], "source": "src/u2.cu", "output": "build/u2.o"},
        ]
        link_cmd = {"compiler": str(nvcc_sh), "args": ["--shared", "build/u1.o", "build/u2.o", "-o", "build/libds41_fast.so"]}
        env = {"PATH": f"{f_bin}:/usr/bin:/bin"}

        # 2nd unit substituted host compiler -> REJECTED!
        mode_f.write_text("sub_host", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx_h:
            bench_vs_upstream._resolve_cuda_dryrun_tools(compile_units, link_cmd, sb_src, env, str(f_cuda))
        self.assertIn("nvcc_host_compiler", str(ctx_h.exception))

        # 2nd unit substituted ptxas -> REJECTED!
        mode_f.write_text("sub_ptxas", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx_p:
            bench_vs_upstream._resolve_cuda_dryrun_tools(compile_units, link_cmd, sb_src, env, str(f_cuda))
        self.assertIn("ptxas", str(ctx_p.exception))

        # Consistent across both units -> PASSES!
        mode_f.write_text("clean", encoding="utf-8")
        res = bench_vs_upstream._resolve_cuda_dryrun_tools(compile_units, link_cmd, sb_src, env, str(f_cuda))
        self.assertEqual(res["nvcc_host_compiler"]["realpath"], os.path.realpath(str(f_bin / "g++")))

    def test_r2_f6_cargo_linker_wrapper_captures_shortlived_obj_procmacro_and_rejects_missing(self) -> None:
        """R2 F6: Linker wrapper captures & hashes short-lived temp .o unlinked after link + proc-macro .so,
        and unexplained missing traced input fails closed."""
        sb_src = self.tmp_path / "r2_f6_sb"
        crate_cwd = sb_src / "front"
        deps_dir = crate_cwd / "target" / "release" / "deps"
        deps_dir.mkdir(parents=True)
        proc_so = deps_dir / "libserde_derive-deadbeef.so"
        proc_so.write_bytes(b"ELF-SERDE-DERIVE-SO")
        exp_proc_sha = hashlib.sha256(proc_so.read_bytes()).hexdigest()

        sb_tmp = self.tmp_path / "r2_f6_tmp"
        sb_tmp.mkdir()
        f_bin = self.tmp_path / "r2_f6_bin"
        f_bin.mkdir()
        crt_o = f_bin / "crt1.o"
        crt_o.write_bytes(b"CRT1")
        shortlived_bytes = b"ELF-EPHEMERAL-RCGU-OBJ"
        exp_obj_sha = hashlib.sha256(shortlived_bytes).hexdigest()

        mode_f = self.tmp_path / "r2_f6_mode.txt"
        fake_cc = f_bin / "cc"
        fake_cc.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"mode = pathlib.Path({str(mode_f)!r}).read_text().strip()\n"
            "for a in sys.argv[1:]:\n"
            "    if a.endswith('.o'):\n"
            "        print(a)\n"
            f"print({str(crt_o)!r})\n"
            "if mode == 'missing':\n"
            "    print('/nonexistent/missing_input.o')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(fake_cc, 0o755)

        fake_rustc = f_bin / "rustc"
        fake_rustc.write_text(
            "#!/usr/bin/env python3\n"
            "import os, pathlib, subprocess, sys\n"
            "if '--print' in sys.argv and 'sysroot' in sys.argv:\n"
            f"    print({str(self.tmp_path / 'rust_sysroot')!r})\n"
            "    raise SystemExit(0)\n"
            "out_dir = sys.argv[sys.argv.index('--out-dir') + 1]\n"
            "tmp_obj = pathlib.Path(out_dir) / 'ephemeral.rcgu.o'\n"
            f"tmp_obj.write_bytes({shortlived_bytes!r})\n"
            "linker = next(a.split('=', 1)[1] for a in sys.argv[1:] if a.startswith('linker='))\n"
            "try:\n"
            "    rc = subprocess.run([linker, str(tmp_obj)]).returncode\n"
            "finally:\n"
            "    tmp_obj.unlink()\n"
            "raise SystemExit(rc)\n",
            encoding="utf-8",
        )
        os.chmod(fake_rustc, 0o755)
        cargo_vv = (
            "   Compiling ds41-serve v0.1.0\n"
            f"     Running `CARGO_PKG_NAME=ds41-serve {fake_rustc} --crate-name ds41_serve --crate-type bin --out-dir {deps_dir}`\n"
        )
        env = {"PATH": f"{f_bin}:/usr/bin:/bin"}

        mode_f.write_text("ok", encoding="utf-8")
        gen_l, ext_l = bench_vs_upstream._capture_cargo_linker_trace(
            cargo_vv, "ds41-serve", crate_cwd, sb_src, "cargo build --release --locked",
            env, sb_tmp, str(fake_cc), str(fake_rustc),
        )
        by_path = {g["path"]: g for g in gen_l}
        self.assertIn("tmp/ds41_serve_probe_out/ephemeral.rcgu.o", by_path)
        self.assertEqual(by_path["tmp/ds41_serve_probe_out/ephemeral.rcgu.o"]["sha256"], exp_obj_sha)
        self.assertIn("front/target/release/deps/libserde_derive-deadbeef.so", by_path)
        self.assertEqual(by_path["front/target/release/deps/libserde_derive-deadbeef.so"]["sha256"], exp_proc_sha)
        self.assertIn("crt1.o", ext_l)

        # Unexplained missing traced input -> FAILS CLOSED (and redacts raw trace line)!
        mode_f.write_text("missing", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx_m:
            bench_vs_upstream._capture_cargo_linker_trace(
                cargo_vv, "ds41-serve", crate_cwd, sb_src, "cargo build --release --locked",
                env, sb_tmp, str(fake_cc), str(fake_rustc),
            )
        self.assertIn("missing on disk during link", str(ctx_m.exception))
        self.assertNotIn("missing_input.o", str(ctx_m.exception))

    def test_r2_f7_ldd_zero_exit_stderr_unresolved_version_fails_closed(self) -> None:
        """R2 F7: ldd rc==0 with unresolved symbol/version diagnostic on stderr MUST FAIL CLOSED."""
        f_bin = self.tmp_path / "r2_f7_bin"
        f_bin.mkdir()
        lib_ok = f_bin / "libc.so.6"
        lib_ok.write_bytes(b"ELF-LIBC")
        target_bin = f_bin / "app"
        target_bin.write_bytes(b"ELF-APP")
        mode_f = self.tmp_path / "r2_f7_mode.txt"
        ldd_sh = f_bin / "ldd"
        ldd_sh.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            f"mode = pathlib.Path({str(mode_f)!r}).read_text().strip()\n"
            f"print('\\tlibc.so.6 => {lib_ok} (0x00007f0000010000)')\n"
            "if mode == 'ver_not_found':\n"
            f"    sys.stderr.write('{target_bin}: {lib_ok}: version `GLIBC_2.38` not found (required by {target_bin})\\n')\n"
            "elif mode == 'no_ver_info':\n"
            f"    sys.stderr.write('{target_bin}: {lib_ok}: no version information available (required by {target_bin})\\n')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(ldd_sh, 0o755)
        env = {"PATH": f"{f_bin}:/usr/bin:/bin"}

        for bad_mode in ("ver_not_found", "no_ver_info"):
            mode_f.write_text(bad_mode, encoding="utf-8")
            with self.assertRaises(ValueError, msg=f"ldd rc=0 stderr mode={bad_mode} must fail"):
                bench_vs_upstream._probe_ldd_dependencies(target_bin, env)

    def test_r2_f8_reconstruct_t0_report_canonical_requires_expected_build_manifest(self) -> None:
        """R2 F8: reconstruct_t0_report(..., require_canonical=True, expected_build_manifest=None) MUST FAIL CLOSED."""
        specs = verify_parity.load_t0_profile_specs(BENCH_DIR / "headline.toml")
        srv_cold = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        srv_k0 = _MockServer(kind="candidate", admit_k=0, pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        try:
            att_fn = self._make_cand_attester(srv_cold.url, srv_cold.port, tag="r2_f8")
            rep, rc = verify_parity.run_t0(
                url=srv_cold.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=att_fn, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc, 0)
            assert rep is not None
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(
                    rep, "tp4-strict-cold", specs["tp4-strict-cold"],
                    require_canonical=True, expected_build_manifest=None,
                )
            # Supplying the independently validated manifest passes cleanly:
            summary = verify_parity.reconstruct_t0_report(
                rep, "tp4-strict-cold", specs["tp4-strict-cold"],
                require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
            )
            self.assertEqual(summary["qualification_mode"], "canonical_profile")
        finally:
            srv_cold.close()
            srv_k0.close()

    def test_r2_f9_t6a_enforces_worker_header_continuity_pre_and_post(self) -> None:
        """R2 F9: Missing or mismatched post-run X-DS-Worker-Instance header with constant body MUST BE REJECTED."""
        cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
        for label, bad_hdr in (("missing_post_hdr", None), ("mismatch_post_hdr", "0" * 32)):
            srv_direct = _MockServer(
                kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0],
                health_load_hdr_after_n=(2, bad_hdr),
            )
            srv_router = _MockServer(
                kind="router",
                workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
                upstream_forward_url=srv_direct.url,
            )
            try:
                cand_att = self._make_cand_attester(srv_direct.url, srv_direct.port, tag=f"r2_f9_c_{label}")
                rtr_att = self._make_router_attester(srv_router.url, srv_router.port, tag=f"r2_f9_r_{label}")

                # Standalone T6a rejects post-run header missing/mismatch!
                d_sa, rc_sa = bench_vs_upstream.run_single_track(
                    "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                    repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=901,
                    direct_url=srv_direct.url, router_admin_url=srv_router.url,
                    candidate_build_manifest=self.cand_manifest_obj,
                    candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
                )
                self.assertEqual(rc_sa, 1, msg=d_sa)
                self.assertFalse(d_sa["qualified"])
                self.assertIn("X-DS-Worker-Instance", d_sa.get("attestation_error", ""))

                # Paired T6a rejects post-run header missing/mismatch!
                srv_direct._load_queries = 0
                with self.assertRaises(ValueError):
                    bench_vs_upstream.run_paired_ab(
                        "T6a", srv_direct.url, srv_router.url, "deepseek-v4.1-flash-1214",
                        repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=902,
                        baseline_kind="direct", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                        baseline_revision="v1", baseline_commit=self.CANDIDATE_COMMIT,
                        profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                        router_admin_url=srv_router.url,
                        candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
                        router_attester_fn=rtr_att,
                    )
            finally:
                srv_direct.close()
                srv_router.close()

        # Also verify offline tampering of post-run header in valid standalone & paired T6a docs is rejected!
        srv_ok_d = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_ok_r = _MockServer(
            kind="router",
            workers=[{"id": "ring-a", "url": srv_ok_d.url, "reg_gen": 11, "worker_instance_id": srv_ok_d.worker_instance_id}],
            upstream_forward_url=srv_ok_d.url,
        )
        try:
            cand_att = self._make_cand_attester(srv_ok_d.url, srv_ok_d.port, tag="r2_f9_ok_c")
            rtr_att = self._make_router_attester(srv_ok_r.url, srv_ok_r.port, tag="r2_f9_ok_r")
            d_ok, rc_ok = bench_vs_upstream.run_single_track(
                "T6a", srv_ok_r.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=903,
                direct_url=srv_ok_d.url, router_admin_url=srv_ok_r.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
            )
            self.assertEqual(rc_ok, 0)
            d_tamper = copy.deepcopy(d_ok)
            d_tamper["direct_endpoint_identity_post"]["health_load"].pop("header_worker_instance_id")
            with self.assertRaises(ValueError):
                bench_vs_upstream.verify_standalone_t6a_evidence(d_tamper, candidate_build_manifest=self.cand_manifest_obj)

            b_t6a, c_t6a = bench_vs_upstream.run_paired_ab(
                "T6a", srv_ok_d.url, srv_ok_r.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=904,
                baseline_kind="direct", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v1", baseline_commit=self.CANDIDATE_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                router_admin_url=srv_ok_r.url,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
                router_attester_fn=rtr_att,
            )
            b_tamper = copy.deepcopy(b_t6a)
            b_tamper["endpoint_identity_post"]["health_load"]["header_worker_instance_id"] = "0" * 32
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_tamper, c_t6a, claim_id="H6", source_revision="v1", baseline_revision="v1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H6", baseline_kind="direct",
                    baseline_commit=self.CANDIDATE_COMMIT,
                )
        finally:
            srv_ok_d.close()
            srv_ok_r.close()

    def test_r2_f10_pf_merge_held_flip_passes_paired_and_t6a_and_preserved_in_raw(self) -> None:
        """R2 F10: pf_merge_held flipping False -> True between pre and post MUST pass paired AND T6a cleanly
        while preserving pf_merge_held verbatim inside raw telemetry snapshots."""
        cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.002, decode_delay_s=0.002)
        srv_cand = _MockServer(
            kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0],
            ttft_delay_s=0.002, decode_delay_s=0.002, pf_merge_held_flip_after_n=2,
        )
        srv_router = _MockServer(
            kind="router", ttft_delay_s=0.002, decode_delay_s=0.002,
            workers=[{"id": "ring-a", "url": srv_cand.url, "reg_gen": 11, "worker_instance_id": srv_cand.worker_instance_id}],
            upstream_forward_url=srv_cand.url,
        )
        try:
            live_att = self._make_live_attester(srv_up.url, srv_up.port, tag="r2_f10_u")
            cand_att = self._make_cand_attester(srv_cand.url, srv_cand.port, tag="r2_f10_c")
            rtr_att = self._make_router_attester(srv_router.url, srv_router.port, tag="r2_f10_r")

            # 1. Paired T1 run where candidate pf_merge_held flips False -> True mid-run!
            b_t1, c_t1 = bench_vs_upstream.run_paired_ab(
                "T1", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=1001,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )
            self.assertFalse(c_t1["endpoint_identity"]["health_load"]["sched_switches"]["pf_merge_held"])
            self.assertTrue(c_t1["samples"][0]["endpoint_identity"]["health_load"]["sched_switches"]["pf_merge_held"])
            recs_t1 = bench_vs_upstream.build_comparison_evidence(
                b_t1, c_t1, claim_id="t1", source_revision="v1", baseline_revision="v0.22.1",
                configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                baseline_raw_reference="b.json", raw_result_reference="c.json",
                profile="tp4-strict-decode-reuse", baseline_kind="upstream", baseline_commit=self.UPSTREAM_COMMIT,
            )
            self.assertEqual(len(recs_t1), 2)

            # 2. Standalone T6a where direct pf_merge_held flips False -> True between pre and post!
            srv_cand._load_queries = 0
            d_sa, rc_sa = bench_vs_upstream.run_single_track(
                "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=1002,
                direct_url=srv_cand.url, router_admin_url=srv_router.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
            )
            self.assertEqual(rc_sa, 0, msg=d_sa)
            self.assertTrue(d_sa["qualified"])
            self.assertEqual(d_sa["qualification_mode"], "qualified_t6a")
            self.assertFalse(d_sa["direct_endpoint_identity"]["health_load"]["sched_switches"]["pf_merge_held"])
            self.assertTrue(d_sa["direct_endpoint_identity_post"]["health_load"]["sched_switches"]["pf_merge_held"])

            # 3. Paired T6a where direct pf_merge_held flips False -> True between pre and post!
            srv_cand._load_queries = 0
            b_t6a, c_t6a = bench_vs_upstream.run_paired_ab(
                "T6a", srv_cand.url, srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=1003,
                baseline_kind="direct", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v1", baseline_commit=self.CANDIDATE_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                router_admin_url=srv_router.url,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
                router_attester_fn=rtr_att,
            )
            self.assertFalse(b_t6a["endpoint_identity"]["health_load"]["sched_switches"]["pf_merge_held"])
            self.assertTrue(b_t6a["endpoint_identity_post"]["health_load"]["sched_switches"]["pf_merge_held"])
            recs_t6a = bench_vs_upstream.build_comparison_evidence(
                b_t6a, c_t6a, claim_id="H6", source_revision="v1", baseline_revision="v1",
                configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                baseline_raw_reference="b.json", raw_result_reference="c.json",
                profile="tp4-strict-decode-reuse", headline_id="H6", baseline_kind="direct",
                baseline_commit=self.CANDIDATE_COMMIT,
            )
            self.assertEqual(len(recs_t6a), 2)
        finally:
            srv_up.close()
            srv_cand.close()
            srv_router.close()

    def test_r3_h1_versioned_and_unrecognized_host_compilers_detected_per_unit(self) -> None:
        """R3 H1: Unit 1 using g++ and Unit 2 using g++-13 MUST be detected & rejected; unrecognized host compilers MUST fail."""
        f_bin = self.tmp_path / "r3_h1_bin"
        f_cuda = self.tmp_path / "r3_h1_cuda"
        for d in (f_bin, f_cuda / "bin", f_cuda / "nvvm" / "bin"):
            d.mkdir(parents=True, exist_ok=True)
        ldd_sh = f_bin / "ldd"
        ldd_sh.write_text("#!/bin/sh\necho '\tnot a dynamic executable'\nexit 1\n", encoding="utf-8")
        os.chmod(ldd_sh, 0o755)
        for t in (
            f_cuda / "nvvm" / "bin" / "cicc",
            f_cuda / "bin" / "ptxas",
            f_cuda / "bin" / "fatbinary",
            f_cuda / "bin" / "cudafe++",
            f_cuda / "bin" / "nvlink",
            f_bin / "g++",
            f_bin / "g++-13",
            f_bin / "aarch64-linux-gnu-g++-13",
            f_bin / "my_unrecognized_cxx",
        ):
            t.write_text("#!/bin/sh\necho 'tool 13.0'\nexit 0\n", encoding="utf-8")
            os.chmod(t, 0o755)

        mode_f = self.tmp_path / "r3_h1_mode.txt"
        nvcc_sh = f_cuda / "bin" / "nvcc"
        nvcc_sh.write_text(
            "#!/usr/bin/env python3\n"
            "import pathlib, sys\n"
            "args = sys.argv[1:]\n"
            "if '--version' in args:\n"
            "    print('nvcc release 13.0')\n"
            "    raise SystemExit(0)\n"
            "src = next((a for a in args if a.endswith('.cu')), '')\n"
            f"mode = pathlib.Path({str(mode_f)!r}).read_text().strip()\n"
            f"print('#$ PATH={f_cuda}/nvvm/bin:{f_cuda}/bin:{f_bin}')\n"
            "if '--shared' in args:\n"
            "    print('#$ nvlink -arch=sm_121a')\n"
            "    print('#$ g++ -shared -o /dev/null')\n"
            "    raise SystemExit(0)\n"
            "if mode == 'gpp_vs_gpp13' and src == 'src/u2.cu':\n"
            "    print(f'#$ g++-13 -E -x c++ {src}')\n"
            "elif mode == 'unrecognized' and src == 'src/u2.cu':\n"
            "    print(f'#$ my_unrecognized_cxx -E -x c++ {src}')\n"
            "elif mode == 'missing_host' and src == 'src/u2.cu':\n"
            "    pass\n"
            "elif mode == 'consistent_triplet':\n"
            "    print(f'#$ aarch64-linux-gnu-g++-13 -E -x c++ {src}')\n"
            "else:\n"
            "    print(f'#$ g++ -E -x c++ {src}')\n"
            "print(f'#$ cudafe++ {src}')\n"
            "print(f'#$ cicc {src}.ptx')\n"
            "print(f'#$ ptxas {src}.cubin')\n"
            "print('#$ fatbinary -o /dev/null')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(nvcc_sh, 0o755)
        sb_src = self.tmp_path / "r3_h1_sb"
        sb_src.mkdir()
        compile_units = [
            {"compiler": str(nvcc_sh), "args": ["-c", "src/u1.cu", "-o", "build/u1.o"], "source": "src/u1.cu", "output": "build/u1.o"},
            {"compiler": str(nvcc_sh), "args": ["-c", "src/u2.cu", "-o", "build/u2.o"], "source": "src/u2.cu", "output": "build/u2.o"},
        ]
        link_cmd = {"compiler": str(nvcc_sh), "args": ["--shared", "build/u1.o", "build/u2.o", "-o", "build/libds41_fast.so"]}
        env = {"PATH": f"{f_bin}:/usr/bin:/bin"}

        # 1. Unit 1 uses g++, Unit 2 uses g++-13 -> MUST REJECT!
        mode_f.write_text("gpp_vs_gpp13", encoding="utf-8")
        with self.assertRaises(ValueError) as ctx_div:
            bench_vs_upstream._resolve_cuda_dryrun_tools(compile_units, link_cmd, sb_src, env, str(f_cuda))
        self.assertIn("nvcc_host_compiler", str(ctx_div.exception))

        # 2. Unit 2 uses unrecognized driver -> MUST REJECT!
        mode_f.write_text("unrecognized", encoding="utf-8")
        with self.assertRaises(ValueError):
            bench_vs_upstream._resolve_cuda_dryrun_tools(compile_units, link_cmd, sb_src, env, str(f_cuda))

        # 3. Unit 2 emits no host compiler -> MUST REJECT!
        mode_f.write_text("missing_host", encoding="utf-8")
        with self.assertRaises(ValueError):
            bench_vs_upstream._resolve_cuda_dryrun_tools(compile_units, link_cmd, sb_src, env, str(f_cuda))

        # 4. Consistent target-prefixed versioned driver across both units -> PASSES!
        mode_f.write_text("consistent_triplet", encoding="utf-8")
        res = bench_vs_upstream._resolve_cuda_dryrun_tools(compile_units, link_cmd, sb_src, env, str(f_cuda))
        self.assertEqual(res["nvcc_host_compiler"]["realpath"], os.path.realpath(str(f_bin / "aarch64-linux-gnu-g++-13")))

    def test_r3_h2_manifest_cuda_home_root_shadow_dependency_rejected(self) -> None:
        """R3 H2: Manifest setting cuda_home='/' with candidate-only /home/build/shadow/new.a MUST BE REJECTED."""
        bad_cand = copy.deepcopy(self.cand_manifest_obj)
        bad_cand["cuda_home"] = "/"
        bad_cand["shared_native_closure"]["lib_cuda_external_linker_inputs"]["new.a"] = {
            "realpath": "/home/build/shadow/new.a",
            "sha256": "e" * 64,
        }
        bad_cand["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_cand)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_paired_build_manifests_equivalence(self.up_manifest_obj, bad_cand)

        for bad_ch in ("/", "/usr", "/home", "/tmp", "/usr/local/cuda-12.8"):
            m_bad = copy.deepcopy(self.cand_manifest_obj)
            m_bad["cuda_home"] = bad_ch
            m_bad["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(m_bad)
            with self.assertRaises(ValueError, msg=f"cuda_home={bad_ch!r} must be rejected"):
                bench_vs_upstream.validate_build_manifest_obj(
                    m_bad, expected_kind="candidate_build_manifest", require_canonical=True
                )

    def test_r3_h3_invalid_image_diagnostic_never_qualifies_as_vision_disabled_skip(self) -> None:
        """R3 H3: Exact frontend invalid_image 400 ('corrupt PNG IDAT CRC rejected by external vision encoder')
        on tp4-strict-cold MUST cause BOTH producer AND reconstruct_t0_report to REJECT as FAIL."""
        specs = verify_parity.load_t0_profile_specs(BENCH_DIR / "headline.toml")
        invalid_img_body = {
            "error": {
                "message": "corrupt PNG IDAT CRC rejected by external vision encoder",
                "type": "invalid_request_error",
                "code": "invalid_image",
            }
        }
        ambiguous_vision_400 = {"error": {"message": "vision encoder internal timeout", "type": "invalid_request_error"}}
        real_disabled_front = {"error": "vision is disabled; restart without --no-vision"}

        srv_k0 = _MockServer(kind="candidate", admit_k=0, pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        srv_inv = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0], custom_mm_400=invalid_img_body,
        )
        srv_ambig = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0], custom_mm_400=ambiguous_vision_400,
        )
        srv_front_off = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0], custom_mm_400=real_disabled_front,
        )
        try:
            # 1. Producer with invalid_image 400 on tp4-strict-cold -> MUST FAIL (rc=1, overall=FAIL)!
            att_inv = self._make_cand_attester(srv_inv.url, srv_inv.port, tag="r3_h3_inv")
            rep_inv, rc_inv = verify_parity.run_t0(
                url=srv_inv.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=att_inv, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc_inv, 1)
            assert rep_inv is not None
            self.assertEqual(rep_inv["overall"], "FAIL")
            t04_inv = next(c for c in rep_inv["checks"] if c["id"] == "T0.4_multimodal_reuse")
            self.assertEqual((t04_inv["status"], t04_inv["skipped"]), ("FAIL", False))
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(
                    rep_inv, "tp4-strict-cold", specs["tp4-strict-cold"],
                    require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
                )

            # 2. Ambiguous 400 containing 'vision' -> MUST ALSO FAIL!
            att_amb = self._make_cand_attester(srv_ambig.url, srv_ambig.port, tag="r3_h3_amb")
            rep_amb, rc_amb = verify_parity.run_t0(
                url=srv_ambig.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=att_amb, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc_amb, 1)
            assert rep_amb is not None
            self.assertEqual(rep_amb["overall"], "FAIL")

            # 3. Real front/src/main.rs disabled-vision phrase -> PASSES as UNSUPPORTED/vision_disabled on tp4-strict-cold
            att_off = self._make_cand_attester(srv_front_off.url, srv_front_off.port, tag="r3_h3_off")
            rep_off, rc_off = verify_parity.run_t0(
                url=srv_front_off.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=att_off, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc_off, 0)
            assert rep_off is not None
            verify_parity.reconstruct_t0_report(
                rep_off, "tp4-strict-cold", specs["tp4-strict-cold"],
                require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
            )

            # 4. Forged report claiming vision_disabled skip while carrying invalid_image body -> reconstruct_t0_report REJECTS!
            forged = copy.deepcopy(rep_off)
            for c in forged["checks"]:
                if c["id"] == "T0.4_multimodal_reuse":
                    c["turn1_error_body"] = invalid_img_body
            forged["content_sha256"] = verify_parity._report_content_hash(forged)
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(
                    forged, "tp4-strict-cold", specs["tp4-strict-cold"],
                    require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
                )
        finally:
            for s in (srv_k0, srv_inv, srv_ambig, srv_front_off):
                s.close()

    def test_r3_h4_paired_t1_rejects_mismatched_health_peer_and_worker_instance_id(self) -> None:
        """R3 H4: 6-block T1 comparison with mismatched health peer OR mismatched response worker_instance_id MUST FAIL."""
        cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-cold.conf").read_bytes()).hexdigest()[:16]
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.002, decode_delay_s=0.002)
        srv_cand = _MockServer(
            kind="candidate", reuse_exact=1, pf_yield_new=1025, ttft_delay_s=0.002, decode_delay_s=0.002,
        )
        srv_drift = _MockServer(
            kind="candidate", reuse_exact=1, pf_yield_new=1025, ttft_delay_s=0.002, decode_delay_s=0.002,
            drift_worker_id_after_post_n=(3, "f" * 32),
        )
        try:
            live_att = self._make_live_attester(srv_up.url, srv_up.port, tag="r3_h4_u")
            cand_att = self._make_cand_attester(srv_cand.url, srv_cand.port, tag="r3_h4_c")
            b_t1, c_t1 = bench_vs_upstream.run_paired_ab(
                "T1", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                repeats=6, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=3001,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-cold", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )
            self.assertEqual(len(c_t1["samples"]), 6)

            # 1. Mismatched candidate block health peer -> REJECTED!
            c_bad_blk_peer = copy.deepcopy(c_t1)
            c_bad_blk_peer["samples"][4]["endpoint_identity"]["peer"] = ["203.0.113.99", srv_cand.port]
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_t1, c_bad_blk_peer, claim_id="H3", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-cold", headline_id="H3", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )

            # 2. Mismatched candidate post health peer -> REJECTED!
            c_bad_post_peer = copy.deepcopy(c_t1)
            c_bad_post_peer["endpoint_identity_post"]["peer"] = ["203.0.113.99", srv_cand.port]
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_t1, c_bad_post_peer, claim_id="H3", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-cold", headline_id="H3", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )

            # 3. Mismatched response X-DS-Worker-Instance on one request -> REJECTED!
            c_bad_wid = copy.deepcopy(c_t1)
            c_bad_wid["request_samples"][3]["worker_instance_id"] = "0" * 32
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_t1, c_bad_wid, claim_id="H3", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-cold", headline_id="H3", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )

            # 4. Live T1 run where response worker_instance_id drifts mid-run -> status FAIL & build_comparison_evidence REJECTS!
            drift_att = self._make_cand_attester(srv_drift.url, srv_drift.port, tag="r3_h4_drift")
            b_dr, c_dr = bench_vs_upstream.run_paired_ab(
                "T1", srv_up.url, srv_drift.url, "deepseek-v4.1-flash-1214",
                repeats=6, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=3002,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-cold", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=drift_att,
            )
            self.assertEqual(c_dr["status"], "FAIL")
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_dr, c_dr, claim_id="H3", source_revision="v1", baseline_revision="v0.22.1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-cold", headline_id="H3", baseline_kind="upstream",
                    baseline_commit=self.UPSTREAM_COMMIT,
                )
        finally:
            srv_up.close()
            srv_cand.close()
            srv_drift.close()

    def test_r3_m1_standalone_t6a_rejects_missing_or_empty_samples_and_decisions(self) -> None:
        """R3 M1: Standalone T6a offline verifier MUST REJECT empty/missing direct_samples, samples, or matched_decisions."""
        srv_direct = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_router = _MockServer(
            kind="router",
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        try:
            cand_att = self._make_cand_attester(srv_direct.url, srv_direct.port, tag="r3_m1_c")
            rtr_att = self._make_router_attester(srv_router.url, srv_router.port, tag="r3_m1_r")
            d_ok, rc_ok = bench_vs_upstream.run_single_track(
                "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=4001,
                direct_url=srv_direct.url, router_admin_url=srv_router.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
            )
            self.assertEqual(rc_ok, 0)
            bench_vs_upstream.verify_standalone_t6a_evidence(d_ok, candidate_build_manifest=self.cand_manifest_obj)

            for label, mutator in (
                ("empty_direct_samples", lambda d: d.__setitem__("direct_samples", [])),
                ("missing_direct_samples", lambda d: d.pop("direct_samples", None)),
                ("empty_router_samples", lambda d: d.__setitem__("samples", [])),
                ("missing_router_samples", lambda d: d.pop("samples", None)),
                ("empty_matched_decisions", lambda d: d["router_routing_evidence"].__setitem__("matched_decisions", [])),
                ("missing_matched_decisions", lambda d: d["router_routing_evidence"].pop("matched_decisions", None)),
                ("missing_routing_evidence", lambda d: d.pop("router_routing_evidence", None)),
            ):
                bad_doc = copy.deepcopy(d_ok)
                mutator(bad_doc)
                with self.assertRaises(ValueError, msg=f"standalone T6a {label} must be rejected"):
                    bench_vs_upstream.verify_standalone_t6a_evidence(bad_doc, candidate_build_manifest=self.cand_manifest_obj)
        finally:
            srv_direct.close()
            srv_router.close()

    def test_r3_m2_epoch_origin_and_decision_timestamps_reconciled_with_utc_window(self) -> None:
        """R3 M2: Shifting run_origin_epoch_ns & matched_decisions ts_ms back 24h while keeping attestation UTC windows unchanged MUST FAIL."""
        cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-decode-reuse.conf").read_bytes()).hexdigest()[:16]
        srv_direct = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_router = _MockServer(
            kind="router",
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        try:
            cand_att = self._make_cand_attester(srv_direct.url, srv_direct.port, tag="r3_m2_c")
            rtr_att = self._make_router_attester(srv_router.url, srv_router.port, tag="r3_m2_r")

            # 1. Paired T6a shifted back 24 hours -> REJECTED!
            b_t6a, c_t6a = bench_vs_upstream.run_paired_ab(
                "T6a", srv_direct.url, srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=5001,
                baseline_kind="direct", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v1", baseline_commit=self.CANDIDATE_COMMIT,
                profile="tp4-strict-decode-reuse", configuration_digest=cfg_dig, topology="tp4-switched",
                router_admin_url=srv_router.url,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
                router_attester_fn=rtr_att,
            )
            shift_s = 86400
            b_shift = copy.deepcopy(b_t6a)
            c_shift = copy.deepcopy(c_t6a)
            b_shift["provenance"]["run_origin_epoch_ns"] -= shift_s * 1_000_000_000
            c_shift["provenance"]["run_origin_epoch_ns"] -= shift_s * 1_000_000_000
            for d in c_shift["router_routing_evidence"]["matched_decisions"]:
                d["ts_ms"] -= shift_s * 1000
            with self.assertRaises(ValueError):
                bench_vs_upstream.build_comparison_evidence(
                    b_shift, c_shift, claim_id="H6", source_revision="v1", baseline_revision="v1",
                    configuration_digest=cfg_dig, topology="tp4-switched", limitations="test",
                    baseline_raw_reference="b.json", raw_result_reference="c.json",
                    profile="tp4-strict-decode-reuse", headline_id="H6", baseline_kind="direct",
                    baseline_commit=self.CANDIDATE_COMMIT,
                )

            # 2. Standalone T6a shifted back 24 hours -> REJECTED!
            d_sa, rc_sa = bench_vs_upstream.run_single_track(
                "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=5002,
                direct_url=srv_direct.url, router_admin_url=srv_router.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
            )
            self.assertEqual(rc_sa, 0)
            d_shift = copy.deepcopy(d_sa)
            d_shift["run_origin_epoch_ns"] -= shift_s * 1_000_000_000
            for d in d_shift["router_routing_evidence"]["matched_decisions"]:
                d["ts_ms"] -= shift_s * 1000
            with self.assertRaises(ValueError):
                bench_vs_upstream.verify_standalone_t6a_evidence(d_shift, candidate_build_manifest=self.cand_manifest_obj)
        finally:
            srv_direct.close()
            srv_router.close()

    def test_r4_h1_make_plan_env_prefixes_and_link_object_reconciliation(self) -> None:
        """R4 H1: Env-prefixed compile units, env_overrides applied to -M probe, missing/dup linked .o & shell ops fail closed."""
        f_bin = self.tmp_path / "r4_h1_bin"
        f_cuda = self.tmp_path / "r4_h1_cuda"
        for d in (f_bin, f_cuda / "bin", f_cuda / "include"):
            d.mkdir(parents=True, exist_ok=True)
        hdr = f_cuda / "include" / "cuda_runtime.h"
        hdr.write_text("#define CUDA_RT 1\n", encoding="utf-8")
        nvcc_sh = f_cuda / "bin" / "nvcc"
        nvcc_sh.write_text(
            "#!/usr/bin/env python3\n"
            "import os, sys\n"
            "if '-M' in sys.argv:\n"
            "    if os.environ.get('NVCC_CCBIN') != 'g++-13':\n"
            "        sys.stderr.write('missing NVCC_CCBIN=g++-13\\n')\n"
            "        raise SystemExit(1)\n"
            f"    print('foo.o: src/foo.cu {hdr}')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(nvcc_sh, 0o755)
        sb_src = self.tmp_path / "r4_h1_sb"
        (sb_src / "src").mkdir(parents=True)
        (sb_src / "src" / "foo.cu").write_text("// foo\n", encoding="utf-8")

        plan_env = (
            "mkdir -p build\n"
            f"NVCC_CCBIN=g++-13 {nvcc_sh} -std=c++17 -c src/foo.cu -o build/foo.o\n"
            f"env -u DROP_ME EXTRA_FLAG=1 {nvcc_sh} -std=c++17 --shared build/foo.o -o build/libds41_fast.so\n"
        )
        parsed = bench_vs_upstream._parse_make_lib_cuda_plan(plan_env)
        self.assertEqual(len(parsed["compile_units"]), 1)
        u0 = parsed["compile_units"][0]
        self.assertEqual(u0["env_overrides"], {"NVCC_CCBIN": "g++-13"})
        self.assertEqual(u0["output"], "build/foo.o")
        self.assertEqual(parsed["link_cmd"]["env_overrides"], {"EXTRA_FLAG": "1"})
        self.assertEqual(parsed["link_cmd"]["env_unset"], ["DROP_ME"])

        # -M probe applies unit env_overrides={"NVCC_CCBIN": "g++-13"} on top of clean_env
        clean_env = {"PATH": f"{f_bin}:/usr/bin:/bin"}
        hdrs = bench_vs_upstream._probe_lib_cuda_unit_headers(
            parsed["compile_units"], sb_src, clean_env, str(f_cuda), []
        )
        self.assertIn("cuda_runtime.h", hdrs)

        # Missing compile unit for linked .o -> MUST FAIL CLOSED
        plan_missing_o = (
            f"{nvcc_sh} -c src/foo.cu -o build/foo.o\n"
            f"{nvcc_sh} --shared build/foo.o build/ghost.o -o build/libds41_fast.so\n"
        )
        with self.assertRaises(ValueError):
            bench_vs_upstream._parse_make_lib_cuda_plan(plan_missing_o)

        # Duplicate compilation unit producing same linked .o -> MUST FAIL CLOSED
        plan_dup_o = (
            f"{nvcc_sh} -c src/foo.cu -o build/foo.o\n"
            f"{nvcc_sh} -c src/foo2.cu -o build/foo.o\n"
            f"{nvcc_sh} --shared build/foo.o -o build/libds41_fast.so\n"
        )
        with self.assertRaises(ValueError):
            bench_vs_upstream._parse_make_lib_cuda_plan(plan_dup_o)

        # Unsupported shell compound command on compile line -> MUST FAIL CLOSED
        for bad_line in (
            f"NVCC_CCBIN=g++-13 {nvcc_sh} -c src/foo.cu -o build/foo.o && echo hi\n"
            f"{nvcc_sh} --shared build/foo.o -o build/libds41_fast.so\n",
            f"{nvcc_sh} -c src/foo.cu -o build/foo.o; rm -f bar\n"
            f"{nvcc_sh} --shared build/foo.o -o build/libds41_fast.so\n",
            f"({nvcc_sh} -c src/foo.cu -o build/foo.o)\n"
            f"{nvcc_sh} --shared build/foo.o -o build/libds41_fast.so\n",
        ):
            with self.assertRaises(ValueError):
                bench_vs_upstream._parse_make_lib_cuda_plan(bad_line)

    def test_r4_h2_single_authoritative_cuda_root_and_core_cross_check(self) -> None:
        """R4 H2: Enforce single authoritative CUDA toolkit root across all maps and core_cuda_and_ib_deps equality."""
        # Build a clean versioned /usr/local/cuda-12.8 manifest with cuda_home=/usr/local/cuda -> MUST PASS
        ver_m = copy.deepcopy(self.cand_manifest_obj)
        snc = ver_m["shared_native_closure"]
        for k, v in list(snc["toolchain"].items()):
            if v["realpath"].startswith("/usr/local/cuda/"):
                v["realpath"] = v["realpath"].replace("/usr/local/cuda/", "/usr/local/cuda-12.8/", 1)
        for k in ("cuda_runtime.h", "cuda_runtime_api.h", "libcudart_static.a", "libdevice.10.bc"):
            snc["core_cuda_and_ib_deps"][k]["realpath"] = snc["core_cuda_and_ib_deps"][k]["realpath"].replace(
                "/usr/local/cuda/", "/usr/local/cuda-12.8/", 1
            )
        snc["lib_cuda_external_headers"]["cuda_runtime.h"][0]["realpath"] = (
            "/usr/local/cuda-12.8/include/cuda_runtime.h"
        )
        snc["lib_cuda_external_linker_inputs"]["libcudart_static.a"]["realpath"] = (
            "/usr/local/cuda-12.8/lib64/libcudart_static.a"
        )
        ver_m["lib_cuda_external_headers_sha256"] = hashlib.sha256(
            json.dumps(snc["lib_cuda_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        ver_m["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(ver_m)
        bench_vs_upstream.validate_build_manifest_obj(
            ver_m, expected_kind="candidate_build_manifest", require_canonical=True
        )

        # 1. lib_cuda_runtime_libs pulling /usr/local/cuda-12.1/lib64/libcublas.so.12 -> REJECTED!
        bad_rt = copy.deepcopy(ver_m)
        bad_rt["shared_native_closure"]["lib_cuda_runtime_libs"]["libcublas.so.12"] = {
            "realpath": "/usr/local/cuda-12.1/lib64/libcublas.so.12",
            "sha256": "c" * 64,
        }
        bad_rt["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_rt)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_rt, expected_kind="candidate_build_manifest", require_canonical=True
            )

        # 2. lib_cuda_external_linker_inputs pulling /usr/local/cuda-12.1/lib64/libcublas.so.12 -> REJECTED!
        bad_lk = copy.deepcopy(ver_m)
        bad_lk["shared_native_closure"]["lib_cuda_external_linker_inputs"]["libcublas.so.12"] = {
            "realpath": "/usr/local/cuda-12.1/lib64/libcublas.so.12",
            "sha256": "c" * 64,
        }
        bad_lk["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_lk)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_lk, expected_kind="candidate_build_manifest", require_canonical=True
            )

        # 3. lib_cuda_external_headers pulling header from /usr/local/cuda-12.1/include/cuda_runtime.h -> REJECTED!
        bad_hdr = copy.deepcopy(ver_m)
        bad_hdr["shared_native_closure"]["lib_cuda_external_headers"]["cuda_fp16.h"] = [
            {
                "root_id": "cuda_include",
                "realpath": "/usr/local/cuda-12.1/include/cuda_fp16.h",
                "sha256": "d" * 64,
            }
        ]
        bad_hdr["lib_cuda_external_headers_sha256"] = hashlib.sha256(
            json.dumps(bad_hdr["shared_native_closure"]["lib_cuda_external_headers"], sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        bad_hdr["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_hdr)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_hdr, expected_kind="candidate_build_manifest", require_canonical=True
            )

        # 4. Mismatched realpath or sha256 between core_cuda_and_ib_deps and lib_cuda_external_linker_inputs -> REJECTED!
        bad_core_sha = copy.deepcopy(ver_m)
        bad_core_sha["shared_native_closure"]["lib_cuda_external_linker_inputs"]["libcudart_static.a"]["sha256"] = "f" * 64
        bad_core_sha["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_core_sha)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_core_sha, expected_kind="candidate_build_manifest", require_canonical=True
            )

        bad_core_rp = copy.deepcopy(ver_m)
        bad_core_rp["shared_native_closure"]["lib_cuda_external_linker_inputs"]["libcudart_static.a"]["realpath"] = (
            "/usr/local/cuda-12.8/lib/libcudart_static.a"
        )
        bad_core_rp["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_core_rp)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_core_rp, expected_kind="candidate_build_manifest", require_canonical=True
            )

    def test_r4_h3_contradictory_vision_disabled_400_payloads_rejected(self) -> None:
        """R4 H3: _is_explicit_vision_disabled_400 rejects contradictory codes or image-decode diagnostics."""
        for bad_body in (
            {"error": {"code": "vision_disabled", "message": "invalid_image: corrupt PNG"}},
            {"code": "vision_disabled", "error": {"code": "invalid_image", "message": "vision is disabled"}},
            {"error": "vision_disabled", "detail": "failed to decode PNG"},
            {"error": {"code": "vision_disabled", "type": "invalid_image"}},
        ):
            self.assertFalse(verify_parity._is_explicit_vision_disabled_400(bad_body), msg=f"must reject {bad_body!r}")

        for ok_body in (
            {"error": {"code": "vision_disabled", "message": "vision is disabled"}},
            {"error": {"code": "vision_disabled"}},
            {"error": {"code": "vision_disabled", "type": "invalid_request_error", "message": "vision is disabled"}},
        ):
            self.assertTrue(verify_parity._is_explicit_vision_disabled_400(ok_body), msg=f"must accept {ok_body!r}")

    def test_r4_h4_skipped_t04_binds_turn1_peer_and_worker_instance_id(self) -> None:
        """R4 H4: Skipped T0.4 MUST capture and verify turn1_peer and turn1_worker_instance_id against cand_peer & cand_wid."""
        specs = verify_parity.load_t0_profile_specs(BENCH_DIR / "headline.toml")
        srv_k0 = _MockServer(kind="candidate", admit_k=0, pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        srv_novis = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0], disable_vision=True)
        srv_no400_wid = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0], disable_vision=True, omit_400_worker_hdr=True
        )
        try:
            # 1. Missing X-DS-Worker-Instance on 400 vision_disabled -> check_multimodal_multiturn returns FAIL, skipped=False
            res_missing = verify_parity.check_multimodal_multiturn(srv_no400_wid.url, "deepseek-v4.1-flash-1214", None)
            self.assertEqual((res_missing["status"], res_missing["skipped"]), ("FAIL", False))

            # 2. Clean canonical tp4-strict-cold run preserves turn1_peer & turn1_worker_instance_id and reconstructs cleanly
            att_fn = self._make_cand_attester(srv_novis.url, srv_novis.port, tag="r4_h4")
            rep, rc = verify_parity.run_t0(
                url=srv_novis.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=att_fn, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc, 0)
            assert rep is not None
            t04 = next(c for c in rep["checks"] if c["id"] == "T0.4_multimodal_reuse")
            self.assertEqual(t04["turn1_peer"], ["127.0.0.1", srv_novis.port])
            self.assertEqual(t04["turn1_worker_instance_id"], srv_novis.worker_instance_id)
            verify_parity.reconstruct_t0_report(
                rep, "tp4-strict-cold", specs["tp4-strict-cold"],
                require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
            )

            # 3. Negative tampering: mismatched turn1_peer, missing/mismatched turn1_worker_instance_id, omitted turn1_peer -> REJECTED!
            for mut_lbl, mut_fn in (
                ("mismatch_peer", lambda c: c.__setitem__("turn1_peer", ["127.0.0.1", srv_novis.port + 1])),
                ("omit_peer", lambda c: c.pop("turn1_peer", None)),
                ("mismatch_wid", lambda c: c.__setitem__("turn1_worker_instance_id", "0" * 32)),
                ("missing_wid", lambda c: c.pop("turn1_worker_instance_id", None)),
            ):
                bad_rep = copy.deepcopy(rep)
                for c in bad_rep["checks"]:
                    if c["id"] == "T0.4_multimodal_reuse":
                        mut_fn(c)
                bad_rep["content_sha256"] = verify_parity._report_content_hash(bad_rep)
                with self.assertRaises(ValueError, msg=f"skipped T0.4 {mut_lbl} must be rejected"):
                    verify_parity.reconstruct_t0_report(
                        bad_rep, "tp4-strict-cold", specs["tp4-strict-cold"],
                        require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
                    )
        finally:
            srv_k0.close()
            srv_novis.close()
            srv_no400_wid.close()

    def test_r4_m1_endpoint_identity_probe_404_peer_and_per_block_full_validation(self) -> None:
        """R4 M1: /health/load 404 preserves peer & detects mismatch; _index_samples_strict validates every block's full endpoint_identity."""
        # 1. Mock probe_endpoint_identity where /health/load 404 comes from a different peer than /health
        orig_http = bench_vs_upstream.http_json_with_peer
        def _fake_http(method: str, url: str, *, bearer_token: str | None = None, timeout: float = 10.0, payload: Any = None):
            if url.endswith("/health"):
                return 200, {}, {"status": "ok"}, ("127.0.0.1", 8100)
            if url.endswith("/v1/models"):
                return 200, {}, {"data": [{"id": "deepseek-v4.1-flash-1214"}]}, ("127.0.0.1", 8100)
            if url.endswith("/health/load"):
                return 404, {}, {"error": "not found"}, ("127.0.0.1", 9999)
            return 404, {}, {}, ("127.0.0.1", 8100)

        bench_vs_upstream.http_json_with_peer = _fake_http
        try:
            ident_404 = bench_vs_upstream.probe_endpoint_identity("http://127.0.0.1:8100")
            self.assertFalse(ident_404["health_load_supported"])
            self.assertEqual(ident_404["peer"], ["127.0.0.1", 9999])
            self.assertIn("health_load_probe_error", ident_404)
            self.assertIn("8100", ident_404["health_load_probe_error"])
        finally:
            bench_vs_upstream.http_json_with_peer = orig_http

        # 2. _index_samples_strict rejects per-block endpoint_identity probe errors, upstream health_load_supported=True, or health_ok!=True
        cfg_dig = hashlib.sha256((REPO_ROOT / "deploy" / "profiles" / "tp4-strict-cold.conf").read_bytes()).hexdigest()[:16]
        srv_up = _MockServer(kind="upstream", ttft_delay_s=0.002, decode_delay_s=0.002)
        srv_cand = _MockServer(kind="candidate", reuse_exact=1, pf_yield_new=1025, ttft_delay_s=0.002, decode_delay_s=0.002)
        try:
            live_att = self._make_live_attester(srv_up.url, srv_up.port, tag="r4_m1_u")
            cand_att = self._make_cand_attester(srv_cand.url, srv_cand.port, tag="r4_m1_c")
            b_doc, c_doc = bench_vs_upstream.run_paired_ab(
                "T1", srv_up.url, srv_cand.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=6001,
                baseline_kind="upstream", source_revision="v1", source_commit=self.CANDIDATE_COMMIT,
                baseline_revision="v0.22.1", baseline_commit=self.UPSTREAM_COMMIT,
                profile="tp4-strict-cold", configuration_digest=cfg_dig, topology="tp4-switched",
                baseline_build_manifest=self.up_manifest_obj, runtime_attester_fn=live_att,
                candidate_build_manifest=self.cand_manifest_obj, candidate_attester_fn=cand_att,
            )
            t0_ns = b_doc["provenance"]["run_t0_mono_ns"]

            c_bad_err = copy.deepcopy(c_doc)
            c_bad_err["samples"][1]["endpoint_identity"]["health_load_probe_error"] = "peer mismatch"
            with self.assertRaises(ValueError):
                bench_vs_upstream._index_samples_strict(c_bad_err, "candidate", baseline_kind="upstream", run_t0_mono_ns=t0_ns)

            b_bad_hl = copy.deepcopy(b_doc)
            b_bad_hl["samples"][1]["endpoint_identity"]["health_load_supported"] = True
            with self.assertRaises(ValueError):
                bench_vs_upstream._index_samples_strict(b_bad_hl, "baseline", baseline_kind="upstream", run_t0_mono_ns=t0_ns)

            b_bad_hok = copy.deepcopy(b_doc)
            b_bad_hok["samples"][1]["endpoint_identity"]["health_ok"] = False
            with self.assertRaises(ValueError):
                bench_vs_upstream._index_samples_strict(b_bad_hok, "baseline", baseline_kind="upstream", run_t0_mono_ns=t0_ns)
        finally:
            srv_up.close()
            srv_cand.close()

    def test_r4_m2_standalone_t6a_enforces_contiguous_pairs_and_abba_non_overlapping_intervals(self) -> None:
        """R4 M2: Standalone T6a MUST reject overlapping intervals, A-B-A-B order, non-contiguous pair_ids, and out-of-order pairs."""
        srv_direct = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_router = _MockServer(
            kind="router",
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        try:
            cand_att = self._make_cand_attester(srv_direct.url, srv_direct.port, tag="r4_m2_c")
            rtr_att = self._make_router_attester(srv_router.url, srv_router.port, tag="r4_m2_r")
            d_ok, rc_ok = bench_vs_upstream.run_single_track(
                "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=7001,
                direct_url=srv_direct.url, router_admin_url=srv_router.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
            )
            self.assertEqual(rc_ok, 0)
            bench_vs_upstream.verify_standalone_t6a_evidence(d_ok, candidate_build_manifest=self.cand_manifest_obj)

            def _retime_row(row: dict[str, Any], new_start_ns: int, t0_ns: int) -> None:
                delta = new_start_ns - int(row["req_start_ns"])
                row["req_start_ns"] = int(row["req_start_ns"]) + delta
                row["first_token_ns"] = int(row["first_token_ns"]) + delta
                row["req_end_ns"] = int(row["req_end_ns"]) + delta
                row["start_mono_ns"] = t0_ns + int(row["req_start_ns"])

            t0_ns = int(d_ok["run_t0_mono_ns"])

            # 1. Overlapping direct/router intervals on pair 0 -> REJECTED!
            d_ov = copy.deepcopy(d_ok)
            _retime_row(d_ov["samples"][0], int(d_ov["direct_samples"][0]["req_start_ns"]) + 1, t0_ns)
            with self.assertRaises(ValueError):
                bench_vs_upstream.verify_standalone_t6a_evidence(d_ov, candidate_build_manifest=self.cand_manifest_obj)

            # 2. Wrong order (A-B-A-B instead of A-B-B-A on odd pair_id=1) -> REJECTED!
            d_abab = copy.deepcopy(d_ok)
            p1_first_start = int(d_abab["samples"][1]["req_start_ns"])
            d_len = int(d_abab["direct_samples"][1]["req_end_ns"]) - int(d_abab["direct_samples"][1]["req_start_ns"])
            _retime_row(d_abab["direct_samples"][1], p1_first_start, t0_ns)
            _retime_row(d_abab["samples"][1], p1_first_start + d_len + 1000, t0_ns)
            with self.assertRaises(ValueError):
                bench_vs_upstream.verify_standalone_t6a_evidence(d_abab, candidate_build_manifest=self.cand_manifest_obj)

            # 3. Non-contiguous pair_ids (0, 2 instead of 0, 1) -> REJECTED!
            d_gap = copy.deepcopy(d_ok)
            d_gap["direct_samples"][1]["pair_id"] = 2
            d_gap["samples"][1]["pair_id"] = 2
            d_gap["router_routing_evidence"]["matched_decisions"][1]["pair_id"] = 2
            d_gap["router_routing_evidence"]["matched_decisions"][1]["block_id"] = 2
            with self.assertRaises(ValueError):
                bench_vs_upstream.verify_standalone_t6a_evidence(d_gap, candidate_build_manifest=self.cand_manifest_obj)

            # 4. Out-of-order pair intervals (pair 1 starting before pair 0 ends) -> REJECTED!
            d_ooo = copy.deepcopy(d_ok)
            _retime_row(d_ooo["samples"][1], int(d_ooo["samples"][0]["req_end_ns"]) - 1, t0_ns)
            with self.assertRaises(ValueError):
                bench_vs_upstream.verify_standalone_t6a_evidence(d_ooo, candidate_build_manifest=self.cand_manifest_obj)
        finally:
            srv_direct.close()
            srv_router.close()

    def test_r4_m3_t6a_decision_tolerance_5000ms_boundaries_live_and_offline(self) -> None:
        """R4 M3: T6A_DECISION_TOLERANCE_MS == 5000 boundaries (+4999/+5000 PASS, +5001 FAIL) on live correlation and offline verify."""
        self.assertEqual(bench_vs_upstream.T6A_DECISION_TOLERANCE_MS, 5000)
        srv_direct = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_router = _MockServer(
            kind="router",
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        try:
            cand_att = self._make_cand_attester(srv_direct.url, srv_direct.port, tag="r4_m3_c")
            rtr_att = self._make_router_attester(srv_router.url, srv_router.port, tag="r4_m3_r")
            d_ok, rc_ok = bench_vs_upstream.run_single_track(
                "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=8001,
                direct_url=srv_direct.url, router_admin_url=srv_router.url,
                candidate_build_manifest=self.cand_manifest_obj,
                candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
            )
            self.assertEqual(rc_ok, 0)

            # Adjust attested UTC bounds within _reconcile_epoch_and_utc_bounds (±2s) so UTC window
            # doesn't mask ±5000ms request window boundaries while keeping attestations valid.
            d_base = copy.deepcopy(d_ok)
            start_ns_orig = bench_vs_upstream._iso_utc_to_epoch_ns(d_base["run_started_at_utc"], "start")
            end_ns_orig = bench_vs_upstream._iso_utc_to_epoch_ns(d_base["run_finished_at_utc"], "end")
            start_s_dt = bench_vs_upstream._utc_iso_now(start_ns_orig - 1_000_000_000)
            end_s_dt = bench_vs_upstream._utc_iso_now(end_ns_orig + 2_000_000_000)
            d_base["run_started_at_utc"] = start_s_dt
            d_base["run_finished_at_utc"] = end_s_dt
            for att_k in ("direct_runtime_attestation_pre", "router_runtime_attestation_pre"):
                d_base[att_k]["captured_at_utc"] = start_s_dt
                d_base[att_k]["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(d_base[att_k])
            for att_k in ("direct_runtime_attestation_post", "router_runtime_attestation_post"):
                d_base[att_k]["captured_at_utc"] = end_s_dt
                d_base[att_k]["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(d_base[att_k])

            origin_ns = int(d_base["run_origin_epoch_ns"])
            r0 = d_base["samples"][0]
            win_hi_base_ms = (origin_ns + int(r0["req_end_ns"])) // 1_000_000
            win_lo_base_ms = (origin_ns + int(r0["req_start_ns"])) // 1_000_000

            # Offline boundaries: ±4999, ±5000 PASS; ±5001 FAIL
            for off_ms, should_pass in ((4999, True), (5000, True), (5001, False), (-4999, True), (-5000, True), (-5001, False)):
                d_test = copy.deepcopy(d_base)
                target_ts = (win_hi_base_ms + off_ms) if off_ms >= 0 else (win_lo_base_ms + off_ms)
                d_test["router_routing_evidence"]["matched_decisions"][0]["ts_ms"] = target_ts
                if should_pass:
                    bench_vs_upstream.verify_standalone_t6a_evidence(d_test, candidate_build_manifest=self.cand_manifest_obj)
                else:
                    with self.assertRaises(ValueError, msg=f"offline T6a offset {off_ms}ms must fail"):
                        bench_vs_upstream.verify_standalone_t6a_evidence(d_test, candidate_build_manifest=self.cand_manifest_obj)

            # Offline _verify_t6a_evidence_core UTC interval boundary check (+5000 PASS, +5001 FAIL)
            utc_end_ms = bench_vs_upstream._iso_utc_to_epoch_ns(d_base["run_finished_at_utc"], "end") // 1_000_000
            utc_start_ms = bench_vs_upstream._iso_utc_to_epoch_ns(d_base["run_started_at_utc"], "start") // 1_000_000
            for utc_off, should_pass in ((5000, True), (5001, False)):
                d_utc = copy.deepcopy(d_base)
                # Widen req_end_ns inside _verify_t6a_evidence_core call only via synthetic direct_reqs/router_reqs?
                # Even simpler: check _verify_t6a_evidence_core with run_origin_epoch_ns shifted so request window covers utc_end_ms + utc_off
                d_utc["samples"][0]["req_end_ns"] = int(d_utc["samples"][0]["req_end_ns"]) + 10_000_000_000
                d_utc["router_routing_evidence"]["matched_decisions"][0]["ts_ms"] = utc_end_ms + utc_off
                if should_pass:
                    bench_vs_upstream._verify_t6a_evidence_core(
                        direct_reqs=d_utc["direct_samples"],
                        router_reqs=d_utc["samples"],
                        direct_ident_pre=d_utc["direct_endpoint_identity"],
                        direct_ident_post=d_utc["direct_endpoint_identity_post"],
                        router_ident_health=d_utc["endpoint_identity"],
                        direct_att_pre=d_utc["direct_runtime_attestation_pre"],
                        direct_att_post=d_utc["direct_runtime_attestation_post"],
                        router_att_pre=d_utc["router_runtime_attestation_pre"],
                        router_att_post=d_utc["router_runtime_attestation_post"],
                        router_identity=d_utc["router_identity"],
                        router_routing_evidence=d_utc["router_routing_evidence"],
                        base_wid=d_utc["baseline_worker_instance_id"],
                        run_start_utc=d_utc["run_started_at_utc"],
                        run_end_utc=d_utc["run_finished_at_utc"],
                        run_origin_epoch_ns=origin_ns,
                        start_utc_ns=utc_start_ms * 1_000_000,
                        end_utc_ns=utc_end_ms * 1_000_000,
                        build_manifest=self.cand_manifest_obj,
                    )
                else:
                    with self.assertRaises(ValueError, msg=f"offline UTC interval offset {utc_off}ms must fail"):
                        bench_vs_upstream._verify_t6a_evidence_core(
                            direct_reqs=d_utc["direct_samples"],
                            router_reqs=d_utc["samples"],
                            direct_ident_pre=d_utc["direct_endpoint_identity"],
                            direct_ident_post=d_utc["direct_endpoint_identity_post"],
                            router_ident_health=d_utc["endpoint_identity"],
                            direct_att_pre=d_utc["direct_runtime_attestation_pre"],
                            direct_att_post=d_utc["direct_runtime_attestation_post"],
                            router_att_pre=d_utc["router_runtime_attestation_pre"],
                            router_att_post=d_utc["router_runtime_attestation_post"],
                            router_identity=d_utc["router_identity"],
                            router_routing_evidence=d_utc["router_routing_evidence"],
                            base_wid=d_utc["baseline_worker_instance_id"],
                            run_start_utc=d_utc["run_started_at_utc"],
                            run_end_utc=d_utc["run_finished_at_utc"],
                            run_origin_epoch_ns=origin_ns,
                            start_utc_ns=utc_start_ms * 1_000_000,
                            end_utc_ns=utc_end_ms * 1_000_000,
                            build_manifest=self.cand_manifest_obj,
                        )

            # Live _correlate_t6a_decisions boundaries: +4999, +5000 PASS; +5001 FAIL
            att_pre_d = d_ok["direct_runtime_attestation_pre"]
            att_pre_r = d_ok["router_runtime_attestation_pre"]
            r_id = d_ok["router_identity"]["router_run_id"]
            pre_reg = {w["id"]: w["reg_gen"] for w in d_ok["router_identity"]["workers"]}
            pre_url = {w["reg_gen"]: w["url"] for w in d_ok["router_identity"]["workers"]}
            req_row = d_ok["samples"][0]
            seq_val = int(req_row["router_decision_seq"].split(":", 1)[1])
            for off_ms, should_pass in ((4999, True), (5000, True), (5001, False)):
                with srv_router._lock:
                    for dec in srv_router._decisions:
                        if dec.get("req_seq") == seq_val:
                            dec["ts_ms"] = win_hi_base_ms + off_ms
                _, ok_live = bench_vs_upstream._correlate_t6a_decisions(
                    srv_router.url, None, srv_direct.url,
                    r_id, pre_reg, pre_url, [req_row],
                    win_lo_base_ms, 16,
                    baseline_worker_instance_id=srv_direct.worker_instance_id,
                    baseline_att_pre=att_pre_d,
                    router_att_pre=att_pre_r,
                    run_origin_epoch_ns=origin_ns,
                )
                self.assertEqual(ok_live, should_pass, msg=f"live correlate offset {off_ms}ms expected {should_pass}")
        finally:
            srv_direct.close()
            srv_router.close()

    def test_r5_h1_nvcc_dryrun_provenance_and_cuda_home_reconciliation(self) -> None:
        """R5 H1: _resolve_cuda_dryrun_tools requires/returns 'nvcc', rejects divergent nvcc across units,
        uses observed nvcc root for non-RDC nvlink fallback, and manifest construction rejects CUDA_HOME mismatch."""
        f_cuda = self.tmp_path / "r5_h1_cuda"
        f_cuda_alt = self.tmp_path / "r5_h1_cuda_alt"
        f_bin = self.tmp_path / "r5_h1_bin"
        f_evil_path = self.tmp_path / "r5_h1_evil_path"
        for d in (
            f_cuda / "nvvm" / "bin", f_cuda / "bin",
            f_cuda_alt / "nvvm" / "bin", f_cuda_alt / "bin",
            f_bin, f_evil_path,
        ):
            d.mkdir(parents=True)

        for tpath in (
            f_cuda / "nvvm" / "bin" / "cicc",
            f_cuda / "bin" / "ptxas",
            f_cuda / "bin" / "fatbinary",
            f_cuda / "bin" / "cudafe++",
            f_cuda / "bin" / "nvlink",
            f_cuda_alt / "nvvm" / "bin" / "cicc",
            f_cuda_alt / "bin" / "ptxas",
            f_cuda_alt / "bin" / "fatbinary",
            f_cuda_alt / "bin" / "cudafe++",
            f_bin / "g++",
        ):
            tpath.write_text("#!/bin/sh\necho 'mock-tool 13.0'\nexit 0\n", encoding="utf-8")
            os.chmod(tpath, 0o755)
        mock_ldd = f_bin / "ldd"
        mock_ldd.write_text("#!/bin/sh\necho '\tstatically linked'\nexit 0\n", encoding="utf-8")
        os.chmod(mock_ldd, 0o755)
        # Poisoned nvlink on PATH must NEVER be selected over observed nvcc toolkit root
        (f_evil_path / "nvlink").write_text("#!/bin/sh\necho 'evil-nvlink'\nexit 0\n", encoding="utf-8")
        os.chmod(f_evil_path / "nvlink", 0o755)

        def _write_mock_nvcc(dst: pathlib.Path, root: pathlib.Path) -> None:
            dst.write_text(
                "#!/usr/bin/env python3\n"
                "import sys\n"
                "args = sys.argv[1:]\n"
                "if '--version' in args:\n"
                "    print('nvcc release 13.0')\n"
                "    raise SystemExit(0)\n"
                "if '--dryrun' in args:\n"
                f"    print('#$ PATH={root}/nvvm/bin:{root}/bin:{f_bin}')\n"
                "    if '--shared' in args:\n"
                "        print('#$ g++ -shared -o /dev/null')\n"
                "    else:\n"
                "        src = args[-1]\n"
                "        print(f'#$ g++ -E -x c++ {src}')\n"
                "        print(f'#$ cudafe++ {src}')\n"
                "        print(f'#$ cicc {src}.ptx')\n"
                "        print(f'#$ ptxas {src}.cubin')\n"
                "        print('#$ fatbinary -o /dev/null')\n"
                "    raise SystemExit(0)\n"
                "raise SystemExit(0)\n",
                encoding="utf-8",
            )
            os.chmod(dst, 0o755)

        nvcc_main = f_cuda / "bin" / "nvcc"
        nvcc_alt = f_cuda_alt / "bin" / "nvcc"
        _write_mock_nvcc(nvcc_main, f_cuda)
        _write_mock_nvcc(nvcc_alt, f_cuda_alt)

        sb_src = self.tmp_path / "r5_h1_sb"
        sb_src.mkdir()
        env = {"PATH": f"{f_evil_path}:{f_bin}:/usr/bin:/bin"}

        # 1. Single consistent nvcc: returns 'nvcc' AND non-RDC nvlink comes from f_cuda/bin (NOT f_evil_path)
        units_ok = [
            {"compiler": str(nvcc_main), "args": ["-c", "src/u1.cu", "-o", "build/u1.o"], "source": "src/u1.cu", "output": "build/u1.o"},
            {"compiler": str(nvcc_main), "args": ["-c", "src/u2.cu", "-o", "build/u2.o"], "source": "src/u2.cu", "output": "build/u2.o"},
        ]
        link_ok = {"compiler": str(nvcc_main), "args": ["--shared", "build/u1.o", "build/u2.o", "-o", "build/libds41_fast.so"]}
        dry_res = bench_vs_upstream._resolve_cuda_dryrun_tools(units_ok, link_ok, sb_src, env, str(f_cuda))
        self.assertIn("nvcc", dry_res)
        self.assertEqual(dry_res["nvcc"]["realpath"], os.path.realpath(str(nvcc_main)))
        self.assertEqual(dry_res["nvlink"]["realpath"], os.path.realpath(str(f_cuda / "bin" / "nvlink")))
        bench_vs_upstream._verify_observed_nvcc_against_cuda_home(dry_res, str(f_cuda), env)

        # 2. Make plan selecting a different nvcc than configured CUDA_HOME -> FAILS CLOSED
        with self.assertRaises(ValueError):
            bench_vs_upstream._verify_observed_nvcc_against_cuda_home(dry_res, str(f_cuda_alt), env)

        # 3. Two compile units invoking two different nvcc binaries -> FAILS CLOSED
        units_div = [
            {"compiler": str(nvcc_main), "args": ["-c", "src/u1.cu", "-o", "build/u1.o"], "source": "src/u1.cu", "output": "build/u1.o"},
            {"compiler": str(nvcc_alt), "args": ["-c", "src/u2.cu", "-o", "build/u2.o"], "source": "src/u2.cu", "output": "build/u2.o"},
        ]
        with self.assertRaises(ValueError) as ctx_nvcc:
            bench_vs_upstream._resolve_cuda_dryrun_tools(units_div, link_ok, sb_src, env, str(f_cuda))
        self.assertIn("nvcc", str(ctx_nvcc.exception))

        # 4. Non-nvcc compile/link plan (only g++) -> FAILS CLOSED (missing 'nvcc')
        units_gpp = [
            {"compiler": str(f_bin / "g++"), "args": ["-c", "src/u1.cpp", "-o", "build/u1.o"], "source": "src/u1.cpp", "output": "build/u1.o"},
        ]
        link_gpp = {"compiler": str(f_bin / "g++"), "args": ["--shared", "build/u1.o", "-o", "build/libds41_fast.so"]}
        with self.assertRaises(ValueError):
            bench_vs_upstream._resolve_cuda_dryrun_tools(units_gpp, link_gpp, sb_src, env, str(f_cuda))

    def test_r5_h2_cuda_lib_key_re_and_router_closure_root_and_core_overlap(self) -> None:
        """R5 H2: Reject off-root libcudart_static.a in BOTH core & linker_inputs, and enforce CUDA root + core overlap on candidate_router_closure."""
        # 1. Verify CUDA_LIB_KEY_RE covers static/shared/versioned CUDA libs cleanly
        for k in (
            "libcudart_static.a", "libcudadevrt.a", "libculibos.a",
            "libcublasLt_static.a", "libcusparse.so.12", "libnvrtc-builtins.so.12.8",
        ):
            self.assertIsNotNone(bench_vs_upstream.CUDA_LIB_KEY_RE.match(k), msg=f"CUDA_LIB_KEY_RE must match {k}")
        for non_tk in ("libcuda.so.1", "libibverbs.so.1", "libc.so.6", "libsqlite3.so.0"):
            self.assertIsNone(bench_vs_upstream.CUDA_LIB_KEY_RE.match(non_tk), msg=f"CUDA_LIB_KEY_RE must not match {non_tk}")

        # 2. Mutually consistent off-root /usr/lib/libcudart_static.a in BOTH core & lib_cuda_external_linker_inputs -> REJECTED!
        bad_offroot = copy.deepcopy(self.cand_manifest_obj)
        bad_offroot["shared_native_closure"]["core_cuda_and_ib_deps"]["libcudart_static.a"] = {
            "realpath": "/usr/lib/libcudart_static.a",
            "sha256": "a" * 64,
        }
        bad_offroot["shared_native_closure"]["lib_cuda_external_linker_inputs"]["libcudart_static.a"] = {
            "realpath": "/usr/lib/libcudart_static.a",
            "sha256": "a" * 64,
        }
        bad_offroot["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_offroot)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_offroot, expected_kind="candidate_build_manifest", require_canonical=True
            )

        # 3. Off-root CUDA lib inside candidate_router_closure.runtime_libs or external_linker_inputs -> REJECTED!
        for rc_field, key_name, bad_rp in (
            ("runtime_libs", "libcudart.so.12", "/usr/local/cuda-12.1/lib64/libcudart.so.12"),
            ("external_linker_inputs", "libcudart_static.a", "/usr/lib/libcudart_static.a"),
        ):
            bad_rc = copy.deepcopy(self.cand_manifest_obj)
            bad_rc["candidate_router_closure"][rc_field][key_name] = {
                "realpath": bad_rp,
                "sha256": "b" * 64,
            }
            bad_rc["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_rc)
            with self.assertRaises(ValueError, msg=f"candidate_router_closure.{rc_field} {bad_rp} must be rejected"):
                bench_vs_upstream.validate_build_manifest_obj(
                    bad_rc, expected_kind="candidate_build_manifest", require_canonical=True
                )

        # 4. Overlapping candidate_router_closure entry disagreeing with core_cuda_and_ib_deps -> REJECTED!
        bad_overlap = copy.deepcopy(self.cand_manifest_obj)
        bad_overlap["candidate_router_closure"]["runtime_libs"]["libibverbs.so.1"] = {
            "realpath": "/usr/lib/x86_64-linux-gnu/libibverbs.so.1",
            "sha256": "f" * 64,
        }
        bad_overlap["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(bad_overlap)
        with self.assertRaises(ValueError):
            bench_vs_upstream.validate_build_manifest_obj(
                bad_overlap, expected_kind="candidate_build_manifest", require_canonical=True
            )

    def test_r5_h3_bidirectional_object_bijection_linker_flags_and_trace_reconciliation(self) -> None:
        """R5 H3: Enforce strict 1-to-1 compiled/linked object bijection, attached -Xlinker=, response-file rejection, and linker trace reconciliation."""
        nvcc = "/usr/local/cuda/bin/nvcc"

        # 1. Compiling a.o and b.o but linking a.o a.o (duplicate linked object) -> REJECTED!
        plan_dup_link = (
            f"{nvcc} -c src/a.cu -o build/a.o\n"
            f"{nvcc} -c src/b.cu -o build/b.o\n"
            f"{nvcc} --shared build/a.o build/a.o -o build/libds41_fast.so\n"
        )
        with self.assertRaises(ValueError):
            bench_vs_upstream._parse_make_lib_cuda_plan(plan_dup_link)

        # 2. Compiling a.o and b.o but linking only a.o (unused compiled object) -> REJECTED!
        plan_unlinked = (
            f"{nvcc} -c src/a.cu -o build/a.o\n"
            f"{nvcc} -c src/b.cu -o build/b.o\n"
            f"{nvcc} --shared build/a.o -o build/libds41_fast.so\n"
        )
        with self.assertRaises(ValueError):
            bench_vs_upstream._parse_make_lib_cuda_plan(plan_unlinked)

        # 3. Attached -Xlinker=extra.o: rejected when uncompiled, accepted ONLY when compiled 1-to-1
        plan_xlinker_eq_uncompiled = (
            f"{nvcc} -c src/a.cu -o build/a.o\n"
            f"{nvcc} --shared build/a.o -Xlinker=build/extra.o -o build/libds41_fast.so\n"
        )
        with self.assertRaises(ValueError):
            bench_vs_upstream._parse_make_lib_cuda_plan(plan_xlinker_eq_uncompiled)

        plan_xlinker_eq_ok = (
            f"{nvcc} -c src/a.cu -o build/a.o\n"
            f"{nvcc} -c src/extra.cu -o build/extra.o\n"
            f"{nvcc} --shared build/a.o -Xlinker=build/extra.o -o build/libds41_fast.so\n"
        )
        parsed_eq = bench_vs_upstream._parse_make_lib_cuda_plan(plan_xlinker_eq_ok)
        self.assertEqual(len(parsed_eq["compile_units"]), 2)

        # 4. Response files & unknown object-bearing flags -> REJECTED fail-closed!
        for bad_link_flags in (
            "@objs.rsp",
            "-Wl,@objs.rsp",
            "-Xlinker @objs.rsp",
            "-Xlinker=@objs.rsp",
            "-Xcompiler=@objs.rsp",
            "--foo=build/extra.o",
        ):
            plan_rsp = (
                f"{nvcc} -c src/a.cu -o build/a.o\n"
                f"{nvcc} --shared build/a.o {bad_link_flags} -o build/libds41_fast.so\n"
            )
            with self.assertRaises(ValueError, msg=f"must reject link arg {bad_link_flags!r}"):
                bench_vs_upstream._parse_make_lib_cuda_plan(plan_rsp)

        # 5. Linker trace reconciliation: stray untraced build/evil.o in trace -> REJECTED!
        sb_src = self.tmp_path / "r5_h3_sb"
        (sb_src / "build").mkdir(parents=True)
        (sb_src / "build" / "a.o").write_bytes(b"OBJ-A")
        (sb_src / "build" / "evil.o").write_bytes(b"OBJ-EVIL")
        ext_so = self.tmp_path / "r5_h3_lib.so"
        ext_so.write_bytes(b"EXT-SO")
        fake_nvcc = self.tmp_path / "r5_h3_nvcc"
        fake_nvcc.write_text(
            "#!/usr/bin/env python3\n"
            "print('build/a.o')\n"
            "print('build/evil.o')\n"
            f"print('{ext_so}')\n"
            "raise SystemExit(0)\n",
            encoding="utf-8",
        )
        os.chmod(fake_nvcc, 0o755)
        with self.assertRaises(ValueError):
            bench_vs_upstream._capture_lib_cuda_linker_trace(
                {"compiler": str(fake_nvcc), "args": ["--shared", "build/a.o", "-o", "build/libds41_fast.so"]},
                sb_src, "make -j4 SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda",
                {"PATH": "/usr/bin:/bin"}, self.tmp_path / "r5_h3_tmp",
                expected_compile_units=[{"output": "build/a.o"}],
            )

    def test_r5_h4_make_plan_rejects_compound_skip_lines_and_accepts_makefile_abi_recipe(self) -> None:
        """R5 H4: Reject compound shell injection on printf/for/syms lines while accepting exact Makefile ABI-check recipe."""
        nvcc = "/usr/local/cuda/bin/nvcc"
        compile_and_link = (
            f"{nvcc} -c src/foo.cu -o build/foo.o\n"
            f"{nvcc} --shared build/foo.o -o build/libds41_fast.so\n"
        )
        for bad_extra in (
            "printf done; cp build/replacement.o build/foo.o\n",
            "for x in a; do cp evil.o build/foo.o; done\n",
            "syms=$(nm -D build/libds41_fast.so); cp evil.o build/foo.o\n",
            "rm -f build/foo.o\n",
        ):
            with self.assertRaises(ValueError, msg=f"must reject {bad_extra!r}"):
                bench_vs_upstream._parse_make_lib_cuda_plan(compile_and_link + bad_extra)

        # Clean exact Makefile ABI-check recipe (all symbols, line continuations) -> ACCEPTED!
        abi_recipe = (
            'syms=$(nm -D --defined-only build/libds41_fast.so); \\\n'
            '\tfor sym in ds41_engine_cancel_async ds41_engine_math_prov_sig \\\n'
            '\t           ds41_engine_sched_switches; do \\\n'
            '\t  printf \'%s\\n\' "$syms" | grep -Eq " T ${sym}$" || { echo "ERROR: missing ABI v5 symbol $sym in build/libds41_fast.so" >&2; exit 1; }; \\\n'
            '\tdone\n'
        )
        parsed = bench_vs_upstream._parse_make_lib_cuda_plan(compile_and_link + abi_recipe)
        self.assertEqual(len(parsed["compile_units"]), 1)

        # Real repo Makefile `make -n SPARKNET_DIR= PREFIX_RESUME_VALIDATION=0 lib-cuda` parses 100% cleanly!
        mk_dry = subprocess.run(
            ["make", "-n", "SPARKNET_DIR=", "PREFIX_RESUME_VALIDATION=0", "lib-cuda"],
            cwd=str(REPO_ROOT), capture_output=True, text=True, check=False, timeout=15,
        )
        self.assertEqual(mk_dry.returncode, 0, msg=mk_dry.stderr)
        real_parsed = bench_vs_upstream._parse_make_lib_cuda_plan(mk_dry.stdout)
        self.assertGreaterEqual(len(real_parsed["compile_units"]), 10)

    def test_r5_m1_nested_and_extra_key_vision_disabled_400_rejected_live_and_offline(self) -> None:
        """R5 M1: _is_explicit_vision_disabled_400, live check_multimodal_multiturn, and offline reconstruct_t0_report reject nested contradictory diagnostics."""
        bad_payloads = (
            {"error": {"code": "vision_disabled", "cause": {"code": "invalid_image", "message": "failed to decode PNG"}}},
            {"error": {"code": "vision_disabled", "details": [{"message": "corrupt png"}]}},
            {"error": {"code": "vision_disabled", "cause": "invalid_image"}},
            {"error": {"code": "vision_disabled", "param": "image_url"}},
        )
        for bad_body in bad_payloads:
            self.assertFalse(verify_parity._is_explicit_vision_disabled_400(bad_body), msg=f"must reject {bad_body!r}")

        # OpenAI-style null param alongside valid code/message -> ACCEPTED
        self.assertTrue(
            verify_parity._is_explicit_vision_disabled_400(
                {"error": {"code": "vision_disabled", "message": "vision is disabled", "type": "invalid_request_error", "param": None}}
            )
        )

        # Live check_multimodal_multiturn + offline reconstruct_t0_report both reject nested cause!
        specs = verify_parity.load_t0_profile_specs(BENCH_DIR / "headline.toml")
        srv_k0 = _MockServer(kind="candidate", admit_k=0, pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0])
        srv_nested_400 = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0],
            custom_mm_400=bad_payloads[0],
        )
        srv_clean_novis = _MockServer(kind="candidate", pf_yield_new=1025, reuse_exact=1, rdp_allow=[0.0], disable_vision=True)
        try:
            res_live = verify_parity.check_multimodal_multiturn(srv_nested_400.url, "deepseek-v4.1-flash-1214", None)
            self.assertEqual((res_live["status"], res_live["skipped"]), ("FAIL", False))

            att_fn = self._make_cand_attester(srv_clean_novis.url, srv_clean_novis.port, tag="r5_m1")
            rep, rc = verify_parity.run_t0(
                url=srv_clean_novis.url, ref_k0_url=srv_k0.url, profile="tp4-strict-cold",
                candidate_build_manifest=self.cand_manifest_path, candidate_pid=22345,
                candidate_attester_fn=att_fn, headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc, 0)
            assert rep is not None
            for bad_body in bad_payloads:
                bad_rep = copy.deepcopy(rep)
                for c in bad_rep["checks"]:
                    if c["id"] == "T0.4_multimodal_reuse":
                        c["turn1_error_body"] = bad_body
                bad_rep["content_sha256"] = verify_parity._report_content_hash(bad_rep)
                with self.assertRaises(ValueError, msg=f"offline T0 must reject {bad_body!r}"):
                    verify_parity.reconstruct_t0_report(
                        bad_rep, "tp4-strict-cold", specs["tp4-strict-cold"],
                        require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
                    )
        finally:
            srv_k0.close()
            srv_nested_400.close()
            srv_clean_novis.close()

    def test_r5_m2_t6a_unmodified_producer_800ms_into_finish_second_boundaries(self) -> None:
        """R5 M2: On unmodified producer timestamps where last request ends 800ms into finish second,
        +4500ms & +5000ms PASS BOTH live and offline, and +5001ms FAILS BOTH live and offline."""
        srv_direct = _MockServer(kind="candidate", pf_yield_new=1025, rdp_allow=[0.0, 1.0])
        srv_router = _MockServer(
            kind="router",
            workers=[{"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id}],
            upstream_forward_url=srv_direct.url,
        )
        try:
            # Deterministic clock starting 200ms into the current UTC second
            # and finishing the last request at 800ms into the same UTC second.
            orig_time_ns = bench_vs_upstream.time.time_ns
            orig_mono_ns = bench_vs_upstream.time.monotonic_ns
            orig_stream = bench_vs_upstream.stream_chat_completion
            base_epoch_ns = ((orig_time_ns() // 1_000_000_000) * 1_000_000_000) + 200_000_000
            mono_base_ns = 10_000_000_000_000
            clock_state = {"offset_ns": 0, "in_stream": False, "call_idx": 0}

            def _fake_time_ns() -> int:
                return base_epoch_ns + clock_state["offset_ns"]

            def _fake_mono_ns() -> int:
                if clock_state["in_stream"]:
                    clock_state["offset_ns"] += 5_000_000
                return mono_base_ns + clock_state["offset_ns"]

            def _fake_stream(url: str, payload: dict[str, Any], *, pair_id: int, api_key: str | None = None, epoch_t0_ns: int | None = None) -> dict[str, Any]:
                clock_state["call_idx"] += 1
                is_router_call = (clock_state["call_idx"] == 2)
                # Direct call: starts at 105ms, finishes at 115ms.
                # Router call: 3 monotonic_ns() calls (start, 1 chunk, end) -> starts at 590ms, finishes at 600ms (.800s into UTC second).
                clock_state["offset_ns"] = 580_000_000 if is_router_call else 100_000_000
                clock_state["in_stream"] = True
                try:
                    return orig_stream(url, payload, pair_id=pair_id, api_key=api_key, epoch_t0_ns=epoch_t0_ns)
                finally:
                    clock_state["in_stream"] = False

            bench_vs_upstream.time.time_ns = _fake_time_ns
            bench_vs_upstream.time.monotonic_ns = _fake_mono_ns
            bench_vs_upstream.stream_chat_completion = _fake_stream
            try:
                cand_att = self._make_cand_attester(srv_direct.url, srv_direct.port, tag="r5_m2_c")
                rtr_att = self._make_router_attester(srv_router.url, srv_router.port, tag="r5_m2_r")
                d_prod, rc_prod = bench_vs_upstream.run_single_track(
                    "T6a", srv_router.url, "deepseek-v4.1-flash-1214",
                    repeats=1, concurrency=1, prompt_tokens=32, max_tokens=16, workload_seed=9001,
                    direct_url=srv_direct.url, router_admin_url=srv_router.url,
                    candidate_build_manifest=self.cand_manifest_obj,
                    candidate_attester_fn=cand_att, router_attester_fn=rtr_att,
                )
            finally:
                bench_vs_upstream.time.time_ns = orig_time_ns
                bench_vs_upstream.time.monotonic_ns = orig_mono_ns
                bench_vs_upstream.stream_chat_completion = orig_stream

            self.assertEqual(rc_prod, 0, msg=json.dumps({k: d_prod.get(k) for k in ("status", "reason", "router_routing_evidence", "direct_summary", "summary")}, indent=2))
            req_row = d_prod["samples"][0]
            req_end_ms = (int(d_prod["run_origin_epoch_ns"]) + int(req_row["req_end_ns"])) // 1_000_000
            self.assertEqual(req_end_ms % 1000, 800)

            att_pre_d = d_prod["direct_runtime_attestation_pre"]
            att_pre_r = d_prod["router_runtime_attestation_pre"]
            r_id = d_prod["router_identity"]["router_run_id"]
            pre_reg = {w["id"]: w["reg_gen"] for w in d_prod["router_identity"]["workers"]}
            pre_url = {w["reg_gen"]: w["url"] for w in d_prod["router_identity"]["workers"]}
            seq_val = int(req_row["router_decision_seq"].split(":", 1)[1])

            # Test unmodified producer timestamps for +4500ms (PASS), +5000ms (PASS), +5001ms (FAIL)
            for off_ms, should_pass in ((4500, True), (5000, True), (5001, False)):
                target_ts = req_end_ms + off_ms
                with srv_router._lock:
                    for dec in srv_router._decisions:
                        if dec.get("req_seq") == seq_val:
                            dec["ts_ms"] = target_ts
                _, ok_live = bench_vs_upstream._correlate_t6a_decisions(
                    srv_router.url, None, srv_direct.url,
                    r_id, pre_reg, pre_url, [req_row],
                    req_end_ms - 600, 16,
                    baseline_worker_instance_id=srv_direct.worker_instance_id,
                    baseline_att_pre=att_pre_d,
                    router_att_pre=att_pre_r,
                    run_origin_epoch_ns=int(d_prod["run_origin_epoch_ns"]),
                )
                self.assertEqual(ok_live, should_pass, msg=f"live offset +{off_ms}ms expected {should_pass}")

                d_off = copy.deepcopy(d_prod)
                d_off["router_routing_evidence"]["matched_decisions"][0]["ts_ms"] = target_ts
                if should_pass:
                    bench_vs_upstream.verify_standalone_t6a_evidence(d_off, candidate_build_manifest=self.cand_manifest_obj)
                else:
                    with self.assertRaises(ValueError, msg=f"offline offset +{off_ms}ms must fail"):
                        bench_vs_upstream.verify_standalone_t6a_evidence(d_off, candidate_build_manifest=self.cand_manifest_obj)

            # Also verify legacy whole-second run_finished_at_utc (without fractional digits) accounts for full finish second
            d_legacy = copy.deepcopy(d_prod)
            whole_end = d_legacy["run_finished_at_utc"].split(".", 1)[0] + "Z"
            whole_start = d_legacy["run_started_at_utc"].split(".", 1)[0] + "Z"
            d_legacy["run_started_at_utc"] = whole_start
            d_legacy["run_finished_at_utc"] = whole_end
            for att_k in ("direct_runtime_attestation_pre", "router_runtime_attestation_pre"):
                d_legacy[att_k]["captured_at_utc"] = whole_start
                d_legacy[att_k]["content_sha256"] = bench_vs_upstream._build_manifest_content_hash(d_legacy[att_k])
            d_legacy["router_routing_evidence"]["matched_decisions"][0]["ts_ms"] = req_end_ms + 4500
            bench_vs_upstream.verify_standalone_t6a_evidence(d_legacy, candidate_build_manifest=self.cand_manifest_obj)
        finally:
            srv_direct.close()
            srv_router.close()

    def test_r6_linker_trace_multiplicity_long_linker_options_and_embedded_hash_recipe(self) -> None:
        """R6 closure: duplicate repo objects in linker trace, --linker-options=@rsp, and embedded # compound recipes MUST fail closed."""
        from unittest import mock as _mock

        # 1. Long-form --linker-options=@objs.rsp, nested assignments, and two-token flag operands fail closed
        for bad_args in (
            ["--shared", "--linker-options=@objs.rsp", "-o", "libds41_fast.so"],
            ["--shared", "--linker-options", "@objs.rsp", "-o", "libds41_fast.so"],
            ["--shared", "--linker-options=--foo=@objs.rsp", "-o", "libds41_fast.so"],
            ["--shared", "--compiler-options=--foo=@objs.rsp", "-o", "libds41_fast.so"],
            ["--shared", "-L", "@dirs.rsp", "build/a.o", "-o", "libds41_fast.so"],
            ["--shared", "-o", "@out.rsp", "build/a.o"],
            ["--shared", "--foo=@objs.rsp", "-o", "libds41_fast.so"],
        ):
            with self.assertRaises(ValueError, msg=f"expected fail-closed for {bad_args!r}"):
                bench_vs_upstream._extract_linked_objects_from_args(bad_args)
        self.assertEqual(
            bench_vs_upstream._extract_linked_objects_from_args(
                ["--shared", "build/a.o", "--linker-options=build/b.o", "-o", "libds41_fast.so"]
            ),
            ["build/a.o", "build/b.o"],
        )

        # 2. Embedded '#' in a recipe must NOT swallow a following compound command,
        #    while genuine trailing POSIX shell comments at word boundaries ARE cleanly stripped!
        plan_hash_bypass = "\n".join([
            "echo phase#1; cp build/replacement.o build/a.o",
            "nvcc -c src/a.cu -o build/a.o",
            "nvcc --shared build/a.o -o build/libds41_fast.so",
        ])
        with self.assertRaises(ValueError):
            bench_vs_upstream._parse_make_lib_cuda_plan(plan_hash_bypass)

        plan_trailing_comment = "\n".join([
            "nvcc -c src/a.cu -o build/a.o # compile unit a",
            "nvcc --shared build/a.o -o build/libds41_fast.so # build/retired.o",
        ])
        parsed_tc = bench_vs_upstream._parse_make_lib_cuda_plan(plan_trailing_comment)
        self.assertEqual([u["output"] for u in parsed_tc["compile_units"]], ["build/a.o"])
        self.assertNotIn("build/retired.o", parsed_tc["link_cmd"]["args"])
        self.assertNotIn("#", parsed_tc["link_cmd"]["args"])

        # 2b. POSIX backslash-newline continuation immediately before '#1; cp ...' MUST NOT invent a space
        plan_cont_hash = (
            "echo phase\\\n"
            "#1; cp build/replacement.o build/a.o\n"
            "nvcc -c src/a.cu -o build/a.o\n"
            "nvcc --shared build/a.o -o build/libds41_fast.so\n"
        )
        with self.assertRaises(ValueError):
            bench_vs_upstream._parse_make_lib_cuda_plan(plan_cont_hash)

        # 2c. Compile-side & link-side response-file / NVCC options-file forms MUST fail closed without leaking inline env values
        for bad_compile in (
            "nvcc -c src/a.cu -Xcompiler @flags.rsp -o build/a.o",
            "nvcc -c src/a.cu --compiler-options=@flags.rsp -o build/a.o",
            "nvcc -c src/a.cu --compiler-options=--foo=@flags.rsp -o build/a.o",
            "nvcc -c src/a.cu -I @inc.rsp -o build/a.o",
            "nvcc -c src/a.cu @flags.rsp -o build/a.o",
            "nvcc -c src/a.cu --options-file=flags.rsp -o build/a.o",
            "nvcc -c src/a.cu --options-file flags.rsp -o build/a.o",
            "nvcc -c src/a.cu -optf=flags.rsp -o build/a.o",
            "nvcc -c src/a.cu -optf flags.rsp -o build/a.o",
        ):
            bad_plan = f"INLINE_VAL=canary_omit_991 {bad_compile}\nnvcc --shared build/a.o -o build/libds41_fast.so\n"
            with self.assertRaises(ValueError, msg=f"compile response/options file must fail: {bad_compile!r}") as ctx_c:
                bench_vs_upstream._parse_make_lib_cuda_plan(bad_plan)
            self.assertNotIn("canary_omit_991", str(ctx_c.exception))

        for bad_link in (
            "nvcc --shared build/a.o --options-file=link.rsp -o build/libds41_fast.so",
            "nvcc --shared build/a.o --options-file link.rsp -o build/libds41_fast.so",
            "nvcc --shared build/a.o -optf=link.rsp -o build/libds41_fast.so",
            "nvcc --shared build/a.o -optf link.rsp -o build/libds41_fast.so",
        ):
            bad_plan = f"nvcc -c src/a.cu -o build/a.o\n{bad_link}\n"
            with self.assertRaises(ValueError, msg=f"link options file must fail: {bad_link!r}"):
                bench_vs_upstream._parse_make_lib_cuda_plan(bad_plan)

        # 2d. Escaped space or tab before '#' (including across line continuation) is a literal char, NOT a shell comment
        plan_esc_ws = (
            "nvcc -c -Iinclude\\ #1 -Iother\\\n\\ #2 src/a.cu -o build/a.o # trailing comment\n"
            "nvcc --shared build/a.o -o build/libds41_fast.so\n"
        )
        parsed_ew = bench_vs_upstream._parse_make_lib_cuda_plan(plan_esc_ws)
        self.assertEqual([u["output"] for u in parsed_ew["compile_units"]], ["build/a.o"])
        self.assertIn("-Iinclude #1", parsed_ew["compile_units"][0]["args"])
        self.assertIn("-Iother #2", parsed_ew["compile_units"][0]["args"])
        self.assertNotIn("trailing", parsed_ew["compile_units"][0]["args"])

        # 2e. Shell parameter expansion (producing @file or -optf), unclassified response files with inline env/env --,
        #     and vertical-tab/form-feed embedded '#' bypasses MUST fail closed without leaking inline env values
        for bad_exp in (
            'nvcc -c "${1:--optf=flags.rsp}" src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n',
            'nvcc -c "${1:-@flags.rsp}" src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n',
            'nvcc -c src/a.cu -o build/a.o\nnvcc --shared "${1:--optf=link.rsp}" build/a.o -o build/libds41_fast.so\n',
            'nvcc -c src/a.cu -o build/a.o\nnvcc --shared "${1:-@link.rsp}" build/a.o -o build/libds41_fast.so\n',
            'INLINE_VAL=canary_omit_992 nvcc @compile.rsp\nnvcc --shared build/a.o -o build/libds41_fast.so\n',
            'INLINE_VAL=canary_omit_992 nvcc --options-file=link.rsp\nnvcc -c src/a.cu -o build/a.o\n',
            'env -- INLINE_VAL=canary_omit_992 nvcc -c @compile.rsp src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n',
            'echo phase\x0b#1; cp build/replacement.o build/a.o\nnvcc -c src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n',
            'echo phase\x0c#1; cp build/replacement.o build/a.o\nnvcc -c src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n',
        ):
            with self.assertRaises(ValueError, msg=f"must fail closed: {bad_exp!r}") as ctx_e:
                bench_vs_upstream._parse_make_lib_cuda_plan(bad_exp)
            self.assertNotIn("canary_omit_992", str(ctx_e.exception))

        # 2f. `env -- FOO=bar nvcc -c ...` properly parses FOO=bar as an env override, NOT cmd0
        plan_env_dd = (
            "env -- NVCC_CCBIN=g++-13 nvcc -c src/a.cu -o build/a.o\n"
            "nvcc --shared build/a.o -o build/libds41_fast.so\n"
        )
        parsed_dd = bench_vs_upstream._parse_make_lib_cuda_plan(plan_env_dd)
        self.assertEqual(parsed_dd["compile_units"][0]["compiler"], "nvcc")
        self.assertEqual(parsed_dd["compile_units"][0]["env_overrides"], {"NVCC_CCBIN": "g++-13"})

        # 2g. Non-identifier env assignment name + @rhs redaction, bare CR through raw-byte make -n capture, and
        #     failing make -n redacting stdout/stderr inline assignments
        plan_dot_env = (
            "env -- foo.bar=1 SECRET_VAL=@canary_omit_993 nvcc -c src/a.cu -o build/a.o\n"
            "nvcc --shared build/a.o -o build/libds41_fast.so\n"
        )
        with self.assertRaises(ValueError) as ctx_dot:
            bench_vs_upstream._parse_make_lib_cuda_plan(plan_dot_env)
        self.assertNotIn("canary_omit_993", str(ctx_dot.exception))

        bare_cr_bytes = (
            b"echo phase\r#1; cp build/replacement.o build/a.o\n"
            b"nvcc -c src/a.cu -o build/a.o\n"
            b"nvcc --shared build/a.o -o build/libds41_fast.so\n"
        )
        with _mock.patch("subprocess.run", return_value=_mock.Mock(returncode=0, stdout=bare_cr_bytes, stderr=b"")) as m_run:
            with self.assertRaises(ValueError):
                bench_vs_upstream._capture_and_parse_make_lib_cuda_plan(self.tmp_path, {"PATH": "/usr/bin:/bin"})
            self.assertEqual(m_run.call_args.kwargs.get("text"), False)

        fail_bytes = b"INLINE=canary_omit_994 nvcc -c src/a.cu -o build/a.o\n"
        with _mock.patch("subprocess.run", return_value=_mock.Mock(returncode=2, stdout=fail_bytes, stderr=fail_bytes)):
            with self.assertRaises(ValueError) as ctx_mk:
                bench_vs_upstream._capture_and_parse_make_lib_cuda_plan(self.tmp_path, {"PATH": "/usr/bin:/bin"})
            self.assertNotIn("canary_omit_994", str(ctx_mk.exception))

        # 2h. Unquoted pathname expansion (*, ?, [, ~) fails closed, while quoted/escaped literals pass;
        #     probe timeouts & object-flag / trace-stderr failures redact sensitive markers
        for bad_glob in (
            "nvcc -c -Iinclude/* src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n",
            "nvcc -c -Iinclude/? src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n",
            "nvcc -c -Iinclude/[ab] src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n",
            "nvcc -c ~/inc src/a.cu -o build/a.o\nnvcc --shared build/a.o -o build/libds41_fast.so\n",
        ):
            with self.assertRaises(ValueError, msg=f"unquoted glob must fail: {bad_glob!r}"):
                bench_vs_upstream._parse_make_lib_cuda_plan(bad_glob)

        ok_quoted_glob = (
            'nvcc -c "-DFOO=a*b" -Iinclude\\* src/a.cu -o build/a.o\n'
            'nvcc --shared build/a.o -o build/libds41_fast.so\n'
        )
        parsed_qg = bench_vs_upstream._parse_make_lib_cuda_plan(ok_quoted_glob)
        self.assertEqual([u["output"] for u in parsed_qg["compile_units"]], ["build/a.o"])

        with self.assertRaises(ValueError) as ctx_objf:
            bench_vs_upstream._extract_linked_objects_from_args(["--shared", "--weird=canary_omit_995.o", "-o", "libds41_fast.so"])
        self.assertNotIn("canary_omit_995", str(ctx_objf.exception))

        with _mock.patch(
            "subprocess.run",
            side_effect=subprocess.TimeoutExpired(cmd=["nvcc", "-DKEY=canary_omit_996"], timeout=30),
        ):
            with self.assertRaises(ValueError) as ctx_to:
                bench_vs_upstream._run_probe_subprocess(["nvcc", "-DKEY=canary_omit_996"], stage="dryrun probe", timeout=30.0)
            self.assertNotIn("canary_omit_996", str(ctx_to.exception))
            self.assertIsNone(ctx_to.exception.__cause__)

        with _mock.patch("subprocess.run", return_value=_mock.Mock(returncode=0, stdout="", stderr="canary_omit_997_stderr\n")):
            with self.assertRaises(ValueError) as ctx_tr:
                bench_vs_upstream._parse_ld_trace_inputs("canary_omit_997_stderr\n", self.tmp_path, self.tmp_path, "make lib-cuda", {})
            self.assertNotIn("canary_omit_997", str(ctx_tr.exception))

        # 3. Duplicate object occurrence in linker trace (build/a.o listed twice) fails multiplicity check
        sb = self.tmp_path / "r6_trace_sb"
        (sb / "build").mkdir(parents=True)
        (sb / "build" / "a.o").write_bytes(b"ELF_OBJ_A")
        ext_so = self.tmp_path / "r6_ext" / "libfoo.so.1"
        ext_so.parent.mkdir(parents=True)
        ext_so.write_bytes(b"ELF_SO")
        sb_tmp = self.tmp_path / "r6_trace_tmp"
        sb_tmp.mkdir()
        fake_nvcc = sb_tmp / "nvcc"
        fake_nvcc.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        fake_nvcc.chmod(0o755)
        dup_trace = f"build/a.o\nbuild/a.o\n{ext_so}\n"
        single_trace = f"build/a.o\n{ext_so}\n"
        link_cmd = {"compiler": str(fake_nvcc), "args": ["--shared", "build/a.o", "-o", "build/libds41_fast.so"], "env_overrides": {}}
        comp_units = [{"output": "build/a.o", "source": "src/a.cu"}]
        clean_env = {"PATH": f"{sb_tmp}:/usr/bin:/bin"}

        with _mock.patch("subprocess.run", return_value=_mock.Mock(returncode=0, stdout=dup_trace, stderr="")):
            with self.assertRaises(ValueError) as ctx_dup:
                bench_vs_upstream._capture_lib_cuda_linker_trace(
                    link_cmd, sb, "make lib-cuda", clean_env, sb_tmp, expected_compile_units=comp_units,
                )
            self.assertIn("multiplicity", str(ctx_dup.exception))

        with _mock.patch("subprocess.run", return_value=_mock.Mock(returncode=0, stdout=single_trace, stderr="")):
            gen_ok, ext_ok = bench_vs_upstream._capture_lib_cuda_linker_trace(
                link_cmd, sb, "make lib-cuda", clean_env, sb_tmp, expected_compile_units=comp_units,
            )
            self.assertEqual([g["path"] for g in gen_ok], ["build/a.o"])
            self.assertIn("libfoo.so.1", ext_ok)

    def test_cross_m6_t03_rdp_echo_tier_verification_live_and_offline(self) -> None:
        """Cross-M6: T0.3 must enforce authoritative frontend rdp echo [0, 1, 0] in BOTH live and offline checks."""
        specs = verify_parity.load_t0_profile_specs(BENCH_DIR / "headline.toml")
        reuse_spec = specs["tp4-strict-decode-reuse"]
        digest_ok = "0123456789abcdef"
        digest_other = "fedcba9876543210"
        srv_ok = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
        )
        srv_k0 = _MockServer(
            kind="candidate", admit_k=0, pf_yield_new=1025, reuse_exact=0, rdp_allow=[0.0, 1.0],
        )
        srv_no_echo = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", emit_rdp_echo=False,
        )
        srv_bad_phase = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_phase="admitted",
        )
        srv_bad_digest = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16="not-16-hex",
        )
        srv_null_steered_digest = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=None,
        )
        srv_base_alias_true = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a",
            rdp_echo_override=lambda _b, steered: {
                "lambda": 1 if steered else 0,
                "alias": True,
                "digest16": digest_ok if steered else None,
                "phase": "done",
            },
        )
        srv_bool_lambda = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a",
            rdp_echo_override=lambda _b, steered: {
                "lambda": bool(steered),
                "alias": bool(steered),
                "digest16": digest_ok if steered else None,
                "phase": "done",
            },
        )
        servers = (
            srv_ok, srv_k0, srv_no_echo, srv_bad_phase, srv_bad_digest,
            srv_null_steered_digest, srv_base_alias_true, srv_bool_lambda,
        )
        try:
            # 1. Valid canonical run_t0 with expected_rdp_digest16 passes live AND offline reconstruction.
            att_fn = self._make_cand_attester(srv_ok.url, srv_ok.port, tag="m6_ok")
            rep_ok, rc_ok = verify_parity.run_t0(
                url=srv_ok.url,
                ref_k0_url=srv_k0.url,
                profile="tp4-strict-decode-reuse",
                rdp_model="rdp-a",
                expected_rdp_digest16=digest_ok,
                candidate_build_manifest=self.cand_manifest_path,
                candidate_pid=22345,
                candidate_attester_fn=att_fn,
                headline_toml=BENCH_DIR / "headline.toml",
            )
            self.assertEqual(rc_ok, 0, msg=f"expected PASS, got rc={rc_ok}: {rep_ok}")
            assert rep_ok is not None
            t03_ok = next(c for c in rep_ok["checks"] if c["id"] == "T0.3_rdp_isolation")
            self.assertTrue(t03_ok["rdp_tiers_verified"])
            self.assertEqual(t03_ok["rdp_digest16"], digest_ok)
            self.assertEqual(t03_ok["base_before"]["rdp"], {"lambda": 0, "alias": False, "digest16": None, "phase": "done"})
            self.assertEqual(t03_ok["rdp_run"]["rdp"], {"lambda": 1, "alias": True, "digest16": digest_ok, "phase": "done"})
            self.assertEqual(t03_ok["base_after"]["rdp"], {"lambda": 0, "alias": False, "digest16": None, "phase": "done"})
            verify_parity.reconstruct_t0_report(
                rep_ok, "tp4-strict-decode-reuse", reuse_spec,
                require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
                expected_rdp_digest16=digest_ok,
            )
            # Mismatched expected_rdp_digest16 rejected offline AND live.
            with self.assertRaises(ValueError):
                verify_parity.reconstruct_t0_report(
                    rep_ok, "tp4-strict-decode-reuse", reuse_spec,
                    require_canonical=True, expected_build_manifest=self.cand_manifest_obj,
                    expected_rdp_digest16=digest_other,
                )
            res_wrong_dig = verify_parity.check_rdp_isolation(
                srv_ok.url, "deepseek-v4.1-flash-1214", "rdp-a", None, expected_rdp_digest16=digest_other,
            )
            self.assertEqual(res_wrong_dig["status"], "FAIL")
            self.assertFalse(res_wrong_dig["rdp_tiers_verified"])

            # 2. LIVE: Swapped baseline and steered model args ([1, 0, 1]) MUST FAIL even though
            #    outer outputs match and middle diverges!
            res_swapped = verify_parity.check_rdp_isolation(
                srv_ok.url, "rdp-a", "deepseek-v4.1-flash-1214", None,
            )
            self.assertEqual(res_swapped["status"], "FAIL")
            self.assertTrue(res_swapped["baseline_unchanged_after_rdp"])
            self.assertTrue(res_swapped["rdp_effect_observed"])
            self.assertFalse(res_swapped["rdp_tiers_verified"])
            self.assertIn("lambda==0", res_swapped.get("rdp_tier_error", ""))

            # 3. LIVE: Missing rdp echo, wrong phase, invalid/null digest16, baseline alias=True, bool lambda -> ALL FAIL.
            for label, bad_srv in (
                ("missing_echo", srv_no_echo),
                ("bad_phase", srv_bad_phase),
                ("bad_digest16", srv_bad_digest),
                ("null_steered_digest16", srv_null_steered_digest),
                ("baseline_alias_true", srv_base_alias_true),
                ("bool_lambda", srv_bool_lambda),
            ):
                with self.subTest(live_negative=label):
                    r_bad = verify_parity.check_rdp_isolation(
                        bad_srv.url, "deepseek-v4.1-flash-1214", "rdp-a", None,
                    )
                    self.assertEqual(r_bad["status"], "FAIL", f"{label} unexpectedly passed: {r_bad}")

            # 4. OFFLINE reconstruction negatives: tampered reports MUST be rejected!
            def _tamper_t03(mutator):
                tampered = copy.deepcopy(rep_ok)
                c03 = next(c for c in tampered["checks"] if c["id"] == "T0.3_rdp_isolation")
                mutator(tampered, c03)
                tampered["content_sha256"] = verify_parity._report_content_hash(tampered)
                return tampered

            def _swap_101(_rep, c03):
                c03["base_before"]["rdp"] = {"lambda": 1, "alias": True, "digest16": digest_ok, "phase": "done"}
                c03["rdp_run"]["rdp"] = {"lambda": 0, "alias": False, "digest16": None, "phase": "done"}
                c03["base_after"]["rdp"] = {"lambda": 1, "alias": True, "digest16": digest_ok, "phase": "done"}

            offline_cases = [
                ("swapped_101", _swap_101),
                ("missing_rdp_base_before", lambda _r, c: c["base_before"].pop("rdp")),
                ("missing_rdp_mid", lambda _r, c: c["rdp_run"].pop("rdp")),
                ("missing_rdp_base_after", lambda _r, c: c["base_after"].pop("rdp")),
                ("bad_phase_base_before", lambda _r, c: c["base_before"]["rdp"].__setitem__("phase", "admitted")),
                ("bad_phase_mid", lambda _r, c: c["rdp_run"]["rdp"].__setitem__("phase", "admitted")),
                ("null_digest_mid", lambda _r, c: c["rdp_run"]["rdp"].__setitem__("digest16", None)),
                ("nonhex_digest_mid", lambda _r, c: c["rdp_run"]["rdp"].__setitem__("digest16", "zzzzzzzzzzzzzzzz")),
                ("nonnull_digest_base", lambda _r, c: c["base_before"]["rdp"].__setitem__("digest16", digest_ok)),
                ("base_alias_true", lambda _r, c: c["base_after"]["rdp"].__setitem__("alias", True)),
                ("bool_lambda_mid", lambda _r, c: c["rdp_run"]["rdp"].__setitem__("lambda", True)),
                ("wrong_digest_vs_config", lambda _r, c: c["rdp_run"]["rdp"].__setitem__("digest16", digest_other)),
            ]
            for label, mut in offline_cases:
                with self.subTest(offline_negative=label):
                    bad_rep = _tamper_t03(mut)
                    with self.assertRaises(ValueError, msg=f"offline reconstruction must reject {label}"):
                        verify_parity.reconstruct_t0_report(
                            bad_rep, "tp4-strict-decode-reuse", reuse_spec,
                            require_canonical=False,
                        )
        finally:
            for s in servers:
                s.close()

    def test_cross_r2_h2_key_files_never_expose_secrets_in_child_argv(self) -> None:
        """Cross-R2-H2: run_vs_upstream.sh must pass only --*-key-file paths; ZERO credential values in child argv."""
        sec_client = "SENTINEL_CLIENT_KEY_R2H2_ALPHA_9f3c"
        sec_direct = "SENTINEL_DIRECT_KEY_R2H2_BETA_4e1a"
        sec_cp = "SENTINEL_ROUTER_CP_KEY_R2H2_GAMMA_7b2d"
        sec_ref = "SENTINEL_REF_KEY_R2H2_DELTA_8c5e"
        all_sentinels = (sec_client, sec_direct, sec_cp, sec_ref)

        key_dir = self.tmp_path / "r2h2_keys"
        key_dir.mkdir()
        client_kf = key_dir / "client.key"
        direct_kf = key_dir / "direct.key"
        cp_kf = key_dir / "router_cp.key"
        ref_kf = key_dir / "ref.key"
        client_kf.write_bytes(f"{sec_client}\r\n".encode("utf-8"))
        direct_kf.write_bytes(f"{sec_direct}\n".encode("utf-8"))
        cp_kf.write_bytes(f"{sec_cp}\r\n".encode("utf-8"))
        ref_kf.write_bytes(f"{sec_ref}\n".encode("utf-8"))

        # Shim python3 on PATH to record EVERY child sys.argv before exec'ing real Python.
        shim_dir = self.tmp_path / "r2h2_shim"
        shim_dir.mkdir()
        argv_log = self.tmp_path / "r2h2_child_argv.jsonl"
        shim_py = shim_dir / "python3"
        shim_py.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            f"with open({str(argv_log)!r}, 'a', encoding='utf-8') as f:\n"
            "    f.write(json.dumps(sys.argv) + '\\n')\n"
            f"os.execv({sys.executable!r}, [{sys.executable!r}] + sys.argv[1:])\n",
            encoding="utf-8",
        )
        os.chmod(shim_py, 0o755)
        shim_env = dict(os.environ)
        shim_env["PATH"] = f"{shim_dir}{os.pathsep}{shim_env.get('PATH', '')}"
        for env_k in ("DS41_API_KEY", "DS41_DIRECT_API_KEY", "DS41_ROUTER_CP_KEY"):
            shim_env.pop(env_k, None)

        srv_cand = _MockServer(
            kind="candidate", api_key=sec_client, pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16="0123456789abcdef",
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_ref = _MockServer(
            kind="candidate", api_key=sec_ref, admit_k=0, pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_direct = _MockServer(
            kind="candidate", api_key=sec_direct, pf_yield_new=1025, reuse_exact=0,
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_router = _MockServer(
            kind="router", api_key=sec_client, router_cp_key=sec_cp,
            ttft_delay_s=0.002, decode_delay_s=0.003,
            workers=[
                {"id": "ring-a", "url": srv_direct.url, "reg_gen": 11, "worker_instance_id": srv_direct.worker_instance_id},
                {"id": "ring-b", "url": srv_cand.url, "reg_gen": 12, "worker_instance_id": srv_cand.worker_instance_id},
            ],
            upstream_forward_url=srv_direct.url, upstream_forward_key=sec_direct,
        )
        wrapper = str(BENCH_DIR / "run_vs_upstream.sh")
        try:
            # 1. Authenticated T0 + T4 via run_vs_upstream.sh using --api-key-file, --ref-api-key-file,
            #    --direct-api-key-file, --router-cp-key-file.
            out_t0_t4 = self.tmp_path / "r2h2_t0_t4"
            res1 = subprocess.run(
                [
                    "bash", wrapper,
                    "--candidate-url", srv_cand.url,
                    "--ref-k0-url", srv_ref.url,
                    "--api-key-file", str(client_kf),
                    "--ref-api-key-file", str(ref_kf),
                    "--direct-api-key-file", str(direct_kf),
                    "--router-cp-key-file", str(cp_kf),
                    "--rdp-model", "rdp-a",
                    "--expected-rdp-digest16", "0123456789abcdef",
                    "--profile", "tp4-strict-decode-reuse",
                    "--tracks", "T0 T4",
                    "--repeats", "2",
                    "--prompt-tokens", "64",
                    "--max-tokens", "16",
                    "--out-dir", str(out_t0_t4),
                ],
                env=shim_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res1.returncode, 0, msg=f"T0+T4 wrapper failed:\nSTDOUT:{res1.stdout}\nSTDERR:{res1.stderr}")
            t0_doc = json.loads((out_t0_t4 / "T0_parity.json").read_text(encoding="utf-8"))
            self.assertEqual(t0_doc["overall"], "PASS")
            t4_doc = json.loads((out_t0_t4 / "T4_candidate.json").read_text(encoding="utf-8"))
            self.assertEqual(t4_doc["status"], "OK")
            self.assertTrue(t4_doc["rdp_verified"])
            self.assertEqual(t4_doc["rdp_digest16"], "0123456789abcdef")

            # 2. Authenticated T6b via run_vs_upstream.sh exercising router data-plane + router control-plane keys!
            out_t6b = self.tmp_path / "r2h2_t6b"
            res2 = subprocess.run(
                [
                    "bash", wrapper,
                    "--candidate-url", srv_router.url,
                    "--router-admin-url", srv_router.url,
                    "--api-key-file", str(client_kf),
                    "--direct-api-key-file", str(direct_kf),
                    "--router-cp-key-file", str(cp_kf),
                    "--profile", "tp4-strict-decode-reuse",
                    "--tracks", "T6b",
                    "--repeats", "2",
                    "--prompt-tokens", "64",
                    "--max-tokens", "16",
                    "--out-dir", str(out_t6b),
                ],
                env=shim_env, capture_output=True, text=True, check=False,
            )
            self.assertEqual(res2.returncode, 0, msg=f"T6b wrapper failed:\nSTDOUT:{res2.stdout}\nSTDERR:{res2.stderr}")
            t6b_doc = json.loads((out_t6b / "T6b_candidate.json").read_text(encoding="utf-8"))
            self.assertEqual(t6b_doc["status"], "OK")

            # 3. Inspect EVERY captured child python3 argv: ZERO credential values, ZERO legacy secret flags!
            recorded_argvs = [
                json.loads(line)
                for line in argv_log.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            self.assertGreaterEqual(len(recorded_argvs), 3)
            saw_verify_file_flag = False
            saw_bench_file_flags = False
            for child_argv in recorded_argvs:
                joined = " ".join(str(x) for x in child_argv)
                for secret in all_sentinels:
                    self.assertNotIn(secret, joined, f"secret leaked into child argv: {child_argv!r}")
                for forbidden_flag in ("--api-key", "--baseline-api-key", "--router-cp-key", "--ref-api-key"):
                    self.assertNotIn(forbidden_flag, child_argv, f"plaintext key flag used in child argv: {child_argv!r}")
                if any(str(x).endswith("verify_parity.py") for x in child_argv):
                    self.assertIn("--api-key-file", child_argv)
                    self.assertIn("--ref-api-key-file", child_argv)
                    saw_verify_file_flag = True
                if any(str(x).endswith("bench_vs_upstream.py") for x in child_argv):
                    self.assertIn("--api-key-file", child_argv)
                    self.assertIn("--baseline-api-key-file", child_argv)
                    self.assertIn("--router-cp-key-file", child_argv)
                    saw_bench_file_flags = True
            self.assertTrue(saw_verify_file_flag, "verify_parity.py was not observed in shim log")
            self.assertTrue(saw_bench_file_flags, "bench_vs_upstream.py was not observed in shim log")

            # 4. Fail-closed checks on empty, unreadable, multi-line, NUL, and conflicting key files
            #    (and ensure credential contents are never printed in error messages).
            empty_kf = key_dir / "empty.key"
            empty_kf.write_text("\r\n", encoding="utf-8")
            multiline_kf = key_dir / "multiline.key"
            multiline_kf.write_text("SECRET_LINE_ONE\nSECRET_LINE_TWO\n", encoding="utf-8")
            nul_kf = key_dir / "nul.key"
            nul_kf.write_bytes(b"SECRET_BEFORE\x00AFTER\n")
            missing_kf = key_dir / "does_not_exist.key"

            for bad_kf in (empty_kf, multiline_kf, nul_kf, missing_kf, key_dir):
                with self.assertRaises(ValueError) as cm_b:
                    bench_vs_upstream.read_secret_file(bad_kf, label="--api-key-file")
                self.assertNotIn("SECRET_LINE_ONE", str(cm_b.exception))
                self.assertNotIn("SECRET_BEFORE", str(cm_b.exception))
                with self.assertRaises(ValueError) as cm_v:
                    verify_parity.read_secret_file(bad_kf, label="--api-key-file")
                self.assertNotIn("SECRET_LINE_ONE", str(cm_v.exception))
                self.assertNotIn("SECRET_BEFORE", str(cm_v.exception))

            # Conflicting --api-key and --api-key-file rejected by wrapper and Python CLIs
            r_conflict = subprocess.run(
                [
                    "bash", wrapper,
                    "--candidate-url", srv_cand.url,
                    "--api-key", sec_client,
                    "--api-key-file", str(client_kf),
                    "--tracks", "T4",
                    "--out-dir", str(self.tmp_path / "r2h2_conflict"),
                ],
                env=shim_env, capture_output=True, text=True, check=False,
            )
            self.assertNotEqual(r_conflict.returncode, 0)
            self.assertNotIn(sec_client, r_conflict.stderr)
        finally:
            for s in (srv_cand, srv_ref, srv_direct, srv_router):
                s.close()

    def test_cross_r2_m4_t4_terminal_sse_rdp_echo_verification(self) -> None:
        """Cross-R2-M4: Standalone T4 must verify terminal SSE rdp echo on every pair (live + offline)."""
        digest_ok = "0123456789abcdef"
        digest_other = "fedcba9876543210"

        srv_ok = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_noop = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
            noop_rdp=True, ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_no_echo = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", emit_rdp_echo=False,
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_admitted_only = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok, rdp_phase="admitted",
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        # Non-RDP dual-model (e.g. GLP) where output text differs between models, but lambda==0 on both!
        srv_non_rdp_diverging = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a",
            rdp_echo_override=lambda _b, _steered: {
                "lambda": 0,
                "alias": False,
                "digest16": None,
                "phase": "done",
            },
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        # Changing / inconsistent digest16 across T4 pairs!
        steered_counter = {"n": 0}

        def _changing_digest(_body: dict[str, Any], steered: bool) -> dict[str, Any]:
            if not steered:
                return {"lambda": 0, "alias": False, "digest16": None, "phase": "done"}
            steered_counter["n"] += 1
            dig = digest_ok if steered_counter["n"] == 1 else digest_other
            return {"lambda": 1, "alias": True, "digest16": dig, "phase": "done"}

        srv_changing_digest = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_echo_override=_changing_digest,
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_bool_lambda = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a",
            rdp_echo_override=lambda _b, steered: {
                "lambda": bool(steered),
                "alias": bool(steered),
                "digest16": digest_ok if steered else None,
                "phase": "done",
            },
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_null_steered_digest = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=None,
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        srv_base_alias_true = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a",
            rdp_echo_override=lambda _b, steered: {
                "lambda": 1 if steered else 0,
                "alias": True,
                "digest16": digest_ok if steered else None,
                "phase": "done",
            },
            ttft_delay_s=0.002, decode_delay_s=0.003,
        )
        servers = (
            srv_ok, srv_noop, srv_no_echo, srv_admitted_only, srv_non_rdp_diverging,
            srv_changing_digest, srv_bool_lambda, srv_null_steered_digest, srv_base_alias_true,
        )
        try:
            # 1. Valid baseline lambda=0 + steered lambda=1 + stable 16-hex digest16 + phase="done" -> PASS!
            doc_ok, rc_ok = bench_vs_upstream.run_single_track(
                "T4", srv_ok.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="rdp-a", expected_rdp_digest16=digest_ok,
            )
            self.assertEqual(rc_ok, 0, msg=f"valid T4 failed: {doc_ok}")
            self.assertEqual(doc_ok["status"], "OK")
            self.assertTrue(doc_ok["rdp_verified"])
            self.assertEqual(doc_ok["rdp_digest16"], digest_ok)
            self.assertEqual(len(doc_ok["rdp_pair_verification"]), 3)
            self.assertTrue(all(p["verified"] for p in doc_ok["rdp_pair_verification"]))
            self.assertEqual(
                bench_vs_upstream.verify_standalone_t4_report(doc_ok, expected_rdp_digest16=digest_ok),
                digest_ok,
            )

            # 2. Mismatched --expected-rdp-digest16 -> FAIL!
            doc_wrong_dig, rc_wrong_dig = bench_vs_upstream.run_single_track(
                "T4", srv_ok.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="rdp-a", expected_rdp_digest16=digest_other,
            )
            self.assertEqual(rc_wrong_dig, 1)
            self.assertEqual(doc_wrong_dig["status"], "FAIL")
            self.assertFalse(doc_wrong_dig["rdp_verified"])

            # 3. --allow-noop-rdp allows identical output ONLY when valid lambda=1 + digest16 ran!
            doc_noop_fail, rc_noop_fail = bench_vs_upstream.run_single_track(
                "T4", srv_noop.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="rdp-a", allow_noop_rdp=False,
            )
            self.assertEqual(rc_noop_fail, 1)
            self.assertTrue(doc_noop_fail["rdp_verified"])
            self.assertEqual(doc_noop_fail["rdp_diverged_pairs"], 0)

            doc_noop_ok, rc_noop_ok = bench_vs_upstream.run_single_track(
                "T4", srv_noop.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="rdp-a", allow_noop_rdp=True,
            )
            self.assertEqual(rc_noop_ok, 0, msg=f"allow_noop_rdp with valid echo should pass: {doc_noop_ok}")
            self.assertTrue(doc_noop_ok["rdp_verified"])
            self.assertEqual(doc_noop_ok["rdp_digest16"], digest_ok)

            # 4. --allow-noop-rdp MUST NEVER waive missing or non-RDP echo!
            for label, bad_srv in (("no_echo", srv_no_echo), ("non_rdp_lambda0", srv_non_rdp_diverging)):
                with self.subTest(allow_noop_negative=label):
                    doc_b, rc_b = bench_vs_upstream.run_single_track(
                        "T4", bad_srv.url, "deepseek-v4.1-flash-1214",
                        repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                        rdp_model="rdp-a", allow_noop_rdp=True,
                    )
                    self.assertEqual(rc_b, 1, f"{label} must FAIL even with allow_noop_rdp=True")
                    self.assertFalse(doc_b["rdp_verified"])

            # 5. Swapped baseline/steered models ([1, 0]) -> FAIL even though output text diverges!
            doc_swap, rc_swap = bench_vs_upstream.run_single_track(
                "T4", srv_ok.url, "rdp-a",
                repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="deepseek-v4.1-flash-1214",
            )
            self.assertEqual(rc_swap, 1)
            self.assertEqual(doc_swap["rdp_diverged_pairs"], 2)
            self.assertFalse(doc_swap["rdp_verified"])
            self.assertIsNone(doc_swap["rdp_digest16"])

            # 6. All live negative fixtures MUST FAIL!
            live_negatives = (
                ("missing_terminal_echo", srv_no_echo, "missing authoritative terminal"),
                ("admitted_only_phase", srv_admitted_only, "phase=='done'"),
                ("non_rdp_diverging_lambda0", srv_non_rdp_diverging, "lambda==1"),
                ("changing_digest16_across_pairs", srv_changing_digest, "inconsistent"),
                ("bool_lambda", srv_bool_lambda, "strict int 0 or 1"),
                ("null_steered_digest16", srv_null_steered_digest, "valid 16-hex"),
                ("base_alias_true", srv_base_alias_true, "alias==False"),
            )
            for label, bad_srv, expected_err_sub in live_negatives:
                with self.subTest(t4_live_negative=label):
                    doc_neg, rc_neg = bench_vs_upstream.run_single_track(
                        "T4", bad_srv.url, "deepseek-v4.1-flash-1214",
                        repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                        rdp_model="rdp-a",
                    )
                    self.assertEqual(rc_neg, 1, f"{label} unexpectedly passed: {doc_neg}")
                    self.assertEqual(doc_neg["status"], "FAIL")
                    self.assertFalse(doc_neg["rdp_verified"])
                    self.assertIsNone(doc_neg["rdp_digest16"])
                    joined_errs = "; ".join(doc_neg.get("rdp_verification_errors") or ())
                    self.assertIn(expected_err_sub, joined_errs, f"{label}: unexpected errors {joined_errs!r}")

            # 7. Offline T4 report verification rejects tampered reports!
            offline_mutations = [
                ("missing_base_rdp", lambda d: d["baseline_samples"][0].__setitem__("rdp", None)),
                ("missing_steered_rdp", lambda d: d["samples"][1].__setitem__("rdp", None)),
                ("steered_lambda_0", lambda d: d["samples"][0]["rdp"].__setitem__("lambda", 0)),
                ("base_lambda_1", lambda d: d["baseline_samples"][0]["rdp"].__setitem__("lambda", 1)),
                ("inconsistent_digest", lambda d: d["samples"][1]["rdp"].__setitem__("digest16", digest_other)),
                ("admitted_phase", lambda d: d["samples"][0]["rdp"].__setitem__("phase", "admitted")),
                ("wrong_report_digest", lambda d: d.__setitem__("rdp_digest16", digest_other)),
            ]
            for label, mut in offline_mutations:
                with self.subTest(t4_offline_negative=label):
                    bad_doc = copy.deepcopy(doc_ok)
                    mut(bad_doc)
                    with self.assertRaises(ValueError, msg=f"verify_standalone_t4_report must reject {label}"):
                        bench_vs_upstream.verify_standalone_t4_report(bad_doc)
        finally:
            for s in servers:
                s.close()

    def test_cross_r3_m2_t4_done_echo_bound_to_terminal_finish_chunk(self) -> None:
        """Cross-R3-M2: phase='done' rdp echo must appear on the exact terminal SSE finish_reason chunk."""
        digest_ok = "0123456789abcdef"
        digest_other = "fedcba9876543210"

        def _echo(steered: bool, phase: str, digest: str | None = digest_ok) -> dict[str, Any]:
            return {
                "lambda": 1 if steered else 0,
                "alias": bool(steered),
                "digest16": digest if steered else None,
                "phase": phase,
            }

        # Positive: exact front/src/main.rs 3-event layout (content + admitted, finish + done, trailing usage without rdp)
        def _valid_main_rs_sse(_body, steered, pt, ct, cached, chunk1):
            return [
                {"choices": [{"index": 0, "delta": {"role": "assistant", "content": chunk1 + "answer."}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "rdp": _echo(steered, "done")},
                {"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}}},
            ]

        # Negative (a): earlier content chunk carries phase="done", finish chunk has NO rdp echo
        def _premature_done_sse(_body, steered, pt, ct, cached, chunk1):
            return [
                {"choices": [{"index": 0, "delta": {"content": chunk1}, "finish_reason": None}], "rdp": _echo(steered, "done")},
                {
                    "choices": [{"index": 0, "delta": {"content": "answer."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}},
                },
            ]

        # Negative (b1): content chunk carries phase="admitted", finish chunk has finish_reason WITHOUT rdp echo
        def _finish_missing_rdp_after_admitted(_body, steered, pt, ct, cached, chunk1):
            return [
                {"choices": [{"index": 0, "delta": {"content": chunk1}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
                {
                    "choices": [{"index": 0, "delta": {"content": "answer."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}},
                },
            ]

        # Negative (b2): content chunks + finish chunk carrying finish_reason WITHOUT any rdp echo
        def _finish_missing_rdp_no_admitted(_body, _steered, pt, ct, cached, chunk1):
            return [
                {"choices": [{"index": 0, "delta": {"content": chunk1}, "finish_reason": None}]},
                {
                    "choices": [{"index": 0, "delta": {"content": "answer."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}},
                },
            ]

        # Negative (c1): premature phase="done" on content chunk AND phase="done" on finish chunk
        def _premature_plus_terminal_done(_body, steered, pt, ct, cached, chunk1):
            return [
                {"choices": [{"index": 0, "delta": {"content": chunk1}, "finish_reason": None}], "rdp": _echo(steered, "done")},
                {
                    "choices": [{"index": 0, "delta": {"content": "answer."}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}},
                    "rdp": _echo(steered, "done"),
                },
            ]

        # Negative (c2): duplicate identical phase="done" across two finish chunks
        def _duplicate_terminal_done(_body, steered, pt, ct, cached, chunk1):
            return [
                {"choices": [{"index": 0, "delta": {"content": chunk1}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
                {"choices": [{"index": 0, "delta": {"content": "answer."}, "finish_reason": "stop"}], "rdp": _echo(steered, "done")},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}},
                    "rdp": _echo(steered, "done"),
                },
            ]

        # Negative (c3): conflicting phase="done" across two finish chunks
        def _conflicting_terminal_done(_body, steered, pt, ct, cached, chunk1):
            return [
                {"choices": [{"index": 0, "delta": {"content": chunk1}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
                {"choices": [{"index": 0, "delta": {"content": "answer."}, "finish_reason": "stop"}], "rdp": _echo(steered, "done", digest_ok)},
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}},
                    "rdp": _echo(steered, "done", digest_other),
                },
            ]

        # Negative (d): misplaced phase="done" on trailing usage chunk (choices=[]) after finish chunk without rdp
        def _misplaced_done_on_usage_chunk(_body, steered, pt, ct, cached, chunk1):
            return [
                {"choices": [{"index": 0, "delta": {"content": chunk1}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
                {"choices": [{"index": 0, "delta": {"content": "answer."}, "finish_reason": "stop"}]},
                {
                    "choices": [],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}},
                    "rdp": _echo(steered, "done"),
                },
            ]

        srv_valid = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
            custom_sse_events=_valid_main_rs_sse, ttft_delay_s=0.002, decode_delay_s=0.002,
        )
        neg_specs = [
            ("premature_done_then_finish_without_rdp", _premature_done_sse, "premature_done_rdp_echo_without_finish_reason"),
            ("admitted_then_finish_without_rdp", _finish_missing_rdp_after_admitted, "terminal_finish_chunk_missing_done_rdp_echo"),
            ("no_admitted_and_finish_without_rdp", _finish_missing_rdp_no_admitted, "terminal_finish_chunk_missing_done_rdp_echo"),
            ("premature_and_terminal_done", _premature_plus_terminal_done, "premature_done_rdp_echo_without_finish_reason"),
            ("duplicate_terminal_done", _duplicate_terminal_done, "duplicate_done_rdp_echo"),
            ("conflicting_terminal_done", _conflicting_terminal_done, "conflicting_done_rdp_echo"),
            ("misplaced_done_on_usage_chunk", _misplaced_done_on_usage_chunk, "misplaced_done_rdp_echo_without_finish_reason"),
        ]
        neg_servers = [
            (
                label,
                _MockServer(
                    kind="candidate", pf_yield_new=1025, reuse_exact=0,
                    rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
                    custom_sse_events=fn, ttft_delay_s=0.002, decode_delay_s=0.002,
                ),
                err_sub,
            )
            for label, fn, err_sub in neg_specs
        ]
        try:
            # 1. Valid front/src/main.rs 3-event layout passes live + offline!
            doc_ok, rc_ok = bench_vs_upstream.run_single_track(
                "T4", srv_valid.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="rdp-a", expected_rdp_digest16=digest_ok,
            )
            self.assertEqual(rc_ok, 0, msg=f"valid main.rs SSE layout failed: {doc_ok}")
            self.assertTrue(doc_ok["rdp_verified"])
            self.assertTrue(all(s["rdp_done_on_finish_chunk"] is True for s in doc_ok["baseline_samples"]))
            self.assertTrue(all(s["rdp_done_on_finish_chunk"] is True for s in doc_ok["samples"]))
            self.assertEqual(
                bench_vs_upstream.verify_standalone_t4_report(doc_ok, expected_rdp_digest16=digest_ok),
                digest_ok,
            )

            # 2. All negative SSE framing cases FAIL BOTH direct stream_chat_completion(require_rdp_done=True) AND T4!
            for label, bad_srv, expected_err in neg_servers:
                with self.subTest(r3_m2_negative=label):
                    res_s = bench_vs_upstream.stream_chat_completion(
                        bad_srv.url,
                        {"model": "rdp-a", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "max_tokens": 16},
                        pair_id=0,
                        require_rdp_done=True,
                    )
                    self.assertFalse(res_s["ok"], f"{label}: stream_chat_completion unexpectedly ok: {res_s}")
                    self.assertFalse(res_s["rdp_done_on_finish_chunk"])
                    self.assertEqual(res_s["rdp_error"], expected_err)
                    if res_s["rdp"] is not None:
                        self.assertNotEqual(res_s["rdp"].get("phase"), "done")

                    doc_neg, rc_neg = bench_vs_upstream.run_single_track(
                        "T4", bad_srv.url, "deepseek-v4.1-flash-1214",
                        repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                        rdp_model="rdp-a",
                    )
                    self.assertEqual(rc_neg, 1, f"{label}: T4 unexpectedly passed: {doc_neg}")
                    self.assertEqual(doc_neg["status"], "FAIL")
                    self.assertFalse(doc_neg["rdp_verified"])
                    self.assertIsNone(doc_neg["rdp_digest16"])
                    joined_errs = "; ".join(doc_neg.get("rdp_verification_errors") or ())
                    self.assertIn(expected_err, joined_errs, f"{label}: missing expected error in {joined_errs!r}")
        finally:
            srv_valid.close()
            for _, s, _ in neg_servers:
                s.close()

    def test_cross_r3_m3_t4_offline_output_hash_divergence_reconstruction(self) -> None:
        """Cross-R3-M3: Offline T4 verification must reconstruct output divergence from per-sample SHA-256 hashes."""
        digest_ok = "0123456789abcdef"

        def _reasoning_only_div_sse(_body, steered, pt, ct, cached, _chunk1):
            # Identical content, diverging reasoning_content -> must be counted as diverged!
            return [
                {
                    "choices": [{"index": 0, "delta": {"reasoning_content": "rdp-thought" if steered else "base-thought", "content": "same answer."}, "finish_reason": None}],
                    "rdp": {"lambda": 1 if steered else 0, "alias": bool(steered), "digest16": digest_ok if steered else None, "phase": "admitted"},
                },
                {
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}},
                    "rdp": {"lambda": 1 if steered else 0, "alias": bool(steered), "digest16": digest_ok if steered else None, "phase": "done"},
                },
            ]

        srv_ok = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
            ttft_delay_s=0.002, decode_delay_s=0.002,
        )
        srv_noop = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
            noop_rdp=True, ttft_delay_s=0.002, decode_delay_s=0.002,
        )
        srv_reasoning = _MockServer(
            kind="candidate", pf_yield_new=1025, reuse_exact=0,
            rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
            custom_sse_events=_reasoning_only_div_sse, ttft_delay_s=0.002, decode_delay_s=0.002,
        )
        try:
            # 1. Valid diverging T4 report persists 64-hex content_sha256 & reasoning_sha256 (and strips raw text)
            doc_ok, rc_ok = bench_vs_upstream.run_single_track(
                "T4", srv_ok.url, "deepseek-v4.1-flash-1214",
                repeats=3, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="rdp-a", expected_rdp_digest16=digest_ok,
            )
            self.assertEqual(rc_ok, 0, msg=f"valid T4 failed: {doc_ok}")
            for coll in (doc_ok["baseline_samples"], doc_ok["samples"]):
                for s in coll:
                    self.assertNotIn("text", s)
                    self.assertRegex(s["content_sha256"], r"\A[0-9a-f]{64}\Z")
                    self.assertRegex(s["reasoning_sha256"], r"\A[0-9a-f]{64}\Z")
                    self.assertIn(s["finish_reason"], ("stop", "length"))
                    self.assertTrue(s["rdp_done_on_finish_chunk"])
            self.assertEqual(bench_vs_upstream.verify_standalone_t4_report(doc_ok), digest_ok)

            # 2. Reasoning-only divergence (identical content_sha256, different reasoning_sha256) passes live & offline!
            doc_reas, rc_reas = bench_vs_upstream.run_single_track(
                "T4", srv_reasoning.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="rdp-a", expected_rdp_digest16=digest_ok,
            )
            self.assertEqual(rc_reas, 0, msg=f"reasoning-only divergence T4 failed: {doc_reas}")
            self.assertEqual(doc_reas["rdp_diverged_pairs"], 2)
            for b_s, r_s in zip(doc_reas["baseline_samples"], doc_reas["samples"]):
                self.assertEqual(b_s["content_sha256"], r_s["content_sha256"])
                self.assertNotEqual(b_s["reasoning_sha256"], r_s["reasoning_sha256"])
            self.assertEqual(bench_vs_upstream.verify_standalone_t4_report(doc_reas), digest_ok)

            # 3. Valid noop T4 with allow_noop_rdp=True passes offline verification (0 == reconstructed 0)
            doc_noop, rc_noop = bench_vs_upstream.run_single_track(
                "T4", srv_noop.url, "deepseek-v4.1-flash-1214",
                repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                rdp_model="rdp-a", allow_noop_rdp=True,
            )
            self.assertEqual(rc_noop, 0, msg=f"valid allow_noop T4 failed: {doc_noop}")
            self.assertEqual(doc_noop["rdp_diverged_pairs"], 0)
            self.assertEqual(bench_vs_upstream.verify_standalone_t4_report(doc_noop), digest_ok)

            # 4. Fabricated rdp_diverged_pairs=1 when baseline & steered have identical hashes, allow_noop_rdp=False -> REJECTED!
            fab_doc = copy.deepcopy(doc_noop)
            fab_doc["allow_noop_rdp"] = False
            fab_doc["rdp_diverged_pairs"] = 1
            with self.assertRaises(ValueError, msg="fabricated rdp_diverged_pairs=1 with identical hashes must fail"):
                bench_vs_upstream.verify_standalone_t4_report(fab_doc)

            # 5. Fabricated rdp_diverged_pairs=1 with identical hashes even when allow_noop_rdp=True -> REJECTED!
            fab_noop = copy.deepcopy(doc_noop)
            fab_noop["rdp_diverged_pairs"] = 1
            with self.assertRaises(ValueError, msg="disagreeing rdp_diverged_pairs=1 with allow_noop_rdp=True must fail"):
                bench_vs_upstream.verify_standalone_t4_report(fab_noop)

            # 6. Additional offline hash / pair_id / finish_reason / terminal-binding tampering cases -> ALL REJECTED!
            def _make_all_identical(d: dict[str, Any]) -> None:
                for b_s, r_s in zip(d["baseline_samples"], d["samples"]):
                    r_s["content_sha256"] = b_s["content_sha256"]
                    r_s["reasoning_sha256"] = b_s["reasoning_sha256"]
                d["rdp_diverged_pairs"] = 1
                d["allow_noop_rdp"] = False

            tamper_cases = [
                ("identical_hashes_fabricated_div_1", _make_all_identical),
                ("underreported_diverged_pairs", lambda d: d.__setitem__("rdp_diverged_pairs", 1)),
                ("mismatched_pair_id_set", lambda d: d["samples"][0].__setitem__("pair_id", 99)),
                ("duplicate_steered_pair_id", lambda d: d["samples"][1].__setitem__("pair_id", 0)),
                ("duplicate_base_pair_id", lambda d: d["baseline_samples"][1].__setitem__("pair_id", 0)),
                ("missing_pair_id", lambda d: d["samples"][0].pop("pair_id")),
                ("bool_pair_id", lambda d: d["samples"][0].__setitem__("pair_id", True)),
                ("missing_base_content_sha256", lambda d: d["baseline_samples"][0].pop("content_sha256")),
                ("missing_steered_content_sha256", lambda d: d["samples"][0].pop("content_sha256")),
                ("missing_base_reasoning_sha256", lambda d: d["baseline_samples"][0].pop("reasoning_sha256")),
                ("missing_steered_reasoning_sha256", lambda d: d["samples"][0].pop("reasoning_sha256")),
                ("short_content_sha256", lambda d: d["samples"][0].__setitem__("content_sha256", "deadbeef")),
                ("uppercase_reasoning_sha256", lambda d: d["baseline_samples"][0].__setitem__("reasoning_sha256", "A" * 64)),
                ("invalid_finish_reason", lambda d: d["samples"][0].__setitem__("finish_reason", "tool_calls")),
                ("missing_finish_reason", lambda d: d["baseline_samples"][0].pop("finish_reason")),
                ("rdp_done_not_on_finish_chunk_base", lambda d: d["baseline_samples"][0].__setitem__("rdp_done_on_finish_chunk", False)),
                ("rdp_done_not_on_finish_chunk_steered", lambda d: d["samples"][0].pop("rdp_done_on_finish_chunk")),
            ]
            for label, mut in tamper_cases:
                with self.subTest(r3_m3_offline_negative=label):
                    bad_doc = copy.deepcopy(doc_ok)
                    mut(bad_doc)
                    with self.assertRaises(ValueError, msg=f"verify_standalone_t4_report must reject {label}"):
                        bench_vs_upstream.verify_standalone_t4_report(bad_doc)
        finally:
            for s in (srv_ok, srv_noop, srv_reasoning):
                s.close()

    def test_cross_r3_m_verify_post_finish_and_non_string_delta_rejected(self) -> None:
        """Reject post-finish choice deltas and non-string content/reasoning deltas (while permitting trailing usage-only events)."""
        digest_ok = "0123456789abcdef"

        def _echo(steered: bool, phase: str) -> dict[str, Any]:
            return {
                "lambda": 1 if steered else 0,
                "alias": bool(steered),
                "digest16": digest_ok if steered else None,
                "phase": phase,
            }

        def _post_finish_content(_body, steered, pt, ct, cached, chunk1):
            events = [
                {"choices": [{"index": 0, "delta": {"content": "same"}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "rdp": _echo(steered, "done")},
            ]
            if steered:
                events.append({"choices": [{"index": 0, "delta": {"content": " fabricated-post-finish"}, "finish_reason": None}]})
            events.append({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}}})
            return events

        def _post_finish_reasoning(_body, steered, pt, ct, cached, chunk1):
            events = [
                {"choices": [{"index": 0, "delta": {"content": "same"}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "rdp": _echo(steered, "done")},
            ]
            if steered:
                events.append({"choices": [{"index": 0, "delta": {"reasoning_content": "post-finish-thought"}, "finish_reason": None}]})
            events.append({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}}})
            return events

        def _non_string_content(_body, steered, pt, ct, cached, chunk1):
            events = [
                {"choices": [{"index": 0, "delta": {"content": "valid"}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
            ]
            if steered:
                events.append({"choices": [{"index": 0, "delta": {"content": ["answer"]}, "finish_reason": None}]})
            events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "rdp": _echo(steered, "done")})
            events.append({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}}})
            return events

        def _non_string_reasoning(_body, steered, pt, ct, cached, chunk1):
            events = [
                {"choices": [{"index": 0, "delta": {"content": "valid"}, "finish_reason": None}], "rdp": _echo(steered, "admitted")},
            ]
            if steered:
                events.append({"choices": [{"index": 0, "delta": {"reasoning_content": 12345}, "finish_reason": None}]})
            events.append({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "rdp": _echo(steered, "done")})
            events.append({"choices": [], "usage": {"prompt_tokens": pt, "completion_tokens": ct, "prompt_tokens_details": {"cached_tokens": cached}}})
            return events

        cases = [
            ("post_finish_content", _post_finish_content, "post_finish_choice_event"),
            ("post_finish_reasoning", _post_finish_reasoning, "post_finish_choice_event"),
            ("non_string_content", _non_string_content, "malformed_sse_content_type"),
            ("non_string_reasoning", _non_string_reasoning, "malformed_sse_reasoning_type"),
        ]
        servers = []
        try:
            for label, builder, expected_err in cases:
                with self.subTest(case=label):
                    srv = _MockServer(
                        kind="candidate", pf_yield_new=1025, reuse_exact=0,
                        rdp_allow=[0.0, 1.0], rdp_model="rdp-a", rdp_digest16=digest_ok,
                        custom_sse_events=builder, ttft_delay_s=0.002, decode_delay_s=0.002,
                    )
                    servers.append(srv)
                    sample = bench_vs_upstream.stream_chat_completion(
                        srv.url,
                        {"model": "rdp-a", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "max_tokens": 16},
                        pair_id=0,
                        require_rdp_done=True,
                    )
                    self.assertFalse(sample["ok"], f"{label} must fail stream_ok: {sample}")
                    self.assertGreater(sample["malformed_sse_frames"], 0)
                    self.assertEqual(sample["error"], expected_err)
                    doc_neg, rc_neg = bench_vs_upstream.run_single_track(
                        "T4", srv.url, "deepseek-v4.1-flash-1214",
                        repeats=2, concurrency=1, prompt_tokens=64, max_tokens=16, workload_seed=42,
                        rdp_model="rdp-a",
                    )
                    self.assertEqual(rc_neg, 1, f"{label}: T4 must fail: {doc_neg}")

            # Raw-wire tests: duplicate JSON keys, choice index != 0 / multiple choices, and invalid UTF-8 bytes
            import http.server
            import threading

            def _serve_raw_sse(raw_payload: bytes) -> tuple[str, Any]:
                class _RawHandler(http.server.BaseHTTPRequestHandler):
                    def do_POST(self) -> None:
                        cl = int(self.headers.get("Content-Length") or "0")
                        if cl > 0:
                            self.rfile.read(cl)
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Content-Length", str(len(raw_payload)))
                        self.end_headers()
                        self.wfile.write(raw_payload)

                    def log_message(self, fmt: str, *args: Any) -> None:
                        return

                httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RawHandler)
                t = threading.Thread(target=httpd.serve_forever, daemon=True)
                t.start()
                return f"http://127.0.0.1:{httpd.server_port}", httpd

            raw_cases = [
                (
                    "duplicate_rdp_key_conflicting",
                    (
                        b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"admitted"}}\n\n'
                        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"rdp":{"lambda":1,"alias":true,"digest16":"fedcba9876543210","phase":"done"},"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"done"}}\n\n'
                        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
                        b'data: [DONE]\n\n'
                    ),
                    "duplicate_json_key:rdp",
                ),
                (
                    "duplicate_rdp_key_identical",
                    (
                        b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"admitted"}}\n\n'
                        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"done"},"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"done"}}\n\n'
                        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
                        b'data: [DONE]\n\n'
                    ),
                    "duplicate_json_key:rdp",
                ),
                (
                    "switched_choice_index_1",
                    (
                        b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"admitted"}}\n\n'
                        b'data: {"choices":[{"index":1,"delta":{"content":"extra"},"finish_reason":"stop"}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"done"}}\n\n'
                        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
                        b'data: [DONE]\n\n'
                    ),
                    "malformed_sse_choice_index",
                ),
                (
                    "multiple_choices_in_event",
                    (
                        b'data: {"choices":[{"index":0,"delta":{"content":"hi"},"finish_reason":null},{"index":1,"delta":{"content":"alt"},"finish_reason":null}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"admitted"}}\n\n'
                        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"done"}}\n\n'
                        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
                        b'data: [DONE]\n\n'
                    ),
                    "malformed_sse_multiple_choices",
                ),
                (
                    "invalid_utf8_byte_in_sse",
                    (
                        b'data: {"choices":[{"index":0,"delta":{"content":"hi\xff"},"finish_reason":null}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"admitted"}}\n\n'
                        b'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}],"rdp":{"lambda":1,"alias":true,"digest16":"0123456789abcdef","phase":"done"}}\n\n'
                        b'data: {"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":2,"prompt_tokens_details":{"cached_tokens":0}}}\n\n'
                        b'data: [DONE]\n\n'
                    ),
                    "malformed_sse_utf8",
                ),
            ]
            for label, payload, expected_err in raw_cases:
                with self.subTest(raw_case=label):
                    url_r, httpd = _serve_raw_sse(payload)
                    try:
                        res = bench_vs_upstream.stream_chat_completion(
                            url_r,
                            {"model": "rdp-a", "messages": [{"role": "user", "content": "hi"}], "temperature": 0.0, "max_tokens": 16},
                            pair_id=0,
                            require_rdp_done=True,
                        )
                        self.assertFalse(res["ok"], f"{label} must fail stream_ok: {res}")
                        self.assertGreater(res["malformed_sse_frames"], 0)
                        self.assertEqual(res["error"], expected_err)
                    finally:
                        httpd.shutdown()
                        httpd.server_close()
        finally:
            for s in servers:
                s.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
