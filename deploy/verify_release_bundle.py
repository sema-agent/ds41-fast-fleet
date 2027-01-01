#!/usr/bin/env python3
"""Release bundle verifier for ds41-fast-fleet (4-artifact bundle + SHA-256 + ELF exports + CLI + render roundtrip).

Verifies:
  1. Presence, non-zero size, executable permissions, and SHA-256 digests of release artifacts:
       - `ds41-serve` (front)
       - `deepseek-router` (router)
       - `dr-admin.py` (router control helper)
       - `libds41_fast.so` (CUDA/Blackwell shared library — required with `--require-all-four`)
  2. Structural ELF64 shared-object validation and native `dlopen`/`dlsym` symbol resolution on
     `libds41_fast.so`: valid header, target architecture (matching `ds41-serve` when ELF), bounded
     `PT_LOAD`/`PT_DYNAMIC` headers, and unambiguous exported `.dynsym` definitions for all 26
     mandatory `ds41_engine_*` FFI symbols (14 core + 6 production fleet + 4 RDP + 2 external-vision).
     (Offline bundle compatibility does NOT verify runtime `DS41_ABI_VERSION`, compiled capability
     bits, or CUDA/RoCE init; target-host startup + `ds_fleet.py verify` is the runtime gate.)
  3. Live CLI `--help`, `--print-host-credit-protocol == 2`, `deepseek-router --print-runtime-deps`,
     `deepseek-router --inspect-safety-store`, and `dr-admin.py` recovery/rollback CLI surface checks.
  4. Declarative config `validate` + `render` + `SHA256SUMS` roundtrip on shipped example manifests.
"""
from __future__ import annotations

import argparse
import ctypes
import errno
import fcntl
import hashlib
import json
import os
import pathlib
import platform
import re
import secrets
import stat
import struct
import subprocess
import sys
import tempfile
from typing import Any, Iterable

DEPLOY_DIR = pathlib.Path(__file__).resolve().parent
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

import ds_fleet  # noqa: E402
import fleet_contract as fc  # noqa: E402

CPU_ARTIFACTS = ("ds41-serve", "deepseek-router", "dr-admin.py")
ALL_FOUR_ARTIFACTS = ("ds41-serve", "libds41_fast.so", "deepseek-router", "dr-admin.py")
# Required advertised --help CLI surfaces matching front/src/main.rs:11400-11420 & router/src/main.rs:30-47
REQUIRED_SERVE_HELP_FLAGS: tuple[str, ...] = (
    "--rank", "--world-size", "--lib", "--pack", "--bind", "--allow-remote-bind", "--worker",
    "--peers", "--verbs", "--tokenizer", "--max-slots", "--api-key-file", "--admin-sock",
    "--load-hosts", "--maint-file", "--vision", "--no-vision", "--rdp", "--rdp-parts",
    "--print-host-credit-protocol", "--help",
)
REQUIRED_ROUTER_HELP_FLAGS: tuple[str, ...] = (
    "--data-host", "--data-port", "--admin-host", "--admin-port", "--lane-key-env",
    "--client-keys", "--cp-keys", "--allowed-worker-urls", "--workers-json", "--bootstrap-empty",
    "--state-path", "--require-existing-safety-store-id", "--inspect-safety-store",
    "--init-safety-store", "--mode", "--init-op-id", "--print-host-credit-protocol",
    "--print-runtime-deps", "--cost-routing-mode", "--max-body-mib", "--load-stale-secs",
    "--mem-low-hard-gib", "--mem-high-ok-gib", "--host-credit-shm", "--diag-capture-dir",
    "--diag-capture-ttl-hours", "--diag-capture-max-mib", "--diag-events-only", "--diag-sweep-once",
)
REQUIRED_DR_ADMIN_GLOBAL_FLAGS: tuple[str, ...] = (
    "--admin-url",
    "--cp-key-file",
    "--structured",
)
REQUIRED_DR_ADMIN_FLAGS: dict[str, tuple[str, ...]] = {
    "workers": ("--structured", "--check-rollback-safe", "--rollback-workers-json"),
    "metrics": ("--structured",),
    "drain-status": ("--structured",),
    "drain": ("--structured", "--owner", "--expected-generation", "--expected-run-id"),
    "drain-abort": ("--structured", "--owner", "--expected-generation", "--expected-run-id"),
    "undrain": ("--structured", "--owner", "--expected-generation", "--expected-run-id", "--force", "--migration-release", "--reconcile-release"),
    "refresh-drained-probes": ("--structured", "--owner", "--expected-generation", "--expected-run-id"),
    "admit-abort": ("--structured", "--admit-op-id", "--worker-id", "--expected-admit-gen", "--expected-run-id"),
    "admit-receipt": ("--structured", "--admit-op-id"),
    "delete-abort": ("--structured", "--worker-id", "--delete-op-id", "--expected-delete-gen", "--expected-run-id", "--expected-reg-gen"),
    "acquire-stop-fence": (
        "--structured", "--worker-id", "--endpoint", "--op-id", "--expected-fence-gen",
        "--transfer-from-endpoint", "--expected-source-fence-gen", "--expected-run-id",
        "--owner", "--expected-generation",
    ),
    "clear-stop-fence": ("--structured", "--op-id", "--endpoint", "--expected-fence-gen", "--expected-run-id", "--owner", "--expected-generation"),
    "check-coverage": ("--structured", "--body-json", "--body-file"),
    "commit-reconcile-freeze": ("--structured", "--body-json", "--body-file"),
    "ack-reconciled-membership": ("--structured", "--body-json", "--body-file"),
    "finalize-stop-fence": ("--structured", "--body-json", "--body-file"),
    "recover-quarantined-worker": ("--structured", "--body-json", "--body-file"),
    "add": ("--structured", "--hosts", "--verified-rdp-tiers", "--expected-run-id", "--admit-op-id", "--expected-admit-gen", "--clear-stop-fence-op-id"),
    "remove": (
        "--structured", "--force", "--owner", "--expected-generation", "--expected-run-id",
        "--expected-reg-gen", "--expected-url", "--delete-op-id", "--expected-delete-gen",
        "--hold-stop-fence", "--stop-fence-op-id",
    ),
    "rollback-precheck": (
        "--target-url", "--allowed-targets", "--client-key-file",
        "--tier0-wild-key-file", "--anthropic-nsfw-model",
        "--allow-model", "--deny-model", "--allowed-tier", "--denied-tier",
    ),
}
REQUIRED_DR_ADMIN_SUBCOMMANDS: tuple[str, ...] = tuple(REQUIRED_DR_ADMIN_FLAGS.keys())
CORE_ENGINE_EXPORTS: frozenset[str] = frozenset({
    "ds41_engine_create",
    "ds41_engine_destroy",
    "ds41_engine_info",
    "ds41_engine_submit",
    "ds41_engine_submit_vl",
    "ds41_engine_cancel",
    "ds41_engine_abort_all",
    "ds41_engine_step",
    "ds41_engine_health_generate",
    "ds41_engine_metrics",
})
# Production fleet telemetry & attestation exports required by front/src/ffi_prod.rs & deploy/ds_fleet.py verify
# (cluster memory credit v2, disk_tier/runtime stats, cluster release identity/verify, sched_switches, math_prov_sig).
PROD_FLEET_ENGINE_EXPORTS: frozenset[str] = frozenset({
    "ds41_engine_cluster_mem_v2",
    "ds41_engine_runtime_stats",
    "ds41_engine_cluster_identity",
    "ds41_engine_verify_cluster_release",
    "ds41_engine_sched_switches",
    "ds41_engine_math_prov_sig",
})
# RDP adapter exports required by front/src/ffi.rs:1038-1049,1584-1585 & front/src/main.rs:11734-11738 when rings.rdp.enabled=true.
RDP_ENGINE_EXPORTS: frozenset[str] = frozenset({
    "ds41_engine_rdp_info",
    "ds41_engine_submit_ex",
    "ds41_engine_submit_images_ex",
})
# External vision spool exports required by front/src/ffi.rs:1067-1090 when rings.vision.mode="external".
EXTERNAL_VISION_ENGINE_EXPORTS: frozenset[str] = frozenset({
    "ds41_engine_submit_images_ex",
    "ds41_engine_cancel_async",
    "ds41_engine_spool_acquire_batch",
    "ds41_engine_spool_commit_key",
    "ds41_engine_spool_abort_key",
    "ds41_engine_spool_wait_inflight",
    "ds41_engine_spool_release_batch",
    "ds41_engine_spool_stats",
})
REQUIRED_ENGINE_EXPORTS: frozenset[str] = (
    CORE_ENGINE_EXPORTS
    | PROD_FLEET_ENGINE_EXPORTS
    | RDP_ENGINE_EXPORTS
    | EXTERNAL_VISION_ENGINE_EXPORTS
)
CERTIFIED_ENGINE_MODES: tuple[str, ...] = ("core", "prod_fleet", "rdp", "external_vision")

ELF_MAGIC = b"\x7fELF"
ELFCLASS64 = 2
ELFDATA2LSB = 1
EV_CURRENT = 1
ET_DYN = 3
PT_LOAD = 1
PT_DYNAMIC = 2
PF_X = 1
DT_NULL = 0
DT_STRTAB = 5
DT_SYMTAB = 6
DT_STRSZ = 10
DT_SYMENT = 11
DT_VERSYM = 0x6FFFFFF0
SHT_PROGBITS = 1
SHT_STRTAB = 3
SHT_DYNSYM = 11
SHF_ALLOC = 0x2
SHF_EXECINSTR = 0x4
STB_GLOBAL = 1
STB_WEAK = 2
STT_FUNC = 2
STT_GNU_IFUNC = 10
STV_DEFAULT = 0
STV_PROTECTED = 3


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _host_elf_machine() -> int | None:
    if not sys.platform.startswith("linux"):
        return None
    m = platform.machine().lower()
    if m in ("aarch64", "arm64"):
        return 183
    if m in ("x86_64", "amd64"):
        return 62
    return None


def probe_native_shared_library(
    lib_path: pathlib.Path,
    exports: Iterable[str] = REQUIRED_ENGINE_EXPORTS,
    *,
    extra_lib_dirs: list[str] | None = None,
) -> tuple[bool, str | None]:
    """Run an isolated subprocess dlopen + dlsym probe matching front/src/ffi.rs symbol loading."""
    export_list = sorted(set(exports))
    want_syms_sha = hashlib.sha256(",".join(export_list).encode("utf-8")).hexdigest()
    code = (
        "import ctypes, hashlib, json, sys\n"
        "lib_path = sys.argv[1]\n"
        "syms = sys.argv[2:]\n"
        "lib = ctypes.CDLL(lib_path)\n"
        "missing = []\n"
        "resolved = []\n"
        "for s in syms:\n"
        "    try:\n"
        "        fn = getattr(lib, s)\n"
        "        if not fn:\n"
        "            missing.append(s)\n"
        "        else:\n"
        "            resolved.append(s)\n"
        "    except AttributeError:\n"
        "        missing.append(s)\n"
        "if missing:\n"
        "    sys.stderr.write('missing symbols: ' + ','.join(missing) + '\\n')\n"
        "    sys.exit(3)\n"
        "sym_sha = hashlib.sha256(','.join(resolved).encode('utf-8')).hexdigest()\n"
        "print(json.dumps({'loaded': True, 'symbols_resolved': len(resolved), 'symbols_sha256': sym_sha}))\n"
    )
    env = dict(os.environ)
    if extra_lib_dirs:
        dirs = [d for d in extra_lib_dirs if d and os.path.isdir(d)]
        if dirs:
            cur = env.get("LD_LIBRARY_PATH", "")
            env["LD_LIBRARY_PATH"] = ":".join(dirs + ([cur] if cur else []))
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code, str(lib_path.resolve()), *export_list],
            capture_output=True,
            text=True,
            env=env,
            timeout=15,
        )
    except Exception as exc:
        return False, f"native loader probe execution error: {exc}"
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()[:300]
        return False, f"dlopen/dlsym failed (rc={proc.returncode}): {detail}"
    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    if not lines:
        return False, "native loader probe exited 0 without emitting completion JSON record"
    try:
        doc = json.loads(lines[-1])
    except Exception as exc:
        return False, f"native loader probe emitted malformed completion JSON ({exc})"
    if not isinstance(doc, dict) or doc.get("loaded") is not True:
        return False, f"native loader probe completion record did not confirm loaded=true: {doc!r}"
    got_cnt = doc.get("symbols_resolved")
    if isinstance(got_cnt, bool) or not isinstance(got_cnt, int) or got_cnt != len(export_list):
        return False, f"native loader probe resolved {got_cnt!r} symbols != expected {len(export_list)}"
    if doc.get("symbols_sha256") != want_syms_sha:
        return False, "native loader probe symbols_sha256 digest mismatch"
    return True, None


def check_elf64_shared_object(
    lib_path: pathlib.Path,
    *,
    serve_path: pathlib.Path | None = None,
) -> tuple[bool, str | None, int | None]:
    """Validate ELF64 LE ET_DYN structure, PT_DYNAMIC, executable PT_LOAD backing, and callable FFI exports."""
    try:
        data = lib_path.read_bytes()
    except OSError as exc:
        return False, str(exc), None
    fsize = len(data)
    if fsize < 64:
        return False, "file shorter than 64-byte ELF64 header", None
    if data[:4] != ELF_MAGIC or data[4] != ELFCLASS64 or data[5] != ELFDATA2LSB or data[6] != EV_CURRENT:
        return False, "not a 64-bit little-endian ELF v1 file", None

    e_type, e_machine, e_ver, _e_entry, e_phoff, e_shoff, _e_flags, _e_ehsize, e_phentsize, e_phnum, e_shentsize, e_shnum, _e_shstrndx = (
        struct.unpack_from("<HHIQQQIHHHHHH", data, 16)
    )
    if e_ver != EV_CURRENT:
        return False, f"unexpected ELF e_version={e_ver}", None
    if e_type != ET_DYN:
        return False, f"unexpected ELF e_type={e_type} (expected ET_DYN={ET_DYN})", None
    if e_machine not in (62, 183):  # x86_64 or aarch64
        return False, f"unsupported ELF e_machine={e_machine}", None

    if serve_path is not None and serve_path.is_file():
        shdr = serve_path.read_bytes()[:24]
        if len(shdr) >= 20 and shdr[:4] == ELF_MAGIC and shdr[4] == ELFCLASS64 and shdr[5] == ELFDATA2LSB:
            serve_machine = struct.unpack_from("<H", shdr, 18)[0]
            if serve_machine != e_machine:
                return False, f"architecture mismatch: libds41_fast.so e_machine={e_machine} != ds41-serve e_machine={serve_machine}", e_machine

    # Verify program header table, file-backed & executable PT_LOAD segments, and unambiguous PT_DYNAMIC segment
    if e_phoff == 0 or e_phentsize < 56 or e_phnum == 0 or e_phoff + e_phentsize * e_phnum > fsize:
        return False, "invalid or out-of-bounds ELF64 program header table", e_machine
    all_loads: list[tuple[int, int, int, int, int]] = []  # (p_vaddr, p_filesz, p_memsz, p_offset, p_flags)
    exec_loads: list[tuple[int, int, int]] = []  # (p_vaddr, p_filesz, p_offset)
    dyn_segs: list[tuple[int, int, int]] = []  # (p_vaddr, p_offset, p_filesz)
    for i in range(e_phnum):
        p_type, p_flags, p_offset, p_vaddr, _p_paddr, p_filesz, p_memsz, _p_align = struct.unpack_from(
            "<IIQQQQQQ", data, e_phoff + i * e_phentsize
        )
        if p_type == PT_LOAD:
            if p_offset + p_filesz > fsize or p_memsz < p_filesz:
                return False, f"PT_LOAD segment {i} out of file bounds or memsz < filesz", e_machine
            if p_memsz > 0:
                all_loads.append((p_vaddr, p_filesz, p_memsz, p_offset, p_flags))
            if (p_flags & PF_X) and p_filesz > 0:
                exec_loads.append((p_vaddr, p_filesz, p_offset))
        elif p_type == PT_DYNAMIC:
            if p_filesz < 16 or p_memsz < p_filesz or p_offset + p_filesz > fsize:
                return False, f"PT_DYNAMIC segment {i} invalid or out of file bounds", e_machine
            dyn_segs.append((p_vaddr, p_offset, p_filesz))
    if not exec_loads:
        return False, "ELF64 shared object has zero executable (PF_X) PT_LOAD segments", e_machine
    if len(dyn_segs) != 1:
        return False, f"ELF64 shared object expected exactly 1 PT_DYNAMIC segment, found {len(dyn_segs)}", e_machine

    def vaddr_to_file_offset(vaddr: int, span: int, *, require_exec: bool = False) -> int | None:
        """Translate [vaddr, vaddr+span) through PT_LOAD; reject ANY partial, non-exec (when required), or conflicting overlapping load segment."""
        if span <= 0:
            return None
        req_end = vaddr + span
        mapped_off: int | None = None
        for pv, pfsz, pmsz, poff, pf in all_loads:
            seg_end = pv + pmsz
            # Does this PT_LOAD (including any zero-filled memory tail) intersect [vaddr, req_end)?
            if vaddr < seg_end and pv < req_end:
                if require_exec and not (pf & PF_X):
                    return None
                # Every intersecting PT_LOAD MUST fully back the entire requested span at the exact same file offset!
                if not (pv <= vaddr and req_end <= pv + pfsz):
                    return None
                cand_off = poff + (vaddr - pv)
                if mapped_off is not None and mapped_off != cand_off:
                    return None
                mapped_off = cand_off
        return mapped_off

    # Verify PT_DYNAMIC runtime virtual address maps unambiguously through PT_LOAD to the exact inspected p_offset!
    dyn_vaddr, dyn_off, dyn_sz = dyn_segs[0]
    mapped_dyn_off = vaddr_to_file_offset(dyn_vaddr, dyn_sz)
    if mapped_dyn_off != dyn_off:
        return (
            False,
            f"PT_DYNAMIC p_vaddr=0x{dyn_vaddr:x} maps to file offset {mapped_dyn_off!r} != p_offset=0x{dyn_off:x}",
            e_machine,
        )

    # Verify PT_DYNAMIC exposes DT_SYMTAB, DT_STRTAB, DT_STRSZ (>0), DT_SYMENT (==24) AND resolve through PT_LOAD!
    dyn_off, dyn_sz = dyn_segs[0][1], dyn_segs[0][2]
    dyn_tags: dict[int, int] = {}
    for pos in range(dyn_off, dyn_off + dyn_sz - 15, 16):
        d_tag, d_val = struct.unpack_from("<qQ", data, pos)
        if d_tag == DT_NULL:
            break
        dyn_tags[d_tag] = d_val
    for req_tag, tag_name in ((DT_SYMTAB, "DT_SYMTAB"), (DT_STRTAB, "DT_STRTAB"), (DT_STRSZ, "DT_STRSZ"), (DT_SYMENT, "DT_SYMENT")):
        if req_tag not in dyn_tags:
            return False, f"PT_DYNAMIC missing required {tag_name} entry", e_machine
    if dyn_tags[DT_STRSZ] == 0 or dyn_tags[DT_SYMENT] != 24:
        return False, f"PT_DYNAMIC invalid DT_STRSZ={dyn_tags[DT_STRSZ]} or DT_SYMENT={dyn_tags[DT_SYMENT]} (expected 24)", e_machine
    dyn_strtab_off = vaddr_to_file_offset(dyn_tags[DT_STRTAB], dyn_tags[DT_STRSZ])
    if dyn_strtab_off is None or dyn_strtab_off + dyn_tags[DT_STRSZ] > fsize:
        return False, "PT_DYNAMIC DT_STRTAB does not map unambiguously inside a file-backed PT_LOAD segment", e_machine
    dyn_symtab_off = vaddr_to_file_offset(dyn_tags[DT_SYMTAB], 24)
    if dyn_symtab_off is None:
        return False, "PT_DYNAMIC DT_SYMTAB does not map unambiguously inside a file-backed PT_LOAD segment", e_machine

    # Verify section header table & SHT_DYNSYM strictly matching loader-visible DT_SYMTAB / DT_STRTAB!
    if e_shoff == 0 or e_shentsize < 64 or e_shnum == 0 or e_shoff + e_shentsize * e_shnum > fsize:
        return False, "invalid or out-of-bounds ELF64 section header table", e_machine
    sections: list[tuple[int, int, int, int, int, int, int]] = []
    for i in range(e_shnum):
        _sh_name, sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, _sh_info, _sh_align, sh_entsize = struct.unpack_from(
            "<IIQQQQIIQQ", data, e_shoff + i * e_shentsize
        )
        sections.append((sh_type, sh_flags, sh_addr, sh_offset, sh_size, sh_link, sh_entsize))

    matched_loader_dynsym = False
    required_by_bytes: dict[bytes, str] = {s.encode("ascii"): s for s in REQUIRED_ENGINE_EXPORTS}
    seen_required: dict[str, list[bool]] = {}
    for sh_type, _sh_flags, _sh_addr, sh_offset, sh_size, sh_link, sh_entsize in sections:
        if sh_type != SHT_DYNSYM:
            continue
        if sh_entsize != 24 or sh_size == 0 or (sh_size % 24) != 0 or sh_offset + sh_size > fsize or sh_link >= len(sections):
            return False, "malformed SHT_DYNSYM section (expected exact 24-byte Elf64_Sym entries)", e_machine
        if sh_offset != dyn_symtab_off or sh_entsize != dyn_tags[DT_SYMENT]:
            continue
        if matched_loader_dynsym:
            return False, "multiple SHT_DYNSYM sections match PT_DYNAMIC DT_SYMTAB", e_machine
        if vaddr_to_file_offset(dyn_tags[DT_SYMTAB], sh_size) != sh_offset:
            return False, "SHT_DYNSYM exceeds PT_LOAD mapping of DT_SYMTAB", e_machine
        str_type, _str_flags, _str_addr, str_off, str_size, _, _ = sections[sh_link]
        if str_type != SHT_STRTAB or str_off != dyn_strtab_off or str_size != dyn_tags[DT_STRSZ] or str_off + str_size > fsize:
            return False, "SHT_DYNSYM linked string table does not match PT_DYNAMIC DT_STRTAB/DT_STRSZ", e_machine
        num_syms = sh_size // 24
        versym_off: int | None = None
        if DT_VERSYM in dyn_tags:
            versym_off = vaddr_to_file_offset(dyn_tags[DT_VERSYM], num_syms * 2)
            if versym_off is None or versym_off + num_syms * 2 > fsize:
                return False, "PT_DYNAMIC DT_VERSYM does not map unambiguously inside a file-backed PT_LOAD segment", e_machine
        matched_loader_dynsym = True
        strtab = data[str_off : str_off + str_size]
        for sym_idx in range(1, num_syms):
            pos = sh_offset + sym_idx * sh_entsize
            st_name, st_info, st_other, st_shndx, st_val, st_size = struct.unpack_from("<IBBHQQ", data, pos)
            if st_name == 0:
                continue
            if st_name >= len(strtab):
                return False, f"SHT_DYNSYM symbol {sym_idx} st_name=0x{st_name:x} out of DT_STRTAB bounds", e_machine
            end = strtab.find(b"\x00", st_name)
            if end < 0:
                return False, f"SHT_DYNSYM symbol {sym_idx} name is not NUL-terminated in DT_STRTAB", e_machine
            raw_name = strtab[st_name:end]
            sym = required_by_bytes.get(raw_name)
            if sym is None:
                continue
            bind = st_info >> 4
            sym_type = st_info & 0xF
            vis = st_other & 0x3
            # Zero-sized function symbols (st_size == 0) are explicitly rejected: every compiled C/CUDA/Rust
            # FFI export has positive machine-code size and must be fully backed across its entire declared span.
            sym_ok = (
                (1 <= st_shndx < len(sections))
                and bind in (STB_GLOBAL, STB_WEAK)
                and sym_type == STT_FUNC
                and vis == STV_DEFAULT
                and st_size > 0
            )
            if sym_ok and versym_off is not None:
                # Reject local (0) or hidden non-default (bit 0x8000) GNU symbol versions!
                v_ent = struct.unpack_from("<H", data, versym_off + sym_idx * 2)[0]
                if v_ent == 0 or (v_ent & 0x8000) != 0:
                    sym_ok = False
            if sym_ok:
                t_type, t_flags, t_addr, t_off, t_sz, _, _ = sections[st_shndx]
                if (
                    t_type != SHT_PROGBITS
                    or (t_flags & (SHF_ALLOC | SHF_EXECINSTR)) != (SHF_ALLOC | SHF_EXECINSTR)
                    or t_sz == 0
                    or t_off + t_sz > fsize
                    or not (t_addr <= st_val and st_val + st_size <= t_addr + t_sz)
                ):
                    sym_ok = False
                else:
                    sec_sym_off = t_off + (st_val - t_addr)
                    if vaddr_to_file_offset(st_val, st_size, require_exec=True) != sec_sym_off:
                        sym_ok = False
            seen_required.setdefault(sym, []).append(sym_ok)

    if not matched_loader_dynsym:
        return False, "no SHT_DYNSYM section matches PT_DYNAMIC DT_SYMTAB/DT_STRTAB loader tables", e_machine

    dups = sorted(s for s, oks in seen_required.items() if len(oks) > 1)
    if dups:
        return False, f"libds41_fast.so has ambiguous/duplicate dynamic symbol definitions for required FFI exports: {dups}", e_machine

    missing = sorted(s for s in REQUIRED_ENGINE_EXPORTS if len(seen_required.get(s, ())) != 1 or not seen_required[s][0])
    if missing:
        return False, f"libds41_fast.so missing or invalid STT_FUNC/STV_DEFAULT FFI exports: {missing}", e_machine
    return True, None, e_machine


def _has_exact_cli_flag(help_text: str, flag: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9_-]){re.escape(flag)}(?![A-Za-z0-9_-])", help_text))


def _snapshot_and_hash_artifact(src: pathlib.Path, dst: pathlib.Path | None, *, require_exec: bool) -> tuple[int, int, int, str]:
    try:
        lst = os.lstat(src)
    except FileNotFoundError as exc:
        raise ValueError(f"missing required release artifact: {src}") from exc
    if stat.S_ISLNK(lst.st_mode):
        raise ValueError(f"refusing symlink release artifact: {src}")
    if not stat.S_ISREG(lst.st_mode):
        raise ValueError(f"release artifact is not a regular file: {src}")
    if require_exec and not os.access(src, os.X_OK):
        raise ValueError(f"binary artifact is not executable: {src}")
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(src, flags)
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode) or (fst.st_dev, fst.st_ino) != (lst.st_dev, lst.st_ino):
            raise ValueError(f"release artifact replaced while opening: {src}")
        if fst.st_size <= 0:
            raise ValueError(f"empty release artifact: {src}")
        h = hashlib.sha256()
        total = 0
        out_f = None
        if dst is not None:
            out_fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o700 if require_exec else 0o600)
            out_f = os.fdopen(out_fd, "wb")
        try:
            with os.fdopen(fd, "rb", closefd=False) as inf:
                for chunk in iter(lambda: inf.read(1 << 20), b""):
                    h.update(chunk)
                    total += len(chunk)
                    if out_f is not None:
                        out_f.write(chunk)
        finally:
            if out_f is not None:
                out_f.close()
        if total != fst.st_size or total <= 0:
            raise ValueError(f"release artifact size changed while hashing: {src}")
        return (fst.st_dev, fst.st_ino, total, h.hexdigest())
    finally:
        os.close(fd)


def _validate_inspect_safety_store_schema(
    doc: Any,
    *,
    expect_db_exists: bool,
    expected_db_path: pathlib.Path,
    expected_safety_store_id: str | None = None,
    expected_init_op_id: str | None = None,
) -> None:
    """Validate complete --inspect-safety-store JSON schema emitted by router/src/store.rs:13501-13530."""
    if not isinstance(doc, dict):
        raise ValueError(f"--inspect-safety-store output is not a JSON object: {type(doc).__name__}")
    req_bools = (
        ("db_exists", expect_db_exists),
        ("safety_store_persistent", expect_db_exists),
        ("store_lock_uncontested", expect_db_exists),
        ("active_run", False),
        ("unattributable_legacy_safety", False),
        ("causal_unattributable_corrupt", False),
        ("effective_unclean_crash", False),
        ("has_any_legacy_json_or_sidecar", False),
    )
    for bk, want_b in req_bools:
        if bk not in doc or not isinstance(doc[bk], bool) or doc[bk] is not want_b:
            raise ValueError(
                f"--inspect-safety-store field {bk!r}={doc.get(bk)!r} != expected boolean {want_b!r}"
            )
    for ik in ("unclean_crash_epoch", "unclean_coverage_reconciled_epoch"):
        iv = doc.get(ik)
        if ik not in doc or isinstance(iv, bool) or not isinstance(iv, int) or iv != 0:
            raise ValueError(
                f"--inspect-safety-store field {ik!r}={iv!r} != expected integer 0"
            )
    req_lists = (
        "legacy_json_candidates",
        "prior_migrated_archives",
        "dirty_or_reset_sidecars",
        "foreign_db_files",
        "corrupt_causal_fence_urls",
        "active_causal_fence_urls",
        "active_stop_fences",
        "pending_admit_records",
        "admission_state_violations",
        "records",
    )
    for lk in req_lists:
        if lk not in doc or not isinstance(doc[lk], list) or len(doc[lk]) != 0:
            raise ValueError(f"--inspect-safety-store field {lk!r} must be an empty list on a fresh probe store")
    want_resolved = str(expected_db_path.resolve())
    if not isinstance(doc.get("resolved_db_path"), str) or doc["resolved_db_path"] != want_resolved:
        raise ValueError(
            f"--inspect-safety-store resolved_db_path={doc.get('resolved_db_path')!r} != expected {want_resolved!r}"
        )
    if not isinstance(doc.get("resolved_legacy_json_path"), str) or not doc["resolved_legacy_json_path"]:
        raise ValueError("--inspect-safety-store missing non-empty string resolved_legacy_json_path")
    if expect_db_exists:
        ssid = doc.get("safety_store_id")
        if not isinstance(ssid, str) or not fc.HEX_32_RE.match(ssid):
            raise ValueError(f"--inspect-safety-store populated DB missing valid 32-hex safety_store_id ({ssid!r})")
        if expected_safety_store_id is not None and ssid != expected_safety_store_id:
            raise ValueError(
                f"--inspect-safety-store safety_store_id={ssid!r} != init safety_store_id={expected_safety_store_id!r}"
            )
        if expected_init_op_id is not None and doc.get("store_init_op_id") != expected_init_op_id:
            raise ValueError(
                f"--inspect-safety-store store_init_op_id={doc.get('store_init_op_id')!r} != expected {expected_init_op_id!r}"
            )
        if not isinstance(doc.get("resolved_db_realpath"), str) or doc["resolved_db_realpath"] != want_resolved:
            raise ValueError(
                f"--inspect-safety-store populated DB resolved_db_realpath={doc.get('resolved_db_realpath')!r} != {want_resolved!r}"
            )
    else:
        for nk in ("safety_store_id", "store_init_op_id", "resolved_db_realpath"):
            if nk not in doc or doc[nk] is not None:
                raise ValueError(f"--inspect-safety-store absent DB expected {nk}=null, got {doc.get(nk)!r}")


def _validate_init_safety_store_output(
    doc: Any,
    *,
    expected_db_path: pathlib.Path,
    expected_init_op_id: str,
    expect_created: bool = True,
    expected_safety_store_id: str | None = None,
) -> str:
    """Validate --init-safety-store JSON output (router/src/store.rs:11400-11407) and return safety_store_id."""
    if not isinstance(doc, dict):
        raise ValueError(f"--init-safety-store output is not a JSON object: {type(doc).__name__}")
    want_resolved = str(expected_db_path.resolve())
    if doc.get("created") is not expect_created:
        raise ValueError(f"--init-safety-store created={doc.get('created')!r} != {expect_created!r}")
    if doc.get("store_init_op_id") != expected_init_op_id:
        raise ValueError(f"--init-safety-store store_init_op_id={doc.get('store_init_op_id')!r} != {expected_init_op_id!r}")
    if doc.get("resolved_db_path") != want_resolved or doc.get("resolved_db_realpath") != want_resolved:
        raise ValueError(
            f"--init-safety-store path mismatch: path={doc.get('resolved_db_path')!r} realpath={doc.get('resolved_db_realpath')!r} want={want_resolved!r}"
        )
    ssid = doc.get("safety_store_id")
    if not isinstance(ssid, str) or not fc.HEX_32_RE.match(ssid):
        raise ValueError(f"--init-safety-store missing valid 32-hex safety_store_id ({ssid!r})")
    if expected_safety_store_id is not None and ssid != expected_safety_store_id:
        raise ValueError(
            f"--init-safety-store replay safety_store_id={ssid!r} != original {expected_safety_store_id!r}"
        )
    return ssid


def verify_bundle(
    artifacts_dir: pathlib.Path,
    *,
    require_all_four: bool = True,
    manifest_path: pathlib.Path | None = None,
    check_help: bool = True,
    offline_skip_exec: bool = False,
    allow_cross_platform_structural: bool = False,
) -> dict[str, Any]:
    artifacts_dir = pathlib.Path(artifacts_dir).resolve()
    required = ALL_FOUR_ARTIFACTS if require_all_four else CPU_ARTIFACTS
    digests: dict[str, str] = {}
    sizes: dict[str, int] = {}
    identities: dict[str, tuple[int, int, int, str]] = {}

    with tempfile.TemporaryDirectory(prefix="ds41-bundle-snap-") as snap_td:
        os.chmod(snap_td, 0o700)
        snap_dir = pathlib.Path(snap_td)
        for name in required:
            p = artifacts_dir / name
            req_exec = name in ("ds41-serve", "deepseek-router")
            dev, ino, sz, dig = _snapshot_and_hash_artifact(p, snap_dir / name, require_exec=req_exec)
            identities[name] = (dev, ino, sz, dig)
            digests[name] = dig
            sizes[name] = sz

        if manifest_path is not None:
            if not manifest_path.is_file():
                raise ValueError(f"bundle manifest not found: {manifest_path}")
            mdoc = json.loads(manifest_path.read_text(encoding="utf-8"))
            if require_all_four and (
                mdoc.get("manifest_kind") == "cpu_only_partial"
                or mdoc.get("mode") == "cpu_only"
                or ("manifest_kind" in mdoc and mdoc.get("manifest_kind") != "full_four_artifact")
            ):
                raise ValueError(
                    "refusing non-full manifest for 4-artifact bundle verification (--require-all-four)"
                )
            if (not require_all_four) and "manifest_kind" in mdoc and mdoc.get("manifest_kind") not in (
                "cpu_only_partial",
                "full_four_artifact",
            ):
                raise ValueError(f"unsupported manifest_kind {mdoc.get('manifest_kind')!r}")
            arts = mdoc.get("artifacts")
            if not isinstance(arts, dict):
                raise ValueError("bundle manifest missing 'artifacts' object")
            for name in required:
                entry = arts.get(name)
                want_sha = entry.get("sha256") if isinstance(entry, dict) else entry
                if not isinstance(want_sha, str) or not fc.HEX_64_RE.match(want_sha):
                    raise ValueError(f"bundle manifest missing valid sha256 for {name!r}")
                if want_sha != digests[name]:
                    raise ValueError(f"sha256 mismatch for {name!r}: bundle={digests[name]} != manifest={want_sha}")

        observed_protocols: dict[str, int] = {}
        help_surface_verified = False
        dr_admin_ok = False
        cli_compat_ok = False
        if not offline_skip_exec:
            if check_help:
                for name, req_help_flags in (
                    ("ds41-serve", REQUIRED_SERVE_HELP_FLAGS),
                    ("deepseek-router", REQUIRED_ROUTER_HELP_FLAGS),
                ):
                    p = subprocess.run([str(snap_dir / name), "--help"], capture_output=True, text=True, timeout=15)
                    if p.returncode != 0:
                        raise ValueError(f"{name} --help failed (rc={p.returncode}): {p.stderr.strip()[:200]}")
                    help_out = p.stdout + "\n" + p.stderr
                    missing_h = [fl for fl in req_help_flags if not _has_exact_cli_flag(help_out, fl)]
                    if missing_h:
                        raise ValueError(f"{name} --help missing required launch flag(s): {missing_h}")
                help_surface_verified = True

            dr = snap_dir / "dr-admin.py"
            p_dr = subprocess.run([sys.executable, str(dr), "--help"], capture_output=True, text=True, timeout=15)
            if p_dr.returncode != 0:
                raise ValueError(f"dr-admin.py --help failed (rc={p_dr.returncode})")
            for gflag in REQUIRED_DR_ADMIN_GLOBAL_FLAGS:
                if not _has_exact_cli_flag(p_dr.stdout, gflag):
                    raise ValueError(f"dr-admin.py --help missing required global option {gflag!r}")
            for subcmd, req_flags in REQUIRED_DR_ADMIN_FLAGS.items():
                p_sub = subprocess.run([sys.executable, str(dr), subcmd, "--help"], capture_output=True, text=True, timeout=15)
                if p_sub.returncode != 0:
                    raise ValueError(f"dr-admin.py missing required subcommand {subcmd!r}")
                for flag in req_flags:
                    if not _has_exact_cli_flag(p_sub.stdout, flag):
                        raise ValueError(f"dr-admin.py {subcmd} --help missing required flag {flag!r}")
            dr_admin_ok = True

            for name in ("ds41-serve", "deepseek-router"):
                p_hc = subprocess.run(
                    [str(snap_dir / name), "--print-host-credit-protocol"],
                    capture_output=True, text=True, timeout=15,
                )
                if p_hc.returncode != 0:
                    raise ValueError(f"{name} --print-host-credit-protocol failed (rc={p_hc.returncode})")
                observed_protocols[name] = fc.validate_host_credit_protocol_output(p_hc.stdout, binary_name=name)

            p_rd = subprocess.run([str(snap_dir / "deepseek-router"), "--print-runtime-deps"], capture_output=True, text=True, timeout=15)
            if p_rd.returncode != 0:
                raise ValueError(f"deepseek-router --print-runtime-deps failed (rc={p_rd.returncode})")

            # Side-effect-free rendered launch-argument compatibility checks on BOTH deepseek-router and ds41-serve!
            reg_compat = ds_fleet.load_registry()
            multi_cfg = ds_fleet.load_and_validate_config(DEPLOY_DIR / "multi-ring.toml.example", reg_compat)
            dummy_ssid = "a" * 32
            r_bin = str(snap_dir / "deepseek-router")
            # 1. deepseek-router runs parse_cli(&argv) BEFORE checking --help (router/src/main.rs:419-429):
            #    verify BOTH normal and --bootstrap-empty + diag-capture rendered args parse cleanly with exit 0!
            diag_cfg = json.loads(json.dumps(multi_cfg))
            diag_cfg["router"]["diag_capture_dir"] = "/var/log/ds41-diag"
            diag_cfg["router"]["diag_capture_ttl_hours"] = 24
            diag_cfg["router"]["diag_capture_max_mib"] = 512
            for r_variant, r_args in (
                ("standard", ds_fleet.build_router_args(multi_cfg, bootstrap_empty=False, safety_store_id=dummy_ssid)[1:]),
                ("bootstrap_diag", ds_fleet.build_router_args(diag_cfg, bootstrap_empty=True, safety_store_id=dummy_ssid)[1:]),
                (
                    "init_safety_store",
                    [
                        "--init-safety-store", "/tmp/probe-init.db",
                        "--mode", "create-fresh",
                        "--init-op-id", "00000000-0000-4000-8000-000000000000",
                    ],
                ),
                (
                    "diag_sweep_once",
                    [
                        "--diag-capture-dir", "/var/log/ds41-diag",
                        "--diag-capture-ttl-hours", "24",
                        "--diag-sweep-once",
                    ],
                ),
            ):
                p_rc = subprocess.run([r_bin, *r_args, "--help"], capture_output=True, text=True, timeout=15)
                if p_rc.returncode != 0:
                    raise ValueError(
                        f"deepseek-router rejected rendered '{r_variant}' launch arguments (rc={p_rc.returncode}): "
                        f"{(p_rc.stderr or p_rc.stdout).strip()[:250]}"
                    )
            p_rbad = subprocess.run([r_bin, "--ds41-unknown-compat-sentinel-flag", "--help"], capture_output=True, text=True, timeout=15)
            if p_rbad.returncode == 0:
                raise ValueError("deepseek-router failed negative CLI validation probe (accepted unknown sentinel flag with --help)")

            with tempfile.TemporaryDirectory(prefix="ds41-inspect-") as td:
                probe_db = pathlib.Path(td).resolve() / "probe-state.db"
                probe_init_op = "00000000-0000-4000-8000-000000000000"
                # 1. Inspect absent safety store and validate complete empty-store schema (router/src/store.rs:13501-13530)
                p_in_empty = subprocess.run(
                    [r_bin, "--inspect-safety-store", str(probe_db)],
                    capture_output=True, text=True, timeout=15,
                )
                if p_in_empty.returncode != 0:
                    raise ValueError(f"deepseek-router --inspect-safety-store (empty) failed (rc={p_in_empty.returncode})")
                _validate_inspect_safety_store_schema(
                    json.loads(p_in_empty.stdout),
                    expect_db_exists=False,
                    expected_db_path=probe_db,
                )
                # 2. Initialize fresh safety store in isolated temp dir and verify persisted identity + populated schema!
                p_init = subprocess.run(
                    [
                        r_bin,
                        "--init-safety-store", str(probe_db),
                        "--mode", "create-fresh",
                        "--init-op-id", probe_init_op,
                    ],
                    capture_output=True, text=True, timeout=15,
                )
                if p_init.returncode != 0:
                    raise ValueError(f"deepseek-router --init-safety-store failed (rc={p_init.returncode})")
                init_ssid = _validate_init_safety_store_output(
                    json.loads(p_init.stdout),
                    expected_db_path=probe_db,
                    expected_init_op_id=probe_init_op,
                    expect_created=True,
                )
                p_in_pop = subprocess.run(
                    [r_bin, "--inspect-safety-store", str(probe_db)],
                    capture_output=True, text=True, timeout=15,
                )
                if p_in_pop.returncode != 0:
                    raise ValueError(f"deepseek-router --inspect-safety-store (populated) failed (rc={p_in_pop.returncode})")
                _validate_inspect_safety_store_schema(
                    json.loads(p_in_pop.stdout),
                    expect_db_exists=True,
                    expected_db_path=probe_db,
                    expected_safety_store_id=init_ssid,
                    expected_init_op_id=probe_init_op,
                )
                # 3. Verify idempotent replay with the SAME --init-op-id returns created=false & unchanged identity
                #    (router/src/store.rs:11166-11189, 11388-11407)!
                p_replay = subprocess.run(
                    [
                        r_bin,
                        "--init-safety-store", str(probe_db),
                        "--mode", "create-fresh",
                        "--init-op-id", probe_init_op,
                    ],
                    capture_output=True, text=True, timeout=15,
                )
                if p_replay.returncode != 0:
                    raise ValueError(f"deepseek-router --init-safety-store idempotent replay failed (rc={p_replay.returncode})")
                _validate_init_safety_store_output(
                    json.loads(p_replay.stdout),
                    expected_db_path=probe_db,
                    expected_init_op_id=probe_init_op,
                    expect_created=False,
                    expected_safety_store_id=init_ssid,
                )
                # 4. Verify a DIFFERENT --init-op-id against the existing store FAILS CLOSED without mutating identity!
                foreign_init_op = "00000000-0000-4000-8000-000000000001"
                p_foreign = subprocess.run(
                    [
                        r_bin,
                        "--init-safety-store", str(probe_db),
                        "--mode", "create-fresh",
                        "--init-op-id", foreign_init_op,
                    ],
                    capture_output=True, text=True, timeout=15,
                )
                if p_foreign.returncode != 78 or "existing_or_legacy_router_state_refused" not in (p_foreign.stderr + p_foreign.stdout):
                    raise ValueError(
                        f"deepseek-router --init-safety-store foreign --init-op-id expected rc=78 + "
                        f"existing_or_legacy_router_state_refused, got rc={p_foreign.returncode}"
                    )
                p_in_after = subprocess.run(
                    [r_bin, "--inspect-safety-store", str(probe_db)],
                    capture_output=True, text=True, timeout=15,
                )
                if p_in_after.returncode != 0:
                    raise ValueError(
                        f"deepseek-router --inspect-safety-store (post-refusal) failed (rc={p_in_after.returncode})"
                    )
                _validate_inspect_safety_store_schema(
                    json.loads(p_in_after.stdout),
                    expect_db_exists=True,
                    expected_db_path=probe_db,
                    expected_safety_store_id=init_ssid,
                    expected_init_op_id=probe_init_op,
                )

            # 2. ds41-serve parses xs_contract::split_args + parse_cli_args BEFORE check_bind_addr_allowed
            #    (front/src/main.rs:11645-11655), exiting 78 mentioning '--allow-remote-bind' with ZERO I/O side effects!
            #    Worker ranks (front/src/main.rs:681-684) parse all worker flags including --worker BEFORE rejecting
            #    DS41_START_HELD=1 with exit 78 mentioning 'only valid on serving rank 0' with ZERO I/O side effects!
            s_bin = str(snap_dir / "ds41-serve")
            probe_ring = json.loads(json.dumps(multi_cfg["rings"][0]))
            probe_ring["allow_remote_bind"] = False
            probe_ring["rdp"] = {"enabled": True, "pack_path": "/nonexistent/rdp.dsrdp", "parts": "attn", "verified_tiers": [0.0, 1.0]}
            probe_specs = ds_fleet.build_launch_specs(multi_cfg, probe_ring, "v1.0.0", reg_compat)
            r0_args = [a for a in probe_specs[0]["argv"][1:] if a != "--allow-remote-bind"]
            s_env = dict(os.environ)
            s_env["DS41_HOST_CREDIT_SHM"] = "0"
            s_env.pop("DS41_START_HELD", None)
            p_sc = subprocess.run([s_bin, *r0_args], capture_output=True, text=True, env=s_env, timeout=15)
            sc_out = (p_sc.stderr + "\n" + p_sc.stdout).strip()
            if p_sc.returncode != 78 or "--allow-remote-bind" not in sc_out:
                raise ValueError(
                    f"ds41-serve failed side-effect-free rendered rank-0 launch-arg compatibility probe "
                    f"(expected rc=78 with --allow-remote-bind, got rc={p_sc.returncode}: {sc_out[:250]})"
                )
            # Rank 0 WITH --allow-remote-bind KEPT (removing ONLY --api-key-file): verifies --allow-remote-bind is BOTH
            # parsed AND functionally enables non-loopback bind before xs_contract::startup exits 78 mentioning '--api-key-file'
            # (front/src/main.rs:11652-11657, front/src/xs_contract.rs:517-520) with ZERO I/O side effects!
            arb_ring = json.loads(json.dumps(probe_ring))
            arb_ring["allow_remote_bind"] = True
            arb_specs = ds_fleet.build_launch_specs(multi_cfg, arb_ring, "v1.0.0", reg_compat)
            raw_arb = list(arb_specs[0]["argv"][1:])
            r0_arb_args: list[str] = []
            ai = 0
            while ai < len(raw_arb):
                if raw_arb[ai] == "--api-key-file":
                    ai += 2
                    continue
                r0_arb_args.append(raw_arb[ai])
                ai += 1
            p_sarb = subprocess.run([s_bin, *r0_arb_args], capture_output=True, text=True, env=s_env, timeout=15)
            sarb_out = (p_sarb.stderr + "\n" + p_sarb.stdout).strip()
            if p_sarb.returncode != 78 or "--api-key-file" not in sarb_out or "--allow-remote-bind" in sarb_out:
                raise ValueError(
                    f"ds41-serve failed side-effect-free --allow-remote-bind launch-arg compatibility probe "
                    f"(expected rc=78 mentioning '--api-key-file' without '--allow-remote-bind', got rc={p_sarb.returncode}: {sarb_out[:250]})"
                )
            # Rank 0 --no-vision variant
            novis_ring = json.loads(json.dumps(probe_ring))
            novis_ring["vision"] = {"mode": "off"}
            novis_specs = ds_fleet.build_launch_specs(multi_cfg, novis_ring, "v1.0.0", reg_compat)
            r0_novis_args = [a for a in novis_specs[0]["argv"][1:] if a != "--allow-remote-bind"]
            p_snv = subprocess.run([s_bin, *r0_novis_args], capture_output=True, text=True, env=s_env, timeout=15)
            snv_out = (p_snv.stderr + "\n" + p_snv.stdout).strip()
            if p_snv.returncode != 78 or "--allow-remote-bind" not in snv_out:
                raise ValueError(
                    f"ds41-serve failed side-effect-free rendered --no-vision launch-arg compatibility probe "
                    f"(expected rc=78 with --allow-remote-bind, got rc={p_snv.returncode}: {snv_out[:250]})"
                )
            # Full rendered rank-1 worker spec + semantic rank-0 --worker check (DS41_START_HELD=1 -> exit 78 before any I/O!)
            w_env = dict(s_env)
            w_env["DS41_START_HELD"] = "1"
            r1_args = list(probe_specs[1]["argv"][1:])
            for w_label, w_argv in (
                ("worker_rank1", r1_args),
                ("worker_flag_semantics", ["--rank", "0", "--world-size", "4", "--worker"]),
            ):
                p_sw = subprocess.run([s_bin, *w_argv], capture_output=True, text=True, env=w_env, timeout=15)
                sw_out = (p_sw.stderr + "\n" + p_sw.stdout).strip()
                if p_sw.returncode != 78 or "only valid on serving rank 0" not in sw_out:
                    raise ValueError(
                        f"ds41-serve failed side-effect-free '{w_label}' launch-arg compatibility probe "
                        f"(expected rc=78 with 'only valid on serving rank 0', got rc={p_sw.returncode}: {sw_out[:250]})"
                    )
            p_sbad = subprocess.run(
                [s_bin, "--rank", "0", "--bind", "198.51.100.11:8000", "--ds41-unknown-compat-sentinel-flag"],
                capture_output=True, text=True, env=s_env, timeout=15,
            )
            sbad_out = (p_sbad.stderr + "\n" + p_sbad.stdout).strip()
            if p_sbad.returncode == 0 or "--allow-remote-bind" in sbad_out:
                raise ValueError(
                    f"ds41-serve failed negative CLI validation probe (accepted unknown sentinel flag: rc={p_sbad.returncode}, {sbad_out[:200]})"
                )
            cli_compat_ok = True

        reg = ds_fleet.load_registry()
        rendered_examples = 0
        with tempfile.TemporaryDirectory(prefix="ds41-bundle-render-") as td:
            for example_name in ("cluster.toml.example", "multi-ring.toml.example"):
                cfg = ds_fleet.load_and_validate_config(DEPLOY_DIR / example_name, reg)
                out_dir = pathlib.Path(td) / example_name.replace(".", "_")
                ds_fleet.cmd_render(cfg, reg, out_dir, release_id="v1.0.0")
                ds_fleet.verify_rendered_bundle(out_dir)
                rendered_examples += 1

        lib_elf_valid, lib_elf_error, lib_elf_machine = (False, None, None)
        native_dlopen_verified = False
        native_dlopen_note: str | None = None
        if "libds41_fast.so" in required:
            lib_elf_valid, lib_elf_error, lib_elf_machine = check_elf64_shared_object(
                snap_dir / "libds41_fast.so",
                serve_path=(snap_dir / "ds41-serve"),
            )
            if not lib_elf_valid:
                raise ValueError(f"invalid libds41_fast.so ELF: {lib_elf_error}")
            host_m = _host_elf_machine()
            if not offline_skip_exec and host_m is not None and host_m == lib_elf_machine:
                dl_ok, dl_err = probe_native_shared_library(
                    snap_dir / "libds41_fast.so",
                    REQUIRED_ENGINE_EXPORTS,
                    extra_lib_dirs=["/usr/local/cuda/lib64"],
                )
                if not dl_ok:
                    raise ValueError(f"libds41_fast.so failed native dlopen/dlsym probe: {dl_err}")
                native_dlopen_verified = True
            else:
                native_dlopen_note = "structural_only_cross_platform"

        # Final TOCTOU re-attestation: verify every original source artifact still has identical
        # (st_dev, st_ino, size, sha256) and is NOT a symlink before certifying!
        for name in required:
            p = artifacts_dir / name
            req_exec = name in ("ds41-serve", "deepseek-router")
            post_id = _snapshot_and_hash_artifact(p, None, require_exec=req_exec)
            if post_id != identities[name]:
                raise ValueError(
                    f"release artifact modified or replaced during verification (TOCTOU): {p} "
                    f"(pre={identities[name][3][:16]} != post={post_id[3][:16]})"
                )

    protocols_ok = observed_protocols == {
        "ds41-serve": fc.HOST_CREDIT_PROTOCOL_VERSION,
        "deepseek-router": fc.HOST_CREDIT_PROTOCOL_VERSION,
    }
    exec_probes_ok = (not offline_skip_exec) and protocols_ok and dr_admin_ok and cli_compat_ok
    cpu_ok = bool(exec_probes_ok and help_surface_verified)
    structural_ok = bool(require_all_four and cpu_ok and lib_elf_valid)
    # Offline verification certifies artifact SHA-256, complete CLI/help/protocol flags, ELF64 structure, and native
    # dlopen/dlsym symbol resolution; live DS41_ABI_VERSION, compiled capability bits (RDP/external-spool), and
    # CUDA/RoCE init require target-host startup + `ds_fleet.py verify`! Skipping --help produces a reduced-assurance
    # diagnostic report ONLY and MUST NEVER certify bundle_compatible or write a release manifest.
    bundle_compatible = bool(structural_ok and native_dlopen_verified)
    reduced_assurance = bool(
        offline_skip_exec
        or (not help_surface_verified)
        or (require_all_four and allow_cross_platform_structural and not native_dlopen_verified)
    )
    if require_all_four:
        if not check_help:
            overall_ok = bool(
                (exec_probes_ok or offline_skip_exec)
                and lib_elf_valid
                and (native_dlopen_verified or allow_cross_platform_structural)
            )
        else:
            overall_ok = bundle_compatible or (allow_cross_platform_structural and structural_ok)
    else:
        overall_ok = True if offline_skip_exec else exec_probes_ok
    return {
        "ok": overall_ok,
        "manifest_kind": "full_four_artifact" if require_all_four else "cpu_only_partial",
        "cpu_compatible": cpu_ok,
        "help_surface_verified": help_surface_verified,
        "structural_ok": structural_ok,
        "bundle_compatible": bundle_compatible,
        "reduced_assurance": reduced_assurance,
        "runtime_abi_verified": False,
        "runtime_startup_gate_required": True,
        "host_credit_protocol_version": fc.HOST_CREDIT_PROTOCOL_VERSION if protocols_ok else None,
        "observed_protocols": observed_protocols,
        "mode": "all_four" if require_all_four else "cpu_only",
        "artifacts": {k: {"sha256": digests[k], "size_bytes": sizes[k]} for k in required},
        "examples_rendered_and_verified": rendered_examples,
        "libds41_fast_elf_valid": lib_elf_valid,
        "certified_modes": list(CERTIFIED_ENGINE_MODES) if lib_elf_valid else [],
        "native_symbols_verified": native_dlopen_verified,
        "native_dlopen_verified": native_dlopen_verified,
        "native_dlopen_note": native_dlopen_note,
    }


def _normalize_darwin_root_prefix(abs_path: pathlib.Path) -> pathlib.Path:
    """Resolve ONLY macOS OS-level root symlinks (/var, /tmp, /etc -> /private/*) so every component uses O_NOFOLLOW."""
    if sys.platform != "darwin":
        return abs_path
    parts = abs_path.parts
    if len(parts) >= 2 and parts[0] == "/" and parts[1] in ("var", "tmp", "etc"):
        top = pathlib.Path("/") / parts[1]
        if os.path.islink(top):
            return pathlib.Path("/private", *parts[1:])
    return abs_path


def _open_dir_componentwise(parent_dir: pathlib.Path, *, create_missing: bool = True) -> tuple[int, list[tuple[int, int, str]]]:
    """Walk EVERY path component from '/' using O_DIRECTORY | O_NOFOLLOW anchored to the previous dir_fd.

    Eliminates pre-open ancestor symlink replacement races (every mkdir & open operates strictly relative to
    an already-verified parent descriptor!). Returns (leaf_dir_fd, [(st_dev, st_ino, component_name), ...]).
    """
    abs_parent = parent_dir if parent_dir.is_absolute() else pathlib.Path.cwd() / parent_dir
    for part in abs_parent.parts[1:]:
        if part == "..":
            raise ValueError(f"refusing '..' path traversal component in --write-manifest destination: {parent_dir}")
    norm_parent = _normalize_darwin_root_prefix(abs_parent)
    open_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    cur_fd = os.open("/", os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    chain: list[tuple[int, int, str]] = []
    try:
        st_root = os.fstat(cur_fd)
        chain.append((st_root.st_dev, st_root.st_ino, "/"))
        for part in norm_parent.parts[1:]:
            if part in ("", "."):
                continue
            try:
                lst = os.lstat(part, dir_fd=cur_fd)
            except FileNotFoundError:
                if not create_missing:
                    raise ValueError(f"missing --write-manifest ancestor directory component {part!r} in {parent_dir}")
                try:
                    os.mkdir(part, 0o755, dir_fd=cur_fd)
                except FileExistsError:
                    pass
                lst = os.lstat(part, dir_fd=cur_fd)
            if stat.S_ISLNK(lst.st_mode):
                raise ValueError(f"refusing symlink ancestor component {part!r} in --write-manifest destination: {parent_dir}")
            if not stat.S_ISDIR(lst.st_mode):
                raise ValueError(f"--write-manifest ancestor component {part!r} is not a directory: {parent_dir}")
            try:
                next_fd = os.open(part, open_flags, dir_fd=cur_fd)
            except OSError as exc:
                if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                    raise ValueError(
                        f"refusing symlink/non-dir ancestor component {part!r} in --write-manifest destination: {parent_dir}"
                    ) from exc
                raise
            st_next = os.fstat(next_fd)
            if not stat.S_ISDIR(st_next.st_mode) or (st_next.st_dev, st_next.st_ino) != (lst.st_dev, lst.st_ino):
                os.close(next_fd)
                raise ValueError(
                    f"--write-manifest ancestor component {part!r} was replaced while opening: {parent_dir}"
                )
            os.close(cur_fd)
            cur_fd = next_fd
            chain.append((st_next.st_dev, st_next.st_ino, part))
        return cur_fd, chain
    except Exception:
        os.close(cur_fd)
        raise


def _verify_dir_chain_unchanged(parent_dir: pathlib.Path, expected_chain: list[tuple[int, int, str]]) -> None:
    """Re-walk from '/' with O_NOFOLLOW and verify every ancestor inode matches expected_chain verbatim."""
    check_fd, cur_chain = _open_dir_componentwise(parent_dir, create_missing=False)
    try:
        if cur_chain != expected_chain:
            raise ValueError(f"--write-manifest parent directory chain was replaced during publication: {parent_dir}")
    finally:
        os.close(check_fd)


def _link_fd_to_absent_dest_linux(tmp_fd: int, dst_dir_fd: int, dst_name: str) -> bool:
    """On Linux, atomically link verified open fd `tmp_fd` into an ABSENT destination via linkat(/proc/self/fd/<fd>).

    Eliminates mutable source pathname resolution on Linux. Returns True on success, False if unsupported/unavailable,
    raises FileExistsError on EEXIST, or OSError on real I/O errors.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        fn = getattr(libc, "linkat", None)
        if fn is None:
            return False
        fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
        fn.restype = ctypes.c_int
    except Exception:
        return False
    AT_FDCWD = -100
    AT_SYMLINK_FOLLOW = 0x400
    proc_path = f"/proc/self/fd/{tmp_fd}".encode("ascii")
    dst_b = os.fsencode(dst_name)
    rc = fn(AT_FDCWD, proc_path, dst_dir_fd, dst_b, AT_SYMLINK_FOLLOW)
    if rc == 0:
        return True
    err = ctypes.get_errno()
    if err == errno.EEXIST:
        raise FileExistsError(err, os.strerror(err), dst_name)
    if err in (errno.ENOENT, errno.EPERM, errno.EACCES, errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL, errno.EXDEV):
        return False
    raise OSError(err, os.strerror(err), proc_path.decode("ascii"), None, dst_name)


def _atomic_noreplace_rename_at(src_dir_fd: int, src_name: str, dst_dir_fd: int, dst_name: str) -> bool:
    """Atomically move src -> dst ONLY if dst does not exist (RENAME_EXCL on macOS, RENAME_NOREPLACE on Linux).

    Returns True on atomic move, False if unsupported (ENOSYS/ENOTSUP/EINVAL), raises FileExistsError on EEXIST.
    """
    src_b = os.fsencode(src_name)
    dst_b = os.fsencode(dst_name)
    if sys.platform == "darwin":
        try:
            libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib", use_errno=True)
            fn = libc.renameatx_np
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
        except Exception:
            return False
        rc = fn(src_dir_fd, src_b, dst_dir_fd, dst_b, 0x00000004)  # RENAME_EXCL
        if rc == 0:
            return True
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(err, os.strerror(err), dst_name)
        if err in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
            return False
        raise OSError(err, os.strerror(err), src_name, None, dst_name)
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6", use_errno=True)
        except Exception:
            return False
        fn = getattr(libc, "renameat2", None)
        if fn is not None:
            fn.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            fn.restype = ctypes.c_int
            rc = fn(src_dir_fd, src_b, dst_dir_fd, dst_b, 1)  # RENAME_NOREPLACE
        else:
            arch = platform.machine().lower()
            sysno = {"x86_64": 316, "amd64": 316, "aarch64": 276, "arm64": 276}.get(arch)
            if sysno is None:
                return False
            sc = libc.syscall
            sc.argtypes = [ctypes.c_long, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
            sc.restype = ctypes.c_long
            rc = sc(sysno, src_dir_fd, src_b, dst_dir_fd, dst_b, 1)
        if rc == 0:
            return True
        err = ctypes.get_errno()
        if err == errno.EEXIST:
            raise FileExistsError(err, os.strerror(err), dst_name)
        if err in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EINVAL):
            return False
        raise OSError(err, os.strerror(err), src_name, None, dst_name)
    return False


def _publish_absent_dest_atomic(
    tmp_fd: int,
    src_dir_fd: int,
    src_name: str,
    dst_dir_fd: int,
    dst_name: str,
    *,
    dest_desc: str,
) -> bool:
    """Publish verified staged manifest into an ABSENT destination strictly without overwriting concurrent creators.

    Order:
      1. Linux descriptor-bound linkat(/proc/self/fd/<tmp_fd>) (returns False: src_name stays linked until cleaned).
      2. Kernel RENAME_EXCL (macOS) / RENAME_NOREPLACE (Linux) (returns True: src_name atomically moved).
      3. Atomic os.link(..., follow_symlinks=False) (returns False: src_name stays linked until cleaned).
      4. Fail closed if none of these non-overwriting kernel primitives is available.

    Threat model: on Linux, linkat binds directly to the verified fd. On non-Linux platforms lacking fd-linking,
    the private 0700 staging directory owned by the invoking UID is a trusted same-UID boundary, and post-publish
    inode/content verification still detects any tampering and fails closed reporting an uncertain outcome.
    """
    if _link_fd_to_absent_dest_linux(tmp_fd, dst_dir_fd, dst_name):
        return False
    if _atomic_noreplace_rename_at(src_dir_fd, src_name, dst_dir_fd, dst_name):
        return True
    try:
        os.link(src_name, dst_name, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd, follow_symlinks=False)
        return False
    except FileExistsError:
        raise
    except (NotImplementedError, OSError) as lnk_exc:
        if isinstance(lnk_exc, OSError) and lnk_exc.errno not in (
            errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK
        ):
            raise
        raise ValueError(
            f"filesystem supports neither atomic fd-link, RENAME_NOREPLACE/RENAME_EXCL, nor atomic os.link for {dest_desc}; "
            "refusing unsafe overwriting publish"
        ) from lnk_exc


def _is_trusted_cleanup_parent(parent_st: os.stat_result) -> bool:
    """Return True iff parent dir prevents untrusted renames:
    - owned by euid with no group/world write bits, OR
    - sticky bit set AND owned by a trusted owner (root uid 0 or euid)."""
    mode = stat.S_IMODE(parent_st.st_mode)
    euid = os.geteuid()
    if parent_st.st_uid == euid and (mode & 0o022) == 0:
        return True
    if (mode & stat.S_ISVTX) != 0 and parent_st.st_uid in (0, euid):
        return True
    return False


def _fsync_fd_strict(fd: int) -> None:
    """Propagate all real I/O fsync errors; tolerate only filesystem-unsupported fsync errnos."""
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP):
            raise


def _write_manifest_atomic_safe(
    manifest_dest: pathlib.Path,
    artifacts_dir: pathlib.Path,
    artifact_names: tuple[str, ...],
    report: dict[str, Any],
) -> None:
    """Write-once atomic manifest publisher (create-new ONLY; zero in-place overwrite, zero post-publish pathname rollback)."""
    if not manifest_dest.name or manifest_dest.name in (".", ".."):
        raise ValueError(f"invalid --write-manifest filename: {manifest_dest}")
    abs_dest = manifest_dest if manifest_dest.is_absolute() else pathlib.Path.cwd() / manifest_dest
    for part in abs_dest.parts[1:]:
        if part == "..":
            raise ValueError(f"refusing '..' path traversal component in --write-manifest destination: {manifest_dest}")

    resolved_art_dir = pathlib.Path(artifacts_dir).resolve()
    dir_fd, parent_chain = _open_dir_componentwise(abs_dest.parent, create_missing=True)
    lock_name = f".ds41-manifest-{abs_dest.name}.lock"
    stage_dir_name = f".ds41-manifest-stage-{secrets.token_hex(8)}"
    tmp_name = "manifest.tmp"
    lock_fd: int | None = None
    stage_fd: int | None = None
    stage_st: os.stat_result | None = None
    tmp_fd: int | None = None
    tmp_st: os.stat_result | None = None
    tmp_in_stage = False
    stage_created = False
    stage_verified_private = False
    try:
        # Serialize cooperating publishers targeting the same manifest destination via inode-verified flock!
        for _lock_attempt in range(32):
            try:
                cand_fd = os.open(
                    lock_name,
                    os.O_CREAT | os.O_EXCL | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0),
                    0o600,
                    dir_fd=dir_fd,
                )
            except FileExistsError:
                try:
                    cand_fd = os.open(
                        lock_name,
                        os.O_RDWR | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0),
                        dir_fd=dir_fd,
                    )
                except FileNotFoundError:
                    continue
                except OSError as lk_open_exc:
                    if lk_open_exc.errno in (errno.ELOOP, errno.EISDIR):
                        raise ValueError(
                            f"refusing symlink/directory manifest lock file {lock_name!r} in {abs_dest.parent}"
                        ) from lk_open_exc
                    raise
            try:
                cand_st = os.fstat(cand_fd)
                if not stat.S_ISREG(cand_st.st_mode):
                    raise ValueError(f"refusing non-regular manifest lock file {lock_name!r} in {abs_dest.parent}")
                fcntl.flock(cand_fd, fcntl.LOCK_EX)
                try:
                    cur_lst = os.lstat(lock_name, dir_fd=dir_fd)
                except FileNotFoundError:
                    os.close(cand_fd)
                    continue
                if (cur_lst.st_dev, cur_lst.st_ino) == (cand_st.st_dev, cand_st.st_ino):
                    lock_fd = cand_fd
                    break
                os.close(cand_fd)
            except Exception:
                os.close(cand_fd)
                raise
        if lock_fd is None:
            raise ValueError(f"unable to acquire stable manifest lock file {lock_name!r} in {abs_dest.parent}")

        parent_st = os.fstat(dir_fd)
        # Always protect ALL_FOUR_ARTIFACTS (including libds41_fast.so even during --cpu-only!) BEFORE generic write-once check
        art_dir_st = os.stat(resolved_art_dir)
        same_dir_as_artifacts = (parent_st.st_dev, parent_st.st_ino) == (art_dir_st.st_dev, art_dir_st.st_ino)
        protected_names = tuple(dict.fromkeys((*ALL_FOUR_ARTIFACTS, *artifact_names)))
        for name in protected_names:
            if same_dir_as_artifacts and abs_dest.name == name:
                raise ValueError(
                    f"refusing --write-manifest destination aliasing release artifact {name!r}: {manifest_dest}"
                )

        # Write-once gate: refuse ANY pre-existing destination (regular file, symlink, directory, FIFO) untouched!
        try:
            dest_stat = os.lstat(abs_dest.name, dir_fd=dir_fd)
        except FileNotFoundError:
            dest_stat = None
        if dest_stat is not None:
            if stat.S_ISLNK(dest_stat.st_mode):
                raise ValueError(f"refusing symlink --write-manifest destination: {manifest_dest}")
            if stat.S_ISDIR(dest_stat.st_mode):
                raise ValueError(f"refusing directory --write-manifest destination: {manifest_dest}")
            raise ValueError(
                f"refusing to overwrite existing --write-manifest destination (write-once; specify a new path or remove it explicitly): {manifest_dest}"
            )

        # Stage inside private 0700 directory pinned by stage_fd, verify owner+0700 BEFORE creating any file,
        # and keep tmp_fd OPEN across publication!
        os.mkdir(stage_dir_name, 0o700, dir_fd=dir_fd)
        stage_created = True
        stage_fd = os.open(
            stage_dir_name,
            os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0),
            dir_fd=dir_fd,
        )
        stage_st = os.fstat(stage_fd)
        if (
            not stat.S_ISDIR(stage_st.st_mode)
            or stage_st.st_uid != os.geteuid()
            or stat.S_IMODE(stage_st.st_mode) != 0o700
        ):
            stage_created = False
            raise ValueError(
                f"--write-manifest private staging directory ownership/mode mismatch "
                f"(uid={stage_st.st_uid}, mode={oct(stat.S_IMODE(stage_st.st_mode))}): {manifest_dest}"
            )
        stage_verified_private = True

        payload = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        wflags = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
        tmp_fd = os.open(tmp_name, wflags, 0o600, dir_fd=stage_fd)
        tmp_in_stage = True
        tmp_st = os.fstat(tmp_fd)
        view = memoryview(payload)
        written = 0
        while written < len(view):
            written += os.write(tmp_fd, view[written:])
        os.fchmod(tmp_fd, 0o644)
        _fsync_fd_strict(tmp_fd)
        _fsync_fd_strict(stage_fd)

        # Pre-publish verification: entire ancestor chain, private staging dir, source inode + bytes, destination still absent!
        _verify_dir_chain_unchanged(abs_dest.parent, parent_chain)
        cur_stage_ent = os.lstat(stage_dir_name, dir_fd=dir_fd)
        if (cur_stage_ent.st_dev, cur_stage_ent.st_ino) != (stage_st.st_dev, stage_st.st_ino):
            raise ValueError(f"--write-manifest private staging directory was replaced before publication: {manifest_dest}")
        src_ent = os.lstat(tmp_name, dir_fd=stage_fd)
        if not stat.S_ISREG(src_ent.st_mode) or (src_ent.st_dev, src_ent.st_ino) != (tmp_st.st_dev, tmp_st.st_ino):
            raise ValueError(f"--write-manifest temporary source was replaced before publication: {manifest_dest}")
        try:
            os.lstat(abs_dest.name, dir_fd=dir_fd)
            raise ValueError(f"--write-manifest destination was created concurrently before publication: {manifest_dest}")
        except FileNotFoundError:
            pass
        os.lseek(tmp_fd, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while True:
            blk = os.read(tmp_fd, 65536)
            if not blk:
                break
            chunks.append(blk)
        if b"".join(chunks) != payload:
            raise ValueError(f"--write-manifest temporary source bytes modified before publication: {manifest_dest}")

        # Single atomic non-overwriting publish into ABSENT destination (ZERO os.rename/os.replace overwrite!)
        try:
            moved = _publish_absent_dest_atomic(
                tmp_fd, stage_fd, tmp_name, dir_fd, abs_dest.name, dest_desc=str(manifest_dest)
            )
        except FileExistsError as exc:
            raise ValueError(f"--write-manifest destination was created concurrently; refusing overwrite: {manifest_dest}") from exc
        if moved:
            tmp_in_stage = False

        # Non-blocking post-publish verification (ZERO pathname-based os.unlink rollback on failure!):
        # Any open/FIFO/content/inode/fsync/parent-detachment error leaves abs_dest untouched and reports uncertain outcome!
        try:
            pub_flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
            pub_fd = os.open(abs_dest.name, pub_flags, dir_fd=dir_fd)
            try:
                pub_st = os.fstat(pub_fd)
                if not stat.S_ISREG(pub_st.st_mode) or (pub_st.st_dev, pub_st.st_ino) != (tmp_st.st_dev, tmp_st.st_ino):
                    raise ValueError("published inode/type mismatch")
                with os.fdopen(os.dup(pub_fd), "rb") as pf:
                    pub_bytes = pf.read()
                if pub_bytes != payload:
                    raise ValueError("published content mismatch")
            finally:
                os.close(pub_fd)
            _fsync_fd_strict(dir_fd)
            post_read_st = os.lstat(abs_dest.name, dir_fd=dir_fd)
            if not stat.S_ISREG(post_read_st.st_mode) or (post_read_st.st_dev, post_read_st.st_ino) != (tmp_st.st_dev, tmp_st.st_ino):
                raise ValueError("destination replaced during post-publish read verification")
            _verify_dir_chain_unchanged(abs_dest.parent, parent_chain)
        except Exception as pub_exc:
            raise ValueError(
                f"--write-manifest post-publish verification failed ({pub_exc}); "
                f"publication outcome uncertain; destination left untouched for operator inspection: {manifest_dest}"
            ) from pub_exc

        # Trusted-parent staging cleanup (skip rmdir in untrusted non-sticky group/world-writable parents!)
        if tmp_in_stage:
            try:
                cur_tmp_ok = os.lstat(tmp_name, dir_fd=stage_fd)
                if (cur_tmp_ok.st_dev, cur_tmp_ok.st_ino) == (tmp_st.st_dev, tmp_st.st_ino):
                    os.unlink(tmp_name, dir_fd=stage_fd)
                    tmp_in_stage = False
            except OSError:
                pass

        os.close(tmp_fd)
        tmp_fd = None
        os.close(stage_fd)
        stage_fd = None
        if not tmp_in_stage and _is_trusted_cleanup_parent(os.fstat(dir_fd)):
            try:
                cur_stage_post = os.lstat(stage_dir_name, dir_fd=dir_fd)
                if (cur_stage_post.st_dev, cur_stage_post.st_ino) == (stage_st.st_dev, stage_st.st_ino):
                    os.rmdir(stage_dir_name, dir_fd=dir_fd)
                    stage_created = False
            except OSError:
                pass
        _fsync_fd_strict(dir_fd)

        # Final post-cleanup & post-fsync identity + parent-chain re-check!
        try:
            final_dst_st = os.lstat(abs_dest.name, dir_fd=dir_fd)
            if not stat.S_ISREG(final_dst_st.st_mode) or (final_dst_st.st_dev, final_dst_st.st_ino) != (tmp_st.st_dev, tmp_st.st_ino):
                raise ValueError("destination replaced during final cleanup")
            _verify_dir_chain_unchanged(abs_dest.parent, parent_chain)
        except Exception as fin_exc:
            raise ValueError(
                f"--write-manifest final post-cleanup verification failed ({fin_exc}); "
                f"publication outcome uncertain; destination left untouched for operator inspection: {manifest_dest}"
            ) from fin_exc
    except Exception:
        if tmp_fd is not None:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if stage_verified_private and tmp_in_stage and stage_fd is not None and tmp_st is not None:
            try:
                s_ent = os.lstat(tmp_name, dir_fd=stage_fd)
                if (s_ent.st_dev, s_ent.st_ino) == (tmp_st.st_dev, tmp_st.st_ino):
                    os.unlink(tmp_name, dir_fd=stage_fd)
                    tmp_in_stage = False
            except OSError:
                pass
        if stage_fd is not None:
            try:
                os.close(stage_fd)
            except OSError:
                pass
        if stage_verified_private and stage_created and not tmp_in_stage and _is_trusted_cleanup_parent(os.fstat(dir_fd)):
            try:
                cur_s = os.lstat(stage_dir_name, dir_fd=dir_fd)
                if stage_st is not None and (cur_s.st_dev, cur_s.st_ino) == (stage_st.st_dev, stage_st.st_ino):
                    os.rmdir(stage_dir_name, dir_fd=dir_fd)
            except OSError:
                pass
        raise
    finally:
        if lock_fd is not None:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                os.close(lock_fd)
            except OSError:
                pass
        os.close(dir_fd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Verify ds41-fast-fleet 4-artifact release bundle")
    ap.add_argument("--artifacts-dir", type=pathlib.Path, required=True)
    ap.add_argument("--manifest", type=pathlib.Path, default=None)
    ap.add_argument("--cpu-only", action="store_true")
    ap.add_argument("--require-all-four", action="store_true")
    ap.add_argument("--skip-help", action="store_true")
    ap.add_argument("--offline-skip-exec", action="store_true")
    ap.add_argument("--allow-cross-platform-structural", action="store_true")
    ap.add_argument("--write-manifest", type=pathlib.Path, default=None)
    args = ap.parse_args(argv)

    require_four = True if args.require_all_four else (not args.cpu_only)
    try:
        report = verify_bundle(
            args.artifacts_dir,
            require_all_four=require_four,
            manifest_path=args.manifest,
            check_help=not args.skip_help,
            offline_skip_exec=args.offline_skip_exec,
            allow_cross_platform_structural=args.allow_cross_platform_structural,
        )
    except Exception as exc:
        print(f"BUNDLE VERIFY FAILED: {exc}", file=sys.stderr)
        return 1

    if args.write_manifest is not None:
        if require_four:
            if report.get("bundle_compatible") is not True or report.get("help_surface_verified") is not True:
                print(
                    "BUNDLE VERIFY FAILED: refusing --write-manifest for non-bundle-compatible 4-artifact report",
                    file=sys.stderr,
                )
                return 1
        else:
            if (
                report.get("cpu_compatible") is not True
                or report.get("help_surface_verified") is not True
                or args.offline_skip_exec
            ):
                print(
                    "BUNDLE VERIFY FAILED: refusing --write-manifest for unverified/reduced-assurance CPU-only report",
                    file=sys.stderr,
                )
                return 1
        try:
            _write_manifest_atomic_safe(
                args.write_manifest,
                args.artifacts_dir,
                ALL_FOUR_ARTIFACTS,
                report,
            )
        except Exception as exc:
            print(f"BUNDLE VERIFY FAILED: {exc}", file=sys.stderr)
            return 1
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
