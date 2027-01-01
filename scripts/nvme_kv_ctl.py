#!/usr/bin/env python3
"""Inspect or erase the NVMe prefix-cache files (DS41_NVME_KV) of THIS node.

  nvme_kv_ctl.py status [--dir DIR]     entries, bytes, time since last use, TTL (no content)
  nvme_kv_ctl.py wipe   [--dir DIR]     erase all stored conversations

`wipe` works with the engine running: it leaves a marker and waits until the engine, once idle, has
erased its file. With the engine stopped it deletes the file. Run it on every node. An SSD may keep
old cells until it trims them; use disk encryption if that matters. Standard library only.
"""
import argparse
import fcntl
import hashlib
import os
import re
import struct
import sys
import time

BLOCK, ENTRY, RECORDS = 1 << 20, 32768, 512
VERSION, USAGE, TTL, BITMAP, DATA = 3, 4096, 20480, 65536, (1 << 20) + 512 * 32768
META = 976  # sizeof(RecordMeta) v3 (with 4-rank segmented provenance commitment)
CHECK, U64 = 0x5544533431545453, (1 << 64) - 1


def default_dir():
    return os.environ.get("DS41_NVME_KV_DIR") or os.path.expanduser("~/.cache/ds41-fast-kv")


def files(d, suffix="kv"):
    """Yield (directory fd, name, display path) for stock and one level of math namespaces."""
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW

    def scan(fd, path, top):
        for entry in sorted(os.scandir(fd), key=lambda e: e.name):
            name = entry.name
            if re.fullmatch(r"rank[0-9]+\." + suffix, name) and entry.is_file(follow_symlinks=False):
                yield fd, name, os.path.join(path, name)
            elif top and re.fullmatch(r"mp-[0-9a-fA-F]{16}", name) and entry.is_dir(follow_symlinks=False):
                # Pin the directory even if its name is replaced during a wipe.
                child = os.open(name, flags, dir_fd=fd)
                try:
                    yield from scan(child, os.path.join(path, name), False)
                finally:
                    os.close(child)

    try:
        root = os.open(os.fspath(d).rstrip(os.sep) or d, flags)
    except FileNotFoundError:
        return
    try:
        yield from scan(root, d, True)
    finally:
        os.close(root)


def exists(fd, name):
    try:
        os.stat(name, dir_fd=fd, follow_symlinks=False)
        return True
    except FileNotFoundError:
        return False


def in_use(fd):
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return False
    except OSError:
        return True


def usage(f, off):
    """UsageSlot: (uid, value) or None when the slot is not valid."""
    f.seek(off)
    uid, val, check, _ = struct.unpack("<QqQQ", f.read(32))
    return (uid, val) if check == (uid ^ (val & U64) ^ CHECK) else None


def records(f):
    out = []
    for i in range(RECORDS):
        f.seek(BLOCK + i * ENTRY)
        e = f.read(ENTRY)
        if len(e) != ENTRY or e[:8] != b"DS41NKVE" or hashlib.sha256(e[:-32]).digest() != e[-32:]:
            continue
        # RecordMeta: uid, token_digest, namespace, seq (u64), created (i64), payload, ckpt_hash (u64), len (i32)
        f_ = struct.unpack_from("<QQQQqQQi", e, 16)
        n_blocks, = struct.unpack_from("<I", e, 16 + 80)
        u = usage(f, USAGE + i * 32)
        out.append({"used": u[1] if u and u[0] == f_[0] else f_[4], "bytes": f_[5], "tokens": f_[7],
                    "blocks": struct.unpack_from("<%dI" % n_blocks, e, 16 + META)})
    return out


def unerased(f, size, recs):
    """Blocks without a record that the engine has not overwritten with zeros yet."""
    f.seek(BITMAP)
    bits = f.read((size - DATA) // BLOCK // 8 + 1)
    marked = {i * 8 + b for i, v in enumerate(bits) if v for b in range(8) if v >> b & 1}
    return len(marked - {b for r in recs for b in r["blocks"]})


def hours(s):
    return "%.1f h" % (s / 3600) if s < 48 * 3600 else "%.1f days" % (s / 86400)


def status(d):
    found = False
    for fd, name, p in files(d):
        found = True
        with os.fdopen(os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=fd), "rb") as f:
            busy = in_use(f.fileno())
            st = os.fstat(f.fileno())
            head = f.read(16)
            if st.st_size < DATA or head[:8] != b"DS41NKVS" or struct.unpack_from("<I", head, 8)[0] != VERSION:
                print(f"{p}: not a file of this version ({st.st_size / 2**30:.1f} GiB); the engine empties it at start")
                continue
            r = records(f)
            ttl = usage(f, TTL)
            left = unerased(f, st.st_size, r)
        now = time.time()
        ages = [max(0.0, now - x["used"]) for x in r]
        print(f"{p}: {'in use by an engine' if busy else 'not in use'}, mode {st.st_mode & 0o777:04o}, "
              f"cap {st.st_size / 2**30:.1f} GiB")
        print(f"  entries: {len(r)}, {sum(x['bytes'] for x in r)} bytes ({sum(x['bytes'] for x in r) / 2**30:.2f} GiB), "
              f"{sum(x['tokens'] for x in r) / 1e6:.2f}M tokens")
        print("  last used: " + (f"oldest {hours(max(ages))} ago, newest {hours(min(ages))} ago" if ages else "-"))
        print("  TTL since last use: " + ("unknown" if not ttl else hours(ttl[1]) if ttl[1] > 0 else "none"))
        print(f"  waiting to be erased: {left} MiB")
    if not found:
        print(f"{d}: no stored conversations")
    return 0


def wipe(d, timeout):
    rc = 0
    for fd, name, p in files(d):
        with os.fdopen(os.open(name, os.O_RDWR | os.O_NOFOLLOW, dir_fd=fd), "r+b") as f:
            busy = in_use(f.fileno())
            if os.fstat(f.fileno()).st_nlink != 1:
                print(f"{p}: refusing to erase a file without exactly one link", file=sys.stderr)
                rc = 1
                continue
            if not busy:
                f.truncate(0)
                os.fsync(f.fileno())
                os.unlink(name, dir_fd=fd)
                print(f"{p}: deleted")
                continue
        marker = name[:-3] + ".wipe"
        os.close(os.open(marker, os.O_WRONLY | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=fd))
        end = time.monotonic() + timeout
        while exists(fd, marker) and time.monotonic() < end:
            time.sleep(0.2)
        if exists(fd, marker):
            print(f"{p}: NOT erased yet; the engine does it when it is idle (marker left in place)", file=sys.stderr)
            rc = 1
        else:
            print(f"{p}: erased by the running engine")
    for fd, marker, _ in files(d, "wipe"):
        if not exists(fd, marker[:-5] + ".kv"):
            os.unlink(marker, dir_fd=fd)
    if rc == 0:
        print(f"{d}: no stored conversations left")
    return rc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["status", "wipe"])
    ap.add_argument("--dir", default=default_dir())
    ap.add_argument("--timeout", type=float, default=60.0, help="seconds to wait for a running engine")
    a = ap.parse_args()
    return status(a.dir) if a.command == "status" else wipe(a.dir, a.timeout)


if __name__ == "__main__":
    sys.exit(main())
