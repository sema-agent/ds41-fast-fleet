#!/usr/bin/env python3
"""Offline unit test suite for declarative deploy/ (fleet_contract, ds_fleet, verify_release_bundle).

Zero external dependencies; runs purely locally with injectable/shell-compatible transport stubs.
"""
from __future__ import annotations

import errno
import hashlib
import http.server
import io
import json
import os
import pathlib
import pwd
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from typing import Any
from unittest import mock

DEPLOY_DIR = pathlib.Path(__file__).resolve().parent
if str(DEPLOY_DIR) not in sys.path:
    sys.path.insert(0, str(DEPLOY_DIR))

import ds_fleet  # noqa: E402
import fleet_contract as fc  # noqa: E402
import verify_release_bundle as vrb  # noqa: E402


class FakeRunner:
    """Deterministic fake SSH Runner recording calls and returning scripted host responses."""

    def __init__(self, handler: Any) -> None:
        self.handler = handler
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def probe(self, ssh_target: str, payload: dict[str, Any], *, timeout: int = 30) -> dict[str, Any]:
        del timeout
        self.calls.append((ssh_target, payload))
        return self.handler(ssh_target, payload)


def _write_toml(tmp: pathlib.Path, name: str, text: str) -> pathlib.Path:
    p = tmp / name
    p.write_text(text, encoding="utf-8")
    return p


class TestFleetContractAndValidate(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = ds_fleet.load_registry()

    def test_shipped_examples_validate_and_profiles_match_registry(self) -> None:
        ds_fleet.verify_profiles_match_registry(self.reg)
        for name in ("cluster.toml.example", "multi-ring.toml.example"):
            cfg = ds_fleet.load_and_validate_config(DEPLOY_DIR / name, self.reg)
            res = ds_fleet.cmd_validate(cfg, self.reg)
            self.assertTrue(res["ok"], f"{name} failed validate")

    def test_cpp_switch_parity_all_three_profiles(self) -> None:
        for pname, want_sig, want_exact in (
            ("tp4-strict-cold", "0x0000000000000000", 1),
            ("tp4-strict-decode-reuse", "0x0000000000000000", 0),
            ("tp4-low-ttft-ced128", "0x0000000000000001", 0),
        ):
            env = dict(self.reg["profiles"][pname]["env"])
            sw = fc.compute_effective_switches(env, world=4)
            self.assertEqual(sw["math_prov_sig"], want_sig)
            self.assertEqual(sw["reuse_exact_int"], want_exact)
            fc.validate_profile_switch_contract(pname, env, 4)

    def test_rejects_unknown_keys_root_user_ssh_option_injection_and_bad_paths(self) -> None:
        base_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            bad1 = _write_toml(tdir, "u.toml", base_txt.replace("host_credit_floor_mib = 4096", "host_credit_floor_mib = 4096\ntypo_key = 1"))
            with self.assertRaisesRegex(ds_fleet.FleetError, "unknown configuration key"):
                ds_fleet.load_and_validate_config(bad1, self.reg)

            bad2 = _write_toml(tdir, "root.toml", base_txt.replace('service_user = "ds41"', 'service_user = "root"'))
            with self.assertRaisesRegex(ds_fleet.FleetError, "non-root"):
                ds_fleet.load_and_validate_config(bad2, self.reg)

            bad3 = _write_toml(tdir, "ssh.toml", base_txt.replace('ssh = "ds41@198.51.100.11"', 'ssh = "-oProxyCommand=id"'))
            with self.assertRaisesRegex(ds_fleet.FleetError, "invalid SSH target"):
                ds_fleet.load_and_validate_config(bad3, self.reg)

            bad4 = _write_toml(tdir, "trav.toml", base_txt.replace('base_dir = "/opt/ds41-fleet"', 'base_dir = "/opt/../etc"'))
            with self.assertRaisesRegex(ds_fleet.FleetError, "without '..'"):
                ds_fleet.load_and_validate_config(bad4, self.reg)

            bad5 = _write_toml(tdir, "shm.toml", base_txt.replace('"/dev/shm/ds41-mem-credit.shm"', '"/tmp/evil.shm"'))
            with self.assertRaisesRegex(ds_fleet.FleetError, "must match"):
                ds_fleet.load_and_validate_config(bad5, self.reg)

    def test_strict_booleans_and_non_loopback_remote_bind_guard(self) -> None:
        cluster_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8")
        multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            # String "false" MUST be rejected for booleans
            for fname, txt in (
                ("b_arb.toml", cluster_txt.replace("allow_remote_bind = true", 'allow_remote_bind = "false"')),
                ("b_rdp.toml", cluster_txt.replace("enabled = false", 'enabled = "false"')),
                ("b_rt.toml", multi_txt.replace("enabled = true", 'enabled = "false"', 1)),
                ("b_db.toml", multi_txt.replace("diag_capture_bodies = false", 'diag_capture_bodies = "false"')),
            ):
                with self.assertRaisesRegex(ds_fleet.FleetError, "TOML boolean"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, fname, txt), self.reg)

            # Non-loopback bind_host with allow_remote_bind = false OR OMITTED MUST fail closed (front/src/main.rs:435,11206)
            bad_nl = cluster_txt.replace("allow_remote_bind = true", "allow_remote_bind = false")
            with self.assertRaisesRegex(ds_fleet.FleetError, "non-loopback bind_host"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "nl.toml", bad_nl), self.reg)

            omitted_nl = cluster_txt.replace("allow_remote_bind = true\n", "")
            with self.assertRaisesRegex(ds_fleet.FleetError, "non-loopback bind_host"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "nl_omit.toml", omitted_nl), self.reg)

            # Loopback bind_host with allow_remote_bind omitted defaults to false and omits --allow-remote-bind
            ok_lb = cluster_txt.replace('bind_host = "198.51.100.11"', 'bind_host = "127.0.0.1"').replace(
                "allow_remote_bind = true\n", ""
            )
            cfg_lb = ds_fleet.load_and_validate_config(_write_toml(tdir, "lb.toml", ok_lb), self.reg)
            self.assertFalse(cfg_lb["rings"][0]["allow_remote_bind"])
            specs_lb = ds_fleet.build_launch_specs(cfg_lb, cfg_lb["rings"][0], "v1.0.0", self.reg)
            self.assertNotIn("--allow-remote-bind", specs_lb[0]["argv"])

    def test_external_vision_numeric_socket_addr_and_model_alias_restrictions(self) -> None:
        base_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            # Reject DNS hostname, URL extras, unbracketed IPv6, and bracketed IPv4 (front/src/external_vision.rs:290-295)
            for idx, bad_url in enumerate((
                "tcp://encoder.example:18950",
                "tcp://198.51.100.12:18950/extra",
                "tcp://198.51.100.12:0",
                "https://198.51.100.12:18950",
                "tcp://::1:18950",
                "tcp://2001:db8::12:18950",
                "tcp://[127.0.0.1]:18950",
                "http://[198.51.100.12]:18950",
            )):
                txt = base_txt.replace('mode = "builtin"', f'mode = "external"\nexternal_url = "{bad_url}"')
                with self.assertRaises(ds_fleet.FleetError, msg=f"expected rejection for {bad_url!r}"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"ev_{idx}.toml", txt), self.reg)

            # Accept numeric IPv4 and bracketed IPv6 SocketAddr
            for idx, ok_url in enumerate(("tcp://198.51.100.12:18950", "http://[2001:db8::12]:18950")):
                txt = base_txt.replace('mode = "builtin"', f'mode = "external"\nexternal_url = "{ok_url}"')
                ds_fleet.load_and_validate_config(_write_toml(tdir, f"ev_ok_{idx}.toml", txt), self.reg)

            # Reject any colon in model_name or model_aliases, and reject claude-* prefix (front/src/rdp.rs:296,482)
            for idx, bad_mod in enumerate((
                base_txt.replace('model_aliases = ["deepseek-flash", "deepseek-v4.1-flash-1214"]', 'model_aliases = ["model:latest"]'),
                base_txt.replace('model_name = "deepseek-v4.1-flash"', 'model_name = "model:v1"'),
                base_txt.replace('model_aliases = ["deepseek-flash", "deepseek-v4.1-flash-1214"]', 'model_aliases = ["claude-opus"]'),
            )):
                with self.assertRaises(ds_fleet.FleetError):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"mod_{idx}.toml", bad_mod), self.reg)

    def test_rejects_router_non_loopback_admin_json_state_and_floor_mismatch(self) -> None:
        base_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            bad_adm = _write_toml(tdir, "adm.toml", base_txt.replace('admin_host = "127.0.0.1"', 'admin_host = "0.0.0.0"'))
            with self.assertRaisesRegex(ds_fleet.FleetError, "loopback"):
                ds_fleet.load_and_validate_config(bad_adm, self.reg)

            bad_st = _write_toml(tdir, "st.toml", base_txt.replace("router-state.db", "router-state.json"))
            with self.assertRaisesRegex(ds_fleet.FleetError, r"\.db"):
                ds_fleet.load_and_validate_config(bad_st, self.reg)

            bad_fl = _write_toml(tdir, "fl.toml", base_txt.replace("mem_low_hard_gib = 4.0", "mem_low_hard_gib = 3.0"))
            with self.assertRaisesRegex(ds_fleet.FleetError, "must equal host_credit_floor_mib"):
                ds_fleet.load_and_validate_config(bad_fl, self.reg)

            bad_wc = _write_toml(tdir, "wc.toml", base_txt.replace('bind_host = "198.51.100.11"', 'bind_host = "0.0.0.0"'))
            with self.assertRaisesRegex(ds_fleet.FleetError, "wildcard"):
                ds_fleet.load_and_validate_config(bad_wc, self.reg)

    def test_non_integral_gib_credit_floor_round_trip_alignment(self) -> None:
        base_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        exact_gib = repr(4097 / 1024.0)  # 4.0009765625
        txt = base_txt.replace("host_credit_floor_mib = 4096", "host_credit_floor_mib = 4097").replace(
            "mem_low_hard_gib = 4.0", f"mem_low_hard_gib = {exact_gib}"
        )
        with tempfile.TemporaryDirectory() as td:
            cfg = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "f4097.toml", txt), self.reg)
            argv = ds_fleet.build_router_args(cfg)
            rendered_low = argv[argv.index("--mem-low-hard-gib") + 1]
            self.assertEqual(rendered_low, exact_gib)
            self.assertEqual(float(rendered_low) * 1_073_741_824.0, float(4097 * 1_048_576))

    def test_router_diag_bounds_events_only_default_and_timer_interval(self) -> None:
        base_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        timer_txt = (DEPLOY_DIR / "systemd" / "ds-diag-expire.timer").read_text(encoding="utf-8")
        self.assertIn("OnUnitActiveSec=5m", timer_txt)
        self.assertIn("RandomizedDelaySec=15", timer_txt)

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            # Even with diag_capture_dir == "", always emit --diag-events-only AND UnsetEnvironment=ROUTER_DIAG_*
            cfg_empty_diag = ds_fleet.load_and_validate_config(_write_toml(tdir, "empty_diag.toml", base_txt), self.reg)
            self.assertIn("--diag-events-only", ds_fleet.build_router_args(cfg_empty_diag))
            unit_empty_diag = ds_fleet.render_router_systemd_unit(cfg_empty_diag)
            self.assertIn("UnsetEnvironment=ROUTER_DIAG_CAPTURE_DIR", unit_empty_diag)
            self.assertIn("--diag-events-only", unit_empty_diag)

            # diag_capture_bodies = true without diag_capture_dir rejected
            bad_body = base_txt.replace("diag_capture_bodies = false", "diag_capture_bodies = true")
            with self.assertRaisesRegex(ds_fleet.FleetError, "diag_capture_bodies"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "bad_b.toml", bad_body), self.reg)

            diag_txt = base_txt.replace('diag_capture_dir = ""', 'diag_capture_dir = "/var/log/ds41-diag"')
            cfg_ev = ds_fleet.load_and_validate_config(_write_toml(tdir, "ev.toml", diag_txt), self.reg)
            self.assertIn("--diag-events-only", ds_fleet.build_router_args(cfg_ev))
            self.assertNotIn("UnsetEnvironment=ROUTER_DIAG_CAPTURE_DIR", ds_fleet.render_router_systemd_unit(cfg_ev))

            # Explicit opt-in omits --diag-events-only
            cfg_bd = ds_fleet.load_and_validate_config(
                _write_toml(tdir, "bd.toml", diag_txt.replace("diag_capture_bodies = false", "diag_capture_bodies = true")),
                self.reg,
            )
            self.assertNotIn("--diag-events-only", ds_fleet.build_router_args(cfg_bd))

            for ttl, mmib in ((1, 64), (72, 16384)):
                ok_txt = diag_txt.replace(
                    'diag_capture_dir = "/var/log/ds41-diag"',
                    f'diag_capture_dir = "/var/log/ds41-diag"\ndiag_capture_ttl_hours = {ttl}\ndiag_capture_max_mib = {mmib}',
                )
                cfg = ds_fleet.load_and_validate_config(_write_toml(tdir, f"ok_{ttl}_{mmib}.toml", ok_txt), self.reg)
                unit = ds_fleet.render_diag_expire_unit(cfg)
                self.assertIn(f"--diag-capture-ttl-hours {ttl}", unit)
                self.assertNotIn("--diag-capture-max-mib", unit)

            for bad_field, bad_val in (
                ("diag_capture_ttl_hours", 0),
                ("diag_capture_ttl_hours", 73),
                ("diag_capture_max_mib", 16),
                ("diag_capture_max_mib", 63),
                ("diag_capture_max_mib", 16385),
            ):
                bad_txt = diag_txt.replace(
                    'diag_capture_dir = "/var/log/ds41-diag"',
                    f'diag_capture_dir = "/var/log/ds41-diag"\n{bad_field} = {bad_val}',
                )
                with self.assertRaisesRegex(ds_fleet.FleetError, bad_field):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"bad_{bad_field}_{bad_val}.toml", bad_txt), self.reg)

    def test_rdp_rejects_non_canonical_tiers_and_accepts_canonical_zero_one(self) -> None:
        base_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            ok_txt = base_txt.replace(
                "[rings.rdp]\nenabled = false",
                '[rings.rdp]\nenabled = true\npack_path = "/srv/models/rdp/adapter.dsrdp"\nparts = "attn"\nverified_tiers = [0.0, 1.0]',
            )
            cfg = ds_fleet.load_and_validate_config(_write_toml(tdir, "rdp_ok.toml", ok_txt), self.reg)
            self.assertEqual(cfg["rings"][0]["rdp"]["verified_tiers"], [0.0, 1.0])

            for bad_tiers in ("[0.0, 0.5]", "[0.0, 1.5]", "[0.0]"):
                bad_txt = base_txt.replace(
                    "[rings.rdp]\nenabled = false",
                    f'[rings.rdp]\nenabled = true\npack_path = "/srv/models/rdp/adapter.dsrdp"\nparts = "attn"\nverified_tiers = {bad_tiers}',
                )
                with self.assertRaisesRegex(ds_fleet.FleetError, "canonical frontend tiers|out of allowed range"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"rdp_bad_{abs(hash(bad_tiers))}.toml", bad_txt), self.reg)

    def test_rejects_disabled_expert_adopt_h8_combo_and_keep_free_margin(self) -> None:
        base_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            b1 = _write_toml(tdir, "ea.toml", base_txt + '\n[rings.env_overrides]\nDS41_PAGE_KINDS_EXPERT_ADOPT = "1"\n')
            with self.assertRaisesRegex(ds_fleet.FleetError, "reserved key"):
                ds_fleet.load_and_validate_config(b1, self.reg)

            b2 = _write_toml(
                tdir, "h8.toml",
                base_txt + '\n[rings.env_overrides]\nDS41_CED_EARLY_C4 = "1"\nDS41_PF_SCRATCH = "0"\nDS41_CED_C4_FUSED_IDX_AG = "0"\nDS41_CQSP64_PHYS_CACHE = "0"\n',
            )
            cfg2 = ds_fleet.load_and_validate_config(b2, self.reg)
            with self.assertRaisesRegex(ds_fleet.FleetError, "H8 4-switch"):
                ds_fleet.build_launch_specs(cfg2, cfg2["rings"][0], "v1.0.0", self.reg)

            b3 = _write_toml(tdir, "kf.toml", base_txt + '\n[rings.env_overrides]\nDS41_PAGE_KINDS_KEEP_FREE_MIB = "4200"\n')
            with self.assertRaisesRegex(ds_fleet.FleetError, "DS41_PAGE_KINDS_KEEP_FREE_MIB"):
                ds_fleet.load_and_validate_config(b3, self.reg)

    def test_rejects_path_and_port_collisions_when_router_colocated(self) -> None:
        base_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            coloc_port = base_txt.replace('ssh = "ds41@198.51.100.10"', 'ssh = "ds41@198.51.100.11"').replace("data_port = 30000", "data_port = 8000")
            with self.assertRaisesRegex(ds_fleet.FleetError, "port_collision"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "cp.toml", coloc_port), self.reg)

            coloc_path = base_txt.replace('client_keys = "/etc/ds41-fleet/secrets/router-client-keys"', 'client_keys = "/etc/ds41-fleet/secrets/router-cp-keys"')
            with self.assertRaisesRegex(ds_fleet.FleetError, "managed_path_collision"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "kp.toml", coloc_path), self.reg)


class TestInitKeysAndRender(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = ds_fleet.load_registry()
        self.multi_cfg = ds_fleet.load_and_validate_config(DEPLOY_DIR / "multi-ring.toml.example", self.reg)

    def test_init_keys_permissions_parity_no_leak_and_refuses_overwrite_or_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            kdir = pathlib.Path(td) / "keys"
            res = ds_fleet.cmd_init_keys(self.multi_cfg, kdir)
            self.assertTrue(res["ok"])
            self.assertEqual(stat.S_IMODE(kdir.stat().st_mode), 0o700)

            lane_raw = (kdir / "lane.api-key").read_text(encoding="utf-8").strip()
            lane_env = (kdir / "router-lane-key.env").read_text(encoding="utf-8").strip()
            self.assertEqual(lane_env, f"LANE_API_KEY={lane_raw}")
            client_doc = json.loads((kdir / "router-client-keys").read_text(encoding="utf-8").strip())
            cp_doc = json.loads((kdir / "router-cp-keys").read_text(encoding="utf-8").strip())
            self.assertEqual(cp_doc["role"], "admin")
            self.assertEqual(client_doc["allowed_lambdas"], [0.0])

            manifest_txt = (kdir / "keys-manifest.json").read_text(encoding="utf-8")
            ret_txt = json.dumps(res)
            for secret in (lane_raw, client_doc["key"], cp_doc["key"]):
                self.assertNotIn(secret, manifest_txt)
                self.assertNotIn(secret, ret_txt)

            for fn in ("lane.api-key", "router-lane-key.env", "router-client-keys", "router-cp-keys", "keys-manifest.json"):
                self.assertEqual(stat.S_IMODE((kdir / fn).stat().st_mode), 0o600)

            with self.assertRaisesRegex(ds_fleet.FleetError, "--force"):
                ds_fleet.cmd_init_keys(self.multi_cfg, kdir, force=False)

            res2 = ds_fleet.cmd_init_keys(self.multi_cfg, kdir, force=True)
            self.assertTrue(res2["ok"])
            self.assertNotEqual((kdir / "lane.api-key").read_text(encoding="utf-8").strip(), lane_raw)

            sym = pathlib.Path(td) / "sym-keys"
            sym.symlink_to(kdir)
            with self.assertRaisesRegex(ds_fleet.FleetError, "symlink"):
                ds_fleet.cmd_init_keys(self.multi_cfg, sym, force=True)

    def test_render_determinism_exclude_ring_safe_force_and_concurrent_race_protection(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            out1 = tdir / "bundle1"
            out2 = tdir / "bundle2"
            r1 = ds_fleet.cmd_render(self.multi_cfg, self.reg, out1, release_id="v1.0.0", safety_store_id="a" * 32)
            r2 = ds_fleet.cmd_render(self.multi_cfg, self.reg, out2, release_id="v1.0.0", safety_store_id="a" * 32)
            self.assertTrue(r1["ok"] and r2["ok"])
            self.assertEqual((out1 / "SHA256SUMS").read_bytes(), (out2 / "SHA256SUMS").read_bytes())

            # Rendered workers.json MUST be compact (zero spaces) so dr-admin.py urlencode + router percent_decode round-trips cleanly!
            wjson_raw = (out1 / "hosts/198.51.100.10/router/workers.json").read_text(encoding="utf-8").strip()
            self.assertNotIn(" ", wjson_raw)
            self.assertNotIn("\n", wjson_raw)
            encoded_qs = urllib.parse.urlencode([("rollback_workers_json", wjson_raw)])
            self.assertNotIn("+", encoded_qs)
            # Simulate router/src/server.rs percent_decode (does NOT convert '+' to space)
            _, enc_val = encoded_qs.split("=", 1)
            decoded_by_router = urllib.parse.unquote(enc_val)
            self.assertEqual(json.loads(decoded_by_router), json.loads(wjson_raw))

            # --exclude-ring omits ring-a from WORKERS_JSON while keeping it in ALLOWED_WORKER_URLS
            out_ex = tdir / "bundle-no-ring-a"
            ds_fleet.cmd_render(
                self.multi_cfg, self.reg, out_ex,
                release_id="v1.0.1", safety_store_id="a" * 32, exclude_rings=["ring-a"],
            )
            wenv_ex = (out_ex / "hosts/198.51.100.10/router/workers.env").read_text(encoding="utf-8")
            self.assertIn("http://198.51.100.11:8000", wenv_ex)
            wjson_ex = json.loads((out_ex / "hosts/198.51.100.10/router/workers.json").read_text(encoding="utf-8"))
            self.assertEqual([w["id"] for w in wjson_ex], ["ring-b"])

            # Excluding every ring without --bootstrap-empty fails closed
            with self.assertRaisesRegex(ds_fleet.FleetError, "--bootstrap-empty"):
                ds_fleet.cmd_render(
                    self.multi_cfg, self.reg, tdir / "bundle-empty-err",
                    release_id="v1.0.1", exclude_rings=["ring-a", "ring-b"],
                )

            # Safe --force succeeds on unmodified bundle; refuses keys dir & unrelated files
            ds_fleet.cmd_render(self.multi_cfg, self.reg, out1, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertEqual(json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))["release_id"], "v1.0.1")

            kdir = tdir / "keys-protect"
            ds_fleet.cmd_init_keys(self.multi_cfg, kdir)
            with self.assertRaisesRegex(ds_fleet.FleetError, "non-bundle directory"):
                ds_fleet.cmd_render(self.multi_cfg, self.reg, kdir, release_id="v1.0.0", force=True)
            self.assertTrue((kdir / "lane.api-key").is_file())

            # Concurrent creation of initially-absent target during staging MUST fail & preserve created files!
            race_absent = tdir / "race-absent"
            real_verify = ds_fleet.verify_rendered_bundle

            def create_concurrent_target(p: pathlib.Path) -> dict[str, Any]:
                res = real_verify(p)
                race_absent.mkdir(exist_ok=True)
                (race_absent / "precious.txt").write_text("do-not-delete", encoding="utf-8")
                return res

            with mock.patch("ds_fleet.verify_rendered_bundle", side_effect=create_concurrent_target):
                with self.assertRaisesRegex(ds_fleet.FleetError, "concurrent creation"):
                    ds_fleet.cmd_render(self.multi_cfg, self.reg, race_absent, release_id="v1.0.0", force=False)
            self.assertEqual((race_absent / "precious.txt").read_text(encoding="utf-8"), "do-not-delete")

            # Concurrent unrelated file dropped into existing bundle during --force staging MUST abort & restore!
            def drop_unrelated_during_staging(p: pathlib.Path) -> dict[str, Any]:
                res = real_verify(p)
                (out1 / "concurrent-drop.txt").write_text("keep-me", encoding="utf-8")
                return res

            with mock.patch("ds_fleet.verify_rendered_bundle", side_effect=drop_unrelated_during_staging):
                with self.assertRaisesRegex(ds_fleet.FleetError, "unrelated file"):
                    ds_fleet.cmd_render(self.multi_cfg, self.reg, out1, release_id="v1.0.2", force=True)
            self.assertEqual((out1 / "concurrent-drop.txt").read_text(encoding="utf-8"), "keep-me")
            (out1 / "concurrent-drop.txt").unlink()

            # Concurrent target replacement right before atomic directory exchange MUST detect displaced inode mismatch & restore it!
            other_bundle = tdir / "other-valid-bundle"
            ds_fleet.cmd_render(self.multi_cfg, self.reg, other_bundle, release_id="v9.9.9", safety_store_id="c" * 32)
            real_exch_r = ds_fleet._atomic_exchange_dirs
            swapped = {"done": False}

            def race_swap_on_displace(src: pathlib.Path, dst: pathlib.Path) -> bool:
                if not swapped["done"] and dst == out1:
                    swapped["done"] = True
                    # Simulate external actor replacing out1 with a different valid bundle right before atomic exchange!
                    orig_moved = tdir / "orig-moved-aside"
                    os.rename(out1, orig_moved)
                    os.rename(other_bundle, out1)
                return real_exch_r(src, dst)

            with mock.patch("ds_fleet._atomic_exchange_dirs", side_effect=race_swap_on_displace):
                with self.assertRaisesRegex(ds_fleet.FleetError, "replaced concurrently before atomic exchange"):
                    ds_fleet.cmd_render(self.multi_cfg, self.reg, out1, release_id="v1.0.3", force=True)
            # The replacement bundle was swapped back intact to out1 and NOT deleted!
            self.assertEqual(json.loads((out1 / "manifest.json").read_text(encoding="utf-8"))["release_id"], "v9.9.9")

    def test_ssh_remote_command_executes_via_posix_shell_with_json_stdin(self) -> None:
        ssh_argv = ds_fleet.SshRunner.build_ssh_argv("ds41@198.51.100.11", timeout=15)
        self.assertIn("--", ssh_argv)
        remote_cmd = ssh_argv[-1]
        self.assertNotIn("\n", remote_cmd)
        # Linux MAX_ARG_STRLEN on 4 KiB-page systems is 131,072 bytes per argv element; enforce <= 65,536 bytes!
        for arg in ssh_argv:
            self.assertLess(
                len(arg.encode("utf-8")),
                65536,
                f"SSH argv element too large for Linux MAX_ARG_STRLEN: {len(arg.encode('utf-8'))} bytes",
            )
        payload = {"mode": "status", "units": [], "symlinks": []}
        proc = subprocess.run(
            ["/bin/sh", "-c", remote_cmd],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertTrue(doc["ok"])
        self.assertEqual(doc["units"], {})
        self.assertEqual(doc["links"], {})


class TestPreflightStatusVerify(unittest.TestCase):
    def setUp(self) -> None:
        self.reg = ds_fleet.load_registry()
        self.cfg = ds_fleet.load_and_validate_config(DEPLOY_DIR / "multi-ring.toml.example", self.reg)
        self.lane_sha = hashlib.sha256(b"shared-lane-secret").hexdigest()
        self.hc_vals = ds_fleet.build_host_credit_env(self.cfg, self.reg)
        self.ssid = "b" * 32

    def _preflight_ok_handler(self, ssh_target: str, req: dict[str, Any]) -> dict[str, Any]:
        del ssh_target
        client_sha = hashlib.sha256(b"distinct-client-secret").hexdigest()
        admin_sha = hashlib.sha256(b"distinct-admin-secret").hexdigest()
        klist = []
        for k in req["keys"]:
            entry: dict[str, Any] = {
                "path": k["path"],
                "exists": True,
                "mode": "0o600",
                "mode_ok": True,
                "valid": True,
                "secret_sha256": self.lane_sha if k["kind"] in ("raw_lane", "lane_env") else hashlib.sha256(k["path"].encode()).hexdigest(),
            }
            if k["kind"] == "client_keys":
                entry["entry_key_sha256s"] = [client_sha]
            elif k["kind"] == "cp_keys":
                entry["cp_entries_meta"] = [{"is_admin": True, "secret_sha256": admin_sha}]
            klist.append(entry)
        ret: dict[str, Any] = {
            "ok": True,
            "mem_avail_mib": 16384.0,
            "checks": {
                "service_user": {"exists": True, "uid": 1001, "non_root": True},
                "systemd": {"ok": True},
                "binaries": {b: {"exists": True, "executable": True} for b in req["binaries"]},
                "ldd": {t: {"ok": True, "missing": []} for t in req["ldd_targets"]},
                "required_files": {f: {"exists": True, "readable": True, "ok": True} for f in req["required_files"]},
                "rank_env_files": {
                    r["path"]: {
                        "exists": True, "readable": True, "ok": True,
                        "missing_keys": [], "mismatched_keys": [], "unexpected_keys": [],
                        "duplicate_keys": [], "malformed_lines": 0,
                    }
                    for r in req.get("rank_env_files", [])
                },
                "disks": {d["path"]: {"free_gib": 256.0, "min_free_gib": d["min_free_gib"], "ok": True} for d in req["disk_checks"]},
                "rdma": {dev: True for dev in req["rdma_devices"]},
                "host_credit_env": {"exists": True, "values": dict(self.hc_vals), "unexpected_keys": [], "invalid_value_keys": [], "duplicate_keys": [], "malformed_lines": 0},
                "immutable_paths": {
                    p: {"exists": True, "ok": True, "uid": 0, "mode": "0o755", "error": None}
                    for p in req.get("immutable_paths", [])
                },
                "keys": klist,
            },
        }
        if req.get("router_workers_env_file"):
            acsv, wlist = ds_fleet.build_router_workers(self.cfg)
            ret["checks"]["router_workers_env"] = {
                "exists": True,
                "readable": True,
                "values": {
                    "ALLOWED_WORKER_URLS": acsv,
                    "WORKERS_JSON": json.dumps(wlist, separators=(",", ":"), sort_keys=True),
                },
                "unexpected_keys": [],
                "invalid_value_keys": [],
                "duplicate_keys": [],
                "malformed_lines": 0,
            }
        return ret

    def test_preflight_pass_key_mismatch_and_rdp_all_ranks(self) -> None:
        runner = FakeRunner(self._preflight_ok_handler)
        res = ds_fleet.cmd_preflight(self.cfg, self.reg, runner)
        self.assertTrue(res["ok"], res["failures"])
        self.assertEqual(len(runner.calls), 9)

        rdp_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8").replace(
            "[rings.rdp]\nenabled = false",
            '[rings.rdp]\nenabled = true\npack_path = "/srv/models/rdp/adapter.dsrdp"\nparts = "attn"\nverified_tiers = [0.0, 1.0]',
        )
        with tempfile.TemporaryDirectory() as td:
            rdp_cfg = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "rdp.toml", rdp_txt), self.reg)
            rdp_runner = FakeRunner(self._preflight_ok_handler)
            res_rdp = ds_fleet.cmd_preflight(rdp_cfg, self.reg, rdp_runner)
            self.assertTrue(res_rdp["ok"], res_rdp["failures"])
            for _, req in rdp_runner.calls:
                self.assertIn("/srv/models/rdp/adapter.dsrdp", req["required_files"])

    def _verify_ok_handler(
        self,
        ssh_target: str,
        req: dict[str, Any],
        *,
        exclude_ring_in_env: str | None = None,
        cfg_override: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        use_cfg = cfg_override or self.cfg
        now_ts = time.time()
        units = {}
        links = {}
        for u in req["units"]:
            if u == "deepseek-router.service":
                units[u] = {"ActiveState": "active", "SubState": "running", "MainPID": "500", "proc_exe": "/opt/ds41-fleet/router/releases/v1.0.0/bin/deepseek-router"}
            elif u == "ds-diag-expire.timer":
                units[u] = {"ActiveState": "active", "SubState": "waiting", "UnitFileState": "enabled"}
            elif u == "ds-diag-expire.service":
                units[u] = {"ActiveState": "inactive", "SubState": "dead", "UnitFileState": "static"}
            else:
                rid = "ring-a" if "ring-a" in u else ("ring-b" if "ring-b" in u else "ring-c")
                units[u] = {"ActiveState": "active", "SubState": "running", "MainPID": "600", "proc_exe": f"/opt/ds41-fleet/rings/{rid}/releases/v1.0.0/bin/ds41-serve"}
        for lk in req["symlinks"]:
            links[lk] = lk.replace("/current", "/releases/v1.0.0")
        doc: dict[str, Any] = {"ok": True, "probe_unix_ts": now_ts, "mem_avail_mib": 16384.0, "units": units, "links": links}
        inst_id = (
            "a" * 32 if "198.51.100.11" in ssh_target else (
                "b" * 32 if "198.51.100.21" in ssh_target else (
                    "c" * 32 if "198.51.100.31" in ssh_target else "a" * 32
                )
            )
        )
        if req.get("engine_bind") and req.get("mode") == "verify":
            eb = req["engine_bind"]
            eb_pid = int((units.get(eb["unit"]) or {}).get("MainPID", "600"))
            doc["pre_listener"] = {
                "host": eb["host"], "port": int(eb["port"]), "pid": eb_pid,
                "inodes": ["90001"], "state": "owned_by_pid", "owned_by_pid": True,
            }
            doc["post_listener"] = {
                "host": eb["host"], "port": int(eb["port"]), "pid": eb_pid,
                "inodes": ["90001"], "state": "owned_by_pid", "owned_by_pid": True,
            }
            doc["post_units"] = {k: dict(v) for k, v in units.items()}
        if req.get("api_key_file") and req.get("mode") == "verify":
            doc["api_key_file_check"] = {
                "path": req["api_key_file"],
                "exists": True,
                "mode": "0o600",
                "mode_ok": True,
                "valid": True,
                "secret_sha256": self.lane_sha,
                "error": None,
            }
            if req.get("engine_auth_url") or req.get("engine_url"):
                matched_ring = next(
                    (r for r in use_cfg["rings"] if any(n["ssh"] == ssh_target for n in r["nodes"])),
                    use_cfg["rings"][0],
                )
                doc["engine_auth"] = {
                    "status": 200,
                    "ok": True,
                    "worker_instance_id": inst_id,
                    "models": ds_fleet._expected_ring_model_ids(matched_ring),
                    "models_match_expected": True,
                    "duplicate_model_count": 0,
                    "unexpected_model_count": 0,
                    "missing_model_count": 0,
                    "error": None,
                }
        if req.get("engine_url"):
            matched_ring_http = next(
                (r for r in use_cfg["rings"] if any(n["ssh"] == ssh_target for n in r["nodes"])),
                use_cfg["rings"][0],
            )
            keys = [n["load_key"] for n in sorted(matched_ring_http["nodes"], key=lambda x: int(x["rank"]))]
            doc["engine_http"] = {
                "health": {"status": 200, "worker_instance_id": inst_id, "body": {"status": "ok"}},
                "load": {
                    "status": 200,
                    "worker_instance_id": inst_id,
                    "body": {
                        "schema_version": 2,
                        "worker_instance_id": inst_id,
                        "engine_load_supported": True,
                        "maint": False,
                        "engine_stats": "live",
                        "engine_gen": "0000000000000001",
                        "max_slots": int(matched_ring_http["max_slots"]),
                        "active_slots": 0,
                        "queued_reqs": 0,
                        "rdp_selector_contract": 2,
                        "rdp_allow": (
                            list(matched_ring_http["rdp"]["verified_tiers"])
                            if (matched_ring_http.get("rdp") or {}).get("enabled")
                            else [0.0]
                        ),
                        "math_prov_sig": "0x0000000000000000",
                        "disk_tier_active": True,
                        "hosts": [
                            {"host": k, "mem_avail_gib": 16.5, "mem_credit_gib": 12.5, "at": now_ts - 1.0, "fresh": True}
                            for k in keys
                        ],
                        "min_mem_credit_gib": 12.5,
                        "sched_switches": {"reuse_exact": 0},
                    },
                },
                "vision": {"status": 200, "worker_instance_id": inst_id, "body": {"status": "ok", "ready": True, "vision_enabled": True, "external_vision": False, "mode": "native"}},
            }
            if req.get("smoke"):
                doc["smoke"] = {"status": 200, "ok": True, "worker_instance_id": inst_id}
            doc["post_probe_unix_ts"] = now_ts + 0.1
            doc["post_load"] = json.loads(json.dumps(doc["engine_http"]["load"]))
            doc["post_units"] = {k: dict(v) for k, v in units.items()}
        if req.get("router"):
            allowed_csv, startup_workers = ds_fleet.build_router_workers(
                use_cfg,
                exclude_rings=({exclude_ring_in_env} if exclude_ring_in_env else None),
            )
            allowed_exact = sorted({ds_fleet._normalize_exact_worker_url(u) for u in allowed_csv.split(",") if u.strip()})
            want_exec_argv = ds_fleet.build_router_args(use_cfg, bootstrap_empty=False, safety_store_id=self.ssid)
            hc_vals = ds_fleet.build_host_credit_env(use_cfg, self.reg)
            hc_keys = sorted(hc_vals.keys())
            want_unit_txt = ds_fleet.render_router_systemd_unit(use_cfg, bootstrap_empty=False, safety_store_id=self.ssid)
            want_unit_sha = hashlib.sha256(want_unit_txt.encode("utf-8")).hexdigest()
            want_unset = list(ds_fleet._MANDATORY_ROUTER_UNSET_ENV)
            if not (use_cfg.get("router") or {}).get("diag_capture_dir"):
                want_unset.extend(ds_fleet._DIAG_ROUTER_UNSET_ENV)
            client_sha = hashlib.sha256(b"distinct-client-secret").hexdigest()
            admin_sha = hashlib.sha256(b"distinct-admin-secret").hexdigest()
            doc["router"] = {
                "readiness": {"status": 200, "body": {"status": "ready", "draining": False, "eligible": 2, "total": 2}},
                "workers_env": {
                    "ALLOWED_WORKER_URLS": allowed_csv,
                    "WORKERS_JSON": json.dumps(startup_workers, separators=(",", ":"), sort_keys=True),
                },
                "workers_env_meta": {
                    "present_keys": ["ALLOWED_WORKER_URLS", "WORKERS_JSON"],
                    "unexpected_keys": [],
                    "invalid_value_keys": [],
                    "duplicate_keys": [],
                    "malformed_lines": 0,
                },
                "host_credit_env": {
                    "exists": True,
                    "values": dict(hc_vals),
                    "present_keys": hc_keys,
                    "unexpected_keys": [],
                    "invalid_value_keys": [],
                    "duplicate_keys": [],
                    "malformed_lines": 0,
                },
                "data_listener": {
                    "host": use_cfg["router"]["data_host"],
                    "port": int(use_cfg["router"]["data_port"]),
                    "pid": 500,
                    "inodes": ["80001"],
                    "state": "owned_by_pid",
                    "owned_by_pid": True,
                },
                "admin_listener": {
                    "host": use_cfg["router"]["admin_host"],
                    "port": int(use_cfg["router"]["admin_port"]),
                    "pid": 500,
                    "inodes": ["80002"],
                    "state": "owned_by_pid",
                    "owned_by_pid": True,
                },
                "lane_key_env_check": {
                    "path": use_cfg["router"]["lane_key_env"],
                    "exists": True,
                    "mode": "0o600",
                    "mode_ok": True,
                    "valid": True,
                    "secret_sha256": self.lane_sha,
                    "unexpected_keys": [],
                    "duplicate_keys": [],
                    "malformed_lines": 0,
                    "error": None,
                },
                "client_keys_check": {
                    "path": use_cfg["router"]["client_keys"],
                    "exists": True,
                    "mode": "0o600",
                    "mode_ok": True,
                    "valid": True,
                    "secret_sha256": client_sha,
                    "entry_key_sha256s": [client_sha],
                    "error": None,
                },
                "cp_keys_check": {
                    "path": use_cfg["router"]["cp_keys"],
                    "exists": True,
                    "mode": "0o600",
                    "mode_ok": True,
                    "valid": True,
                    "secret_sha256": admin_sha,
                    "cp_entries_meta": [{"is_admin": True, "secret_sha256": admin_sha}],
                    "error": None,
                },
                "startup_membership": {
                    "fragment_path": "/etc/systemd/system/deepseek-router.service",
                    "fragment_sha256": want_unit_sha,
                    "fragment_error": None,
                    "dropin_paths": [],
                    "need_daemon_reload": "no",
                    "pass_environment": [],
                    "unit_env_files": [
                        "/etc/ds41-fleet/host-credit.env",
                        "/etc/ds41-fleet/secrets/router-lane-key.env",
                        "/etc/ds41-fleet/router-workers.env",
                    ],
                    "unit_env_file_entries": [
                        {"path": "/etc/ds41-fleet/host-credit.env", "ignore_errors": False},
                        {"path": "/etc/ds41-fleet/secrets/router-lane-key.env", "ignore_errors": False},
                        {"path": "/etc/ds41-fleet/router-workers.env", "ignore_errors": False},
                    ],
                    "unset_env_names": list(want_unset),
                    "unset_env_assignment_count": 0,
                    "unset_env_unknown_count": 0,
                    "exec_start_count": 1,
                    "exec_path_matches_expected": True,
                    "exec_argv_matches_expected": True,
                    "exec_argv_len": len(want_exec_argv),
                    "expected_exec_argv_len": len(want_exec_argv),
                    "exec_argv_mismatch_indices": [],
                    "exec_argv_unexpected_flags": [],
                    "exec_argv_unknown_flags": 0,
                    "has_workers_json_arg": False,
                    "has_allowed_urls_arg": False,
                    "has_bootstrap_empty_arg": False,
                    "has_ephemeral_state_arg": False,
                    "state_path_matches_expected": True,
                    "state_path_arg_count": 1,
                    "safety_store_pin_args": [self.ssid],
                    "invalid_safety_store_pin_count": 0,
                    "inline_env_keys": ["MALLOC_ARENA_MAX", "MALLOC_MMAP_THRESHOLD_"],
                    "inline_membership_keys": [],
                    "other_env_file_membership_keys": [],
                    "env_file_keys": {
                        "/etc/ds41-fleet/host-credit.env": hc_keys,
                        "/etc/ds41-fleet/secrets/router-lane-key.env": ["LANE_API_KEY"],
                        "/etc/ds41-fleet/router-workers.env": ["ALLOWED_WORKER_URLS", "WORKERS_JSON"],
                    },
                    "env_file_duplicate_keys": {},
                    "unreadable_env_files": [],
                    "env_files_parse_error": None,
                },
                "diag_runtime": {
                    "cmdline_capture_dir": None,
                    "cmdline_events_only": True,
                    "cmdline_ttl_hours": None,
                    "cmdline_max_mib": None,
                    "env_diag": {},
                    "env_diag_error": None,
                    "env_diag_unknown_count": 0,
                    "env_diag_invalid_count": 0,
                    "unset_environment": list(want_unset),
                    "env_file_diag_keys": [],
                },
                "workers": {
                    "router_run_id": "run-1",
                    "loaded_lane_key_sha256": self.lane_sha,
                    "admit_generation": 1,
                    "inventory_epoch": 1,
                    "draining": False,
                    "clean_shutdown_allowed": True,
                    "in_flight_admin_writes": 0,
                    "allowed_worker_urls": allowed_exact,
                    "ephemeral_state": False,
                    "safety_store_persistent": True,
                    "safety_store_dirty": False,
                    "safety_store_id": self.ssid,
                    "unclean_crash_epoch": 0,
                    "unclean_coverage_reconciled_epoch": 0,
                    "pending_add_ids": [],
                    "pending_add_endpoints": [],
                    "pending_delete_workers": [],
                    "unsettled_worker_writes": [],
                    "quarantined_startup_workers": [],
                    "endpoint_stop_fences": [],
                    "workers": [
                        {
                            "id": r["id"],
                            "url": ds_fleet._format_http_url(r["bind_host"], r["port"]),
                            "expected_hosts": [n["load_key"] for n in sorted(r["nodes"], key=lambda x: int(x["rank"]))],
                            "eligible": True,
                            "routable_cold": True,
                            "state": "healthy",
                            "maint": False,
                            "max_slots": int(r["max_slots"]),
                            "active_slots": 0,
                            "queued_reqs": 0,
                            "models": ds_fleet._expected_ring_model_ids(r),
                            "reg_gen": 1,
                            "last_worker_instance_id": ("a" * 32 if r["id"] == "ring-a" else ("b" * 32 if r["id"] == "ring-b" else "c" * 32)),
                            "v2_transport_verified": True,
                            "v2_transport_verified_instance": ("a" * 32 if r["id"] == "ring-a" else ("b" * 32 if r["id"] == "ring-b" else "c" * 32)),
                            "v2_handshake_transport_veto": False,
                            "rdp_selector_contract": 2,
                            "last_confirmed_rdp_selector_contract": 2,
                            "has_seen_authoritative_rdp_allow": True,
                            "rdp_tiers_source": "authoritative_load",
                            "uncertain_safety": False,
                            "uncertain_tier_safety": False,
                            "coverage_snapshot": {
                                "had_confirmed_v2": True,
                                "protected_tiers": [float(t) for t in ((r.get("rdp") or {}).get("verified_tiers") or []) if float(t) != 0.0],
                            },
                            "admit_op_id": f"admit-init-{r['id']}",
                            "delete_generation": 0,
                            "committed_reg_epoch": 1,
                            "coverage_rev": 1,
                        }
                        for r in use_cfg["rings"]
                    ],
                },
                "safety_store_lock": {
                    "path": "/var/lib/deepseek-router/router-state.db.lock",
                    "state": "held_by_router",
                    "held_by_router_pid": True,
                },
                "safety_store": {
                    "resolved_db_path": "/var/lib/deepseek-router/router-state.db",
                    "db_exists": True,
                    "safety_store_persistent": True,
                    "safety_store_id": self.ssid,
                    "active_run": True,
                    "store_lock_uncontested": False,
                    "unclean_crash_epoch": 0,
                    "unclean_coverage_reconciled_epoch": 0,
                    "active_stop_fences": [],
                    "pending_admit_records": [],
                    "records": [
                        {
                            "worker_id": r["id"],
                            "url": ds_fleet._format_http_url(r["bind_host"], r["port"]),
                            "committed_registered": (r["id"] != exclude_ring_in_env),
                            "committed_reg_epoch": 1,
                            "coverage_rev": 1,
                            "pending_admit_op": None,
                            "pending_admit_run_id": None,
                            "uncertain_safety": False,
                            "uncertain_tier_safety": False,
                        }
                        for r in use_cfg["rings"]
                    ],
                },
            }
            if req["router"].get("smoke"):
                doc["router"]["smoke"] = {"status": 200, "ok": True}
            if req["router"].get("rdp_smoke"):
                doc["router"]["smoke_rdp"] = {"status": 200, "ok": True}
            if (use_cfg.get("router") or {}).get("diag_capture_dir"):
                doc["router"]["diag_expire_audit"] = {
                    "timer": {
                        "fragment_path": "/etc/systemd/system/ds-diag-expire.timer",
                        "fragment_sha256": hashlib.sha256(ds_fleet.render_diag_expire_timer().encode("utf-8")).hexdigest(),
                        "fragment_error": None,
                        "dropin_paths": [],
                        "need_daemon_reload": "no",
                        "unit_file_state": "enabled",
                        "active_state": "active",
                        "sub_state": "waiting",
                        "triggers": "ds-diag-expire.service",
                        "next_elapse_monotonic": "5min 0s",
                        "next_elapse_realtime": "n/a",
                        "active_enter_unix_s": now_ts - 600.0,
                        "show_error": None,
                    },
                    "service": {
                        "fragment_path": "/etc/systemd/system/ds-diag-expire.service",
                        "fragment_sha256": hashlib.sha256(ds_fleet.render_diag_expire_unit(use_cfg).encode("utf-8")).hexdigest(),
                        "fragment_error": None,
                        "dropin_paths": [],
                        "need_daemon_reload": "no",
                        "active_state": "inactive",
                        "sub_state": "dead",
                        "result": "success",
                        "exec_main_status": "0",
                        "last_start_unix_s": now_ts - 120.0,
                        "last_exit_unix_s": now_ts - 119.0,
                        "exec_start_count": 1,
                        "exec_path_matches_expected": True,
                        "exec_argv_matches_expected": True,
                        "show_error": None,
                    },
                }
        return doc

    def test_verify_strict_hosts_credit_ownership_rdp_types_and_off_pool_concurrency(self) -> None:
        vf = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(self._verify_ok_handler),
            expected_release_id="v1.0.0",
            expected_router_release_id="v1.0.0",
            expected_safety_store_id=self.ssid,
            smoke=True,
        )
        self.assertTrue(vf["ok"], vf["failures"])

        # Reject zero credit (< 16 MiB) and wrong rank keys in /health/load
        def bad_hosts(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "engine_http" in d and "198.51.100.11" in ssh:
                d["engine_http"]["load"]["body"]["hosts"][0]["host"] = "wrong0"
                d["engine_http"]["load"]["body"]["hosts"][1]["mem_credit_gib"] = 0.0
                d["engine_http"]["load"]["body"]["min_mem_credit_gib"] = 0.0
            return d

        r_bh = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(bad_hosts), ring_id="ring-a")
        self.assertFalse(r_bh["ok"])
        self.assertTrue(any("rank keys" in f for f in r_bh["failures"]))
        self.assertTrue(any("cold request headroom" in f for f in r_bh["failures"]))

        # Reject stale/unlocked inactive safety store copy (active_run=False, store_lock_uncontested=True)
        def stale_db_copy(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                d["router"]["safety_store"]["active_run"] = False
                d["router"]["safety_store"]["store_lock_uncontested"] = True
                d["router"]["safety_store"]["resolved_db_path"] = "/var/tmp/other.db"
            return d

        r_st = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(stale_db_copy))
        self.assertFalse(r_st["ok"])
        self.assertTrue(any("active_run" in f for f in r_st["failures"]))
        self.assertTrue(any("lock is uncontested" in f for f in r_st["failures"]))
        self.assertTrue(any("resolved_db_path" in f for f in r_st["failures"]))

        # Reject invalid JSON types in rdp_allow (e.g. [False] or ["0.0"]) cleanly without exception!
        for bad_allow in ([False], ["0.0"], [None], "bad"):
            def bad_rdp(ssh: str, req: dict[str, Any], val: Any = bad_allow) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d and "198.51.100.11" in ssh:
                    d["engine_http"]["load"]["body"]["rdp_allow"] = val
                return d

            r_br = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(bad_rdp), ring_id="ring-a")
            self.assertFalse(r_br["ok"], f"rdp_allow={bad_allow!r} must fail")
            self.assertTrue(any("rdp_allow" in f for f in r_br["failures"]))

        # Off-pool: pass when fenced (live + durable parity), restart-safe workers.env installed, & clean
        def off_pool_base(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                live_f = {
                    "worker_id": "ring-a",
                    "endpoint": "http://198.51.100.11:8000",
                    "op_id": "sf-ring-a-v101",
                    "fence_gen": 2,
                    "auth_mode": "coverage_verified",
                    "removal_committed": True,
                    "coverage_verified": True,
                    "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                disk_f = dict(live_f)
                disk_f.pop("clearing_by", None)
                disk_f["active"] = True
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [disk_f]
            return d

        vf_op = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(off_pool_base),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-ring-a-v101",
            expected_release_id="v1.0.0", expected_safety_store_id=self.ssid, smoke=True,
        )
        self.assertTrue(vf_op["ok"], vf_op["failures"])

        def off_pool_concurrent_admit(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_base(ssh, req)
            if "router" in d:
                d["router"]["workers"]["pending_add_ids"] = ["ring-a"]
                d["router"]["workers"]["endpoint_stop_fences"][0]["clearing_by"] = "admit-race-1"
            return d

        vf_race = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(off_pool_concurrent_admit),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-ring-a-v101",
        )
        self.assertFalse(vf_race["ok"])
        self.assertTrue(any("pending admission" in f for f in vf_race["failures"]))
        self.assertTrue(any("clearing_by" in f for f in vf_race["failures"]))

    def test_verify_rejects_stale_timestamps_durable_pending_bad_sibling_bad_workers_env_diag_and_midverify_drift(self) -> None:
        # 1. Rank 'at' timestamp validation: missing, stale (> load_stale_secs), future (< -30s), bool/malformed
        now_ts = time.time()
        for bad_at, expect_pat in (
            (None, "missing or malformed 'at'"),
            (False, "missing or malformed 'at'"),
            ("not-a-ts", "missing or malformed 'at'"),
            (now_ts - 60.0, "timestamp stale"),
            (now_ts + 45.0, "skewed into future"),
        ):
            def bad_ts_handler(ssh: str, req: dict[str, Any], val: Any = bad_at) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d and "198.51.100.11" in ssh:
                    d["probe_unix_ts"] = now_ts
                    if val is None:
                        d["engine_http"]["load"]["body"]["hosts"][0].pop("at", None)
                    else:
                        d["engine_http"]["load"]["body"]["hosts"][0]["at"] = val
                return d

            r_ts = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(bad_ts_handler), ring_id="ring-a")
            self.assertFalse(r_ts["ok"], f"expected failure for at={bad_at!r}")
            self.assertTrue(any(expect_pat in f for f in r_ts["failures"]), r_ts["failures"])

        # 2. In-pool verify rejects forgotten workers.env restore (still excluding ring-a) & residual ROUTER_DIAG_CAPTURE_DIR
        def stale_wenv_and_diag(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["diag_runtime"]["env_diag"] = {"ROUTER_DIAG_CAPTURE_DIR": "/var/tmp/leaked-diag"}
                d["router"]["diag_runtime"]["cmdline_events_only"] = False
            return d

        r_wd = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(stale_wenv_and_diag), ring_id="ring-a")
        self.assertFalse(r_wd["ok"])
        self.assertTrue(any("installed workers.env WORKERS_JSON" in f for f in r_wd["failures"]))
        self.assertTrue(any("--diag-events-only" in f for f in r_wd["failures"]))
        self.assertTrue(any("live process env enables diagnostic dir" in f for f in r_wd["failures"]))

        # 3. Off-pool helper with durable crash-reconstructed pending_admit_records, unsettled_worker_writes,
        #    quarantined_startup_workers, wrong sibling URL/expected_hosts, AND post-verify router drift!
        def off_pool_clean(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                live_f = {
                    "worker_id": "ring-a",
                    "endpoint": "http://198.51.100.11:8000",
                    "op_id": "sf-ring-a-v101",
                    "fence_gen": 2,
                    "auth_mode": "coverage_verified",
                    "removal_committed": True,
                    "coverage_verified": True,
                    "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                disk_f = dict(live_f)
                disk_f.pop("clearing_by", None)
                disk_f["active"] = True
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [disk_f]
            return d

        # 3a. Crash-reconstructed durable pending_admit_records + unsettled_worker_writes + quarantined_startup_workers
        def off_pool_crash_pending(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_clean(ssh, req)
            if "router" in d:
                d["router"]["safety_store"]["pending_admit_records"] = [
                    {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "pending_admit_op": "admit-crash-1"}
                ]
                d["router"]["workers"]["unsettled_worker_writes"] = [
                    {"kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000", "op_id": "admit-crash-1"}
                ]
                d["router"]["workers"]["quarantined_startup_workers"] = [
                    {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "committed_reg_epoch": 1, "coverage_rev": 1}
                ]
            return d

        r_cp = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(off_pool_crash_pending),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-ring-a-v101",
        )
        self.assertFalse(r_cp["ok"])
        self.assertTrue(any("pending_admit_records" in f for f in r_cp["failures"]))
        self.assertTrue(any("unsettled_worker_writes" in f for f in r_cp["failures"]))
        self.assertTrue(any("quarantined_startup_workers" in f for f in r_cp["failures"]))

        # 3b. Wrong sibling URL / expected_hosts rejected in --off-pool
        def off_pool_bad_sibling(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_clean(ssh, req)
            if "router" in d:
                d["router"]["workers"]["workers"][0]["url"] = "http://198.51.100.99:9999"
                d["router"]["workers"]["workers"][0]["expected_hosts"] = ["wrong1", "wrong2", "wrong3", "wrong4"]
            return d

        r_bs = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(off_pool_bad_sibling),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-ring-a-v101",
        )
        self.assertFalse(r_bs["ok"])
        self.assertTrue(any("matching configured url and expected_hosts" in f for f in r_bs["failures"]))

        # 3c. Mid-verify router mutation (fence cleared / router restarted on 2nd post-verify probe) rejected!
        router_probe_count = {"n": 0}

        def off_pool_midverify_drift(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_clean(ssh, req)
            if "router" in d:
                router_probe_count["n"] += 1
                if router_probe_count["n"] >= 2:
                    d["router"]["workers"]["router_run_id"] = "run-2"
                    d["router"]["workers"]["endpoint_stop_fences"][0]["fence_gen"] = 3
            return d

        r_dr = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(off_pool_midverify_drift),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-ring-a-v101",
        )
        self.assertEqual(router_probe_count["n"], 2)
        self.assertFalse(r_dr["ok"])
        self.assertTrue(any("router_run_id changed" in f for f in r_dr["failures"]))
        self.assertTrue(any("stop fence changed" in f for f in r_dr["failures"]))

    def test_r4_diag_env_flag_ttl_max_startup_overrides_duplicate_lane_key_and_routed_smoke(self) -> None:
        # 1. R4-H2: ROUTER_DIAG_EVENTS_ONLY=on MUST NOT pass (router/src/main.rs:261-264 accepts only 1/true/yes),
        #    and effective diag_capture_ttl_hours / diag_capture_max_mib must match manifest!
        diag_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8").replace(
            'diag_capture_dir = ""',
            'diag_capture_dir = "/var/log/ds41-diag"\ndiag_capture_ttl_hours = 24\ndiag_capture_max_mib = 512',
        )
        with tempfile.TemporaryDirectory() as td:
            diag_cfg = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "diag.toml", diag_txt), self.reg)

            def diag_env_on_and_wrong_limits(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["diag_runtime"] = {
                        "cmdline_capture_dir": "/var/log/ds41-diag",
                        "cmdline_events_only": False,
                        "cmdline_ttl_hours": None,
                        "cmdline_max_mib": None,
                        "env_diag": {
                            "ROUTER_DIAG_EVENTS_ONLY": "on",
                            "ROUTER_DIAG_CAPTURE_MAX_MIB": "1024",
                        },
                        "env_diag_error": None,
                        "unset_environment": [],
                        "env_file_diag_keys": [],
                    }
                return d

            r_bad_diag = ds_fleet.cmd_verify(diag_cfg, self.reg, FakeRunner(diag_env_on_and_wrong_limits))
            self.assertFalse(r_bad_diag["ok"])
            self.assertTrue(any("events-only" in f for f in r_bad_diag["failures"]), r_bad_diag["failures"])
            self.assertTrue(any("diag_capture_ttl_hours" in f for f in r_bad_diag["failures"]), r_bad_diag["failures"])
            self.assertTrue(any("diag_capture_max_mib" in f for f in r_bad_diag["failures"]), r_bad_diag["failures"])

            def diag_exact_ok(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, cfg_override=diag_cfg)
                if "router" in d:
                    d["router"]["diag_runtime"] = {
                        "cmdline_capture_dir": "/var/log/ds41-diag",
                        "cmdline_events_only": True,
                        "cmdline_ttl_hours": "24",
                        "cmdline_max_mib": "512",
                        "env_diag": {},
                        "env_diag_error": None,
                        "unset_environment": [],
                        "env_file_diag_keys": [],
                    }
                return d

            r_ok_diag = ds_fleet.cmd_verify(diag_cfg, self.reg, FakeRunner(diag_exact_ok))
            self.assertTrue(r_ok_diag["ok"], r_ok_diag["failures"])

        # 2. R4-H3: Correct installed workers.env MUST STILL FAIL if loaded systemd unit overrides membership or omits file
        def stale_unit_overrides(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                d["router"]["startup_membership"] = {
                    "unit_env_files": ["/etc/ds41-fleet/host-credit.env"],
                    "has_workers_json_arg": True,
                    "has_allowed_urls_arg": False,
                    "has_bootstrap_empty_arg": True,
                    "inline_membership_keys": ["WORKERS_JSON"],
                    "other_env_file_membership_keys": ["/etc/ds41-fleet/override.env:WORKERS_JSON"],
                }
            return d

        r_su = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(stale_unit_overrides))
        self.assertFalse(r_su["ok"])
        self.assertTrue(any("--workers-json" in f for f in r_su["failures"]))
        self.assertTrue(any("EnvironmentFiles=" in f for f in r_su["failures"]))
        self.assertTrue(any("Environment= overrides" in f for f in r_su["failures"]))
        self.assertTrue(any("other EnvironmentFile(s) override" in f for f in r_su["failures"]))
        self.assertTrue(any("--bootstrap-empty" in f for f in r_su["failures"]))

        # 3. R4-H6: Duplicate LANE_API_KEY (appended rotation) & invalid HTTP token grammar MUST fail preflight key inspection,
        #    and in-pool --smoke MUST require routed router data-plane smoke success!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            dup_env = tdir / "dup-lane.env"
            dup_env.write_text("LANE_API_KEY=old_key_first\nLANE_API_KEY=new_key_second\n", encoding="utf-8")
            os.chmod(dup_env, 0o600)
            bad_tok = tdir / "bad-tok.key"
            bad_tok.write_text("has space in token\n", encoding="utf-8")
            os.chmod(bad_tok, 0o600)
            good_env = tdir / "good-lane.env"
            good_env.write_text("LANE_API_KEY=clean_token_123\n", encoding="utf-8")
            os.chmod(good_env, 0o600)
            good_raw = tdir / "good-lane.key"
            good_raw.write_text("clean_token_123\n", encoding="utf-8")
            os.chmod(good_raw, 0o600)

            probe_payload = {
                "mode": "preflight",
                "service_user": "root",
                "binaries": [],
                "ldd_targets": [],
                "required_files": [],
                "disk_checks": [],
                "rdma_devices": [],
                "keys": [
                    {"path": str(dup_env), "kind": "lane_env"},
                    {"path": str(bad_tok), "kind": "raw_lane"},
                    {"path": str(good_env), "kind": "lane_env"},
                    {"path": str(good_raw), "kind": "raw_lane"},
                ],
            }
            proc = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps(probe_payload),
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            kres = json.loads(proc.stdout)["checks"]["keys"]
            self.assertFalse(kres[0]["valid"])
            self.assertEqual(kres[0]["error"], "duplicate_LANE_API_KEY")
            self.assertFalse(kres[1]["valid"])
            self.assertEqual(kres[1]["error"], "invalid_http_token_secret")
            self.assertTrue(kres[2]["valid"] and kres[3]["valid"])
            self.assertEqual(kres[2]["secret_sha256"], kres[3]["secret_sha256"])

        def routed_smoke_fail(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d and req["router"].get("smoke"):
                d["router"]["smoke"] = {"status": 401, "ok": False, "error": "lane auth mismatch"}
            return d

        r_rsm = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(routed_smoke_fail), smoke=True)
        self.assertFalse(r_rsm["ok"])
        self.assertTrue(any("routed data-plane --smoke failed" in f for f in r_rsm["failures"]))

    def test_r5_tp4_ring_roce_ipv4_ports_unset_env_bool_rdp_maint_fence_and_key_schemas(self) -> None:
        base_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            # 1. R5-H6: tp4-ring (Sparknet) rejected until Sparknet topology maps are supported
            tp4_ring = base_txt.replace('topology = "tp4-switched"', 'topology = "tp4-ring"').replace(
                'verbs = "rocep1s0f0:3,roceP2p1s0f0:3"',
                'verbs = "rocep1s0f0:3,roceP2p1s0f0:3,rocep3s0f0:3,rocep4s0f0:3"',
            )
            with self.assertRaisesRegex(ds_fleet.FleetError, "tp4-ring"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "tp4r.toml", tp4_ring), self.reg)

            # 2. R5-M1: RoCE IPv4 non-wildcard, derived max base port, and derived ctrl/pairwise port collisions
            for idx, bad_rip in enumerate(("node0.local", "2001:db8::11", "0.0.0.0")):
                bad_txt = base_txt.replace('roce_ip = "203.0.113.11"', f'roce_ip = "{bad_rip}"')
                self.assertNotEqual(bad_txt, base_txt)
                with self.assertRaisesRegex(ds_fleet.FleetError, "IPv4"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"rip_{idx}.toml", bad_txt), self.reg)

            high_port = base_txt.replace("roce_port = 29610", "roce_port = 65450")
            with self.assertRaisesRegex(ds_fleet.FleetError, "roce_port"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "rp_hi.toml", high_port), self.reg)

            # Rank 0 HTTP port colliding with derived ctrl port base_port + 100 + 1 (29610 + 101 = 29711)
            ctrl_coll = base_txt.replace("port = 8000", "port = 29711")
            with self.assertRaisesRegex(ds_fleet.FleetError, "port_collision"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "rp_col.toml", ctrl_coll), self.reg)

            # 3. R5-M2: Boolean verified_rdp_tiers ([false, true]) in installed WORKERS_JSON MUST fail even though Python == [0.0, 1.0]!
            multi_rdp_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8").replace(
                "[rings.rdp]\nenabled = false",
                '[rings.rdp]\nenabled = true\npack_path = "/srv/models/rdp/adapter.dsrdp"\nparts = "attn"\nverified_tiers = [0.0, 1.0]',
            )
            rdp_cfg = ds_fleet.load_and_validate_config(_write_toml(tdir, "mrdp.toml", multi_rdp_txt), self.reg)

            def bool_rdp_wenv(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d:
                    d["engine_http"]["load"]["body"]["rdp_allow"] = [0.0, 1.0]
                    d["post_load"]["body"]["rdp_allow"] = [0.0, 1.0]
                if "router" in d:
                    _, sw = ds_fleet.build_router_workers(rdp_cfg)
                    bad_sw = json.loads(json.dumps(sw))
                    bad_sw[0]["verified_rdp_tiers"] = [False, True]
                    d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(bad_sw, separators=(",", ":"))
                return d

            r_bool = ds_fleet.cmd_verify(rdp_cfg, self.reg, FakeRunner(bool_rdp_wenv))
            self.assertFalse(r_bool["ok"])
            self.assertTrue(any("booleans forbidden" in f for f in r_bool["failures"]), r_bool["failures"])

            # 4. R5-H2 & R5-H3: UnsetEnvironment removing WORKERS_JSON/ALLOWED_WORKER_URLS, optional workers.env, extra/unreadable env files
            def bad_unset_and_envfiles(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["startup_membership"]["unset_env_names"] = ["WORKERS_JSON", "ALLOWED_WORKER_URLS"]
                    d["router"]["startup_membership"]["unit_env_files"].append("/etc/ds41-fleet/sneaky.env")
                    d["router"]["startup_membership"]["unit_env_file_entries"][2]["ignore_errors"] = True
                    d["router"]["startup_membership"]["unreadable_env_files"] = ["/etc/ds41-fleet/sneaky.env:PermissionError"]
                return d

            r_ue = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(bad_unset_and_envfiles))
            self.assertFalse(r_ue["ok"])
            self.assertTrue(any("UnsetEnvironment removes required startup membership" in f for f in r_ue["failures"]), r_ue["failures"])
            self.assertTrue(any("exact verbatim sequence" in f for f in r_ue["failures"]), r_ue["failures"])
            self.assertTrue(any("optional (ignore_errors=yes)" in f for f in r_ue["failures"]), r_ue["failures"])
            self.assertTrue(any("unreadable or non-regular EnvironmentFile" in f for f in r_ue["failures"]), r_ue["failures"])

            # 5. R5-H4: --allow-maintenance-fence accepts committed maintenance_force_lease fence ONLY when explicitly requested,
            #    reconciled, durable-matched, and drain lease released; default off-pool STILL rejects coverage_verified=false!
            def maint_fence_handler(ssh: str, req: dict[str, Any], *, still_draining: bool = False) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                if "router" in d:
                    d["router"]["readiness"]["body"]["draining"] = still_draining
                    d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                    live_f = {
                        "worker_id": "ring-a",
                        "endpoint": "http://198.51.100.11:8000",
                        "op_id": "sf-maint-1",
                        "fence_gen": 2,
                        "auth_mode": "maintenance_force_lease",
                        "removal_committed": True,
                        "coverage_verified": False,
                        "clearing_by": None,"auth_source": "allow_maintenance_drain", "auth_drain_owner": "ops-maint", "auth_drain_gen": 2, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }
                    disk_f = dict(live_f)
                    disk_f.pop("clearing_by", None)
                    disk_f["active"] = True
                    d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                    d["router"]["safety_store"]["active_stop_fences"] = [disk_f]
                return d

            # Default off-pool rejects coverage_verified=False
            r_mf_def = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(maint_fence_handler),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-maint-1",
            )
            self.assertFalse(r_mf_def["ok"])
            self.assertTrue(any("not coverage-verified" in f for f in r_mf_def["failures"]))

            # With --allow-maintenance-fence: PASSES when drain released, FAILS if still draining
            r_mf_ok = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(maint_fence_handler),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-maint-1",
                allow_maintenance_fence=True, smoke=True,
            )
            self.assertTrue(r_mf_ok["ok"], r_mf_ok["failures"])

            r_mf_dr = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(lambda s, q: maint_fence_handler(s, q, still_draining=True)),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-maint-1",
                allow_maintenance_fence=True,
            )
            self.assertFalse(r_mf_dr["ok"])
            self.assertTrue(any("maintenance drain lease released" in f for f in r_mf_dr["failures"]))

            # 6. R5-M3: Byte-level 512B/NBSP raw_lane, strict client_keys/cp_keys schemas, & usable-admin collision
            over512 = tdir / "over512.key"
            over512.write_bytes((b"A" * 513) + b"\n")
            os.chmod(over512, 0o600)
            nbsp_key = tdir / "nbsp.key"
            nbsp_key.write_bytes(b"validkey\xc2\xa0\n")  # trailing UTF-8 U+00A0 NBSP
            os.chmod(nbsp_key, 0o600)
            bad_ck = tdir / "bad-client.keys"
            bad_ck.write_text(json.dumps({"id": "c1", "consumer": "d", "key": "ck1", "allowed_models": "*", "allowed_lambdas": [True]}) + "\n", encoding="utf-8")
            os.chmod(bad_ck, 0o600)
            bad_cp = tdir / "bad-cp.keys"
            bad_cp.write_text(json.dumps({"id": "a1", "role": "admin", "key": "ak1"}) + "\n", encoding="utf-8")  # missing 'name'
            os.chmod(bad_cp, 0o600)

            probe_in = {
                "mode": "preflight", "service_user": "root",
                "binaries": [], "ldd_targets": [], "required_files": [], "disk_checks": [], "rdma_devices": [],
                "keys": [
                    {"path": str(over512), "kind": "raw_lane"},
                    {"path": str(nbsp_key), "kind": "raw_lane"},
                    {"path": str(bad_ck), "kind": "client_keys"},
                    {"path": str(bad_cp), "kind": "cp_keys"},
                ],
            }
            p_k = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_in), capture_output=True, text=True, timeout=15)
            self.assertEqual(p_k.returncode, 0, p_k.stderr)
            ks = json.loads(p_k.stdout)["checks"]["keys"]
            self.assertEqual(ks[0]["error"], "api_key_exceeds_512_bytes")
            self.assertEqual(ks[1]["error"], "invalid_http_token_secret")
            self.assertEqual(ks[2]["error"], "client_keys_invalid_allowed_lambdas")
            self.assertEqual(ks[3]["error"], "cp_keys_invalid_name")

            # Usable-admin collision check: FIRST admin key collides with consumer key even if followed by valid 2nd admin!
            def colliding_admin_preflight(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._preflight_ok_handler(ssh, req)
                shared = hashlib.sha256(b"colliding-secret").hexdigest()
                good_second = hashlib.sha256(b"valid-second-admin").hexdigest()
                for kinfo, kspec in zip(d["checks"]["keys"], req["keys"]):
                    if kspec["kind"] == "client_keys":
                        kinfo["entry_key_sha256s"] = [shared]
                    elif kspec["kind"] == "cp_keys":
                        kinfo["cp_entries_meta"] = [
                            {"role": "admin", "secret_sha256": shared},
                            {"role": "admin", "secret_sha256": good_second},
                        ]
                return d

            r_col_adm = ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(colliding_admin_preflight))
            self.assertFalse(r_col_adm["ok"])
            self.assertTrue(any("first role='admin' entry" in f for f in r_col_adm["failures"]), r_col_adm["failures"])

    def test_r6_sparknet_overrides_non_string_id_nvme_prereqs_and_three_ring_overlap_fence(self) -> None:
        base_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            # 1. R6-H1: Sparknet activation via per-ring env_overrides MUST be rejected
            for idx, ov in enumerate(('DS41_TRANSPORT = "sparknet"', 'DS41_SPARKNET_MAP = "/etc/sn.map"')):
                txt = base_txt + f"\n[rings.env_overrides]\n{ov}\n"
                with self.assertRaisesRegex(ds_fleet.FleetError, "reserved key"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"sn_{idx}.toml", txt), self.reg)

            # 2. R6-M2: Non-string ring IDs (integer / boolean) MUST be rejected
            for idx, bad_id in enumerate(("id = 1", "id = true")):
                txt = base_txt.replace('id = "ring-a"', bad_id, 1)
                with self.assertRaisesRegex(ds_fleet.FleetError, "invalid or duplicate ring id"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"nid_{idx}.toml", txt), self.reg)

            # 3. R6-M3: NVMe-enabled strict-cold profile MUST reject DS41_PREFIX_PARK=0 or DS41_KV_PACKED_ONLY=0
            cold_txt = base_txt.replace('profile = "tp4-strict-decode-reuse"', 'profile = "tp4-strict-cold"')
            for idx, bad_nvme in enumerate(('DS41_PREFIX_PARK = "0"', 'DS41_KV_PACKED_ONLY = "0"')):
                txt = cold_txt + f"\n[rings.env_overrides]\n{bad_nvme}\n"
                with self.assertRaisesRegex(ds_fleet.FleetError, "DS41_NVME_KV=1 requires"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"nvme_{idx}.toml", txt), self.reg)

            # 4. R6-H3: 3-ring fleet overlapping maintenance — verifying ring-a off-pool MUST fail if ring-b is ALSO
            #    fenced/quarantined while ring-b remains inside installed startup WORKERS_JSON (even though ring-c is healthy)!
            multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
            ring_c_block = """
[[rings]]
id = "ring-c"
topology = "tp4-switched"
profile = "tp4-strict-decode-reuse"
bind_host = "198.51.100.31"
port = 8000
allow_remote_bind = true
max_slots = 32
max_body_mib = 384
model_name = "deepseek-v4.1-flash"
model_aliases = ["deepseek-flash"]
pack_dir = "/srv/models/deepseek-v4.1-flash"
tokenizer_path = "/srv/models/deepseek-v4.1-flash/tokenizer.json"
nvme_kv_root = "/var/cache/ds41-nvme-kv"
nvme_kv_gib = 128
nvme_kv_min_free_gib = 32
api_key_file = "/etc/ds41-fleet/secrets/ring-c.api-key"
admin_sock = "/run/ds41-fleet/ring-c.admin.sock"
maint_file = "/etc/ds41-fleet/ring-c.MAINT"
verbs = "rocep1s0f0:5,roceP2p1s0f0:5"
roce_port = 29610

[rings.vision]
mode = "builtin"

[rings.rdp]
enabled = false

[[rings.nodes]]
rank = 0
ssh = "ds41@198.51.100.31"
roce_ip = "203.0.113.31"
load_key = "c1"

[[rings.nodes]]
rank = 1
ssh = "ds41@198.51.100.32"
roce_ip = "203.0.113.32"
load_key = "c2"

[[rings.nodes]]
rank = 2
ssh = "ds41@198.51.100.33"
roce_ip = "203.0.113.33"
load_key = "c3"

[[rings.nodes]]
rank = 3
ssh = "ds41@198.51.100.34"
roce_ip = "203.0.113.34"
load_key = "c4"
"""
            cfg3 = ds_fleet.load_and_validate_config(_write_toml(tdir, "three.toml", multi_txt + ring_c_block), self.reg)

            def three_ring_overlap(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a", cfg_override=cfg3)
                if "router" in d:
                    # ring-c is healthy, ring-a AND ring-b BOTH have active stop fences — ring-b is still in WORKERS_JSON!
                    d["router"]["workers"]["workers"] = [
                        {"id": "ring-c", "url": "http://198.51.100.31:8000", "expected_hosts": ["c1", "c2", "c3", "c4"], "eligible": True, "routable_cold": True, "state": "healthy", "maint": False, "max_slots": 32, "active_slots": 0, "queued_reqs": 0, "rdp_selector_contract": 2, "last_confirmed_rdp_selector_contract": 2, "models": ["deepseek-flash", "deepseek-v4.1-flash"], "reg_gen": 1, "committed_reg_epoch": 1, "last_worker_instance_id": "c" * 32},
                    ]
                    fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-a", "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True, "coverage_verified": True, "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                    fb = {"worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000", "op_id": "sf-b", "fence_gen": 3, "auth_mode": "coverage_verified", "removal_committed": True, "coverage_verified": True, "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                    d["router"]["workers"]["endpoint_stop_fences"] = [fa, fb]
                    d["router"]["safety_store"]["active_stop_fences"] = [
                        {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True},
                        {**{k: v for k, v in fb.items() if k != "clearing_by"}, "active": True},
                    ]
                return d

            r_3 = ds_fleet.cmd_verify(
                cfg3, self.reg, FakeRunner(three_ring_overlap),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-a",
            )
            self.assertFalse(r_3["ok"])
            self.assertTrue(
                any("startup WORKERS_JSON includes ring 'ring-b'" in f and "stop fence" in f for f in r_3["failures"]),
                r_3["failures"],
            )

            # 5. R7-H1: 3-ring fleet pending_fence_op in unsettled_worker_writes & durable active_stop_fences MUST fail!
            def three_ring_pending_fence(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = three_ring_overlap(ssh, req)
                if "router" in d:
                    fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-a", "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True, "coverage_verified": True, "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                    d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                    d["router"]["workers"]["unsettled_worker_writes"] = [
                        {"kind": "pending_fence_op", "worker_id": "ring-b", "url": "http://198.51.100.21:8000", "op_id": "sf-b-pend"}
                    ]
                    d["router"]["safety_store"]["active_stop_fences"] = [
                        {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True},
                        {"worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000", "op_id": "sf-b-disk", "active": True},
                    ]
                return d

            r_3p = ds_fleet.cmd_verify(
                cfg3, self.reg, FakeRunner(three_ring_pending_fence),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-a",
            )
            self.assertFalse(r_3p["ok"])
            self.assertTrue(any("durable active_stop_fences" in f for f in r_3p["failures"]), r_3p["failures"])
            self.assertTrue(any("unsettled write" in f for f in r_3p["failures"]), r_3p["failures"])

            # 6. R8-H1: 3-ring fleet HTTP 202 deferred deletion (draining + pending_delete_workers / pending_delete_op,
            #    BEFORE any stop fence or unsettled_worker_writes exists!) MUST fail while ring-b remains in WORKERS_JSON!
            def three_ring_deferred_202(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = three_ring_overlap(ssh, req)
                if "router" in d:
                    fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-a", "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True, "coverage_verified": True, "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                    d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                    d["router"]["safety_store"]["active_stop_fences"] = [
                        {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True},
                    ]
                    d["router"]["workers"]["unsettled_worker_writes"] = []
                    d["router"]["workers"]["pending_delete_workers"] = ["ring-b"]
                    d["router"]["workers"]["workers"] = [
                        {"id": "ring-b", "url": "http://198.51.100.21:8000", "expected_hosts": ["b1", "b2", "b3", "b4"], "eligible": False, "routable_cold": False, "state": "draining", "pending_delete_op": "del-202-b", "maint": False, "max_slots": 32, "active_slots": 0, "queued_reqs": 0, "rdp_selector_contract": 2, "last_confirmed_rdp_selector_contract": 2, "models": ["deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"], "reg_gen": 1, "committed_reg_epoch": 1, "last_worker_instance_id": "b" * 32},
                        {"id": "ring-c", "url": "http://198.51.100.31:8000", "expected_hosts": ["c1", "c2", "c3", "c4"], "eligible": True, "routable_cold": True, "state": "healthy", "maint": False, "max_slots": 32, "active_slots": 0, "queued_reqs": 0, "rdp_selector_contract": 2, "last_confirmed_rdp_selector_contract": 2, "models": ["deepseek-flash", "deepseek-v4.1-flash"], "reg_gen": 1, "committed_reg_epoch": 1, "last_worker_instance_id": "c" * 32},
                    ]
                return d

            r_202 = ds_fleet.cmd_verify(
                cfg3, self.reg, FakeRunner(three_ring_deferred_202),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-a",
            )
            self.assertFalse(r_202["ok"])
            self.assertTrue(
                any("startup WORKERS_JSON includes ring 'ring-b'" in f and "deferred pending deletion" in f for f in r_202["failures"]),
                r_202["failures"],
            )

            # Cross-ID canonical IPv4-mapped IPv6 deferred deletion + missing pending_delete_workers inventory fail closed!
            def three_ring_deferred_v4m_and_missing(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = three_ring_deferred_202(ssh, req)
                if "router" in d:
                    d["router"]["workers"].pop("pending_delete_workers", None)
                    d["router"]["workers"]["workers"][0] = {
                        "id": "alias-b",
                        "url": "http://[::ffff:198.51.100.21]:8000",
                        "expected_hosts": ["b1", "b2", "b3", "b4"],
                        "eligible": False,
                        "routable_cold": False,
                        "state": "healthy",
                        "pending_delete_op": "del-v4m-b",
                        "maint": False,
                    }
                return d

            r_202m = ds_fleet.cmd_verify(
                cfg3, self.reg, FakeRunner(three_ring_deferred_v4m_and_missing),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-a",
            )
            self.assertFalse(r_202m["ok"])
            self.assertTrue(any("missing or malformed pending_delete_workers" in f for f in r_202m["failures"]), r_202m["failures"])
            self.assertTrue(
                any("startup WORKERS_JSON includes ring 'ring-b'" in f and "deferred pending deletion" in f for f in r_202m["failures"]),
                r_202m["failures"],
            )

    def test_r7_ipv4_mapped_ipv6_store_pin_and_nvme_capacity_math(self) -> None:
        multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            # 1. R7-H2: IPv4-mapped IPv6 folds to native IPv4 for endpoint dedup AND cross-ID fence/pending detection!
            self.assertEqual(
                ds_fleet._canonical_endpoint_key("http://[::ffff:198.51.100.11]:8000"),
                "http://198.51.100.11:8000",
            )
            dup_mapped = multi_txt.replace('bind_host = "198.51.100.21"', 'bind_host = "::ffff:198.51.100.11"')
            with self.assertRaisesRegex(ds_fleet.FleetError, "collides"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "dup_v4m.toml", dup_mapped), self.reg)

            def mapped_cross_id_fence(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["workers"]["endpoint_stop_fences"] = [
                        {"worker_id": "other-id", "endpoint": "http://[::ffff:198.51.100.11]:8000", "op_id": "sf-v4m"}
                    ]
                    d["router"]["safety_store"]["pending_admit_records"] = [
                        {"worker_id": "other-id", "url": "http://[::ffff:198.51.100.21]:8000", "pending_admit_op": "ad-v4m"}
                    ]
                return d

            r_m = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(mapped_cross_id_fence))
            self.assertFalse(r_m["ok"])
            self.assertTrue(any("ring 'ring-a'" in f and "live stop fence" in f for f in r_m["failures"]), r_m["failures"])
            self.assertTrue(any("ring 'ring-b'" in f and "pending_admit_records" in f for f in r_m["failures"]), r_m["failures"])

            # 2. R7-H3: Unpinned ExecStart, wrong --state-path, or --allow-ephemeral-state MUST fail verify!
            def unpinned_unit(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["startup_membership"]["safety_store_pin_args"] = []
                    d["router"]["startup_membership"]["state_path_matches_expected"] = False
                    d["router"]["startup_membership"]["has_ephemeral_state_arg"] = True
                return d

            r_up = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(unpinned_unit))
            self.assertFalse(r_up["ok"])
            self.assertTrue(any("--require-existing-safety-store-id" in f for f in r_up["failures"]), r_up["failures"])
            self.assertTrue(any("--state-path" in f for f in r_up["failures"]), r_up["failures"])
            self.assertTrue(any("--allow-ephemeral-state" in f for f in r_up["failures"]), r_up["failures"])

            # 3. R7-M2 & R8-M2: nvme_kv_gib > 4096 rejected; preflight disk check requires file_gib + min_free_gib
            #    and enforces C++ private-dir (0700, owned by service_user, non-symlink) & private-file (regular, owned
            #    by service_user, st_nlink == 1) prerequisites BEFORE granting st_blocks allocation credit!
            too_big = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8").replace("nvme_kv_gib = 128", "nvme_kv_gib = 8192")
            with self.assertRaisesRegex(ds_fleet.FleetError, "nvme_kv_gib"):
                ds_fleet.load_and_validate_config(_write_toml(tdir, "nvbig.toml", too_big), self.reg)

            cur_user = pwd.getpwuid(os.getuid()).pw_name
            priv_dir = tdir / "nvme-priv"
            priv_dir.mkdir(mode=0o700)
            os.chmod(priv_dir, 0o700)

            # Valid 0700 dir owned by service_user with absurd capacity requirement fails cleanly on space (no perm error)
            probe_disk = {
                "mode": "preflight", "service_user": cur_user,
                "binaries": [], "ldd_targets": [], "required_files": [],
                "disk_checks": [{"path": str(priv_dir), "cache_file": str(priv_dir / "rank0.kv"), "file_gib": 999999, "min_free_gib": 32}],
                "rdma_devices": [], "keys": [],
            }
            p_dk = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_disk), capture_output=True, text=True, timeout=15)
            self.assertEqual(p_dk.returncode, 0, p_dk.stderr)
            dres = json.loads(p_dk.stdout)["checks"]["disks"][str(priv_dir)]
            self.assertFalse(dres["ok"])
            self.assertNotIn("error", dres)
            self.assertEqual(dres["required_gib"], 1000031.0)

            # Valid existing cache file owned by service_user with nlink=1 in 0700 dir gets st_blocks credit
            cfile = priv_dir / "rank0.kv"
            cfile.write_bytes(b"X" * (16 * 1024 * 1024))  # 16 MiB (> 0.01 GiB so round(..., 2) > 0)
            os.chmod(cfile, 0o600)
            probe_ok_c = {
                "mode": "preflight", "service_user": cur_user,
                "binaries": [], "ldd_targets": [], "required_files": [],
                "disk_checks": [{"path": str(priv_dir), "cache_file": str(cfile), "file_gib": 1, "min_free_gib": 0}],
                "rdma_devices": [], "keys": [],
            }
            p_okc = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_ok_c), capture_output=True, text=True, timeout=15)
            self.assertEqual(p_okc.returncode, 0, p_okc.stderr)
            dres_ok = json.loads(p_okc.stdout)["checks"]["disks"][str(priv_dir)]
            self.assertTrue(dres_ok["ok"], dres_ok)
            self.assertGreater(dres_ok["existing_allocated_gib"], 0.0)

            # Multiple hard links (st_nlink == 2) MUST fail preflight with ZERO credit!
            hlink = priv_dir / "rank0.hardlink.kv"
            os.link(cfile, hlink)
            try:
                p_hl = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_ok_c), capture_output=True, text=True, timeout=15)
                self.assertEqual(p_hl.returncode, 0, p_hl.stderr)
                dres_hl = json.loads(p_hl.stdout)["checks"]["disks"][str(priv_dir)]
                self.assertFalse(dres_hl["ok"], dres_hl)
                self.assertEqual(dres_hl["existing_allocated_gib"], 0.0)
                self.assertIn("hard links", dres_hl.get("error", ""))
            finally:
                hlink.unlink()

            # Group/world permissions on NVMe dir (0o755) AND non-writable owner-only dir (0o500) MUST fail with ZERO credit!
            for bad_dmode in (0o755, 0o500):
                os.chmod(priv_dir, bad_dmode)
                try:
                    p_pm = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_ok_c), capture_output=True, text=True, timeout=15)
                    self.assertEqual(p_pm.returncode, 0, p_pm.stderr)
                    dres_pm = json.loads(p_pm.stdout)["checks"]["disks"][str(priv_dir)]
                    self.assertFalse(dres_pm["ok"], (oct(bad_dmode), dres_pm))
                    self.assertEqual(dres_pm["existing_allocated_gib"], 0.0)
                    self.assertIn("expected private 0o700", dres_pm.get("error", ""))
                finally:
                    os.chmod(priv_dir, 0o700)

            # R9-M2: 0o500 dir with NO existing cache file AND 0o400 existing cache file AND non-writable parent for missing dir!
            if os.getuid() != 0:
                ro_dir = tdir / "nvme-ro-empty"
                ro_dir.mkdir(mode=0o500)
                os.chmod(ro_dir, 0o500)
                try:
                    probe_ro_dir = {
                        "mode": "preflight", "service_user": cur_user,
                        "binaries": [], "ldd_targets": [], "required_files": [],
                        "disk_checks": [{"path": str(ro_dir), "cache_file": str(ro_dir / "rank0.kv"), "file_gib": 1, "min_free_gib": 0}],
                        "rdma_devices": [], "keys": [],
                    }
                    p_rd = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_ro_dir), capture_output=True, text=True, timeout=15)
                    self.assertEqual(p_rd.returncode, 0, p_rd.stderr)
                    dres_rd = json.loads(p_rd.stdout)["checks"]["disks"][str(ro_dir)]
                    self.assertFalse(dres_rd["ok"], dres_rd)
                    self.assertIn("expected private 0o700", dres_rd.get("error", ""))

                    # Missing NVMe subdir under non-writable 0o500 parent -> MUST FAIL creation access check!
                    miss_sub = ro_dir / "v1"
                    probe_miss_p = {
                        "mode": "preflight", "service_user": cur_user,
                        "binaries": [], "ldd_targets": [], "required_files": [],
                        "disk_checks": [{"path": str(miss_sub), "cache_file": str(miss_sub / "rank0.kv"), "file_gib": 1, "min_free_gib": 0}],
                        "rdma_devices": [], "keys": [],
                    }
                    p_mp = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_miss_p), capture_output=True, text=True, timeout=15)
                    self.assertEqual(p_mp.returncode, 0, p_mp.stderr)
                    dres_mp = json.loads(p_mp.stdout)["checks"]["disks"][str(miss_sub)]
                    self.assertFalse(dres_mp["ok"], dres_mp)
                    self.assertIn("effective creation access", dres_mp.get("error", ""))
                finally:
                    os.chmod(ro_dir, 0o700)

                # Existing 0o400 cache file (owner read-only, kernel O_RDWR open fails before fchmod!) -> MUST FAIL with ZERO credit!
                os.chmod(cfile, 0o400)
                try:
                    p_cf4 = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_ok_c), capture_output=True, text=True, timeout=15)
                    self.assertEqual(p_cf4.returncode, 0, p_cf4.stderr)
                    dres_cf4 = json.loads(p_cf4.stdout)["checks"]["disks"][str(priv_dir)]
                    self.assertFalse(dres_cf4["ok"], dres_cf4)
                    self.assertEqual(dres_cf4["existing_allocated_gib"], 0.0)
                    self.assertIn("O_RDWR open failed", dres_cf4.get("error", ""))
                finally:
                    os.chmod(cfile, 0o600)

            # Symlink cache file MUST fail preflight with ZERO credit!
            sym_dir = tdir / "nvme-sym"
            sym_dir.mkdir(mode=0o700)
            os.chmod(sym_dir, 0o700)
            os.symlink(cfile, sym_dir / "rank0.kv")
            probe_sym = {
                "mode": "preflight", "service_user": cur_user,
                "binaries": [], "ldd_targets": [], "required_files": [],
                "disk_checks": [{"path": str(sym_dir), "cache_file": str(sym_dir / "rank0.kv"), "file_gib": 1, "min_free_gib": 0}],
                "rdma_devices": [], "keys": [],
            }
            p_sy = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_sym), capture_output=True, text=True, timeout=15)
            self.assertEqual(p_sy.returncode, 0, p_sy.stderr)
            dres_sy = json.loads(p_sy.stdout)["checks"]["disks"][str(sym_dir)]
            self.assertFalse(dres_sy["ok"], dres_sy)
            self.assertEqual(dres_sy["existing_allocated_gib"], 0.0)
            self.assertIn("symlink", dres_sy.get("error", ""))

            # Wrong cache-file ownership (inside a valid 0700 dir owned by service_user!) MUST fail with ZERO credit!
            wrapper = (
                "import os, sys\n"
                "_orig_lstat = os.lstat\n"
                f"_target = {str(cfile)!r}\n"
                "class _FakeStat:\n"
                "    def __init__(self, st): self._st = st; self.st_uid = st.st_uid + 1\n"
                "    def __getattr__(self, k): return getattr(self._st, k)\n"
                "def _wrapped_lstat(p, *a, **kw):\n"
                "    st = _orig_lstat(p, *a, **kw)\n"
                "    return _FakeStat(st) if str(p) == _target else st\n"
                "os.lstat = _wrapped_lstat\n"
                f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
            )
            p_wo = subprocess.run([sys.executable, "-c", wrapper], input=json.dumps(probe_ok_c), capture_output=True, text=True, timeout=15)
            self.assertEqual(p_wo.returncode, 0, p_wo.stderr)
            dres_wo = json.loads(p_wo.stdout)["checks"]["disks"][str(priv_dir)]
            self.assertFalse(dres_wo["ok"], dres_wo)
            self.assertEqual(dres_wo["existing_allocated_gib"], 0.0)
            self.assertIn("cache file not owned by service_user", dres_wo.get("error", ""))

            # Non-service-user probe identity MUST fail closed with ZERO credit (no mode-bit guessing)!
            if os.getuid() != 0:
                probe_dir_wo = dict(probe_ok_c, service_user="root")
                p_dwo = subprocess.run([sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY], input=json.dumps(probe_dir_wo), capture_output=True, text=True, timeout=15)
                self.assertEqual(p_dwo.returncode, 0, p_dwo.stderr)
                dres_dwo = json.loads(p_dwo.stdout)["checks"]["disks"][str(priv_dir)]
                self.assertFalse(dres_dwo["ok"], dres_dwo)
                self.assertEqual(dres_dwo["existing_allocated_gib"], 0.0)
                self.assertIn("running preflight as service_user", dres_dwo.get("error", ""))

    def test_r8_off_pool_durable_fence_parity_and_strict_crash_epochs(self) -> None:
        def valid_maint_handler(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                live_f = {
                    "worker_id": "ring-a",
                    "endpoint": "http://198.51.100.11:8000",
                    "op_id": "sf-maint-r8",
                    "fence_gen": 4,
                    "auth_mode": "maintenance_force_lease",
                    "removal_committed": True,
                    "coverage_verified": False,
                    "clearing_by": None,"auth_source": "allow_maintenance_drain", "auth_drain_owner": "ops-maint", "auth_drain_gen": 2, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                disk_f = dict(live_f)
                disk_f.pop("clearing_by", None)
                disk_f["active"] = True
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [disk_f]
            return d

        # Sanity: matching live + durable fence with valid reconciled crash epochs passes!
        r_ok = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(valid_maint_handler),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-maint-r8",
            allow_maintenance_fence=True,
        )
        self.assertTrue(r_ok["ok"], r_ok["failures"])

        # 1. Missing durable active_stop_fences entry while live /workers has fence MUST FAIL!
        def missing_durable_fence(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = valid_maint_handler(ssh, req)
            if "router" in d:
                d["router"]["safety_store"]["active_stop_fences"] = []
            return d

        r_md = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(missing_durable_fence),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-maint-r8",
            allow_maintenance_fence=True,
        )
        self.assertFalse(r_md["ok"])
        self.assertTrue(any("expected 1 durable active_stop_fences entry" in f for f in r_md["failures"]), r_md["failures"])

        # 2. Divergent durable fence fields (fence_gen, auth_mode, op_id, removal_committed, active=False) MUST FAIL!
        for mutate_field, bad_val, expect_pat in (
            ("fence_gen", 99, "durable stop fence fence_gen"),
            ("auth_mode", "coverage_verified", "durable stop fence auth_mode"),
            ("op_id", "sf-other", "durable stop fence op_id"),
            ("removal_committed", False, "durable stop fence for 'ring-a' not committed"),
            ("active", False, "durable stop fence for 'ring-a' is not active"),
        ):
            def div_fence(ssh: str, req: dict[str, Any], mf: str = mutate_field, bv: Any = bad_val) -> dict[str, Any]:
                d = valid_maint_handler(ssh, req)
                if "router" in d:
                    d["router"]["safety_store"]["active_stop_fences"][0][mf] = bv
                return d

            r_dv = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(div_fence),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-maint-r8",
                allow_maintenance_fence=True,
            )
            self.assertFalse(r_dv["ok"], f"expected failure for {mutate_field}={bad_val!r}")
            self.assertTrue(any(expect_pat in f for f in r_dv["failures"]), r_dv["failures"])

        # 3. Missing, boolean, negative, unreconciled, or live-vs-disk divergent crash epochs MUST FAIL!
        for label_case, live_e, disk_e, expect_pat in (
            ("missing_live", (None, 0), (0, 0), "/workers missing or malformed crash epochs"),
            ("bool_disk", (0, 0), (False, 0), "--inspect-safety-store missing or malformed crash epochs"),
            ("neg_live", (-1, -1), (0, 0), "/workers missing or malformed crash epochs"),
            ("unrec_disk", (1, 1), (2, 1), "--inspect-safety-store reports unreconciled"),
            ("reconciled_gt_crash", (1, 2), (1, 2), "unreconciled or inconsistent crash epochs"),
            ("live_disk_diverge", (1, 1), (2, 2), "live /workers crash epochs (1/1) != disk --inspect-safety-store crash epochs (2/2)"),
        ):
            def bad_epochs(ssh: str, req: dict[str, Any], le: Any = live_e, de: Any = disk_e) -> dict[str, Any]:
                d = valid_maint_handler(ssh, req)
                if "router" in d:
                    d["router"]["workers"]["unclean_crash_epoch"] = le[0]
                    d["router"]["workers"]["unclean_coverage_reconciled_epoch"] = le[1]
                    d["router"]["safety_store"]["unclean_crash_epoch"] = de[0]
                    d["router"]["safety_store"]["unclean_coverage_reconciled_epoch"] = de[1]
                return d

            r_ep = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(bad_epochs),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-maint-r8",
                allow_maintenance_fence=True,
            )
            self.assertFalse(r_ep["ok"], f"expected failure for {label_case}")
            self.assertTrue(any(expect_pat in f for f in r_ep["failures"]), (label_case, r_ep["failures"]))

    def test_r9_retained_migration_freeze_live_allowlist_and_off_pool_probe_ordering(self) -> None:
        # 1. R9-H3: Currently healthy router with retained --start-topology-frozen-owner CLI arg, inline Environment=
        #    override, or EnvironmentFile override MUST fail restart-safety verification!
        def frozen_cli_handler(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                d["router"]["startup_membership"]["exec_argv_matches_expected"] = False
                d["router"]["startup_membership"]["exec_argv_unexpected_flags"] = ["--start-topology-frozen-owner"]
            return d

        r_fc = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(frozen_cli_handler))
        self.assertFalse(r_fc["ok"])
        self.assertTrue(any("!= exact rendered launch spec" in f for f in r_fc["failures"]), r_fc["failures"])

        def frozen_env_handler(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                d["router"]["startup_membership"]["inline_env_keys"].append("DEEPSEEK_ROUTER_START_TOPOLOGY_FROZEN_OWNER")
                d["router"]["startup_membership"]["env_file_keys"]["/etc/ds41-fleet/router-workers.env"].append(
                    "DEEPSEEK_ROUTER_START_UNCERTAIN"
                )
            return d

        r_fe = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(frozen_env_handler))
        self.assertFalse(r_fe["ok"])
        self.assertTrue(any("Environment= sets unconfigured override keys" in f for f in r_fe["failures"]), r_fe["failures"])
        self.assertTrue(any("!= exact required" in f for f in r_fe["failures"]), r_fe["failures"])

        # 2. R9-M1: Live /workers.allowed_worker_urls must match expected exact normalized URLs (separate from IPv6 folding!)
        def stale_live_allowlist(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                # workers.env already has ring-a, but running router's live allowlist STILL omits ring-a!
                d["router"]["workers"]["allowed_worker_urls"] = ["http://198.51.100.21:8000"]
                live_f = {
                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-a-al",
                    "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                    "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [
                    {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                ]
            return d

        r_al = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(stale_live_allowlist),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-a-al",
        )
        self.assertFalse(r_al["ok"])
        self.assertTrue(any("live /workers allowed_worker_urls" in f for f in r_al["failures"]), r_al["failures"])

        # Distinct IPv6 spelling (non-compressed vs compressed) MUST NOT silently match in live allowed_worker_urls!
        with tempfile.TemporaryDirectory() as td:
            v6_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8").replace(
                'bind_host = "198.51.100.11"', 'bind_host = "2001:0db8::11"'
            )
            v6_cfg = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "v6.toml", v6_txt), self.reg)

            def v6_spelling_mismatch(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, cfg_override=v6_cfg)
                if "router" in d:
                    # Canonical folding matches, but exact normalized IPv6 spelling differs!
                    d["router"]["workers"]["allowed_worker_urls"] = [
                        "http://198.51.100.21:8000",
                        "http://[2001:0db8::11]:8000",
                    ]
                    d["router"]["workers"]["workers"][0]["url"] = "http://[2001:db8::11]:8000"
                return d

            r_v6 = ds_fleet.cmd_verify(v6_cfg, self.reg, FakeRunner(v6_spelling_mismatch))
            self.assertFalse(r_v6["ok"])
            self.assertTrue(any("live /workers allowed_worker_urls" in f for f in r_v6["failures"]), r_v6["failures"])

        # 3. R9-M3: Dedicated PRE-RANK and POST-RANK router snapshots even when router sorts LAST or is colocated with rank 0!
        with tempfile.TemporaryDirectory() as td:
            base_multi = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
            for case_name, r_ssh in (
                ("router_sorts_last", "ds41@198.51.100.99"),
                ("router_colocated_rank0", "ds41@198.51.100.11"),
            ):
                txt = base_multi.replace('ssh = "ds41@198.51.100.10"', f'ssh = "{r_ssh}"')
                if case_name == "router_colocated_rank0":
                    # Avoid data_port/admin_port collision if any (already 30000/29000 vs 8000)
                    pass
                ocfg = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), f"{case_name}.toml", txt), self.reg)

                def ok_op(ssh: str, req: dict[str, Any], oc: dict[str, Any] = ocfg) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a", cfg_override=oc)
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                        live_f = {
                            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-ord",
                            "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                            "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                        }
                        d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                        d["router"]["safety_store"]["active_stop_fences"] = [
                            {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                        ]
                    return d

                runner = FakeRunner(ok_op)
                res_o = ds_fleet.cmd_verify(
                    ocfg, self.reg, runner,
                    ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-ord", smoke=True,
                )
                self.assertTrue(res_o["ok"], (case_name, res_o["failures"]))
                # First call MUST be router-only (no engine_url/smoke), next is sibling ring-b live auth probe,
                # middle 4 calls MUST be ring-a ranks (no router), last call router-only!
                self.assertEqual(len(runner.calls), 7, (case_name, [c[0] for c in runner.calls]))
                self.assertEqual(runner.calls[0][0], r_ssh)
                self.assertIn("router", runner.calls[0][1])
                self.assertNotIn("engine_url", runner.calls[0][1])
                self.assertEqual(runner.calls[1][0], "ds41@198.51.100.21")
                self.assertIn("engine_auth_url", runner.calls[1][1])
                self.assertNotIn("router", runner.calls[1][1])
                for mid_ssh, mid_req in runner.calls[1:-1]:
                    self.assertNotIn("router", mid_req, (case_name, mid_ssh))
                self.assertEqual(runner.calls[-1][0], r_ssh)
                self.assertIn("router", runner.calls[-1][1])
                self.assertNotIn("engine_url", runner.calls[-1][1])

    def test_redesign_v2_unit_parity_verbatim_paths_env_contents_redaction_and_kernel_nvme(self) -> None:
        # 1. Rendered router systemd unit MUST unconditionally mask all 3 startup-mode override vars!
        unit_txt = ds_fleet.render_router_systemd_unit(self.cfg, safety_store_id=self.ssid)
        self.assertIn(
            "UnsetEnvironment=DEEPSEEK_ROUTER_START_TOPOLOGY_FROZEN_OWNER DEEPSEEK_ROUTER_START_UNCERTAIN ROLLBACK_MODE",
            unit_txt,
        )

        # 2. Inherited PassEnvironment, missing mandatory UnsetEnvironment masks, unmanaged DropInPaths,
        #    NeedDaemonReload=yes, and FragmentPath SHA-256 drift MUST ALL FAIL!
        def inherited_and_unit_drift(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                sm = d["router"]["startup_membership"]
                sm["pass_environment"] = ["ROLLBACK_MODE", "DEEPSEEK_ROUTER_START_TOPOLOGY_FROZEN_OWNER"]
                sm["dropin_paths"] = ["/etc/systemd/system/deepseek-router.service.d/99-maint.conf"]
                sm["need_daemon_reload"] = "yes"
                sm["fragment_sha256"] = "0" * 64
                sm["unset_env_names"] = ["ROUTER_DIAG_CAPTURE_DIR"]
                d["router"]["diag_runtime"]["unset_environment"] = ["ROUTER_DIAG_CAPTURE_DIR"]
            return d

        r_dr = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(inherited_and_unit_drift))
        self.assertFalse(r_dr["ok"])
        for pat in (
            "NeedDaemonReload",
            "unmanaged systemd drop-in",
            "PassEnvironment",
            "missing mandatory startup-mode/diag masks",
            "FragmentPath SHA-256",
        ):
            self.assertTrue(any(pat in f for f in r_dr["failures"]), (pat, r_dr["failures"]))

        # 3. Verbatim path equality (NO os.path.normpath!): trailing slash on --lane-key-env, '..' in --state-path,
        #    trailing slash in unit_env_files, and mismatched ExecStart executable path MUST ALL FAIL!
        for case_name, mutator, expect_pat in (
            (
                "trailing_slash_lane_key",
                lambda sm: sm.__setitem__("exec_argv_matches_expected", False),
                "!= exact rendered launch spec",
            ),
            (
                "dotdot_state_path",
                lambda sm: (
                    sm.__setitem__("exec_argv_matches_expected", False),
                    sm.__setitem__("state_path_matches_expected", False),
                ),
                "--state-path mismatch",
            ),
            (
                "trailing_slash_env_file",
                lambda sm: sm["unit_env_files"].__setitem__(1, "/etc/ds41-fleet/secrets/router-lane-key.env/"),
                "exact verbatim sequence",
            ),
            (
                "missing_exec_path",
                lambda sm: sm.__setitem__("exec_path_matches_expected", False),
                "ExecStart executable path does not match",
            ),
        ):
            def path_mut(ssh: str, req: dict[str, Any], fn: Any = mutator) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    fn(d["router"]["startup_membership"])
                return d

            r_pm = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(path_mut))
            self.assertFalse(r_pm["ok"], f"{case_name} must fail")
            self.assertTrue(any(expect_pat in f for f in r_pm["failures"]), (case_name, r_pm["failures"]))

        # 4. Empty/truncated lane_key_env, wrong host-credit.env values, optional host-credit.env, duplicate keys,
        #    and invalid client_keys/cp_keys MUST ALL FAIL verify!
        def broken_env_contents(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                d["router"]["lane_key_env_check"]["valid"] = False
                d["router"]["lane_key_env_check"]["error"] = "missing_LANE_API_KEY"
                d["router"]["host_credit_env"]["values"]["DS41_HOST_CREDIT_FLOOR_MIB"] = "999999"
                d["router"]["host_credit_env"]["duplicate_keys"] = ["DS41_HOST_CREDIT_FLOOR_MIB"]
                d["router"]["workers_env_meta"]["duplicate_keys"] = ["WORKERS_JSON"]
                d["router"]["startup_membership"]["unit_env_file_entries"][0]["ignore_errors"] = True
                d["router"]["startup_membership"]["env_file_keys"]["/etc/ds41-fleet/secrets/router-lane-key.env"] = []
                d["router"]["client_keys_check"]["valid"] = False
                d["router"]["cp_keys_check"]["valid"] = False
            return d

        r_ec = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(broken_env_contents))
        self.assertFalse(r_ec["ok"])
        for pat in (
            "router lane_key_env invalid for restart",
            "router host-credit.env values mismatch on key(s)",
            "router host-credit.env has duplicate assignments",
            "installed workers.env has duplicate assignments",
            "marks required EnvironmentFile '/etc/ds41-fleet/host-credit.env' optional",
            "!= exact required ['LANE_API_KEY']",
            "router client_keys invalid for restart",
            "router cp_keys invalid for restart",
        ):
            self.assertTrue(any(pat in f for f in r_ec["failures"]), (pat, r_ec["failures"]))

        # 5. Remote probe secret-redaction boundary: injected secrets in workers.env, host-credit.env, AND lane-key.env
        #    MUST NEVER appear anywhere in preflight, status, or verify JSON output!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            canary_a = "CANARY_SECRET_TOKEN_ALPHA_987654321"
            canary_b = "CANARY_SECRET_TOKEN_BETA_123456789"
            hc_f = tdir / "host-credit.env"
            hc_f.write_text(
                f"DS41_HOST_CREDIT_FLOOR_MIB=4096\nLANE_API_KEY={canary_a}\n",
                encoding="utf-8",
            )
            wenv_f = tdir / "router-workers.env"
            wenv_f.write_text(
                f"ALLOWED_WORKER_URLS=http://198.51.100.11:8000\nWORKERS_JSON='[]'\nINJECTED_API_KEY={canary_b}\n",
                encoding="utf-8",
            )
            lk_f = tdir / "router-lane-key.env"
            lk_f.write_text(f"LANE_API_KEY={canary_a}\nEXTRA_SECRET={canary_b}\n", encoding="utf-8")
            os.chmod(lk_f, 0o600)

            cur_user = pwd.getpwuid(os.getuid()).pw_name
            # 5a. Preflight probe on host-credit.env + lane_key_env
            p_pf = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "preflight",
                    "service_user": cur_user,
                    "host_credit_env_file": str(hc_f),
                    "binaries": [], "ldd_targets": [], "required_files": [], "disk_checks": [], "rdma_devices": [],
                    "keys": [{"path": str(lk_f), "kind": "lane_env"}],
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_pf.returncode, 0, p_pf.stderr)
            self.assertNotIn(canary_a, p_pf.stdout)
            self.assertNotIn(canary_b, p_pf.stdout)
            pf_doc = json.loads(p_pf.stdout)
            self.assertEqual(pf_doc["checks"]["host_credit_env"]["unexpected_keys"], ["LANE_API_KEY"])
            self.assertNotIn("LANE_API_KEY", pf_doc["checks"]["host_credit_env"]["values"])
            self.assertFalse(pf_doc["checks"]["keys"][0]["valid"])
            self.assertEqual(pf_doc["checks"]["keys"][0]["unexpected_keys"], ["<redacted_unexpected_key>"])
            self.assertNotIn("EXTRA_SECRET", p_pf.stdout)

            # 5b. Status & Verify probe on router workers.env + host-credit.env + lane_key_env
            for rmode in ("status", "verify"):
                p_rv = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": rmode,
                        "units": [], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1",
                            "admin_url": "http://127.0.0.1:1",
                            "cp_keys": str(tdir / "missing-cp"),
                            "client_keys": str(tdir / "missing-ck"),
                            "dr_admin": str(tdir / "missing-dr"),
                            "router_bin": str(tdir / "missing-rb"),
                            "state_path": str(tdir / "state.db"),
                            "workers_env_file": str(wenv_f),
                            "host_credit_env_file": str(hc_f),
                            "lane_key_env": str(lk_f),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_rv.returncode, 0, p_rv.stderr)
                self.assertNotIn(canary_a, p_rv.stdout, f"{rmode} leaked canary_a!")
                self.assertNotIn(canary_b, p_rv.stdout, f"{rmode} leaked canary_b!")
                self.assertNotIn("INJECTED_API_KEY", p_rv.stdout, f"{rmode} echoed unknown key name!")
                rv_doc = json.loads(p_rv.stdout)["router"]
                self.assertEqual(rv_doc["workers_env_meta"]["unexpected_keys"], ["<redacted_unexpected_key>"])
                self.assertNotIn("INJECTED_API_KEY", rv_doc["workers_env"])
                self.assertEqual(rv_doc["host_credit_env"]["unexpected_keys"], ["LANE_API_KEY"])

            # 6. Kernel-truthful NVMe preflight: ST_RDONLY read-only mount AND ACL/EACCES O_RDWR refusal MUST fail with 0 credit!
            priv_dir = tdir / "nvme-ro-mount"
            priv_dir.mkdir(mode=0o700)
            os.chmod(priv_dir, 0o700)
            cf = priv_dir / "rank0.kv"
            cf.write_bytes(b"Z" * (16 * 1024 * 1024))
            os.chmod(cf, 0o600)
            probe_nv = {
                "mode": "preflight", "service_user": cur_user,
                "binaries": [], "ldd_targets": [], "required_files": [],
                "disk_checks": [{"path": str(priv_dir), "cache_file": str(cf), "file_gib": 1, "min_free_gib": 0}],
                "rdma_devices": [], "keys": [],
            }
            # 6a. Simulated ST_RDONLY mount on a service-owned 0700 dir + 0600 file -> MUST FAIL with 0 credit!
            ro_wrapper = (
                "import os, sys\n"
                "_orig_svfs = os.statvfs\n"
                "class _ROStatVfs:\n"
                "    def __init__(self, sv): self._sv = sv; self.f_flag = getattr(sv, 'f_flag', 0) | getattr(os, 'ST_RDONLY', 1)\n"
                "    def __getattr__(self, k): return getattr(self._sv, k)\n"
                "os.statvfs = lambda p: _ROStatVfs(_orig_svfs(p))\n"
                f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
            )
            p_ro = subprocess.run([sys.executable, "-c", ro_wrapper], input=json.dumps(probe_nv), capture_output=True, text=True, timeout=15)
            self.assertEqual(p_ro.returncode, 0, p_ro.stderr)
            d_ro = json.loads(p_ro.stdout)["checks"]["disks"][str(priv_dir)]
            self.assertFalse(d_ro["ok"], d_ro)
            self.assertEqual(d_ro["existing_allocated_gib"], 0.0)
            self.assertIn("read-only", d_ro.get("error", ""))

            # 6b. Simulated ACL / EACCES denial on kernel O_RDWR open (despite 0700 dir & 0600 file!) -> MUST FAIL with 0 credit!
            acl_wrapper = (
                "import errno, os, sys\n"
                "_orig_open = os.open\n"
                f"_target = {str(cf)!r}\n"
                "def _deny_open(p, flags, *a, **kw):\n"
                "    if str(p) == _target: raise PermissionError(errno.EACCES, 'ACL denied', p)\n"
                "    return _orig_open(p, flags, *a, **kw)\n"
                "os.open = _deny_open\n"
                f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
            )
            p_acl = subprocess.run([sys.executable, "-c", acl_wrapper], input=json.dumps(probe_nv), capture_output=True, text=True, timeout=15)
            self.assertEqual(p_acl.returncode, 0, p_acl.stderr)
            d_acl = json.loads(p_acl.stdout)["checks"]["disks"][str(priv_dir)]
            self.assertFalse(d_acl["ok"], d_acl)
            self.assertEqual(d_acl["existing_allocated_gib"], 0.0)
            self.assertIn("O_RDWR open failed", d_acl.get("error", ""))

    def test_v2_r1_lane_key_parity_early_abort_stale_quarantine_and_in_pool_epochs(self) -> None:
        # 1. v2-R1-H1: Partial lane-key rotation (router lane_key_env != rank-0 api_key_file) MUST FAIL BOTH
        #    in-pool AND off-pool verify, AND mid-verify router lane_key_env drift MUST FAIL off-pool verify!
        stale_sha = hashlib.sha256(b"stale-unrotated-lane-secret").hexdigest()

        def in_pool_lane_mismatch(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "api_key_file_check" in d and "198.51.100.21" in ssh:
                d["api_key_file_check"]["secret_sha256"] = stale_sha
            return d

        r_lm_in = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(in_pool_lane_mismatch))
        self.assertFalse(r_lm_in["ok"])
        self.assertTrue(any("lane API key SHA-256" in f for f in r_lm_in["failures"]), r_lm_in["failures"])
        self.assertTrue(any("ring 'ring-b' rank-0 api_key_file SHA-256" in f for f in r_lm_in["failures"]), r_lm_in["failures"])

        def off_pool_ok(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                live_f = {
                    "worker_id": "ring-a",
                    "endpoint": "http://198.51.100.11:8000",
                    "op_id": "sf-v2r1",
                    "fence_gen": 2,
                    "auth_mode": "coverage_verified",
                    "removal_committed": True,
                    "coverage_verified": True,
                    "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [
                    {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                ]
            return d

        def off_pool_rank0_mismatch(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_ok(ssh, req)
            if "198.51.100.11" in ssh and "api_key_file_check" in d:
                d["api_key_file_check"]["secret_sha256"] = stale_sha
            return d

        r_lm_off = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(off_pool_rank0_mismatch),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r1",
        )
        self.assertFalse(r_lm_off["ok"])
        self.assertTrue(any("lane_key_env SHA-256" in f and "ring 'ring-a'" in f for f in r_lm_off["failures"]), r_lm_off["failures"])

        rot_cnt = {"n": 0}

        def off_pool_midverify_lane_drift(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_ok(ssh, req)
            if "router" in d:
                rot_cnt["n"] += 1
                if rot_cnt["n"] >= 2:
                    d["router"]["lane_key_env_check"]["secret_sha256"] = stale_sha
            return d

        r_lm_drift = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(off_pool_midverify_lane_drift),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r1",
        )
        self.assertFalse(r_lm_drift["ok"])
        self.assertTrue(any("lane_key_env SHA-256 changed during --off-pool" in f for f in r_lm_drift["failures"]), r_lm_drift["failures"])

        # 2. v2-R1-M1: Invalid initial off-pool router snapshot MUST abort IMMEDIATELY with ZERO rank probes / smoke!
        for bad_kind in ("missing_fence", "still_registered", "ssh_error"):
            def bad_initial_router(ssh: str, req: dict[str, Any], kind: str = bad_kind) -> dict[str, Any]:
                if kind == "ssh_error" and "router" in req:
                    raise ds_fleet.FleetError("router SSH unreachable")
                d = off_pool_ok(ssh, req)
                if "router" in d:
                    if kind == "missing_fence":
                        d["router"]["workers"]["endpoint_stop_fences"] = []
                        d["router"]["safety_store"]["active_stop_fences"] = []
                    elif kind == "still_registered":
                        d["router"]["workers"]["workers"].append({
                            "id": "ring-a", "url": "http://198.51.100.11:8000",
                            "expected_hosts": ["a1", "a2", "a3", "a4"],
                            "eligible": True, "routable_cold": True, "state": "healthy", "maint": False,
                        })
                return d

            r_early_runner = FakeRunner(bad_initial_router)
            r_early = ds_fleet.cmd_verify(
                self.cfg, self.reg, r_early_runner,
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r1", smoke=True,
            )
            self.assertFalse(r_early["ok"], bad_kind)
            self.assertEqual(len(r_early_runner.calls), 1, (bad_kind, [c[0] for c in r_early_runner.calls]))
            self.assertIn("router", r_early_runner.calls[0][1], bad_kind)

        # 3. v2-R1-H3: --allow-stale-quarantine pre-restart certification gate
        #    3a. CLI guard rejects invalid flag combinations
        with self.assertRaisesRegex(ds_fleet.FleetError, "--allow-stale-quarantine requires both --off-pool"):
            ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(off_pool_ok), ring_id="ring-a", allow_stale_quarantine=True)
        with self.assertRaisesRegex(ds_fleet.FleetError, "--allow-stale-quarantine requires --expected-router-release-id"):
            ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(off_pool_ok),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r1",
                allow_stale_quarantine=True,
            )
        with self.assertRaisesRegex(ds_fleet.FleetError, "cannot be combined with --smoke"):
            ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(off_pool_ok),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r1",
                expected_router_release_id="v1.0.0",
                allow_stale_quarantine=True, smoke=True,
            )

        #    3b. PASSES when ONLY excluded target ring-a is in quarantined_startup_workers, unit/env/keys/sibling
        #        lane keys/fence/epochs/clean_shutdown_allowed/in_flight_admin_writes/draining all pass, and NEVER
        #        probes ring-a ranks! Ordinary --off-pool STILL rejects the exact same state!
        def stale_q_target_only(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_ok(ssh, req)
            if "router" in d:
                d["router"]["workers"]["quarantined_startup_workers"] = [
                    {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "committed_reg_epoch": 1, "coverage_rev": 1}
                ]
            return d

        r_sq_ord = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(stale_q_target_only),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r1",
        )
        self.assertFalse(r_sq_ord["ok"])
        self.assertTrue(any("quarantined_startup_workers" in f for f in r_sq_ord["failures"]), r_sq_ord["failures"])

        sq_runner = FakeRunner(stale_q_target_only)
        r_sq_ok = ds_fleet.cmd_verify(
            self.cfg, self.reg, sq_runner,
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r1",
            expected_router_release_id="v1.0.0", allow_stale_quarantine=True,
        )
        self.assertTrue(r_sq_ok["ok"], r_sq_ok["failures"])
        self.assertTrue(r_sq_ok.get("pre_restart_quarantine_only"))
        # 3 probes: router pre-snapshot -> surviving sibling ring-b live auth + /health/load + lane-key check -> router post-snapshot (ZERO probes on ring-a, ZERO smoke!)
        self.assertEqual(
            [c[0] for c in sq_runner.calls],
            ["ds41@198.51.100.10", "ds41@198.51.100.21", "ds41@198.51.100.10"],
        )
        self.assertIn("engine_url", sq_runner.calls[1][1])
        self.assertIn("engine_auth_url", sq_runner.calls[1][1])
        self.assertNotIn("smoke", sq_runner.calls[1][1])

        #    3c. --allow-stale-quarantine MUST FAIL on unrelated quarantined worker, unit drift, clean_shutdown_allowed=False,
        #        missing/bool/nonzero in_flight_admin_writes, draining=True, unsettled writes, or sibling lane-key mismatch!
        for case_lbl, mut, pat in (
            (
                "unrelated_quarantined",
                lambda d: d["router"]["workers"]["quarantined_startup_workers"].append(
                    {"worker_id": "ring-c", "url": "http://198.51.100.31:8000"}
                ) if "router" in d else None,
                "permits only excluded ring(s) ['ring-a']",
            ),
            (
                "unit_drift",
                lambda d: d["router"]["startup_membership"].__setitem__("fragment_sha256", "0" * 64) if "router" in d else None,
                "FragmentPath SHA-256",
            ),
            (
                "clean_shutdown_false",
                lambda d: d["router"]["workers"].__setitem__("clean_shutdown_allowed", False) if "router" in d else None,
                "clean_shutdown_allowed=true",
            ),
            (
                "in_flight_missing",
                lambda d: d["router"]["workers"].pop("in_flight_admin_writes", None) if "router" in d else None,
                "integer in_flight_admin_writes=0",
            ),
            (
                "in_flight_bool_false",
                lambda d: d["router"]["workers"].__setitem__("in_flight_admin_writes", False) if "router" in d else None,
                "integer in_flight_admin_writes=0",
            ),
            (
                "in_flight_nonzero",
                lambda d: d["router"]["workers"].__setitem__("in_flight_admin_writes", 1) if "router" in d else None,
                "integer in_flight_admin_writes=0",
            ),
            (
                "draining_workers_true",
                lambda d: d["router"]["workers"].__setitem__("draining", True) if "router" in d else None,
                "/workers draining=false",
            ),
            (
                "unrelated_unsettled",
                lambda d: d["router"]["workers"].__setitem__(
                    "unsettled_worker_writes", [{"kind": "pending_fence_op", "worker_id": "ring-x", "url": "http://198.51.100.99:8000"}]
                ) if "router" in d else None,
                "empty unsettled_worker_writes",
            ),
            (
                "sibling_lane_key_mismatch",
                lambda d: d["api_key_file_check"].__setitem__("secret_sha256", stale_sha) if "api_key_file_check" in d else None,
                "lane API key SHA-256",
            ),
        ):
            def mut_sq(ssh: str, req: dict[str, Any], fn: Any = mut) -> dict[str, Any]:
                d = stale_q_target_only(ssh, req)
                fn(d)
                return d

            r_sq_f = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(mut_sq),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r1",
                expected_router_release_id="v1.0.0", allow_stale_quarantine=True,
            )
            self.assertFalse(r_sq_f["ok"], f"{case_lbl} must fail")
            self.assertTrue(any(pat in f for f in r_sq_f["failures"]), (case_lbl, r_sq_f["failures"]))

        # 4. v2-R1-M4: Ordinary IN-POOL cmd_verify MUST also reject missing, boolean, negative, unreconciled,
        #    or live-vs-disk divergent crash epochs!
        for case_lbl, live_e, disk_e, pat in (
            ("in_pool_missing_live", (None, 0), (0, 0), "/workers missing or malformed crash epochs"),
            ("in_pool_bool_disk", (0, 0), (False, 0), "--inspect-safety-store missing or malformed crash epochs"),
            ("in_pool_neg_live", (-1, -1), (0, 0), "/workers missing or malformed crash epochs"),
            ("in_pool_unrec_live", (2, 1), (2, 1), "unreconciled or inconsistent crash epochs"),
            ("in_pool_diverge", (1, 1), (2, 2), "live /workers crash epochs (1/1) != disk --inspect-safety-store crash epochs (2/2)"),
        ):
            def in_pool_bad_ep(ssh: str, req: dict[str, Any], le: Any = live_e, de: Any = disk_e) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["workers"]["unclean_crash_epoch"] = le[0]
                    d["router"]["workers"]["unclean_coverage_reconciled_epoch"] = le[1]
                    d["router"]["safety_store"]["unclean_crash_epoch"] = de[0]
                    d["router"]["safety_store"]["unclean_coverage_reconciled_epoch"] = de[1]
                return d

            r_ip_ep = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(in_pool_bad_ep))
            self.assertFalse(r_ip_ep["ok"], f"{case_lbl} must fail in-pool")
            self.assertTrue(any(pat in f for f in r_ip_ep["failures"]), (case_lbl, r_ip_ep["failures"]))

    def test_v2_r2_rendered_host_credit_roundtrip_live_key_parity_abort_quarantine_drift_and_smoke_redaction(self) -> None:
        # 1. v2-R2-C1: Rendered host-credit.env from BOTH shipped manifests MUST roundtrip cleanly through the REAL
        #    embedded _REMOTE_PROBE_PY parser for BOTH preflight and verify with ZERO unexpected keys!
        cur_user = pwd.getpwuid(os.getuid()).pw_name
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            for ex_name in ("cluster.toml.example", "multi-ring.toml.example"):
                ex_cfg = ds_fleet.load_and_validate_config(DEPLOY_DIR / ex_name, self.reg)
                bdir = tdir / f"b-{ex_name.replace('.', '_')}"
                ds_fleet.cmd_render(ex_cfg, self.reg, bdir, release_id="v1.0.0")
                hc_files = sorted(bdir.glob("hosts/*/host-credit.env"))
                self.assertTrue(hc_files, ex_name)
                want_hc = ds_fleet.build_host_credit_env(ex_cfg, self.reg)
                self.assertEqual(set(want_hc.keys()), set(fc.HOST_CREDIT_ENV_KEYS))
                p_pf = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "preflight", "service_user": cur_user,
                        "host_credit_env_file": str(hc_files[0]),
                        "binaries": [], "ldd_targets": [], "required_files": [], "disk_checks": [], "rdma_devices": [], "keys": [],
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_pf.returncode, 0, p_pf.stderr)
                pf_hc = json.loads(p_pf.stdout)["checks"]["host_credit_env"]
                self.assertTrue(pf_hc["exists"], pf_hc)
                self.assertEqual(pf_hc["unexpected_keys"], [], (ex_name, pf_hc))
                self.assertEqual(pf_hc["duplicate_keys"], [], (ex_name, pf_hc))
                self.assertEqual(pf_hc["malformed_lines"], 0, (ex_name, pf_hc))
                self.assertEqual(pf_hc["values"], want_hc, (ex_name, pf_hc))

                p_vf = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "verify", "units": [], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "cp_keys": str(tdir / "no-cp"), "client_keys": str(tdir / "no-ck"),
                            "dr_admin": str(tdir / "no-dr"), "router_bin": str(tdir / "no-rb"),
                            "state_path": str(tdir / "no.db"), "workers_env_file": str(tdir / "no-wenv"),
                            "host_credit_env_file": str(hc_files[0]), "lane_key_env": str(tdir / "no-lk"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_vf.returncode, 0, p_vf.stderr)
                vf_hc = json.loads(p_vf.stdout)["router"]["host_credit_env"]
                self.assertTrue(vf_hc["exists"], vf_hc)
                self.assertEqual(vf_hc["unexpected_keys"], [], (ex_name, vf_hc))
                self.assertEqual(vf_hc["values"], want_hc, (ex_name, vf_hc))

        # Helper for valid off-pool / stale-quarantine snapshots
        def off_pool_base(ssh: str, req: dict[str, Any], *, quarantined_a: bool = False) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                live_f = {
                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-v2r2",
                    "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                    "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [
                    {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                ]
                if quarantined_a:
                    d["router"]["workers"]["quarantined_startup_workers"] = [
                        {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "committed_reg_epoch": 1, "coverage_rev": 1}
                    ]
            return d

        # 2. v2-R2-H1: Live loaded key parity — partial key rotation (both files rotated, router still running OLD key;
        #    OR on-disk files match, running ds41-serve still on OLD key -> HTTP 401 on /v1/models; OR empty /workers.models)
        old_sha = hashlib.sha256(b"old-process-loaded-lane-key").hexdigest()

        # 2a. Files rotated on disk, only ring-a restarted; router keystore still loaded old_sha -> MUST FAIL off-pool immediately (0 rank probes!)
        def router_stale_loaded_key(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_base(ssh, req)
            if "router" in d:
                d["router"]["workers"]["loaded_lane_key_sha256"] = old_sha
            return d

        r_rsl_runner = FakeRunner(router_stale_loaded_key)
        r_rsl = ds_fleet.cmd_verify(
            self.cfg, self.reg, r_rsl_runner,
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r2", smoke=True,
        )
        self.assertFalse(r_rsl["ok"])
        self.assertEqual(len(r_rsl_runner.calls), 1)
        self.assertTrue(any("running router keystore loaded_lane_key_sha256" in f for f in r_rsl["failures"]), r_rsl["failures"])

        # 2b. On-disk files match, running ring-a ds41-serve rejected GET /v1/models with HTTP 401 -> MUST FAIL!
        def rank0_live_401(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_base(ssh, req)
            if "engine_auth" in d:
                d["engine_auth"] = {"status": 401, "ok": False, "error": "http_401"}
            return d

        r_r401 = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(rank0_live_401),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r2",
        )
        self.assertFalse(r_r401["ok"])
        self.assertTrue(any("rejected authenticated /v1/models" in f for f in r_r401["failures"]), r_r401["failures"])

        # 2c. Quarantine pre-restart gate: surviving sibling ring-b file matches router, but live ring-b process
        #     rejects authenticated GET /v1/models (401) -> MUST FAIL so router restart cannot break surviving traffic!
        def sibling_live_401(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_base(ssh, req, quarantined_a=True)
            if "engine_auth" in d:
                d["engine_auth"] = {"status": 401, "ok": False, "error": "http_401"}
            return d

        r_s401 = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(sibling_live_401),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r2",
            expected_router_release_id="v1.0.0", allow_stale_quarantine=True,
        )
        self.assertFalse(r_s401["ok"])
        self.assertTrue(any("live surviving ds41-serve rejected authenticated /v1/models" in f for f in r_s401["failures"]), r_s401["failures"])

        # 2d. In-pool: empty /workers.models (router failed authenticated backend /v1/models probe) -> MUST FAIL!
        def empty_worker_models(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                d["router"]["workers"]["workers"][0]["models"] = []
            return d

        r_em = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(empty_worker_models))
        self.assertFalse(r_em["ok"])
        self.assertTrue(any("empty /workers.models" in f for f in r_em["failures"]), r_em["failures"])

        # 3. v2-R2-H2: Returned error envelopes (with OR without "error" key) & missing router_run_id MUST abort
        #    IMMEDIATELY with ZERO rank/sibling probes in BOTH --off-pool and --allow-stale-quarantine!
        for case_lbl, bad_resp, use_sq in (
            ("returned_error_dict_off_pool", {"ok": False, "error": "ssh_timeout"}, False),
            ("returned_ok_false_no_error_off_pool", {"ok": False}, False),
            ("returned_error_dict_quarantine", {"ok": False, "error": "router_down"}, True),
            ("missing_run_id_off_pool", "missing_run_id", False),
            ("missing_run_id_quarantine", "missing_run_id", True),
        ):
            def bad_env_handler(ssh: str, req: dict[str, Any], br: Any = bad_resp, sq: bool = use_sq) -> dict[str, Any]:
                if "router" in req:
                    if isinstance(br, dict):
                        return dict(br)
                    d = off_pool_base(ssh, req, quarantined_a=sq)
                    d["router"]["workers"]["router_run_id"] = ""
                    return d
                return off_pool_base(ssh, req, quarantined_a=sq)

            eb_runner = FakeRunner(bad_env_handler)
            res_eb = ds_fleet.cmd_verify(
                self.cfg, self.reg, eb_runner,
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r2",
                expected_router_release_id=("v1.0.0" if use_sq else None),
                allow_stale_quarantine=use_sq, smoke=(not use_sq),
            )
            self.assertFalse(res_eb["ok"], case_lbl)
            self.assertEqual(len(eb_runner.calls), 1, (case_lbl, [c[0] for c in eb_runner.calls]))

        # 4. v2-R2-H3: Concurrent sibling removal / router restart / lane-key change between pre & post router
        #    snapshots during --allow-stale-quarantine MUST FAIL!
        for drift_lbl, drift_mut, drift_pat in (
            (
                "concurrent_sibling_removed_and_fenced",
                lambda d: (
                    d["router"]["workers"].__setitem__("workers", []),
                    d["router"]["workers"]["endpoint_stop_fences"].append({
                        "worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000", "op_id": "sf-b-race",
                        "fence_gen": 1, "auth_mode": "coverage_verified", "removal_committed": True,
                        "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }),
                ),
                "startup WORKERS_JSON includes ring 'ring-b'",
            ),
            (
                "concurrent_router_restart",
                lambda d: d["router"]["workers"].__setitem__("router_run_id", "run-restarted"),
                "router_run_id changed during --allow-stale-quarantine",
            ),
            (
                "concurrent_in_flight_write",
                lambda d: d["router"]["workers"].__setitem__("in_flight_admin_writes", 1),
                "integer in_flight_admin_writes=0",
            ),
        ):
            rcnt = {"n": 0}

            def q_drift_handler(ssh: str, req: dict[str, Any], fn: Any = drift_mut, c: dict[str, int] = rcnt) -> dict[str, Any]:
                d = off_pool_base(ssh, req, quarantined_a=True)
                if "router" in d:
                    c["n"] += 1
                    if c["n"] >= 2:
                        fn(d)
                return d

            qd_runner = FakeRunner(q_drift_handler)
            res_qd = ds_fleet.cmd_verify(
                self.cfg, self.reg, qd_runner,
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r2",
                expected_router_release_id="v1.0.0", allow_stale_quarantine=True,
            )
            self.assertEqual(rcnt["n"], 2, drift_lbl)
            self.assertFalse(res_qd["ok"], drift_lbl)
            self.assertTrue(any(drift_pat in f for f in res_qd["failures"]), (drift_lbl, res_qd["failures"]))

        # 5. v2-R2-H6 + live GET /v1/models: Malformed smoke credentials MUST NEVER leak into serialized reports,
        #    and real local HTTP auth probe verifies 200 vs 401 cleanly with fixed error categories!
        good_tok = "valid_smoke_token_ABC123"
        bad_rank_canary = "CANARY_BAD_RANK_SECRET_XYZ"
        bad_client_canary = "CANARY_BAD_CLIENT_SECRET_UVW"
        http_hits: list[str] = []

        class _AuthStubHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                http_hits.append(f"GET {self.path}")
                if self.headers.get("Authorization") == f"Bearer {good_tok}":
                    body = json.dumps({"object": "list", "data": [{"id": "deepseek-v4.1-flash"}]}).encode("utf-8")
                    self.send_response(200)
                else:
                    body = b'{"error":"unauthorized"}'
                    self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-DS-Worker-Instance", "e" * 32)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self) -> None:
                http_hits.append(f"POST {self.path}")
                nbytes = int(self.headers.get("Content-Length", "0"))
                if nbytes > 0:
                    self.rfile.read(nbytes)
                if self.headers.get("Authorization") == f"Bearer {good_tok}":
                    body = json.dumps({"choices": [{"message": {"content": "OK"}}]}).encode("utf-8")
                    self.send_response(200)
                else:
                    body = b'{"error":"unauthorized"}'
                    self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-DS-Worker-Instance", "e" * 32)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _AuthStubHandler)
        port = srv.server_address[1]
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tdir = pathlib.Path(td)
                # 5a. Malformed multiline/CRLF rank api_key_file + malformed client_keys MUST skip HTTP and never leak!
                bad_ak = tdir / "bad-rank.key"
                bad_ak.write_bytes(f"{bad_rank_canary}\r\nX-Injected: 1\n".encode("utf-8"))
                os.chmod(bad_ak, 0o600)
                bad_ck = tdir / "bad-client.keys"
                bad_ck.write_text(
                    json.dumps({
                        "id": "c1", "consumer": "d",
                        "key": f"{bad_client_canary}\r\nX-Injected: 1",
                        "allowed_models": "*", "allowed_lambdas": [0.0],
                    }) + "\n",
                    encoding="utf-8",
                )
                os.chmod(bad_ck, 0o600)
                p_bad_sm = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "verify", "units": [], "symlinks": [],
                        "api_key_file": str(bad_ak),
                        "engine_url": f"http://127.0.0.1:{port}",
                        "smoke": {"api_key_file": str(bad_ak), "model": "deepseek-v4.1-flash"},
                        "router": {
                            "data_url": f"http://127.0.0.1:{port}", "admin_url": "http://127.0.0.1:1",
                            "cp_keys": str(tdir / "no-cp"), "client_keys": str(bad_ck),
                            "dr_admin": str(tdir / "no-dr"), "router_bin": str(tdir / "no-rb"),
                            "state_path": str(tdir / "no.db"), "workers_env_file": str(tdir / "no-wenv"),
                            "host_credit_env_file": str(tdir / "no-hc"), "lane_key_env": str(tdir / "no-lk"),
                            "smoke": {"client_keys": str(bad_ck), "model": "deepseek-v4.1-flash"},
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_bad_sm.returncode, 0, p_bad_sm.stderr)
                self.assertNotIn(bad_rank_canary, p_bad_sm.stdout + p_bad_sm.stderr)
                self.assertNotIn(bad_client_canary, p_bad_sm.stdout + p_bad_sm.stderr)
                # Zero authenticated /v1/models or /v1/chat/completions hits were made for invalid keys!
                self.assertFalse(any("/v1/" in h for h in http_hits), http_hits)
                bdoc = json.loads(p_bad_sm.stdout)
                self.assertEqual(bdoc["engine_auth"], {"status": None, "ok": False, "worker_instance_id": None, "models": [], "error": "invalid_api_key_file"})
                self.assertEqual(bdoc["smoke"], {"status": None, "ok": False, "worker_instance_id": None, "error": "invalid_api_key_file"})
                self.assertEqual(bdoc["router"]["smoke"], {"status": None, "ok": False, "error": "invalid_client_keys_file"})

                # 5b. Valid token -> live GET /v1/models & POST /v1/chat/completions succeed (200); wrong valid token -> 401!
                good_ak = tdir / "good-rank.key"
                good_ak.write_text(good_tok + "\n", encoding="utf-8")
                os.chmod(good_ak, 0o600)
                wrong_ak = tdir / "wrong-rank.key"
                wrong_ak.write_text("rotated_different_valid_tok_999\n", encoding="utf-8")
                os.chmod(wrong_ak, 0o600)
                for ak_p, want_ok, want_st, want_err in (
                    (good_ak, True, 200, None),
                    (wrong_ak, False, 401, "http_401"),
                ):
                    p_live = subprocess.run(
                        [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                        input=json.dumps({
                            "mode": "verify", "units": [], "symlinks": [],
                            "api_key_file": str(ak_p),
                            "engine_auth_url": f"http://127.0.0.1:{port}",
                        }),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(p_live.returncode, 0, p_live.stderr)
                    self.assertNotIn(good_tok, p_live.stdout)
                    self.assertNotIn("rotated_different_valid_tok_999", p_live.stdout)
                    ldoc = json.loads(p_live.stdout)
                    want_wi = ("e" * 32) if want_ok else None
                    want_mods = ["deepseek-v4.1-flash"] if want_ok else []
                    want_auth = {"status": want_st, "ok": want_ok, "worker_instance_id": want_wi, "models": want_mods, "error": want_err}
                    if want_ok:
                        want_auth["duplicate_model_count"] = 0
                    self.assertEqual(ldoc["engine_auth"], want_auth)

                # 5c. Router /proc/<pid>/environ allowlist & value redaction: unknown ROUTER_DIAG_* & malformed
                #     known ROUTER_DIAG_* values MUST NEVER leak plaintext into stdout/stderr, while valid known
                #     non-secret keys still parse cleanly!
                proc_canary_unk = "CANARY_PROC_ENVIRON_UNKNOWN_DIAG_777"
                proc_canary_bad = "CANARY_PROC_ENVIRON_MALFORMED_PATH_888"
                proc_canary_lane = "CANARY_PROC_ENVIRON_LANE_SECRET_999"
                proc_wrapper = (
                    "import builtins, io, json, shutil, subprocess, sys\n"
                    "_orig_open = builtins.open\n"
                    f"_env_bytes = b'PATH=/usr/bin\\x00LANE_API_KEY={proc_canary_lane}\\x00ROUTER_DIAG_SECRET_TOKEN={proc_canary_unk}\\x00ROUTER_DIAG_CAPTURE_DIR=/var/log/{proc_canary_bad} bad\\x00ROUTER_DIAG_EVENTS_ONLY=1\\x00'\n"
                    "def _wopen(p, mode='r', *a, **kw):\n"
                    "    if str(p) == '/proc/42424/environ': return io.BytesIO(_env_bytes)\n"
                    "    if str(p) == '/proc/42424/cmdline': return io.BytesIO(b'/opt/bin/deepseek-router\\x00--diag-events-only\\x00')\n"
                    "    return _orig_open(p, mode, *a, **kw)\n"
                    "builtins.open = _wopen\n"
                    "shutil.which = lambda name: '/usr/bin/systemctl' if name == 'systemctl' else None\n"
                    "_orig_run = subprocess.run\n"
                    "def _wrun(cmd, *a, **kw):\n"
                    "    if cmd and cmd[0] == '/usr/bin/systemctl' and 'MainPID' in ' '.join(cmd):\n"
                    "        return subprocess.CompletedProcess(cmd, 0, stdout='ActiveState=active\\nSubState=running\\nMainPID=42424\\n', stderr='')\n"
                    "    return subprocess.CompletedProcess(cmd, 1, stdout='', stderr='')\n"
                    "subprocess.run = _wrun\n"
                    f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
                )
                p_pe = subprocess.run(
                    [sys.executable, "-c", proc_wrapper],
                    input=json.dumps({
                        "mode": "verify", "units": ["deepseek-router.service"], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "cp_keys": str(tdir / "no-cp"), "client_keys": str(tdir / "no-ck"),
                            "dr_admin": str(tdir / "no-dr"), "router_bin": str(tdir / "no-rb"),
                            "state_path": str(tdir / "no.db"), "workers_env_file": str(tdir / "no-wenv"),
                            "host_credit_env_file": str(tdir / "no-hc"), "lane_key_env": str(tdir / "no-lk"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_pe.returncode, 0, p_pe.stderr)
                for sec in (proc_canary_unk, proc_canary_bad, proc_canary_lane, "ROUTER_DIAG_SECRET_TOKEN"):
                    self.assertNotIn(sec, p_pe.stdout + p_pe.stderr)
                pedoc = json.loads(p_pe.stdout)["router"]["diag_runtime"]
                self.assertEqual(pedoc["env_diag_unknown_count"], 1)
                self.assertEqual(pedoc["env_diag_invalid_count"], 1)
                self.assertEqual(
                    pedoc["env_diag"],
                    {"ROUTER_DIAG_CAPTURE_DIR": "<redacted_invalid_value>", "ROUTER_DIAG_EVENTS_ONLY": "1"},
                )
        finally:
            srv.shutdown()
            srv.server_close()

        # 5d. Open server returning 200 on unauthenticated GET /v1/models MUST be rejected by engine_auth!
        class _OpenModelsHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                body = json.dumps({"object": "list", "data": [{"id": "deepseek-v4.1-flash"}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        open_srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _OpenModelsHandler)
        open_port = open_srv.server_address[1]
        threading.Thread(target=open_srv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                ak_ok = pathlib.Path(td) / "open-check.key"
                ak_ok.write_text(good_tok + "\n", encoding="utf-8")
                os.chmod(ak_ok, 0o600)
                p_open = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "verify", "units": [], "symlinks": [],
                        "api_key_file": str(ak_ok),
                        "engine_auth_url": f"http://127.0.0.1:{open_port}",
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_open.returncode, 0, p_open.stderr)
                odoc = json.loads(p_open.stdout)
                self.assertEqual(
                    odoc["engine_auth"],
                    {"status": 200, "ok": False, "worker_instance_id": None, "models": [], "error": "unauthenticated_models_allowed"},
                )
        finally:
            open_srv.shutdown()
            open_srv.server_close()

    def test_v2_r3_lock_inode_ownership_sibling_auth_worker_replacement_rank_errors_and_env_key_redaction(self) -> None:
        # 1. v2-R3-H2: Kernel lock inode ownership inspection distinguishes missing, symlink, unreadable, uncontested,
        #    contested-by-other/replaced-inode, and genuine held_by_router on MainPID!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            # Helper executing inspect_safety_store_lock inside real _REMOTE_PROBE_PY
            def run_lock_probe(
                db_path: pathlib.Path,
                *,
                rpid: int = 51515,
                fake_proc_target: pathlib.Path | None = None,
                fake_fdinfo_txt: str | None = None,
            ) -> dict[str, Any]:
                proc_stub = ""
                if fake_proc_target is not None:
                    fdinfo_stub = ""
                    if fake_fdinfo_txt is not None:
                        fdinfo_stub = (
                            "import builtins, io\n"
                            "_orig_open = builtins.open\n"
                            f"_fdi_path = '/proc/{rpid}/fdinfo/7'\n"
                            f"_fdi_txt = {fake_fdinfo_txt!r}\n"
                            "def _wopen(p, *a, **kw):\n"
                            "    if str(p) == _fdi_path: return io.StringIO(_fdi_txt)\n"
                            "    return _orig_open(p, *a, **kw)\n"
                            "builtins.open = _wopen\n"
                        )
                    proc_stub = (
                        "import os\n"
                        "_orig_listdir = os.listdir\n"
                        "_orig_stat = os.stat\n"
                        f"_fd_dir = '/proc/{rpid}/fd'\n"
                        f"_fake_tgt = {str(fake_proc_target)!r}\n"
                        "os.listdir = lambda p: ['7'] if str(p) == _fd_dir else _orig_listdir(p)\n"
                        "os.stat = lambda p, *a, **kw: _orig_stat(_fake_tgt) if str(p) == f'{_fd_dir}/7' else _orig_stat(p, *a, **kw)\n"
                        + fdinfo_stub
                    )
                wrapper = (
                    "import shutil, subprocess\n"
                    + proc_stub
                    + "shutil.which = lambda name: '/usr/bin/systemctl' if name == 'systemctl' else None\n"
                    + f"def _wrun(cmd, *a, **kw):\n"
                    + f"    if cmd and cmd[0] == '/usr/bin/systemctl' and 'MainPID' in ' '.join(cmd):\n"
                    + f"        return subprocess.CompletedProcess(cmd, 0, stdout='ActiveState=active\\nSubState=running\\nMainPID={rpid}\\n', stderr='')\n"
                    + "    return subprocess.CompletedProcess(cmd, 1, stdout='', stderr='')\n"
                    + "subprocess.run = _wrun\n"
                    + f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
                )
                p = subprocess.run(
                    [sys.executable, "-c", wrapper],
                    input=json.dumps({
                        "mode": "verify", "units": ["deepseek-router.service"], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "cp_keys": str(tdir / "no-cp"), "client_keys": str(tdir / "no-ck"),
                            "dr_admin": str(tdir / "no-dr"), "router_bin": str(tdir / "no-rb"),
                            "state_path": str(db_path), "workers_env_file": str(tdir / "no-wenv"),
                            "host_credit_env_file": str(tdir / "no-hc"), "lane_key_env": str(tdir / "no-lk"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p.returncode, 0, p.stderr)
                return json.loads(p.stdout)["router"]["safety_store_lock"]

            # 1a. Missing .lock -> state == 'missing'
            db_miss = tdir / "miss.db"
            lk_miss = run_lock_probe(db_miss)
            self.assertEqual(lk_miss["state"], "missing")
            self.assertFalse(lk_miss["held_by_router_pid"])

            # 1b. Symlink .lock -> state == 'not_regular'
            db_sym = tdir / "sym.db"
            real_f = tdir / "real-target.lock"
            real_f.write_text("", encoding="utf-8")
            (tdir / "sym.db.lock").symlink_to(real_f)
            lk_sym = run_lock_probe(db_sym)
            self.assertEqual(lk_sym["state"], "not_regular")
            self.assertFalse(lk_sym["held_by_router_pid"])

            # 1c. Unreadable .lock (0o000) -> state == 'unreadable'
            if os.getuid() != 0:
                db_unr = tdir / "unr.db"
                unr_lock = tdir / "unr.db.lock"
                unr_lock.write_text("", encoding="utf-8")
                os.chmod(unr_lock, 0o000)
                try:
                    lk_unr = run_lock_probe(db_unr)
                    self.assertEqual(lk_unr["state"], "unreadable")
                    self.assertFalse(lk_unr["held_by_router_pid"])
                finally:
                    os.chmod(unr_lock, 0o600)

            # 1d. Uncontested regular .lock -> state == 'uncontested'
            db_unc = tdir / "unc.db"
            (tdir / "unc.db.lock").write_text("", encoding="utf-8")
            lk_unc = run_lock_probe(db_unc)
            self.assertEqual(lk_unc["state"], "uncontested")
            self.assertFalse(lk_unc["held_by_router_pid"])

            # 1e. Real child process holding LOCK_EX on .lock:
            #     - when /proc/rpid/fd points to DIFFERENT inode (replaced/unlinked lock!) -> contested_by_other_or_replaced_inode
            #     - when /proc/rpid/fd points to EXACT SAME inode -> held_by_router + held_by_router_pid=True!
            db_live = tdir / "live.db"
            live_lock = tdir / "live.db.lock"
            live_lock.write_text("", encoding="utf-8")
            other_inode = tdir / "old-unlinked.lock"
            other_inode.write_text("", encoding="utf-8")
            with subprocess.Popen(
                [
                    sys.executable, "-c",
                    "import fcntl, sys\nf = open(sys.argv[1], 'r+b')\nfcntl.flock(f.fileno(), fcntl.LOCK_EX)\nprint('LOCKED', flush=True)\nsys.stdin.read()\n",
                    str(live_lock),
                ],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
            ) as holder:
                try:
                    assert holder.stdout is not None
                    self.assertEqual(holder.stdout.readline().strip(), "LOCKED")
                    lk_rep = run_lock_probe(db_live, fake_proc_target=other_inode)
                    self.assertEqual(lk_rep["state"], "contested_by_other_or_replaced_inode")
                    self.assertFalse(lk_rep["held_by_router_pid"])

                    # Matching open FD WITHOUT FLOCK ADVISORY WRITE line in /proc/<rpid>/fdinfo/7 MUST FAIL!
                    lk_unlk = run_lock_probe(db_live, fake_proc_target=live_lock, fake_fdinfo_txt="pos:\t0\nflags:\t0100002\n")
                    self.assertEqual(lk_unlk["state"], "open_fd_without_router_flock")
                    self.assertFalse(lk_unlk["held_by_router_pid"])

                    # Matching open FD WITH exact kernel FLOCK ADVISORY WRITE lock line on router MainPID passes!
                    lst_live = os.lstat(live_lock)
                    valid_fdinfo = (
                        f"pos:\t0\nflags:\t0100002\n"
                        f"lock:\t1: FLOCK  ADVISORY  WRITE 51515 "
                        f"{os.major(lst_live.st_dev):02x}:{os.minor(lst_live.st_dev):02x}:{lst_live.st_ino} 0 EOF\n"
                    )
                    lk_ok = run_lock_probe(db_live, fake_proc_target=live_lock, fake_fdinfo_txt=valid_fdinfo)
                    self.assertEqual(lk_ok["state"], "held_by_router")
                    self.assertTrue(lk_ok["held_by_router_pid"])

                    # Hard-linked lock file (st_nlink == 2) MUST FAIL closed!
                    hl_lock = tdir / "live.db.lock.hardlink"
                    os.link(live_lock, hl_lock)
                    try:
                        lk_hl = run_lock_probe(db_live, fake_proc_target=live_lock, fake_fdinfo_txt=valid_fdinfo)
                        self.assertEqual(lk_hl["state"], "multiple_hard_links")
                        self.assertFalse(lk_hl["held_by_router_pid"])
                    finally:
                        hl_lock.unlink()
                finally:
                    holder.terminate()
                    holder.wait(timeout=5)

            # 1f. cmd_verify rejects non-held_by_router safety_store_lock even when store_lock_uncontested == False!
            for bad_lstate in ("missing", "not_regular", "unreadable", "uncontested", "contested_by_other_or_replaced_inode"):
                def bad_lock_h(ssh: str, req: dict[str, Any], st_lbl: str = bad_lstate) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req)
                    if "router" in d:
                        d["router"]["safety_store"]["store_lock_uncontested"] = False
                        d["router"]["safety_store_lock"] = {"path": "/var/lib/deepseek-router/router-state.db.lock", "state": st_lbl, "held_by_router_pid": False}
                    return d

                r_bl = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(bad_lock_h))
                self.assertFalse(r_bl["ok"], bad_lstate)
                self.assertTrue(any("lock inode ownership not confirmed" in f for f in r_bl["failures"]), (bad_lstate, r_bl["failures"]))

        # Helper for valid off-pool / stale-quarantine snapshots
        def off_pool_base(ssh: str, req: dict[str, Any], *, quarantined_a: bool = False) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                live_f = {
                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-v2r3",
                    "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                    "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [
                    {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                ]
                if quarantined_a:
                    d["router"]["workers"]["quarantined_startup_workers"] = [
                        {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "committed_reg_epoch": 1, "coverage_rev": 1}
                    ]
            return d

        # 2. v2-R3-H3: Ordinary --off-pool MUST reject stale sibling auth (cached /workers.models non-empty,
        #    yet live sibling GET /v1/models returns 401 OR sibling api_key_file rotated OR worker_instance_id mismatches)!
        stale_sha = hashlib.sha256(b"sibling-different-lane-key").hexdigest()
        for sib_lbl, sib_mut, sib_pat in (
            (
                "sibling_live_401",
                lambda d: d.__setitem__("engine_auth", {"status": 401, "ok": False, "worker_instance_id": None, "error": "http_401"}),
                "live surviving ds41-serve rejected authenticated /v1/models",
            ),
            (
                "sibling_key_file_mismatch",
                lambda d: d["api_key_file_check"].__setitem__("secret_sha256", stale_sha),
                "lane API key SHA-256",
            ),
            (
                "sibling_instance_mismatch",
                lambda d: d["engine_auth"].__setitem__("worker_instance_id", "d" * 32),
                f"worker_instance_id={'d' * 32!r} != router /workers last_worker_instance_id={'b' * 32!r}",
            ),
        ):
            def bad_sib_off_pool(ssh: str, req: dict[str, Any], fn: Any = sib_mut) -> dict[str, Any]:
                d = off_pool_base(ssh, req)
                if "198.51.100.21" in ssh and "engine_auth" in d:
                    fn(d)
                return d

            r_bsib = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(bad_sib_off_pool),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r3",
            )
            self.assertFalse(r_bsib["ok"], sib_lbl)
            self.assertTrue(any(sib_pat in f for f in r_bsib["failures"]), (sib_lbl, r_bsib["failures"]))

        # 3. v2-R3-H4: Silent sibling replacement (last_worker_instance_id changed) AND remove/re-add (reg_gen /
        #    admit_generation / inventory_epoch incremented, same id/url/eligible/state!) MUST FAIL BOTH
        #    --allow-stale-quarantine AND ordinary --off-pool!
        for use_sq in (True, False):
            for repl_lbl, repl_mut in (
                (
                    "sibling_restarted_new_instance",
                    lambda d: d["router"]["workers"]["workers"][0].__setitem__("last_worker_instance_id", "d" * 32),
                ),
                (
                    "sibling_removed_and_readmitted",
                    lambda d: (
                        d["router"]["workers"]["workers"][0].__setitem__("reg_gen", 2),
                        d["router"]["workers"].__setitem__("admit_generation", 2),
                        d["router"]["workers"].__setitem__("inventory_epoch", 2),
                    ),
                ),
            ):
                rcnt = {"n": 0}

                def repl_h(ssh: str, req: dict[str, Any], fn: Any = repl_mut, c: dict[str, int] = rcnt, sq: bool = use_sq) -> dict[str, Any]:
                    d = off_pool_base(ssh, req, quarantined_a=sq)
                    if "router" in d:
                        c["n"] += 1
                        if c["n"] >= 2:
                            fn(d)
                    return d

                res_rp = ds_fleet.cmd_verify(
                    self.cfg, self.reg, FakeRunner(repl_h),
                    ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r3",
                    expected_router_release_id=("v1.0.0" if use_sq else None),
                    allow_stale_quarantine=use_sq,
                )
                self.assertEqual(rcnt["n"], 2, (use_sq, repl_lbl))
                self.assertFalse(res_rp["ok"], (use_sq, repl_lbl))
                self.assertTrue(any("worker instance/reg_gen" in f for f in res_rp["failures"]), (use_sq, repl_lbl, res_rp["failures"]))

        # 4. v2-R3-H6: Returned rank probe error envelopes (BOTH {"ok": False, "error": "..."} AND {"ok": False})
        #    on BOTH rank 0 AND worker rank 2 MUST FAIL BOTH in-pool AND off-pool verify!
        for off_m in (False, True):
            for bad_host in ("198.51.100.11", "198.51.100.13"):
                for err_doc in ({"ok": False, "error": "remote_probe_failed"}, {"ok": False}):
                    def rank_err_h(ssh: str, req: dict[str, Any], bh: str = bad_host, ed: dict[str, Any] = err_doc, om: bool = off_m) -> dict[str, Any]:
                        if bh in ssh and "router" not in req:
                            return dict(ed)
                        return off_pool_base(ssh, req) if om else self._verify_ok_handler(ssh, req)

                    res_re = ds_fleet.cmd_verify(
                        self.cfg, self.reg, FakeRunner(rank_err_h),
                        ring_id="ring-a", off_pool=off_m,
                        expected_stop_fence_op_id=("sf-v2r3" if off_m else None),
                    )
                    self.assertFalse(res_re["ok"], (off_m, bad_host, err_doc))
                    self.assertTrue(any("host probe returned error/unsuccessful envelope" in f for f in res_re["failures"]), res_re["failures"])

        # 5. v2-R3-M1: Malformed env records & pasted base64/raw credentials containing '=' MUST NEVER leak via key names!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            b64_canary = "c2VjcmV0X2Jhc2U2NF9jcmVk"
            upper_pad_canary = "RAWUPPERSECRETTOKEN999"
            unknown_key_canary = "CUSTOM_PASTED_CRED_NAME_888"
            space_secret_canary = "bad multiline secret token"
            bad_env = tdir / "poisoned.env"
            bad_env.write_text(
                f"DS41_HOST_CREDIT_FLOOR_MIB=4096\n"
                f"{b64_canary}==\n"
                f"{upper_pad_canary}=\n"
                f"{unknown_key_canary}=someval\n"
                f"{space_secret_canary}=1\n",
                encoding="utf-8",
            )
            p_red = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "preflight", "service_user": pwd.getpwuid(os.getuid()).pw_name,
                    "host_credit_env_file": str(bad_env),
                    "binaries": [], "ldd_targets": [], "required_files": [], "disk_checks": [], "rdma_devices": [], "keys": [],
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_red.returncode, 0, p_red.stderr)
            for secret_s in (b64_canary, upper_pad_canary, unknown_key_canary, space_secret_canary):
                self.assertNotIn(secret_s, p_red.stdout + p_red.stderr, f"leaked {secret_s!r} in env parser output!")
            hc_res = json.loads(p_red.stdout)["checks"]["host_credit_env"]
            self.assertEqual(hc_res["malformed_lines"], 3, hc_res)
            self.assertEqual(hc_res["unexpected_keys"], ["<redacted_unexpected_key>"], hc_res)
            self.assertEqual(hc_res["unexpected_unknown_count"], 1, hc_res)

    def test_v2_r4_keystore_attestation_rank_instance_continuity_fdinfo_flock_diag_redaction_preflight_completeness_and_prefix_snapshot_collision(self) -> None:
        # Helper for valid off-pool snapshot
        def off_pool_base(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                live_f = {
                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-v2r4",
                    "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                    "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [
                    {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                ]
            return d

        # 1. v2-R4-H2: Missing, malformed, or mismatched /workers['loaded_lane_key_sha256'] from router keystore
        #    MUST FAIL BOTH in-pool AND off-pool (with ZERO rank probes on off-pool)!
        bad_key_sha = hashlib.sha256(b"different-keystore-secret").hexdigest()
        for bad_val, pat in (
            (None, "missing valid 64-hex loaded_lane_key_sha256"),
            ("not-hex", "missing valid 64-hex loaded_lane_key_sha256"),
            (bad_key_sha, "running router keystore loaded_lane_key_sha256"),
        ):
            def bad_ks_in(ssh: str, req: dict[str, Any], bv: Any = bad_val) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    if bv is None:
                        d["router"]["workers"].pop("loaded_lane_key_sha256", None)
                    else:
                        d["router"]["workers"]["loaded_lane_key_sha256"] = bv
                return d

            r_in = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(bad_ks_in))
            self.assertFalse(r_in["ok"], bad_val)
            self.assertTrue(any(pat in f for f in r_in["failures"]), (bad_val, r_in["failures"]))

            def bad_ks_off(ssh: str, req: dict[str, Any], bv: Any = bad_val) -> dict[str, Any]:
                d = off_pool_base(ssh, req)
                if "router" in d:
                    if bv is None:
                        d["router"]["workers"].pop("loaded_lane_key_sha256", None)
                    else:
                        d["router"]["workers"]["loaded_lane_key_sha256"] = bv
                return d

            off_run = FakeRunner(bad_ks_off)
            r_off = ds_fleet.cmd_verify(
                self.cfg, self.reg, off_run,
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r4", smoke=True,
            )
            self.assertFalse(r_off["ok"], bad_val)
            self.assertEqual(len(off_run.calls), 1, (bad_val, [c[0] for c in off_run.calls]))
            self.assertTrue(any(pat in f for f in r_off["failures"]), (bad_val, r_off["failures"]))

        # 2. v2-R4-H3: End-to-end rank-0 worker_instance_id & PID/exe continuity across EVERY HTTP probe & post-recheck!
        other_wi = "f" * 32
        for off_m in (False, True):
            for lbl, mut, pat in (
                (
                    "auth_non32_wi",
                    lambda d: d["engine_auth"].__setitem__("worker_instance_id", "not-32-hex"),
                    "authenticated /v1/models missing canonical 32-hex",
                ),
                (
                    "health_hdr_mismatch",
                    lambda d: d["engine_http"]["health"].__setitem__("worker_instance_id", other_wi),
                    "/health X-DS-Worker-Instance header=",
                ),
                (
                    "load_body_mismatch",
                    lambda d: d["engine_http"]["load"]["body"].__setitem__("worker_instance_id", other_wi),
                    "/health/load worker_instance_id=",
                ),
                (
                    "load_hdr_mismatch",
                    lambda d: d["engine_http"]["load"].__setitem__("worker_instance_id", other_wi),
                    "/health/load X-DS-Worker-Instance header=",
                ),
                (
                    "vision_hdr_mismatch",
                    lambda d: d["engine_http"]["vision"].__setitem__("worker_instance_id", other_wi),
                    "/health/vision X-DS-Worker-Instance header=",
                ),
                (
                    "smoke_hdr_mismatch",
                    lambda d: d["smoke"].__setitem__("worker_instance_id", other_wi),
                    "--smoke worker_instance_id=",
                ),
                (
                    "post_load_body_mismatch",
                    lambda d: d["post_load"]["body"].__setitem__("worker_instance_id", other_wi),
                    "post-probe /health/load worker_instance_id=",
                ),
                (
                    "post_load_hdr_mismatch",
                    lambda d: d["post_load"].__setitem__("worker_instance_id", other_wi),
                    "post-probe /health/load X-DS-Worker-Instance header=",
                ),
                (
                    "post_unit_pid_changed",
                    lambda d: d["post_units"]["ds41-rank-ring-a-rank0.service"].__setitem__("MainPID", "999"),
                    "post-probe unit process identity changed",
                ),
                (
                    "post_unit_exe_changed",
                    lambda d: d["post_units"]["ds41-rank-ring-a-rank0.service"].__setitem__("proc_exe", "/opt/ds41-fleet/rings/ring-a/releases/v0.9.0/bin/ds41-serve"),
                    "post-probe unit process identity changed",
                ),
            ):
                def rank0_mut(ssh: str, req: dict[str, Any], fn: Any = mut, om: bool = off_m) -> dict[str, Any]:
                    d = off_pool_base(ssh, req) if om else self._verify_ok_handler(ssh, req)
                    if "198.51.100.11" in ssh and "engine_http" in d:
                        fn(d)
                    return d

                res_r0 = ds_fleet.cmd_verify(
                    self.cfg, self.reg, FakeRunner(rank0_mut),
                    ring_id="ring-a", off_pool=off_m,
                    expected_stop_fence_op_id=("sf-v2r4" if off_m else None),
                    smoke=True,
                )
                self.assertFalse(res_r0["ok"], (off_m, lbl))
                self.assertTrue(any(pat in f for f in res_r0["failures"]), (off_m, lbl, res_r0["failures"]))

        # Live loopback HTTP test: auth_http_get_models MUST reject missing unauth 401 header AND mid-auth instance change!
        wi1, wi2 = "1" * 32, "2" * 32
        good_tok = "v2r4_live_token_abc123"
        for mode_lbl, unauth_hdr, auth_hdr, expect_err in (
            ("missing_unauth_hdr", None, wi1, "missing_unauth_worker_instance_header"),
            ("changed_mid_auth", wi1, wi2, "worker_instance_changed_during_auth"),
            ("non32_auth_hdr", wi1, "short-id", "invalid_or_missing_worker_instance_header"),
        ):
            class _FlakyAuthHandler(http.server.BaseHTTPRequestHandler):
                def log_message(self, fmt: str, *args: Any) -> None:
                    return

                def do_GET(self) -> None:
                    if self.headers.get("Authorization") == f"Bearer {good_tok}":
                        body = json.dumps({"object": "list", "data": [{"id": "deepseek-v4.1-flash"}]}).encode("utf-8")
                        self.send_response(200)
                        if auth_hdr is not None:
                            self.send_header("X-DS-Worker-Instance", auth_hdr)
                    else:
                        body = b'{"error":"unauthorized"}'
                        self.send_response(401)
                        if unauth_hdr is not None:
                            self.send_header("X-DS-Worker-Instance", unauth_hdr)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

            fsrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _FlakyAuthHandler)
            fport = fsrv.server_address[1]
            threading.Thread(target=fsrv.serve_forever, daemon=True).start()
            try:
                with tempfile.TemporaryDirectory() as td:
                    akp = pathlib.Path(td) / "k.key"
                    akp.write_text(good_tok + "\n", encoding="utf-8")
                    os.chmod(akp, 0o600)
                    p_f = subprocess.run(
                        [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                        input=json.dumps({
                            "mode": "verify", "units": [], "symlinks": [],
                            "api_key_file": str(akp),
                            "engine_auth_url": f"http://127.0.0.1:{fport}",
                        }),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(p_f.returncode, 0, p_f.stderr)
                    ea = json.loads(p_f.stdout)["engine_auth"]
                    self.assertFalse(ea["ok"], (mode_lbl, ea))
                    self.assertEqual(ea["error"], expect_err, (mode_lbl, ea))
            finally:
                fsrv.shutdown()
                fsrv.server_close()

        # 3. v2-R4-H4: cmd_verify rejects new fdinfo/hard-link/replace lock failure states!
        for bad_lstate in ("open_fd_without_router_flock", "multiple_hard_links", "replaced_during_check", "proc_fdinfo_unreadable"):
            def bad_lk_v4(ssh: str, req: dict[str, Any], st_lbl: str = bad_lstate) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["safety_store_lock"] = {
                        "path": "/var/lib/deepseek-router/router-state.db.lock",
                        "state": st_lbl,
                        "held_by_router_pid": False,
                    }
                return d

            r_bl4 = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(bad_lk_v4))
            self.assertFalse(r_bl4["ok"], bad_lstate)
            self.assertTrue(any("lock inode ownership not confirmed" in f for f in r_bl4["failures"]), (bad_lstate, r_bl4["failures"]))

        # 4. v2-R4-H5: cmd_verify fails closed when live /proc/<pid>/environ has unknown or invalid ROUTER_DIAG_* vars!
        for cnt_key, pat in (
            ("env_diag_unknown_count", "unknown ROUTER_DIAG_*"),
            ("env_diag_invalid_count", "invalid/malformed ROUTER_DIAG_*"),
        ):
            def bad_diag_cnt(ssh: str, req: dict[str, Any], ck: str = cnt_key) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["diag_runtime"][ck] = 1
                return d

            r_dc = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(bad_diag_cnt))
            self.assertFalse(r_dc["ok"], cnt_key)
            self.assertTrue(any(pat in f for f in r_dc["failures"]), (cnt_key, r_dc["failures"]))

        # 5. v2-R4-M1: cmd_preflight rejects error/unsuccessful envelopes, non-finite mem_avail_mib, omitted check
        #    entries across binaries/ldd/required_files/disks/rdma, wrong key path, and missing lane secret_sha256!
        for pf_lbl, pf_mut, pf_pat in (
            ("err_envelope", lambda d, req: {"ok": False, "error": "probe_crashed"}, "error/unsuccessful envelope"),
            ("ok_false_no_err", lambda d, req: {"ok": False}, "error/unsuccessful envelope"),
            ("missing_checks", lambda d, req: {"ok": True, "mem_avail_mib": 16384.0}, "missing checks object"),
            ("bool_mem", lambda d, req: {**d, "mem_avail_mib": True}, "MemAvailable=True MiB invalid"),
            ("omitted_binary", lambda d, req: (d["checks"]["binaries"].clear() or d), "binary missing/not executable"),
            ("omitted_ldd", lambda d, req: (d["checks"]["ldd"].clear() or d), "ldd failed or omitted"),
            ("omitted_req_file", lambda d, req: (d["checks"]["required_files"].clear() or d), "required file missing or unreadable"),
            ("omitted_disk", lambda d, req: (d["checks"]["disks"].clear() or d), "disk check failed or omitted"),
            ("omitted_rdma", lambda d, req: (d["checks"]["rdma"].clear() or d), "RDMA device missing"),
            ("wrong_key_path", lambda d, req: (d["checks"]["keys"][0].__setitem__("path", "/wrong/path") or d), "invalid:"),
            ("missing_lane_sha", lambda d, req: (d["checks"]["keys"][0].__setitem__("secret_sha256", "not-64-hex") or d), "missing valid 64-hex secret_sha256"),
        ):
            def pf_bad_h(ssh: str, req: dict[str, Any], fn: Any = pf_mut) -> dict[str, Any]:
                d = self._preflight_ok_handler(ssh, req)
                if "198.51.100.11" in ssh:
                    return fn(d, req)
                return d

            r_pf = ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(pf_bad_h), ring_id="ring-a")
            self.assertFalse(r_pf["ok"], pf_lbl)
            self.assertTrue(any(pf_pat in f for f in r_pf["failures"]), (pf_lbl, r_pf["failures"]))

        # 6. v2-R4-M3: Router state_path derived prefix-cache snapshot (.prefix-cache.v2 and .prefix-cache.v2.lock)
        #    MUST be reserved against collisions with managed files on the router host!
        multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            for idx, suf in enumerate((".prefix-cache.v2", ".prefix-cache.v2.lock")):
                col_txt = multi_txt.replace(
                    'workers_env_file = "/etc/ds41-fleet/router-workers.env"',
                    f'workers_env_file = "/var/lib/deepseek-router/router-state.db{suf}"',
                )
                with self.assertRaisesRegex(ds_fleet.FleetError, "managed_path_collision"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"pfx_{idx}.toml", col_txt), self.reg)

    def test_v2_r5_listener_ownership_router_current_parity_allowlist_redaction_post_smoke_maint_preflight_env_drain_and_admin_lock(self) -> None:
        # Helper for valid off-pool / maintenance-fence snapshots
        def off_pool_base(ssh: str, req: dict[str, Any], *, maint_fence: bool = False, quarantined_a: bool = False) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [d["router"]["workers"]["workers"][1]]
                live_f = {
                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-v2r5",
                    "fence_gen": 2,
                    "auth_mode": "maintenance_force_lease" if maint_fence else "coverage_verified",
                    "removal_committed": True,
                    "coverage_verified": (not maint_fence),
                    "clearing_by": None,"auth_source": ("allow_maintenance_drain" if maint_fence else "coverage_verified"), "auth_drain_owner": ("ops-maint" if maint_fence else None), "auth_drain_gen": (2 if maint_fence else None), "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                d["router"]["safety_store"]["active_stop_fences"] = [
                    {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                ]
                if quarantined_a:
                    d["router"]["workers"]["quarantined_startup_workers"] = [
                        {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "committed_reg_epoch": 1, "coverage_rev": 1}
                    ]
            return d

        # 1. v2-R5-H1: Rank-0 HTTP listener ownership bound to verified systemd MainPID (BOTH pre & post) +
        #    sibling listener ownership + router data/admin listener ownership + real /proc/net/tcp kernel parser!
        for off_m in (False, True):
            for l_lbl, l_mut, l_pat in (
                (
                    "pre_listener_other_pid",
                    lambda d: d["pre_listener"].update({"state": "owned_by_other_pid", "owned_by_pid": False}),
                    "TCP listener ownership not confirmed",
                ),
                (
                    "post_listener_other_pid",
                    lambda d: d["post_listener"].update({"state": "owned_by_other_pid", "owned_by_pid": False}),
                    "TCP listener ownership not confirmed",
                ),
                (
                    "listener_shared_reuseport",
                    lambda d: d["pre_listener"].update({"state": "shared_with_other_pid", "owned_by_pid": False}),
                    "TCP listener ownership not confirmed",
                ),
                (
                    "listener_inode_changed_mid_verify",
                    lambda d: d["post_listener"].__setitem__("inodes", ["90002"]),
                    "TCP listener socket inodes changed",
                ),
            ):
                def bad_list_h(ssh: str, req: dict[str, Any], fn: Any = l_mut, om: bool = off_m) -> dict[str, Any]:
                    d = off_pool_base(ssh, req) if om else self._verify_ok_handler(ssh, req)
                    if "198.51.100.11" in ssh and "pre_listener" in d:
                        fn(d)
                    return d

                res_l = ds_fleet.cmd_verify(
                    self.cfg, self.reg, FakeRunner(bad_list_h),
                    ring_id="ring-a", off_pool=off_m,
                    expected_stop_fence_op_id=("sf-v2r5" if off_m else None),
                    expected_release_id="v1.0.0", smoke=True,
                )
                self.assertFalse(res_l["ok"], (off_m, l_lbl))
                self.assertTrue(any(l_pat in f for f in res_l["failures"]), (off_m, l_lbl, res_l["failures"]))

        # Sibling listener owned by another PID fails off-pool; router data/admin listener owned by another PID fails!
        def sib_bad_listener(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = off_pool_base(ssh, req)
            if "198.51.100.21" in ssh and "pre_listener" in d:
                d["pre_listener"].update({"state": "owned_by_other_pid", "owned_by_pid": False})
            return d

        r_sl = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(sib_bad_listener),
            ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r5",
        )
        self.assertFalse(r_sl["ok"])
        self.assertTrue(any("TCP listener ownership not confirmed" in f for f in r_sl["failures"]), r_sl["failures"])

        def router_bad_listener(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                d["router"]["data_listener"].update({"state": "owned_by_other_pid", "owned_by_pid": False})
            return d

        r_rl = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(router_bad_listener))
        self.assertFalse(r_rl["ok"])
        self.assertTrue(any("data port: TCP listener ownership not confirmed" in f for f in r_rl["failures"]), r_rl["failures"])

        # Live _REMOTE_PROBE_PY /proc/net/tcp + /proc/<pid>/fd socket inode matching (host-byte-order IPv4 hex)
        import ipaddress
        v4_packed = ipaddress.IPv4Address("198.51.100.11").packed
        v4_hex = f"{struct.unpack('=I', v4_packed)[0]:08X}:1F40"  # port 8000 = 0x1F40
        for tcp_lbl, tcp_lines, fd_targets, want_state, want_owned in (
            (
                "exact_owned",
                f"  sl local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode\n"
                f"   0: {v4_hex} 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1001 0 77777 1 0\n",
                {"5": "socket:[77777]"},
                "owned_by_pid",
                True,
            ),
            (
                "other_pid_owns_socket",
                f"  sl local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode\n"
                f"   0: {v4_hex} 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1001 0 77777 1 0\n",
                {"5": "socket:[88888]"},
                "owned_by_other_pid",
                False,
            ),
            (
                "shared_reuseport_second_inode",
                f"  sl local_address rem_address st tx_queue rx_queue tr tm->when retrnsmt uid timeout inode\n"
                f"   0: {v4_hex} 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1001 0 77777 1 0\n"
                f"   1: {v4_hex} 00000000:0000 0A 00000000:00000000 00:00000000 00000000 1001 0 77778 1 0\n",
                {"5": "socket:[77777]"},
                "shared_with_other_pid",
                False,
            ),
        ):
            lwrap = (
                "import builtins, io, os, shutil, subprocess\n"
                "_orig_open = builtins.open\n"
                "_orig_listdir = os.listdir\n"
                "_orig_readlink = os.readlink\n"
                f"_tcp_txt = {tcp_lines!r}\n"
                f"_fds = {fd_targets!r}\n"
                "def _wopen(p, *a, **kw):\n"
                "    if str(p) == '/proc/net/tcp': return io.StringIO(_tcp_txt)\n"
                "    if str(p) == '/proc/net/tcp6': return io.StringIO('  sl local_address\\n')\n"
                "    return _orig_open(p, *a, **kw)\n"
                "builtins.open = _wopen\n"
                "os.listdir = lambda p: list(_fds.keys()) if str(p) == '/proc/61616/fd' else _orig_listdir(p)\n"
                "def _wrl(p):\n"
                "    if str(p).startswith('/proc/61616/fd/'): return _fds[str(p).rsplit('/', 1)[1]]\n"
                "    if str(p) == '/proc/61616/exe': return '/opt/ds41-fleet/rings/ring-a/releases/v1.0.0/bin/ds41-serve'\n"
                "    return _orig_readlink(p)\n"
                "os.readlink = _wrl\n"
                "shutil.which = lambda n: '/usr/bin/systemctl' if n == 'systemctl' else None\n"
                "subprocess.run = lambda cmd, *a, **kw: subprocess.CompletedProcess(cmd, 0, stdout='ActiveState=active\\nSubState=running\\nMainPID=61616\\n', stderr='')\n"
                f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
            )
            p_lst = subprocess.run(
                [sys.executable, "-c", lwrap],
                input=json.dumps({
                    "mode": "verify",
                    "units": ["ds41-rank-ring-a-rank0.service"],
                    "symlinks": [],
                    "engine_bind": {"host": "198.51.100.11", "port": 8000, "unit": "ds41-rank-ring-a-rank0.service"},
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_lst.returncode, 0, p_lst.stderr)
            pl_doc = json.loads(p_lst.stdout)["pre_listener"]
            self.assertEqual(pl_doc["state"], want_state, (tcp_lbl, pl_doc))
            self.assertIs(pl_doc["owned_by_pid"], want_owned, (tcp_lbl, pl_doc))

        # 2. v2-R5-H2: Router/rank current symlink switched while old binary kept running MUST FAIL even WITHOUT
        #    --expected-router-release-id / --expected-release-id, AND quarantine restart rejects symlink flip!
        def router_current_switched(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                d["links"]["/opt/ds41-fleet/router/current"] = "/opt/ds41-fleet/router/releases/v1.0.1"
            return d

        r_rcs = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(router_current_switched))
        self.assertFalse(r_rcs["ok"])
        self.assertTrue(any("!= resolved current executable" in f for f in r_rcs["failures"]), r_rcs["failures"])

        def rank_current_switched(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "198.51.100.11" in ssh:
                d["links"]["/opt/ds41-fleet/rings/ring-a/current"] = "/opt/ds41-fleet/rings/ring-a/releases/v1.0.1"
            return d

        r_rkcs = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(rank_current_switched), ring_id="ring-a")
        self.assertFalse(r_rkcs["ok"])
        self.assertTrue(any("!= current" in f for f in r_rkcs["failures"]), r_rkcs["failures"])

        # 3. v2-R5-H3: Secret canaries pasted under EVERY allowlisted env key (host-credit.env, workers.env,
        #    rank0.env, and /proc/<rpid>/cmdline) MUST NEVER leak into remote probe output OR local failure strings!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            canaries = [
                "CANARY_SHM_SECRET_001",
                "CANARY_FLOOR_SECRET_002",
                "CANARY_GB10_SECRET_003",
                "CANARY_MINFREE_SECRET_004",
                "CANARY_ALLOWED_URLS_SECRET_005",
                "CANARY_WORKERS_JSON_SECRET_006",
                "CANARY_WORKERS_EXTRAKEY_007",
                "CANARY_RANK_ENV_SECRET_008",
                "CANARY_CMDLINE_DIAG_SECRET_009",
            ]
            hc_bad = tdir / "hc-bad.env"
            hc_bad.write_text(
                f"DS41_HOST_CREDIT_SHM=/tmp/{canaries[0]}\n"
                f"DS41_HOST_CREDIT_FLOOR_MIB={canaries[1]}\n"
                f"DSGB10_HOST_CREDIT_FLOOR_MIB={canaries[2]}\n"
                f"DS41_MIN_FREE_MIB={canaries[3]}\n",
                encoding="utf-8",
            )
            wenv_bad1 = tdir / "wenv-bad1.env"
            wenv_bad1.write_text(
                f"ALLOWED_WORKER_URLS=http://user:{canaries[4]}@198.51.100.11:8000\n"
                f"WORKERS_JSON={canaries[5]}\n",
                encoding="utf-8",
            )
            wenv_bad2 = tdir / "wenv-bad2.env"
            wenv_bad2.write_text(
                "ALLOWED_WORKER_URLS=http://198.51.100.11:8000\n"
                + f'WORKERS_JSON=[{{"id":"ring-a","url":"http://198.51.100.11:8000","secret":"{canaries[6]}"}}]\n',
                encoding="utf-8",
            )
            rank_bad = tdir / "rank0-bad.env"
            rank_bad.write_text(f"DS41_NVME_KV={canaries[7]}\n", encoding="utf-8")
            cur_user = pwd.getpwuid(os.getuid()).pw_name

            # 3a. Remote preflight probe on poisoned host-credit.env + poisoned rank0.env
            p_p3 = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "preflight", "service_user": cur_user,
                    "host_credit_env_file": str(hc_bad),
                    "binaries": [], "ldd_targets": [], "required_files": [],
                    "rank_env_files": [{"path": str(rank_bad), "expected": {"DS41_NVME_KV": "1"}}],
                    "disk_checks": [], "rdma_devices": [], "keys": [],
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_p3.returncode, 0, p_p3.stderr)
            for c in canaries:
                self.assertNotIn(c, p_p3.stdout + p_p3.stderr, f"preflight remote probe leaked {c}!")
            p3_doc = json.loads(p_p3.stdout)["checks"]
            self.assertEqual(sorted(p3_doc["host_credit_env"]["invalid_value_keys"]), sorted(fc.HOST_CREDIT_ENV_KEYS))
            self.assertFalse(p3_doc["rank_env_files"][str(rank_bad)]["ok"])
            self.assertEqual(p3_doc["rank_env_files"][str(rank_bad)]["mismatched_keys"], ["DS41_NVME_KV"])

            # 3b. Remote verify probe on poisoned workers.env (both bad raw string & extra JSON key) + poisoned cmdline
            for wf in (wenv_bad1, wenv_bad2):
                cmd_wrap = (
                    "import builtins, io, shutil, subprocess\n"
                    "_orig_open = builtins.open\n"
                    f"_cmd_b = b'/opt/bin/deepseek-router\\x00--diag-capture-dir\\x00/var/log/{canaries[8]} bad\\x00'\n"
                    "def _wopen(p, *a, **kw):\n"
                    "    if str(p) == '/proc/45454/cmdline': return io.BytesIO(_cmd_b)\n"
                    "    if str(p) == '/proc/45454/environ': return io.BytesIO(b'PATH=/usr/bin\\x00')\n"
                    "    return _orig_open(p, *a, **kw)\n"
                    "builtins.open = _wopen\n"
                    "shutil.which = lambda n: '/usr/bin/systemctl' if n == 'systemctl' else None\n"
                    "subprocess.run = lambda cmd, *a, **kw: subprocess.CompletedProcess(cmd, 0, stdout='ActiveState=active\\nSubState=running\\nMainPID=45454\\n', stderr='')\n"
                    f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
                )
                p_v3 = subprocess.run(
                    [sys.executable, "-c", cmd_wrap],
                    input=json.dumps({
                        "mode": "verify", "units": ["deepseek-router.service"], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "cp_keys": str(tdir / "no-cp"), "client_keys": str(tdir / "no-ck"),
                            "dr_admin": str(tdir / "no-dr"), "router_bin": str(tdir / "no-rb"),
                            "state_path": str(tdir / "no.db"), "workers_env_file": str(wf),
                            "host_credit_env_file": str(hc_bad), "lane_key_env": str(tdir / "no-lk"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_v3.returncode, 0, p_v3.stderr)
                for c in canaries:
                    self.assertNotIn(c, p_v3.stdout + p_v3.stderr, f"verify remote probe leaked {c}!")
                v3_r = json.loads(p_v3.stdout)["router"]
                self.assertIn("WORKERS_JSON", v3_r["workers_env_meta"]["invalid_value_keys"])
                self.assertEqual(v3_r["diag_runtime"]["cmdline_invalid_count"], 1)

            # 3c. Local cmd_verify & cmd_preflight failure strings MUST NEVER echo raw actual values even if mocked!
            local_canary = "CANARY_LOCAL_FAILURE_ECHO_999"

            def local_leak_verify(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["workers_env"]["ALLOWED_WORKER_URLS"] = f"http://{local_canary}:8000"
                    d["router"]["workers_env"]["WORKERS_JSON"] = f'[{{"id":"{local_canary}","url":"http://198.51.100.11:8000"}}]'
                    d["router"]["host_credit_env"]["values"]["DS41_MIN_FREE_MIB"] = local_canary
                return d

            r_llv = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(local_leak_verify))
            self.assertFalse(r_llv["ok"])
            self.assertNotIn(local_canary, json.dumps(r_llv["failures"]))

            def local_leak_pf(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._preflight_ok_handler(ssh, req)
                d["checks"]["host_credit_env"]["values"]["DS41_MIN_FREE_MIB"] = local_canary
                return d

            r_llp = ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(local_leak_pf), ring_id="ring-a")
            self.assertFalse(r_llp["ok"])
            self.assertNotIn(local_canary, json.dumps(r_llp["failures"]))

        # 4. v2-R5-H4: Same-instance maintenance transition during smoke (identical MainPID, proc_exe, inodes, and
        #    worker_instance_id, but post_load reports maint=True & engine_load_supported=False OR stale timestamp) MUST FAIL!
        for off_m in (False, True):
            for pm_lbl, pm_mut, pm_pat in (
                (
                    "same_instance_entered_maint",
                    lambda d: (
                        d["post_load"]["body"].__setitem__("maint", True),
                        d["post_load"]["body"].__setitem__("engine_load_supported", False),
                    ),
                    "post-probe /health/load maint=True",
                ),
                (
                    "post_load_stale_timestamp",
                    lambda d: d["post_load"]["body"]["hosts"][0].__setitem__("at", d["post_probe_unix_ts"] - 60.0),
                    "timestamp stale",
                ),
                (
                    "post_load_zero_credit",
                    lambda d: (
                        d["post_load"]["body"]["hosts"][0].__setitem__("mem_credit_gib", 0.0),
                        d["post_load"]["body"].__setitem__("min_mem_credit_gib", 0.0),
                    ),
                    "minimum cold request headroom",
                ),
            ):
                def post_maint_h(ssh: str, req: dict[str, Any], fn: Any = pm_mut, om: bool = off_m) -> dict[str, Any]:
                    d = off_pool_base(ssh, req) if om else self._verify_ok_handler(ssh, req)
                    if "198.51.100.11" in ssh and "post_load" in d:
                        fn(d)
                    return d

                r_pm = ds_fleet.cmd_verify(
                    self.cfg, self.reg, FakeRunner(post_maint_h),
                    ring_id="ring-a", off_pool=off_m,
                    expected_stop_fence_op_id=("sf-v2r5" if off_m else None),
                    smoke=True,
                )
                self.assertFalse(r_pm["ok"], (off_m, pm_lbl))
                self.assertTrue(any(pm_pat in f for f in r_pm["failures"]), (off_m, pm_lbl, r_pm["failures"]))

        # 5. v2-R5-M1: Preflight requires mandatory per-rank env file & readable required files under service_user!
        pf_runner = FakeRunner(self._preflight_ok_handler)
        r_pf_ok = ds_fleet.cmd_preflight(self.cfg, self.reg, pf_runner, ring_id="ring-a")
        self.assertTrue(r_pf_ok["ok"], r_pf_ok["failures"])
        # Confirm every rank host requested its current/env/rankN.env!
        rank_env_paths = sorted(r["path"] for _, req in pf_runner.calls for r in req.get("rank_env_files", []))
        self.assertEqual(
            rank_env_paths,
            [f"/opt/ds41-fleet/rings/ring-a/current/env/rank{i}.env" for i in range(4)],
        )

        # Missing rank_env_files entry in probe response fails preflight!
        def pf_miss_renv(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._preflight_ok_handler(ssh, req)
            if "198.51.100.11" in ssh:
                d["checks"]["rank_env_files"] = {}
            return d

        r_pmr = ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(pf_miss_renv), ring_id="ring-a")
        self.assertFalse(r_pmr["ok"])
        self.assertTrue(any("mandatory rank env file" in f for f in r_pmr["failures"]), r_pmr["failures"])

        # Real _REMOTE_PROBE_PY test: missing rank0.env, chmod 000 unreadable pack & rank0.env fail; valid readable pass!
        if os.getuid() != 0:
            with tempfile.TemporaryDirectory() as td:
                tdir = pathlib.Path(td)
                cur_user = pwd.getpwuid(os.getuid()).pw_name
                pack_f = tdir / "rank0.ds41"
                pack_f.write_bytes(b"PACK")
                renv_f = tdir / "rank0.env"
                renv_f.write_text("DS41_NVME_KV=1\nDS41_PF_SCRATCH=1\n", encoding="utf-8")
                os.chmod(pack_f, 0o000)
                os.chmod(renv_f, 0o000)
                try:
                    p_unr = subprocess.run(
                        [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                        input=json.dumps({
                            "mode": "preflight", "service_user": cur_user,
                            "binaries": [], "ldd_targets": [],
                            "required_files": [str(pack_f), str(tdir / "missing.ds41")],
                            "rank_env_files": [
                                {"path": str(renv_f), "expected": {"DS41_NVME_KV": "1", "DS41_PF_SCRATCH": "1"}},
                                {"path": str(tdir / "missing.env"), "expected": {"DS41_NVME_KV": "1"}},
                            ],
                            "disk_checks": [], "rdma_devices": [], "keys": [],
                        }),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(p_unr.returncode, 0, p_unr.stderr)
                    chk = json.loads(p_unr.stdout)["checks"]
                    self.assertFalse(chk["required_files"][str(pack_f)]["ok"])
                    self.assertFalse(chk["required_files"][str(pack_f)]["readable"])
                    self.assertFalse(chk["required_files"][str(tdir / "missing.ds41")]["ok"])
                    self.assertFalse(chk["rank_env_files"][str(renv_f)]["ok"])
                    self.assertFalse(chk["rank_env_files"][str(tdir / "missing.env")]["ok"])
                finally:
                    os.chmod(pack_f, 0o644)
                    os.chmod(renv_f, 0o644)

                # Once readable & exact, both pass!
                p_ok = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "preflight", "service_user": cur_user,
                        "binaries": [], "ldd_targets": [],
                        "required_files": [str(pack_f)],
                        "rank_env_files": [{"path": str(renv_f), "expected": {"DS41_NVME_KV": "1", "DS41_PF_SCRATCH": "1"}}],
                        "disk_checks": [], "rdma_devices": [], "keys": [],
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
                chk_ok = json.loads(p_ok.stdout)["checks"]
                self.assertTrue(chk_ok["required_files"][str(pack_f)]["ok"])
                self.assertTrue(chk_ok["rank_env_files"][str(renv_f)]["ok"])

        # 6. v2-R5-M2: Contradictory live drain state (readiness.draining=False while /workers.draining=True,
        #    either initially OR appearing ONLY in the post-probe /workers snapshot!) MUST FAIL!
        for drain_case, post_only in (("workers_draining_pre", False), ("workers_draining_post_only", True)):
            rcnt = {"n": 0}

            def workers_drain_h(ssh: str, req: dict[str, Any], po: bool = post_only, c: dict[str, int] = rcnt) -> dict[str, Any]:
                d = off_pool_base(ssh, req, maint_fence=True)
                if "router" in d:
                    c["n"] += 1
                    if (not po) or c["n"] >= 2:
                        d["router"]["readiness"]["body"]["draining"] = False
                        d["router"]["workers"]["draining"] = True
                return d

            r_wd = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(workers_drain_h),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-v2r5",
                allow_maintenance_fence=True,
            )
            self.assertFalse(r_wd["ok"], drain_case)
            self.assertTrue(any("draining=True" in f or "workers.draining=True" in f for f in r_wd["failures"]), (drain_case, r_wd["failures"]))
            if post_only:
                self.assertEqual(rcnt["n"], 2)

        # 7. v2-R5-M4: Frontend admin_sock + '.lock' reserved against collisions with maint_file and other managed files!
        cluster_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            for idx, field_rep in enumerate((
                ('maint_file = "/run/ds41-fleet/ring-a.MAINT"', 'maint_file = "/run/ds41-fleet/ring-a.admin.sock.lock"'),
                ('api_key_file = "/etc/ds41-fleet/secrets/ring-a.api-key"', 'api_key_file = "/run/ds41-fleet/ring-a.admin.sock.lock"'),
            )):
                bad_lock_col = cluster_txt.replace(field_rep[0], field_rep[1])
                self.assertNotEqual(bad_lock_col, cluster_txt)
                with self.assertRaisesRegex(ds_fleet.FleetError, "managed_path_collision"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"admlk_{idx}.toml", bad_lock_col), self.reg)

    def test_v2_r6_listener_gating_redirects_systemd_redaction_single_ring_readiness_post_smoke_router_preflight_workers_env_models_and_numeric_hosts(self) -> None:
        # 1. v2-R6-H1: Failed listener ownership MUST block ALL authenticated HTTP requests (rank-0 AND router!),
        #    and HTTP 302 redirects MUST be rejected without following!
        hit_log: list[str] = []
        auth_tok = "v2r6_secret_bearer_token_42"

        class _GateCheckHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                hit_log.append(f"GET {self.path} auth={self.headers.get('Authorization') is not None}")
                if self.path == "/v1/models" and self.headers.get("Authorization") is None:
                    self.send_response(302)
                    self.send_header("Location", "/redirect-target")
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

            def do_POST(self) -> None:
                hit_log.append(f"POST {self.path} auth={self.headers.get('Authorization') is not None}")
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{}")

        gsrv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _GateCheckHandler)
        gport = gsrv.server_address[1]
        threading.Thread(target=gsrv.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tdir = pathlib.Path(td)
                akp = tdir / "lane.key"
                akp.write_text(auth_tok + "\n", encoding="utf-8")
                os.chmod(akp, 0o600)
                ckp = tdir / "client.keys"
                ckp.write_text(json.dumps({"id": "c1", "consumer": "d", "key": auth_tok, "allowed_models": "*", "allowed_lambdas": [0.0]}) + "\n", encoding="utf-8")
                os.chmod(ckp, 0o600)
                cpp = tdir / "cp.keys"
                cpp.write_text(json.dumps({"id": "a1", "name": "adm", "role": "admin", "key": auth_tok}) + "\n", encoding="utf-8")
                os.chmod(cpp, 0o600)
                fake_dr = tdir / "dr-admin.py"
                fake_dr.write_text(
                    "#!/usr/bin/env python3\n"
                    f"import urllib.request; urllib.request.urlopen('http://127.0.0.1:{gport}/admin-leaked')\n",
                    encoding="utf-8",
                )
                os.chmod(fake_dr, 0o755)

                # Mock systemd MainPID=71717 with NO matching socket inode in /proc/net/tcp -> ownership FAILS!
                bad_own_wrap = (
                    "import builtins, io, os, shutil, subprocess\n"
                    "_orig_open = builtins.open\n"
                    "_orig_listdir = os.listdir\n"
                    "_orig_readlink = os.readlink\n"
                    "def _wopen(p, *a, **kw):\n"
                    "    if str(p) in ('/proc/net/tcp', '/proc/net/tcp6'): return io.StringIO('  sl local_address\\n')\n"
                    "    if str(p) in ('/proc/71717/cmdline', '/proc/71717/environ'): return io.BytesIO(b'')\n"
                    "    return _orig_open(p, *a, **kw)\n"
                    "builtins.open = _wopen\n"
                    "os.listdir = lambda p: [] if str(p) == '/proc/71717/fd' else _orig_listdir(p)\n"
                    "os.readlink = lambda p: '/opt/ds41-fleet/rings/ring-a/releases/v1.0.0/bin/ds41-serve' if str(p) == '/proc/71717/exe' else _orig_readlink(p)\n"
                    "shutil.which = lambda n: '/usr/bin/systemctl' if n == 'systemctl' else None\n"
                    "subprocess.run = lambda cmd, *a, **kw: subprocess.CompletedProcess(cmd, 0, stdout='ActiveState=active\\nSubState=running\\nMainPID=71717\\n', stderr='') if (cmd and cmd[0] == '/usr/bin/systemctl') else subprocess.CompletedProcess(cmd, 1, stdout='', stderr='')\n"
                    f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
                )
                # 1a. Rank-0 failed ownership -> ZERO HTTP requests to gsrv!
                p_rk = subprocess.run(
                    [sys.executable, "-c", bad_own_wrap],
                    input=json.dumps({
                        "mode": "verify",
                        "units": ["ds41-rank-ring-a-rank0.service"],
                        "symlinks": [],
                        "engine_bind": {"host": "127.0.0.1", "port": gport, "unit": "ds41-rank-ring-a-rank0.service"},
                        "api_key_file": str(akp),
                        "engine_url": f"http://127.0.0.1:{gport}",
                        "smoke": {"api_key_file": str(akp), "model": "deepseek-v4.1-flash"},
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_rk.returncode, 0, p_rk.stderr)
                rk_doc = json.loads(p_rk.stdout)
                self.assertEqual(rk_doc["engine_auth"]["error"], "skipped_listener_ownership_failed")
                self.assertEqual(rk_doc["smoke"]["error"], "skipped_listener_ownership_failed")
                self.assertEqual(hit_log, [], f"rank-0 sent HTTP traffic despite failed listener ownership: {hit_log}")

                # 1b. Router failed data/admin ownership -> ZERO HTTP requests & dr-admin.py NOT invoked!
                p_rt = subprocess.run(
                    [sys.executable, "-c", bad_own_wrap],
                    input=json.dumps({
                        "mode": "verify",
                        "units": ["deepseek-router.service"],
                        "symlinks": [],
                        "router": {
                            "data_url": f"http://127.0.0.1:{gport}", "admin_url": f"http://127.0.0.1:{gport}",
                            "data_bind": {"host": "127.0.0.1", "port": gport},
                            "admin_bind": {"host": "127.0.0.1", "port": gport},
                            "cp_keys": str(cpp), "client_keys": str(ckp),
                            "dr_admin": str(fake_dr), "router_bin": str(tdir / "no-rb"),
                            "state_path": str(tdir / "no.db"), "workers_env_file": str(tdir / "no-wenv"),
                            "host_credit_env_file": str(tdir / "no-hc"), "lane_key_env": str(tdir / "no-lk"),
                            "smoke": {"client_keys": str(ckp), "model": "deepseek-v4.1-flash"},
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_rt.returncode, 0, p_rt.stderr)
                rt_doc = json.loads(p_rt.stdout)["router"]
                self.assertEqual(rt_doc["workers_error"], "skipped_admin_listener_ownership_failed")
                self.assertEqual(rt_doc["smoke"]["error"], "skipped_data_listener_ownership_failed")
                self.assertEqual(hit_log, [], f"router sent HTTP/admin traffic despite failed listener ownership: {hit_log}")

                # 1c. HTTP 302 redirect on /v1/models MUST be rejected without following to /redirect-target!
                p_rd = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "verify", "units": [], "symlinks": [],
                        "api_key_file": str(akp),
                        "engine_auth_url": f"http://127.0.0.1:{gport}",
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_rd.returncode, 0, p_rd.stderr)
                self.assertEqual(json.loads(p_rd.stdout)["engine_auth"]["error"], "unexpected_unauth_http_302")
                self.assertFalse(any("/redirect-target" in h for h in hit_log), hit_log)
        finally:
            gsrv.shutdown()
            gsrv.server_close()

        # 2. v2-R6-H2: Raw systemd ExecStart args, assignment-form UnsetEnvironment, PassEnvironment, & DropInPaths
        #    containing secret canaries MUST NEVER leak into remote probe output OR final CLI `--json` output!
        exec_canary = "CANARY_EXECSTART_SECRET_111"
        unset_canary = "CANARY_UNSET_ASSIGN_SECRET_222"
        pass_canary = "CANARY_PASSENV_SECRET_333"
        dropin_canary = "CANARY_DROPIN_SECRET_444"
        ef_canary = "CANARY_ENVFILE_SECRET_555"
        frag_canary = "CANARY_FRAGPATH_SECRET_666"
        want_argv_req = ds_fleet.build_router_args(self.cfg, bootstrap_empty=False, safety_store_id=self.ssid)
        drifted_argv = list(want_argv_req) + ["--start-topology-frozen-owner", exec_canary, "--bogus-flag", exec_canary]
        sd_show_out = (
            f"FragmentPath=/tmp/{frag_canary}.service\n"
            f"DropInPaths=/tmp/{dropin_canary} bad\n"
            "NeedDaemonReload=no\n"
            f"PassEnvironment={pass_canary}\n"
            f"UnsetEnvironment=ROLLBACK_MODE SECRET_MASK={unset_canary} UNKNOWN_MASK_VAR\n"
            f"EnvironmentFiles=/tmp/{ef_canary}.env (ignore_errors=no)\n"
            "Environment=MALLOC_ARENA_MAX=2\n"
            f"ExecStart={{ path={want_argv_req[0]} ; argv[]={' '.join(drifted_argv)} ; ignore_errors=no }}\n"
        )
        sd_wrap = (
            "import shutil, subprocess\n"
            f"_sd_out = {sd_show_out!r}\n"
            "shutil.which = lambda n: '/usr/bin/systemctl' if n == 'systemctl' else None\n"
            "def _wrun(cmd, *a, **kw):\n"
            "    if cmd and cmd[0] == '/usr/bin/systemctl' and 'ExecStart' in ' '.join(cmd):\n"
            "        return subprocess.CompletedProcess(cmd, 0, stdout=_sd_out, stderr='')\n"
            "    return subprocess.CompletedProcess(cmd, 0, stdout='ActiveState=active\\nSubState=running\\nMainPID=0\\n', stderr='')\n"
            "subprocess.run = _wrun\n"
            f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
        )
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            p_sd = subprocess.run(
                [sys.executable, "-c", sd_wrap],
                input=json.dumps({
                    "mode": "verify", "units": ["deepseek-router.service"], "symlinks": [],
                    "router": {
                        "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                        "expected_exec_argv": want_argv_req,
                        "cp_keys": str(tdir / "no-cp"), "client_keys": str(tdir / "no-ck"),
                        "dr_admin": str(tdir / "no-dr"), "router_bin": str(tdir / "no-rb"),
                        "state_path": self.cfg["router"]["state_path"], "workers_env_file": str(tdir / "no-wenv"),
                        "host_credit_env_file": str(tdir / "no-hc"), "lane_key_env": str(tdir / "no-lk"),
                    },
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_sd.returncode, 0, p_sd.stderr)
            for c in (exec_canary, unset_canary, pass_canary, dropin_canary, ef_canary, frag_canary, "SECRET_MASK", "UNKNOWN_MASK_VAR"):
                self.assertNotIn(c, p_sd.stdout + p_sd.stderr, f"systemd remote probe leaked {c}!")
            sm_res = json.loads(p_sd.stdout)["router"]["startup_membership"]
            self.assertNotIn("unit_exec_argv", sm_res)
            self.assertEqual(sm_res["fragment_path"], "<redacted_unexpected_fragment_path>")
            self.assertEqual(sm_res["dropin_paths"], ["<redacted_dropin_path>", "<redacted_dropin_path>"])
            self.assertEqual(sm_res["unit_env_files"], ["<redacted_unexpected_env_file>"])
            self.assertFalse(sm_res["exec_argv_matches_expected"])
            self.assertEqual(sm_res["exec_argv_unexpected_flags"], ["--start-topology-frozen-owner"])
            self.assertEqual(sm_res["exec_argv_unknown_flags"], 1)
            self.assertEqual(sm_res["unset_env_assignment_count"], 1)
            self.assertEqual(sm_res["unset_env_unknown_count"], 1)

            # Also verify final CLI `--json` output emits ZERO leaked canary when startup_membership fails!
            def cli_leak_runner(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["startup_membership"] = sm_res
                return d

            buf_out, buf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc_cli = ds_fleet.main(
                    ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "verify"],
                    runner=FakeRunner(cli_leak_runner),
                )
            self.assertEqual(rc_cli, 1)
            cli_all = buf_out.getvalue() + buf_err.getvalue()
            for c in (exec_canary, unset_canary, pass_canary, dropin_canary, ef_canary, frag_canary):
                self.assertNotIn(c, cli_all)
            self.assertIn("assignment-form", cli_all)

        # 3. v2-R6-H3: Single-ring off-pool /readiness accepts ONLY 503 empty-pool not_ready (eligible=0, total=0,
        #    host_credit_live!=false) and rejects host_credit_live=false, wrong status, or nonzero counts on pre & post!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            sr_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8") + """
[router]
enabled = true
ssh = "ds41@198.51.100.10"
data_host = "0.0.0.0"
data_port = 30000
admin_host = "127.0.0.1"
admin_port = 29000
lane_key_env = "/etc/ds41-fleet/secrets/router-lane-key.env"
client_keys = "/etc/ds41-fleet/secrets/router-client-keys"
cp_keys = "/etc/ds41-fleet/secrets/router-cp-keys"
workers_env_file = "/etc/ds41-fleet/router-workers.env"
state_path = "/var/lib/deepseek-router/router-state.db"
cost_routing_mode = "active"
mem_low_hard_gib = 4.0
mem_high_ok_gib = 5.0
diag_capture_dir = ""
diag_capture_bodies = false
"""
            sr_cfg = ds_fleet.load_and_validate_config(_write_toml(tdir, "sr.toml", sr_txt), self.reg)

            def sr_off_pool_handler(ssh: str, req: dict[str, Any], *, rd_override: dict[str, Any] | None = None, on_post_only: bool = False, counter: dict[str, int] | None = None) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, cfg_override=sr_cfg)
                if "router" in d:
                    if counter is not None:
                        counter["n"] += 1
                    _, w_empty = ds_fleet.build_router_workers(sr_cfg, bootstrap_empty=True)
                    d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(w_empty, separators=(",", ":"))
                    want_be_unit = ds_fleet.render_router_systemd_unit(sr_cfg, bootstrap_empty=True, safety_store_id=self.ssid)
                    d["router"]["startup_membership"]["fragment_sha256"] = hashlib.sha256(want_be_unit.encode("utf-8")).hexdigest()
                    d["router"]["startup_membership"]["has_bootstrap_empty_arg"] = True
                    d["router"]["readiness"] = {"status": 503, "body": {"status": "not_ready", "draining": False, "eligible": 0, "total": 0}}
                    d["router"]["workers"]["workers"] = []
                    for _sr_rec in d["router"]["safety_store"]["records"]:
                        if _sr_rec.get("worker_id") == "ring-a":
                            _sr_rec["committed_registered"] = False
                    live_f = {
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-sr",
                        "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                        "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }
                    d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                    d["router"]["safety_store"]["active_stop_fences"] = [
                        {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                    ]
                    if rd_override is not None and ((not on_post_only) or (counter is not None and counter["n"] >= 2)):
                        d["router"]["readiness"] = rd_override
                return d

            r_sr_ok = ds_fleet.cmd_verify(
                sr_cfg, self.reg, FakeRunner(sr_off_pool_handler),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-sr",
                expected_safety_store_id=self.ssid,
            )
            self.assertTrue(r_sr_ok["ok"], r_sr_ok["failures"])

            for bad_rd_lbl, bad_rd, pat, post_only in (
                ("credit_ledger_dead_pre", {"status": 503, "body": {"status": "not_ready", "draining": False, "eligible": 0, "total": 0, "host_credit_live": False}}, "host_credit_live=false", False),
                ("credit_ledger_dead_post", {"status": 503, "body": {"status": "not_ready", "draining": False, "eligible": 0, "total": 0, "host_credit_live": False}}, "host_credit_live=false", True),
                ("unexpected_500", {"status": 500, "body": {"status": "not_ready", "draining": False, "eligible": 0, "total": 0}}, "single-ring --off-pool /readiness", False),
                ("nonzero_total", {"status": 503, "body": {"status": "not_ready", "draining": False, "eligible": 0, "total": 1}}, "single-ring --off-pool /readiness", False),
                ("malformed_body", {"status": 503, "body": "not-json"}, "missing or non-JSON body", False),
            ):
                cnt = {"n": 0}
                r_srb = ds_fleet.cmd_verify(
                    sr_cfg, self.reg,
                    FakeRunner(lambda s, q, o=bad_rd, p=post_only, c=cnt: sr_off_pool_handler(s, q, rd_override=o, on_post_only=p, counter=c)),
                    ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-sr",
                    expected_safety_store_id=self.ssid,
                )
                self.assertFalse(r_srb["ok"], bad_rd_lbl)
                self.assertTrue(any(pat in f for f in r_srb["failures"]), (bad_rd_lbl, r_srb["failures"]))
                if post_only:
                    self.assertEqual(cnt["n"], 2)

        # 4. v2-R6-H4: In-pool --smoke MUST collect a post-smoke router snapshot and reject router restart,
        #    listener replacement, or drain beginning right after a 200 routed smoke!
        for ps_lbl, ps_mut, ps_pat in (
            (
                "router_restarted_after_smoke",
                lambda d: (
                    d["router"]["workers"].__setitem__("router_run_id", "run-post-smoke-2"),
                    d["units"]["deepseek-router.service"].__setitem__("MainPID", "599"),
                    d["router"]["data_listener"].__setitem__("pid", 599),
                    d["router"]["admin_listener"].__setitem__("pid", 599),
                ),
                "router_run_id changed after routed --smoke",
            ),
            (
                "router_draining_after_smoke",
                lambda d: (
                    d["router"]["readiness"]["body"].__setitem__("draining", True),
                    d["router"]["workers"].__setitem__("draining", True),
                ),
                "draining=True",
            ),
        ):
            r_cnt = {"n": 0}

            def post_smoke_mut(ssh: str, req: dict[str, Any], fn: Any = ps_mut, c: dict[str, int] = r_cnt) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    c["n"] += 1
                    # Call 1 = Phase 1 pre-verify snapshot, Call 2 = routed --smoke, Call 3 = post-smoke snapshot!
                    if c["n"] >= 3:
                        fn(d)
                return d

            r_ps = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(post_smoke_mut), smoke=True)
            self.assertEqual(r_cnt["n"], 3, ps_lbl)
            self.assertFalse(r_ps["ok"], ps_lbl)
            self.assertTrue(any(ps_pat in f for f in r_ps["failures"]), (ps_lbl, r_ps["failures"]))

        # 5. v2-R6-M1: Router preflight requires mandatory workers_env_file (missing, chmod 000, malformed/secret, mismatch)!
        def pf_missing_wenv(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._preflight_ok_handler(ssh, req)
            if req.get("router_workers_env_file"):
                d["checks"]["router_workers_env"] = {"exists": False, "readable": False, "error": "missing"}
            return d

        r_pfw = ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(pf_missing_wenv))
        self.assertFalse(r_pfw["ok"])
        self.assertTrue(any("mandatory router workers_env_file" in f for f in r_pfw["failures"]), r_pfw["failures"])

        if os.getuid() != 0:
            with tempfile.TemporaryDirectory() as td:
                tdir = pathlib.Path(td)
                cur_user = pwd.getpwuid(os.getuid()).pw_name
                rw_f = tdir / "router-workers.env"
                rw_f.write_text("ALLOWED_WORKER_URLS=http://198.51.100.11:8000\nWORKERS_JSON='[]'\n", encoding="utf-8")
                os.chmod(rw_f, 0o000)
                try:
                    p_unr_rw = subprocess.run(
                        [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                        input=json.dumps({
                            "mode": "preflight", "service_user": cur_user,
                            "binaries": [], "ldd_targets": [], "required_files": [], "disk_checks": [],
                            "rdma_devices": [], "keys": [], "router_workers_env_file": str(rw_f),
                        }),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(p_unr_rw.returncode, 0, p_unr_rw.stderr)
                    self.assertFalse(json.loads(p_unr_rw.stdout)["checks"]["router_workers_env"]["readable"])
                finally:
                    os.chmod(rw_f, 0o644)

                rw_canary = "CANARY_PREFLIGHT_WENV_777"
                rw_f.write_text(f"ALLOWED_WORKER_URLS=http://198.51.100.11:8000\nWORKERS_JSON={rw_canary}\n", encoding="utf-8")
                p_bad_rw = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "preflight", "service_user": cur_user,
                        "binaries": [], "ldd_targets": [], "required_files": [], "disk_checks": [],
                        "rdma_devices": [], "keys": [], "router_workers_env_file": str(rw_f),
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_bad_rw.returncode, 0, p_bad_rw.stderr)
                self.assertNotIn(rw_canary, p_bad_rw.stdout + p_bad_rw.stderr)
                self.assertIn("WORKERS_JSON", json.loads(p_bad_rw.stdout)["checks"]["router_workers_env"]["invalid_value_keys"])

        # 6. v2-R6-M2: Model catalog attestation rejects missing alias, wrong primary, and missing :nsfw RDP variant!
        for m_lbl, m_mut, m_pat in (
            (
                "missing_alias_on_rank0",
                lambda d: d["engine_auth"].__setitem__("models", ["deepseek-v4.1-flash"]) if "engine_auth" in d else None,
                "authenticated /v1/models catalog mismatch",
            ),
            (
                "missing_alias_on_router",
                lambda d: d["router"]["workers"]["workers"][0].__setitem__("models", ["deepseek-v4.1-flash"]) if "router" in d else None,
                "expected manifest model catalog",
            ),
            (
                "wrong_primary_on_router",
                lambda d: d["router"]["workers"]["workers"][0].__setitem__("models", ["wrong-model", "deepseek-flash", "deepseek-v4.1-flash-1214"]) if "router" in d else None,
                "expected manifest model catalog",
            ),
        ):
            def mod_mut_h(ssh: str, req: dict[str, Any], fn: Any = m_mut) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                fn(d)
                return d

            r_mm = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(mod_mut_h), ring_id="ring-a")
            self.assertFalse(r_mm["ok"], m_lbl)
            self.assertTrue(any(m_pat in f for f in r_mm["failures"]), (m_lbl, r_mm["failures"]))

        # RDP enabled MUST expect ':nsfw' variants for primary AND every alias!
        with tempfile.TemporaryDirectory() as td:
            rdp_txt = (DEPLOY_DIR / "cluster.toml.example").read_text(encoding="utf-8").replace(
                "[rings.rdp]\nenabled = false",
                '[rings.rdp]\nenabled = true\npack_path = "/srv/models/rdp/adapter.dsrdp"\nparts = "attn"\nverified_tiers = [0.0, 1.0]',
            )
            rdp_cfg = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "rdp_cat.toml", rdp_txt), self.reg)
            want_rdp_mods = ds_fleet._expected_ring_model_ids(rdp_cfg["rings"][0])
            self.assertIn("deepseek-v4.1-flash:nsfw", want_rdp_mods)
            self.assertIn("deepseek-flash:nsfw", want_rdp_mods)

            def missing_nsfw_h(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, cfg_override=rdp_cfg)
                if "engine_http" in d:
                    d["engine_http"]["load"]["body"]["rdp_allow"] = [0.0, 1.0]
                    d["post_load"]["body"]["rdp_allow"] = [0.0, 1.0]
                if "engine_auth" in d:
                    d["engine_auth"]["models"] = ["deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"]
                return d

            r_nsfw = ds_fleet.cmd_verify(rdp_cfg, self.reg, FakeRunner(missing_nsfw_h))
            self.assertFalse(r_nsfw["ok"])
            self.assertTrue(any("catalog mismatch" in f for f in r_nsfw["failures"]), r_nsfw["failures"])

        # 7. v2-R6-M3: Numeric listener host contract: router.admin_host="localhost" normalizes cleanly to 127.0.0.1
        #    end-to-end (validate -> render -> verify), while DNS hostnames on bind_host / data_host / admin_host fail validate!
        multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            lh_cfg = ds_fleet.load_and_validate_config(
                _write_toml(tdir, "lh.toml", multi_txt.replace('admin_host = "127.0.0.1"', 'admin_host = "localhost"')),
                self.reg,
            )
            self.assertEqual(lh_cfg["router"]["admin_host"], "127.0.0.1")
            r_lh_v = ds_fleet.cmd_verify(
                lh_cfg, self.reg, FakeRunner(lambda s, q: self._verify_ok_handler(s, q, cfg_override=lh_cfg)),
            )
            self.assertTrue(r_lh_v["ok"], r_lh_v["failures"])

            for idx, (old_s, new_s) in enumerate((
                ('bind_host = "198.51.100.11"', 'bind_host = "ring0.internal"'),
                ('data_host = "0.0.0.0"', 'data_host = "router.internal"'),
                ('admin_host = "127.0.0.1"', 'admin_host = "admin.internal"'),
            )):
                bad_h_txt = multi_txt.replace(old_s, new_s)
                self.assertNotEqual(bad_h_txt, multi_txt)
                with self.assertRaisesRegex(ds_fleet.FleetError, "numeric IP address"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"badh_{idx}.toml", bad_h_txt), self.reg)

    def test_v2_r7_default_unset_env_status_gate_immutable_preflight_recheck_cp_role_rdp_v2_models_and_sibling_drift(self) -> None:
        import http.server
        import shlex as _shlex
        import threading

        # 1. v2-R7-H1: ACTUAL rendered default router systemd unit (from deploy/multi-ring.toml.example)
        #    converted to realistic `systemctl show` output and fed through REAL `_REMOTE_PROBE_PY` -> `cmd_verify`
        #    MUST recognize ROUTER_DIAG_EXPIRE_TTL_HOURS and PASS with ZERO synthesized unset_env_names mocks!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            unit_txt = ds_fleet.render_router_systemd_unit(self.cfg, bootstrap_empty=False, safety_store_id=self.ssid)
            unit_path = tdir / "deepseek-router.service"
            unit_path.write_text(unit_txt, encoding="utf-8")
            hc_path = tdir / "host-credit.env"
            hc_path.write_text(ds_fleet.render_systemd_env_file(ds_fleet.build_host_credit_env(self.cfg, self.reg)), encoding="utf-8")
            lk_path = tdir / "router-lane-key.env"
            lk_path.write_text("LANE_API_KEY=synth-lane-r7-secret\n", encoding="utf-8")
            os.chmod(lk_path, 0o600)
            wenv_path = tdir / "router-workers.env"
            acsv_r7, wlist_r7 = ds_fleet.build_router_workers(self.cfg)
            wenv_path.write_text(ds_fleet.render_router_workers_env(acsv_r7, wlist_r7), encoding="utf-8")
            ck_path = tdir / "client-keys"
            ck_path.write_text(
                json.dumps({"id": "c1", "consumer": "ops", "key": "synth-client-r7-secret", "allowed_models": "*", "allowed_lambdas": "*"}) + "\n",
                encoding="utf-8",
            )
            os.chmod(ck_path, 0o600)
            cp_path = tdir / "cp-keys"
            cp_path.write_text(
                json.dumps({"id": "a1", "name": "ops", "role": "admin", "key": "synth-admin-r7-secret"}) + "\n",
                encoding="utf-8",
            )
            os.chmod(cp_path, 0o600)

            unset_toks: list[str] = []
            env_toks: list[str] = []
            exec_cmd = ""
            for raw_ln in unit_txt.splitlines():
                if raw_ln.startswith("UnsetEnvironment="):
                    unset_toks.extend(raw_ln.split("=", 1)[1].split())
                elif raw_ln.startswith("Environment="):
                    env_toks.append(raw_ln.split("=", 1)[1].strip())
                elif raw_ln.startswith("ExecStart="):
                    exec_cmd = raw_ln.split("=", 1)[1].strip()
            exec_argv = _shlex.split(exec_cmd)
            ef_show = " ".join(f"{p} (ignore_errors=no)" for p in (str(hc_path), str(lk_path), str(wenv_path)))
            sd_rendered = (
                "FragmentPath=/etc/systemd/system/deepseek-router.service\n"
                "DropInPaths=\n"
                "NeedDaemonReload=no\n"
                "PassEnvironment=\n"
                f"UnsetEnvironment={' '.join(unset_toks)}\n"
                f"EnvironmentFiles={ef_show}\n"
                f"Environment={' '.join(env_toks)}\n"
                f"ExecStart={{ path={exec_argv[0]} ; argv[]={' '.join(exec_argv)} ; ignore_errors=no }}\n"
            )
            real_wrap = (
                "import os, shutil, subprocess\n"
                f"_sd_out = {sd_rendered!r}\n"
                f"_unit_file = {str(unit_path)!r}\n"
                "_orig_open = open\n"
                "_orig_lstat = os.lstat\n"
                "def _wopen(p, *a, **kw):\n"
                "    return _orig_open(_unit_file if p == '/etc/systemd/system/deepseek-router.service' else p, *a, **kw)\n"
                "def _wlstat(p, *a, **kw):\n"
                "    return _orig_lstat(_unit_file if p == '/etc/systemd/system/deepseek-router.service' else p, *a, **kw)\n"
                "import builtins; builtins.open = _wopen; os.lstat = _wlstat\n"
                "shutil.which = lambda n: '/usr/bin/systemctl' if n == 'systemctl' else None\n"
                "def _wrun(cmd, *a, **kw):\n"
                "    if cmd and cmd[0] == '/usr/bin/systemctl' and 'ExecStart' in ' '.join(cmd):\n"
                "        return subprocess.CompletedProcess(cmd, 0, stdout=_sd_out, stderr='')\n"
                "    return subprocess.CompletedProcess(cmd, 0, stdout='ActiveState=active\\nSubState=running\\nMainPID=0\\n', stderr='')\n"
                "subprocess.run = _wrun\n"
                f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
            )
            want_argv = ds_fleet.build_router_args(self.cfg, bootstrap_empty=False, safety_store_id=self.ssid)
            p_rend = subprocess.run(
                [sys.executable, "-c", real_wrap],
                input=json.dumps({
                    "mode": "verify", "units": ["deepseek-router.service"], "symlinks": [],
                    "router": {
                        "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                        "expected_exec_argv": want_argv,
                        "cp_keys": str(cp_path), "client_keys": str(ck_path),
                        "dr_admin": str(tdir / "no-dr"), "router_bin": str(tdir / "no-rb"),
                        "state_path": self.cfg["router"]["state_path"],
                        "workers_env_file": str(wenv_path),
                        "host_credit_env_file": str(hc_path),
                        "lane_key_env": str(lk_path),
                    },
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_rend.returncode, 0, p_rend.stderr)
            r_doc = json.loads(p_rend.stdout)["router"]
            sm_real = r_doc["startup_membership"]
            self.assertEqual(sm_real["unset_env_unknown_count"], 0, sm_real)
            self.assertEqual(sm_real["unset_env_assignment_count"], 0, sm_real)
            self.assertIn("ROUTER_DIAG_EXPIRE_TTL_HOURS", sm_real["unset_env_names"])
            self.assertTrue(sm_real["exec_path_matches_expected"])
            self.assertTrue(sm_real["exec_argv_matches_expected"])
            # Feed the REAL remote-parsed unset_env_names + startup_membership metadata into cmd_verify!
            def real_unset_runner(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["startup_membership"]["unset_env_names"] = sm_real["unset_env_names"]
                    d["router"]["startup_membership"]["unset_env_unknown_count"] = sm_real["unset_env_unknown_count"]
                    d["router"]["startup_membership"]["unset_env_assignment_count"] = sm_real["unset_env_assignment_count"]
                    d["router"]["startup_membership"]["exec_argv_matches_expected"] = sm_real["exec_argv_matches_expected"]
                    d["router"]["startup_membership"]["fragment_sha256"] = sm_real["fragment_sha256"]
                    d["router"]["diag_runtime"]["unset_environment"] = r_doc["diag_runtime"]["unset_environment"]
                return d

            r_h1 = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(real_unset_runner),
                expected_safety_store_id=self.ssid,
            )
            self.assertTrue(r_h1["ok"], r_h1["failures"])

        # 2. v2-R7-H2: `status` mode MUST gate BOTH /readiness AND dr-admin.py workers on listener ownership!
        #    When router is stopped (MainPID=0) and an unrelated server occupies the loopback admin/data ports,
        #    ZERO HTTP requests and ZERO admin credentials may be sent!
        status_hits: list[tuple[str, str | None]] = []

        class _SquatterHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                status_hits.append((self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        sq_srv = http.server.HTTPServer(("127.0.0.1", 0), _SquatterHandler)
        sq_port = sq_srv.server_address[1]
        sq_th = threading.Thread(target=sq_srv.serve_forever, daemon=True)
        sq_th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tdir = pathlib.Path(td)
                cp_f = tdir / "cp-keys"
                cp_f.write_text('{"id":"a","name":"a","role":"admin","key":"SQUATTER_ADMIN_SECRET_999"}\n', encoding="utf-8")
                os.chmod(cp_f, 0o600)
                dr_script = pathlib.Path(__file__).resolve().parent.parent / "router" / "scripts" / "dr-admin.py"
                p_st = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "status",
                        "units": ["deepseek-router.service"],
                        "symlinks": [],
                        "router": {
                            "data_url": f"http://127.0.0.1:{sq_port}",
                            "admin_url": f"http://127.0.0.1:{sq_port}",
                            "data_bind": {"host": "127.0.0.1", "port": sq_port},
                            "admin_bind": {"host": "127.0.0.1", "port": sq_port},
                            "cp_keys": str(cp_f),
                            "client_keys": str(tdir / "no-ck"),
                            "dr_admin": str(dr_script),
                            "router_bin": str(tdir / "no-rb"),
                            "state_path": str(tdir / "state.db"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_st.returncode, 0, p_st.stderr)
                st_doc = json.loads(p_st.stdout)["router"]
                self.assertEqual(status_hits, [], f"status mode sent requests to squatter listener: {status_hits!r}")
                self.assertEqual(st_doc["readiness"]["error"], "skipped_data_listener_ownership_failed")
                self.assertEqual(st_doc["workers_error"], "skipped_admin_listener_ownership_failed")
        finally:
            sq_srv.shutdown()
            sq_srv.server_close()

        # 3. v2-R7-M1: Mid-probe listener replacement AFTER unauthenticated 401 probe (right before Bearer)
        #    and right before rank smoke MUST abort BEFORE transmitting Bearer credentials!
        auth_hits: list[tuple[str, str | None]] = []

        class _SwapAuthHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                auth_hdr = self.headers.get("Authorization")
                auth_hits.append((self.path, auth_hdr))
                if not auth_hdr:
                    self.send_response(401)
                    self.send_header("X-DS-Worker-Instance", "a" * 32)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("X-DS-Worker-Instance", "a" * 32)
                self.end_headers()
                self.wfile.write(b'{"object":"list","data":[{"id":"deepseek-flash"}]}')

            def do_POST(self) -> None:
                auth_hits.append((self.path, self.headers.get("Authorization")))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"choices":[{"message":{"content":"OK"}}]}')

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        sw_srv = http.server.HTTPServer(("127.0.0.1", 0), _SwapAuthHandler)
        sw_port = sw_srv.server_address[1]
        sw_th = threading.Thread(target=sw_srv.serve_forever, daemon=True)
        sw_th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                tdir = pathlib.Path(td)
                ak_f = tdir / "lane.key"
                ak_f.write_text("SWAP_BEARER_SECRET_777\n", encoding="utf-8")
                os.chmod(ak_f, 0o600)
                cur_d = (tdir / "rel").resolve()
                cur_d.mkdir()
                # Inject listener inode swap right after initial pre-gate (2nd call to inspect_tcp_listener_owner)
                swap_wrap = (
                    "import os, shutil, subprocess\n"
                    f"_exe = {str(cur_d / 'bin' / 'ds41-serve')!r}\n"
                    "_orig_readlink = os.readlink\n"
                    "os.readlink = lambda p: _exe if str(p).endswith('/exe') else _orig_readlink(p)\n"
                    "shutil.which = lambda n: '/usr/bin/systemctl' if n == 'systemctl' else None\n"
                    "subprocess.run = lambda *a, **kw: subprocess.CompletedProcess(a[0], 0, stdout='ActiveState=active\\nSubState=running\\nMainPID=4242\\n', stderr='')\n"
                    f"_ns = {{'__name__': '__main__'}}\n"
                    "_src = " + repr(ds_fleet._REMOTE_PROBE_PY) + "\n"
                    "_inject = '''\n_orig_itlo = inspect_tcp_listener_owner\n_itlo_n = {'n': 0}\ndef inspect_tcp_listener_owner(h, p, pid):\n    _itlo_n['n'] += 1\n    ino = ['11111'] if _itlo_n['n'] == 1 else ['22222']\n    return {'host': h, 'port': int(p), 'pid': pid, 'inodes': ino, 'state': 'owned_by_pid', 'owned_by_pid': True}\n'''\n"
                    "_src = _src.replace('if mode == \"preflight\":', _inject + '\\nif mode == \"preflight\":', 1)\n"
                    "exec(_src, _ns)\n"
                )
                p_sw = subprocess.run(
                    [sys.executable, "-c", swap_wrap],
                    input=json.dumps({
                        "mode": "verify",
                        "units": ["ds41-rank-ring-a-rank0.service"],
                        "symlinks": [str(cur_d)],
                        "engine_url": f"http://127.0.0.1:{sw_port}",
                        "api_key_file": str(ak_f),
                        "expected_models": ["deepseek-flash"],
                        "engine_bind": {
                            "host": "127.0.0.1", "port": sw_port,
                            "unit": "ds41-rank-ring-a-rank0.service", "current_link": str(cur_d),
                        },
                        "smoke": {"api_key_file": str(ak_f), "model": "deepseek-flash"},
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_sw.returncode, 0, p_sw.stderr)
                sw_out = json.loads(p_sw.stdout)
                self.assertEqual(sw_out["engine_auth"]["error"], "listener_ownership_changed_before_auth")
                self.assertEqual(sw_out["smoke"]["error"], "listener_ownership_changed_before_smoke")
                # Unauthenticated /v1/models 401 probe ran, but ZERO requests ever carried Authorization header!
                self.assertTrue(all(h is None for _, h in auth_hits), f"Bearer token leaked after listener swap: {auth_hits!r}")
        finally:
            sw_srv.shutdown()
            sw_srv.server_close()

        # 4. v2-R7-M2: Misplaced secret in `cp_keys` role field MUST be rejected & NEVER leak into probe or CLI JSON!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            role_canary = "CANARY_CP_ROLE_SECRET_888"
            cp_bad = tdir / "cp-bad"
            cp_bad.write_text(
                json.dumps({"id": "a1", "name": "adm", "role": "admin", "key": "valid-adm-secret"}) + "\n"
                + json.dumps({"id": "x1", "name": "bad", "role": role_canary, "key": "other-secret"}) + "\n",
                encoding="utf-8",
            )
            os.chmod(cp_bad, 0o600)
            cp_good = tdir / "cp-good"
            cp_good.write_text(
                json.dumps({"id": "a1", "name": "adm", "role": "admin", "key": "valid-adm-secret"}) + "\n"
                + json.dumps({"id": "v1", "name": "vw", "role": "viewer", "key": "valid-vw-secret"}) + "\n",
                encoding="utf-8",
            )
            os.chmod(cp_good, 0o600)
            p_cp = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "preflight", "service_user": "root", "cuda_lib_dir": str(tdir),
                    "binaries": [], "ldd_targets": [], "required_files": [], "rank_env_files": [],
                    "disk_checks": [], "rdma_devices": [], "immutable_paths": [],
                    "keys": [
                        {"path": str(cp_bad), "kind": "cp_keys", "role": "bad"},
                        {"path": str(cp_good), "kind": "cp_keys", "role": "good"},
                    ],
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_cp.returncode, 0, p_cp.stderr)
            self.assertNotIn(role_canary, p_cp.stdout + p_cp.stderr)
            k_res = json.loads(p_cp.stdout)["checks"]["keys"]
            self.assertFalse(k_res[0]["valid"])
            self.assertEqual(k_res[0]["error"], "cp_keys_unrecognized_role")
            self.assertTrue(k_res[1]["valid"])
            self.assertEqual([e["is_admin"] for e in k_res[1]["cp_entries_meta"]], [True, False])
            self.assertTrue(all("role" not in e for e in k_res[1]["cp_entries_meta"]))
            # Complete CLI `--json` output also has ZERO role_canary leakage
            def cp_bad_runner(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._preflight_ok_handler(ssh, req)
                for ke in d["checks"]["keys"]:
                    if ke["path"] == self.cfg["router"]["cp_keys"]:
                        ke.update(k_res[0])
                        ke["path"] = self.cfg["router"]["cp_keys"]
                return d

            buf_o, buf_e = io.StringIO(), io.StringIO()
            with redirect_stdout(buf_o), redirect_stderr(buf_e):
                rc_cp = ds_fleet.main(["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "preflight"], runner=FakeRunner(cp_bad_runner))
            self.assertEqual(rc_cp, 1)
            self.assertNotIn(role_canary, buf_o.getvalue() + buf_e.getvalue())

        # 5. v2-R7-H4: Preflight immutable_paths audit rejects service-owned or group/world-writable paths!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            svc_bin = tdir / "ds41-serve"
            svc_bin.write_text("#!/bin/sh\n", encoding="utf-8")
            os.chmod(svc_bin, 0o775)
            p_imm = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "preflight", "service_user": "root", "cuda_lib_dir": str(tdir),
                    "binaries": [], "ldd_targets": [], "required_files": [], "rank_env_files": [],
                    "disk_checks": [], "rdma_devices": [], "keys": [],
                    "immutable_paths": [str(svc_bin)],
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_imm.returncode, 0, p_imm.stderr)
            imm_r = json.loads(p_imm.stdout)["checks"]["immutable_paths"][str(svc_bin)]
            self.assertFalse(imm_r["ok"])
            self.assertTrue(imm_r["error"])

        def bad_imm_runner(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._preflight_ok_handler(ssh, req)
            if "/etc/ds41-fleet" in d["checks"]["immutable_paths"]:
                d["checks"]["immutable_paths"]["/etc/ds41-fleet"] = {
                    "exists": True, "ok": False, "uid": 1001, "mode": "0o755",
                    "error": "uid=1001 != 0 (must be root-owned)",
                }
            return d

        r_imm = ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(bad_imm_runner))
        self.assertFalse(r_imm["ok"])
        self.assertTrue(any("immutable release/config path failed" in f for f in r_imm["failures"]))

        # 6. v2-R7-M3: RDP-enabled worker MUST verify router v2 transport + authoritative tiers + routed RDP override smoke!
        with tempfile.TemporaryDirectory() as td:
            rdp_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8").replace(
                "[rings.rdp]\nenabled = false",
                '[rings.rdp]\nenabled = true\npack_path = "/srv/models/rdp/adapter.dsrdp"\nparts = "attn"\nverified_tiers = [0.0, 1.0]',
                1,
            )
            rdp_cfg = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "rdp_multi.toml", rdp_txt), self.reg)

            def rdp_ok_runner(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, cfg_override=rdp_cfg)
                if "engine_http" in d and "198.51.100.11" in ssh:
                    d["engine_http"]["load"]["body"]["rdp_allow"] = [0.0, 1.0]
                    d["post_load"]["body"]["rdp_allow"] = [0.0, 1.0]
                return d

            seen_rdp_reqs: list[dict[str, Any]] = []
            def rdp_capture_runner(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                if "router" in req:
                    seen_rdp_reqs.append(req["router"])
                return rdp_ok_runner(ssh, req)

            r_rdp_ok = ds_fleet.cmd_verify(rdp_cfg, self.reg, FakeRunner(rdp_capture_runner), smoke=True)
            self.assertTrue(r_rdp_ok["ok"], r_rdp_ok["failures"])
            self.assertTrue(any((rr.get("rdp_smoke") or {}).get("rdp_lambda") == 1.0 for rr in seen_rdp_reqs))

            for rdp_lbl, rdp_mut, rdp_pat in (
                ("v2_transport_false", lambda d: d["router"]["workers"]["workers"][0].__setitem__("v2_transport_verified", False), "v2_transport_verified"),
                ("v2_veto_active", lambda d: d["router"]["workers"]["workers"][0].__setitem__("v2_handshake_transport_veto", True), "v2_handshake_transport_veto"),
                ("v2_instance_stale", lambda d: d["router"]["workers"]["workers"][0].__setitem__("v2_transport_verified_instance", "9" * 32), "v2_transport_verified_instance"),
                ("rdp_tiers_legacy", lambda d: d["router"]["workers"]["workers"][0].__setitem__("rdp_tiers_source", "legacy_profile_models"), "authoritative RDP load"),
                ("rdp_smoke_failed", lambda d: d["router"].__setitem__("smoke_rdp", {"status": 503, "ok": False, "error": "http_503"}), "routed RDP v2 override --smoke failed"),
            ):
                def _mut_rdp(ssh: str, req: dict[str, Any], fn=rdp_mut) -> dict[str, Any]:
                    d = rdp_ok_runner(ssh, req)
                    if "router" in d:
                        fn(d)
                    return d

                r_rb = ds_fleet.cmd_verify(rdp_cfg, self.reg, FakeRunner(_mut_rdp), smoke=True)
                self.assertFalse(r_rb["ok"], rdp_lbl)
                self.assertTrue(any(rdp_pat in f for f in r_rb["failures"]), (rdp_lbl, r_rb["failures"]))

        # 7. v2-R7-M4: 256-byte model + `:nsfw` (261 UTF-8 bytes) & non-ASCII UTF-8 ID pass real auth_http_get_models,
        #    while duplicate model IDs fail and unexpected IDs are NEVER echoed!
        long_256 = "m" * 256
        utf8_mod = "模型-v1"
        exp_long = sorted([long_256, f"{long_256}:nsfw", utf8_mod])
        mock_mod_state: dict[str, Any] = {"ids": list(exp_long)}

        class _LongModelsHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if not self.headers.get("Authorization"):
                    self.send_response(401)
                    self.send_header("X-DS-Worker-Instance", "a" * 32)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("X-DS-Worker-Instance", "a" * 32)
                self.end_headers()
                self.wfile.write(json.dumps({"object": "list", "data": [{"id": m} for m in mock_mod_state["ids"]]}).encode("utf-8"))

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        lm_srv = http.server.HTTPServer(("127.0.0.1", 0), _LongModelsHandler)
        lm_port = lm_srv.server_address[1]
        lm_th = threading.Thread(target=lm_srv.serve_forever, daemon=True)
        lm_th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                ak_f = pathlib.Path(td) / "lane.key"
                ak_f.write_text("LONG_MODEL_SECRET\n", encoding="utf-8")
                os.chmod(ak_f, 0o600)

                def _run_auth_probe() -> dict[str, Any]:
                    p = subprocess.run(
                        [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                        input=json.dumps({
                            "mode": "verify", "units": [], "symlinks": [],
                            "engine_auth_url": f"http://127.0.0.1:{lm_port}",
                            "api_key_file": str(ak_f),
                            "expected_models": exp_long,
                        }),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(p.returncode, 0, p.stderr)
                    return json.loads(p.stdout)["engine_auth"]

                # Valid 261-byte `:nsfw` + UTF-8 catalog PASSES!
                ea_ok = _run_auth_probe()
                self.assertTrue(ea_ok["ok"], ea_ok)
                self.assertTrue(ea_ok["models_match_expected"])
                self.assertEqual(ea_ok["models"], exp_long)
                # Duplicate model ID REJECTED!
                mock_mod_state["ids"] = [long_256, long_256, f"{long_256}:nsfw", utf8_mod]
                ea_dup = _run_auth_probe()
                self.assertFalse(ea_dup["ok"])
                self.assertEqual(ea_dup["error"], "duplicate_model_ids_in_payload")
                self.assertEqual(ea_dup["duplicate_model_count"], 1)
                # Unexpected model ID fails match AND is NEVER echoed!
                unexp_canary = "CANARY_UNEXPECTED_MODEL_555"
                mock_mod_state["ids"] = exp_long + [unexp_canary]
                ea_unexp = _run_auth_probe()
                self.assertFalse(ea_unexp["models_match_expected"])
                self.assertEqual(ea_unexp["unexpected_model_count"], 1)
                self.assertNotIn(unexp_canary, json.dumps(ea_unexp))
        finally:
            lm_srv.shutdown()
            lm_srv.server_close()

        # 8. v2-R7-M5: In a 3-ring `--off-pool` verification, a stale/divergent `/workers.models` catalog on
        #    registered sibling ring-c MUST fail EVEN WHEN ring-b is healthy and matches!
        with tempfile.TemporaryDirectory() as td:
            multi_raw = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
            ring_c_toml = """
[[rings]]
id = "ring-c"
topology = "tp4-switched"
profile = "tp4-strict-decode-reuse"
model_name = "deepseek-v4.1-flash"
model_aliases = ["deepseek-flash"]
bind_host = "198.51.100.31"
port = 8000
allow_remote_bind = true
max_slots = 32
max_body_mib = 384
pack_dir = "/srv/models/ds41-pack"
tokenizer_path = "/srv/models/ds41-pack/tokenizer.json"
nvme_kv_root = "/var/cache/ds41-nvme-kv"
nvme_kv_gib = 128
nvme_kv_min_free_gib = 32
api_key_file = "/etc/ds41-fleet/secrets/ring-c.api-key"
admin_sock = "/run/ds41-fleet/ring-c.admin.sock"
maint_file = "/run/ds41-fleet/ring-c.MAINT"
verbs = "rocep1s0f0:5,roceP2p1s0f0:5"
roce_port = 29610
[rings.vision]
mode = "builtin"
[rings.rdp]
enabled = false
[[rings.nodes]]
rank = 0
ssh = "ds41@198.51.100.31"
load_key = "c1"
roce_ip = "203.0.113.31"
[[rings.nodes]]
rank = 1
ssh = "ds41@198.51.100.32"
load_key = "c2"
roce_ip = "203.0.113.32"
[[rings.nodes]]
rank = 2
ssh = "ds41@198.51.100.33"
load_key = "c3"
roce_ip = "203.0.113.33"
[[rings.nodes]]
rank = 3
ssh = "ds41@198.51.100.34"
load_key = "c4"
roce_ip = "203.0.113.34"
"""
            cfg3 = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "three_r7.toml", multi_raw + ring_c_toml), self.reg)

            def three_ring_bad_c_catalog(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a", cfg_override=cfg3)
                if "router" in d:
                    d["router"]["workers"]["workers"] = [
                        w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"
                    ]
                    for w in d["router"]["workers"]["workers"]:
                        if w["id"] == "ring-c":
                            w["models"] = ["stale-other-model"]
                    live_f = {
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-3r",
                        "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                        "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }
                    d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                    d["router"]["safety_store"]["active_stop_fences"] = [
                        {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                    ]
                return d

            r_3c = ds_fleet.cmd_verify(
                cfg3, self.reg, FakeRunner(three_ring_bad_c_catalog),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-3r",
                expected_safety_store_id=self.ssid,
            )
            self.assertFalse(r_3c["ok"])
            self.assertTrue(
                any("registered sibling ring 'ring-c' /workers.models mismatch" in f for f in r_3c["failures"]),
                r_3c["failures"],
            )

    def test_v2_r8_rdp_override_echo_router_model_redaction_max_slots_and_diag_expire_audit(self) -> None:
        import http.server
        import shlex as _shlex
        import threading

        # 1. v2-R8-M2: Routed RDP override smoke MUST verify response rdp echo (lambda==requested, alias==false, phase=="done")!
        rdp_reply: dict[str, Any] = {"body": {}}

        class _RdpSmokeHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(n)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("X-DS-Worker-Instance", "a" * 32)
                self.end_headers()
                self.wfile.write(json.dumps(rdp_reply["body"]).encode("utf-8"))

            def log_message(self, fmt: str, *args: Any) -> None:
                pass

        rs_srv = http.server.HTTPServer(("127.0.0.1", 0), _RdpSmokeHandler)
        rs_port = rs_srv.server_address[1]
        rs_th = threading.Thread(target=rs_srv.serve_forever, daemon=True)
        rs_th.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                ck_f = pathlib.Path(td) / "ck"
                ck_f.write_text(
                    json.dumps({"id": "c1", "consumer": "ops", "key": "RDP_SMOKE_CLIENT_SECRET", "allowed_models": "*", "allowed_lambdas": "*"}) + "\n",
                    encoding="utf-8",
                )
                os.chmod(ck_f, 0o600)

                def _run_rdp_smoke(body_doc: dict[str, Any]) -> dict[str, Any]:
                    rdp_reply["body"] = body_doc
                    p = subprocess.run(
                        [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                        input=json.dumps({
                            "mode": "verify", "units": [], "symlinks": [],
                            "router": {
                                "data_url": f"http://127.0.0.1:{rs_port}",
                                "admin_url": "http://127.0.0.1:1",
                                "client_keys": str(ck_f), "cp_keys": str(pathlib.Path(td) / "no-cp"),
                                "dr_admin": str(pathlib.Path(td) / "no-dr"), "router_bin": str(pathlib.Path(td) / "no-rb"),
                                "state_path": str(pathlib.Path(td) / "s.db"),
                                "rdp_smoke": {"client_keys": str(ck_f), "model": "deepseek-v4.1-flash", "rdp_lambda": 1.0},
                            },
                        }),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(p.returncode, 0, p.stderr)
                    return json.loads(p.stdout)["router"]["smoke_rdp"]

                base_ch = {"choices": [{"message": {"content": "OK"}}]}
                ok_s = _run_rdp_smoke({**base_ch, "rdp": {"lambda": 1, "alias": False, "digest16": "0123456789abcdef", "phase": "done"}})
                self.assertTrue(ok_s["ok"], ok_s)
                for lbl, bad_body, want_err in (
                    ("missing_rdp", dict(base_ch), "missing_rdp_echo"),
                    ("lambda_zero", {**base_ch, "rdp": {"lambda": 0, "alias": False, "phase": "done"}}, "rdp_lambda_mismatch"),
                    ("lambda_bool", {**base_ch, "rdp": {"lambda": True, "alias": False, "phase": "done"}}, "rdp_lambda_mismatch"),
                    ("alias_true", {**base_ch, "rdp": {"lambda": 1, "alias": True, "phase": "done"}}, "rdp_alias_flag_unexpected"),
                    ("phase_admitted", {**base_ch, "rdp": {"lambda": 1, "alias": False, "phase": "admitted"}}, "rdp_phase_not_done"),
                ):
                    res_b = _run_rdp_smoke(bad_body)
                    self.assertFalse(res_b["ok"], lbl)
                    self.assertEqual(res_b["error"], want_err, (lbl, res_b))
        finally:
            rs_srv.shutdown()
            rs_srv.server_close()

        # 2. v2-R8-M3: Unexpected router /workers.models IDs MUST NEVER appear in status OR verify JSON (target OR sibling)!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            unexp_a = "CANARY_ROUTER_MODEL_TARGET_991"
            unexp_b = "CANARY_ROUTER_MODEL_SIBLING_992"
            fake_dr = tdir / "dr-admin.py"
            fake_dr.write_text(
                "import json, sys\n"
                f"print(json.dumps({{'router_run_id':'run-1','workers':["
                f"{{'id':'ring-a','models':['deepseek-v4.1-flash','deepseek-flash',{unexp_a!r}]}},"
                f"{{'id':'ring-b','models':['deepseek-v4.1-flash','deepseek-flash',{unexp_b!r}]}}"
                "]}))\n",
                encoding="utf-8",
            )
            exp_map = {r["id"]: ds_fleet._expected_ring_model_ids(r) for r in self.cfg["rings"]}
            for pm in ("status", "verify"):
                p_rw = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": pm, "units": [], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "expected_worker_models": exp_map,
                            "dr_admin": str(fake_dr), "cp_keys": str(tdir / "no-cp"),
                            "client_keys": str(tdir / "no-ck"), "router_bin": str(tdir / "no-rb"),
                            "state_path": str(tdir / "s.db"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p_rw.returncode, 0, p_rw.stderr)
                self.assertNotIn(unexp_a, p_rw.stdout + p_rw.stderr, pm)
                self.assertNotIn(unexp_b, p_rw.stdout + p_rw.stderr, pm)
                rw_workers = json.loads(p_rw.stdout)["router"]["workers"]["workers"]
                for w_it in rw_workers:
                    self.assertFalse(w_it["models_match_expected"])
                    self.assertEqual(w_it["models_unexpected_count"], 1)
                    self.assertTrue(w_it["models_sha256"])

            sanitized_workers = json.loads(p_rw.stdout)["router"]["workers"]["workers"]

            # Complete CLI `--json` output for BOTH `status` and `verify` (in-pool AND off-pool sibling) MUST NEVER leak!
            def _router_unexp_runner(ssh: str, req: dict[str, Any], *, off_pool_mode: bool = False) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, exclude_ring_in_env=("ring-a" if off_pool_mode else None))
                if "router" in d:
                    for w_it in d["router"]["workers"]["workers"]:
                        sw_match = next((x for x in sanitized_workers if x["id"] == w_it["id"]), None)
                        if sw_match is not None:
                            w_it["models"] = list(sw_match["models"])
                            w_it["models_match_expected"] = sw_match["models_match_expected"]
                            w_it["models_unexpected_count"] = sw_match["models_unexpected_count"]
                            w_it["models_missing_count"] = sw_match["models_missing_count"]
                            w_it["models_duplicate_count"] = sw_match["models_duplicate_count"]
                            w_it["models_sha256"] = sw_match["models_sha256"]
                    if off_pool_mode:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        live_f = {
                            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-m3",
                            "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                            "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                        }
                        d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                        d["router"]["safety_store"]["active_stop_fences"] = [
                            {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                        ]
                return d

            for cli_args, off_m in (
                (["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "status"], False),
                (["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "verify"], False),
                (["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "verify", "--ring", "ring-a", "--off-pool", "--expected-stop-fence-op-id", "sf-m3"], True),
            ):
                bo, be = io.StringIO(), io.StringIO()
                with redirect_stdout(bo), redirect_stderr(be):
                    rc_m = ds_fleet.main(cli_args, runner=FakeRunner(lambda s, q, om=off_m: _router_unexp_runner(s, q, off_pool_mode=om)))
                all_txt = bo.getvalue() + be.getvalue()
                self.assertNotIn(unexp_a, all_txt, cli_args)
                self.assertNotIn(unexp_b, all_txt, cli_args)
                if "verify" in cli_args:
                    self.assertEqual(rc_m, 1, cli_args)

        # 3. v2-R8-M4: Rank-0 `/health/load` max_slots MUST match manifest (reject missing, bool, 0, mismatched on pre & post)!
        for ms_lbl, ms_val, on_post in (
            ("missing_pre", "__DEL__", False),
            ("bool_pre", True, False),
            ("zero_pre", 0, False),
            ("mismatch_pre", 1, False),
            ("mismatch_post", 1, True),
        ):
            def _ms_runner(ssh: str, req: dict[str, Any], val: Any = ms_val, post_only: bool = on_post) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d and "198.51.100.11" in ssh:
                    tgt = d["post_load"]["body"] if post_only else d["engine_http"]["load"]["body"]
                    if val == "__DEL__":
                        tgt.pop("max_slots", None)
                    else:
                        tgt["max_slots"] = val
                return d

            r_ms = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_ms_runner), ring_id="ring-a")
            self.assertFalse(r_ms["ok"], ms_lbl)
            self.assertTrue(any("max_slots=" in f for f in r_ms["failures"]), (ms_lbl, r_ms["failures"]))

        # 4. v2-R8-M5: Enabled diag_capture_dir MUST verify ds-diag-expire.{timer,service} fragments, ExecStart,
        #    NeedDaemonReload, drop-ins, AND most recent sweep result (rejecting stale/failed service even if timer active)!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            diag_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8").replace(
                'diag_capture_dir = ""',
                'diag_capture_dir = "/var/log/ds41-diag"\ndiag_capture_ttl_hours = 24',
            )
            diag_cfg = ds_fleet.load_and_validate_config(_write_toml(tdir, "diag_r8.toml", diag_txt), self.reg)
            dt_file = tdir / "ds-diag-expire.timer"
            dt_file.write_text(ds_fleet.render_diag_expire_timer(), encoding="utf-8")
            ds_file = tdir / "ds-diag-expire.service"
            ds_file.write_text(ds_fleet.render_diag_expire_unit(diag_cfg), encoding="utf-8")
            de_exp_argv = ds_fleet.build_diag_expire_args(diag_cfg)

            # Real _REMOTE_PROBE_PY parsing of ds-diag-expire.{timer,service}
            now_de = int(time.time())
            dt_show = (
                "FragmentPath=/etc/systemd/system/ds-diag-expire.timer\n"
                "DropInPaths=\nNeedDaemonReload=no\nUnitFileState=enabled\nActiveState=active\nSubState=waiting\n"
                "Triggers=ds-diag-expire.service\nNextElapseUSecMonotonic=5min 12s\nNextElapseUSecRealtime=n/a\n"
                f"ActiveEnterTimestamp=@{now_de - 600}\n"
            )
            ds_show_ok = (
                "FragmentPath=/etc/systemd/system/ds-diag-expire.service\n"
                "DropInPaths=\nNeedDaemonReload=no\nActiveState=inactive\nSubState=dead\nResult=success\nExecMainStatus=0\n"
                f"ExecMainStartTimestamp=@{now_de - 120}\nExecMainExitTimestamp=@{now_de - 119}\n"
                f"ExecStart={{ path={de_exp_argv[0]} ; argv[]={' '.join(de_exp_argv)} ; ignore_errors=no }}\n"
            )
            de_wrap = (
                "import builtins, os, shutil, subprocess\n"
                f"_dt_show = {dt_show!r}\n_ds_show = {ds_show_ok!r}\n"
                f"_fmap = {{'/etc/systemd/system/ds-diag-expire.timer': {str(dt_file)!r}, '/etc/systemd/system/ds-diag-expire.service': {str(ds_file)!r}}}\n"
                "_orig_open = builtins.open; _orig_lstat = os.lstat\n"
                "builtins.open = lambda p, *a, **kw: _orig_open(_fmap.get(p, p), *a, **kw)\n"
                "os.lstat = lambda p, *a, **kw: _orig_lstat(_fmap.get(p, p), *a, **kw)\n"
                "shutil.which = lambda n: '/usr/bin/systemctl' if n == 'systemctl' else None\n"
                "def _wrun(cmd, *a, **kw):\n"
                "    u = cmd[-1] if cmd else ''\n"
                "    if u == 'ds-diag-expire.timer' and 'Triggers' in ' '.join(cmd): return subprocess.CompletedProcess(cmd, 0, stdout=_dt_show, stderr='')\n"
                "    if u == 'ds-diag-expire.service' and 'ExecStart' in ' '.join(cmd): return subprocess.CompletedProcess(cmd, 0, stdout=_ds_show, stderr='')\n"
                "    return subprocess.CompletedProcess(cmd, 0, stdout='ActiveState=active\\nSubState=running\\nMainPID=0\\n', stderr='')\n"
                "subprocess.run = _wrun\n"
                f"exec({ds_fleet._REMOTE_PROBE_PY!r}, {{'__name__': '__main__'}})\n"
            )
            p_de = subprocess.run(
                [sys.executable, "-c", de_wrap],
                input=json.dumps({
                    "mode": "verify", "units": ["deepseek-router.service", "ds-diag-expire.timer", "ds-diag-expire.service"], "symlinks": [],
                    "router": {
                        "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                        "diag_expire_expected_argv": de_exp_argv,
                        "cp_keys": str(tdir / "no-cp"), "client_keys": str(tdir / "no-ck"),
                        "dr_admin": str(tdir / "no-dr"), "router_bin": str(tdir / "no-rb"),
                        "state_path": str(tdir / "s.db"),
                    },
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_de.returncode, 0, p_de.stderr)
            real_de_aud = json.loads(p_de.stdout)["router"]["diag_expire_audit"]
            self.assertTrue(real_de_aud["service"]["exec_argv_matches_expected"], real_de_aud)

            def _diag_ok_runner(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, cfg_override=diag_cfg)
                if "router" in d:
                    d["router"]["diag_runtime"]["cmdline_capture_dir"] = "/var/log/ds41-diag"
                    d["router"]["diag_runtime"]["cmdline_ttl_hours"] = "24"
                    d["router"]["diag_runtime"]["cmdline_max_mib"] = "2048"
                    d["router"]["diag_expire_audit"] = json.loads(json.dumps(real_de_aud))
                return d

            r_de_ok = ds_fleet.cmd_verify(diag_cfg, self.reg, FakeRunner(_diag_ok_runner))
            self.assertTrue(r_de_ok["ok"], r_de_ok["failures"])

            for de_lbl, de_mut, de_pat in (
                ("stale_service_fragment", lambda d: d["router"]["diag_expire_audit"]["service"].__setitem__("fragment_sha256", "0" * 64), "unit content drifted"),
                ("stale_service_exec", lambda d: d["router"]["diag_expire_audit"]["service"].__setitem__("exec_argv_matches_expected", False), "loaded ExecStart drifted"),
                ("pending_reload", lambda d: d["router"]["diag_expire_audit"]["service"].__setitem__("need_daemon_reload", "yes"), "NeedDaemonReload"),
                ("failed_sweep", lambda d: (d["router"]["diag_expire_audit"]["service"].__setitem__("active_state", "failed"), d["router"]["diag_expire_audit"]["service"].__setitem__("result", "exit-code"), d["router"]["diag_expire_audit"]["service"].__setitem__("exec_main_status", "1")), "most recent sweep failed"),
                ("timer_wrong_trigger", lambda d: d["router"]["diag_expire_audit"]["timer"].__setitem__("triggers", "other.service"), "Triggers="),
            ):
                def _de_bad(ssh: str, req: dict[str, Any], fn: Any = de_mut) -> dict[str, Any]:
                    d = _diag_ok_runner(ssh, req)
                    if "router" in d:
                        fn(d)
                    return d

                r_deb = ds_fleet.cmd_verify(diag_cfg, self.reg, FakeRunner(_de_bad))
                self.assertFalse(r_deb["ok"], de_lbl)
                self.assertTrue(any(de_pat in f for f in r_deb["failures"]), (de_lbl, r_deb["failures"]))

    def test_redesign_v3_load_parity_error_redaction_diag_recency_rank_order_and_atomic_init_keys(self) -> None:
        # 1. v2-R9-M1 + M6: /health/load active_slots, queued_reqs, engine_gen (parse + continuity), and engine_stats=='live'
        for lbl, mut_fn, on_post, expect_sub in (
            ("missing_active_slots_pre", lambda b: b.pop("active_slots", None), False, "active_slots="),
            ("bool_active_slots_pre", lambda b: b.__setitem__("active_slots", True), False, "active_slots="),
            ("neg_active_slots_post", lambda b: b.__setitem__("active_slots", -1), True, "active_slots="),
            ("missing_queued_reqs_pre", lambda b: b.pop("queued_reqs", None), False, "queued_reqs="),
            ("bool_queued_reqs_post", lambda b: b.__setitem__("queued_reqs", False), True, "queued_reqs="),
            ("missing_engine_gen_pre", lambda b: b.pop("engine_gen", None), False, "engine_gen="),
            ("zero_engine_gen_hex", lambda b: b.__setitem__("engine_gen", "0000000000000000"), False, "engine_gen="),
            ("zero_engine_gen_int", lambda b: b.__setitem__("engine_gen", 0), False, "engine_gen="),
            ("bool_engine_gen", lambda b: b.__setitem__("engine_gen", True), False, "engine_gen="),
            ("bad_hex_engine_gen", lambda b: b.__setitem__("engine_gen", "0x1234"), False, "engine_gen="),
            ("changed_engine_gen_post", lambda b: b.__setitem__("engine_gen", "0000000000000002"), True, "engine generation changed"),
            ("engine_stats_stale_pre", lambda b: b.__setitem__("engine_stats", "stale"), False, "engine_stats='stale'"),
            ("engine_stats_unavail_post", lambda b: b.__setitem__("engine_stats", "unavailable"), True, "engine_stats='unavailable'"),
            ("engine_stats_missing", lambda b: b.pop("engine_stats", None), False, "engine_stats=None"),
        ):
            def _load_mut_h(ssh: str, req: dict[str, Any], fn: Any = mut_fn, post_only: bool = on_post) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d and "198.51.100.11" in ssh:
                    tgt = d["post_load"]["body"] if post_only else d["engine_http"]["load"]["body"]
                    fn(tgt)
                return d

            r_lm = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_load_mut_h), ring_id="ring-a")
            self.assertFalse(r_lm["ok"], lbl)
            self.assertTrue(any(expect_sub in f for f in r_lm["failures"]), (lbl, r_lm["failures"]))

        # Numeric non-zero u64 engine_gen matching between pre & post MUST PASS (mirroring router parse_engine_gen)
        def _int_gen_h(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "engine_http" in d and "198.51.100.11" in ssh:
                d["engine_http"]["load"]["body"]["engine_gen"] = 42
                d["post_load"]["body"]["engine_gen"] = "000000000000002a"
            return d

        r_ig = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_int_gen_h), ring_id="ring-a")
        self.assertTrue(r_ig["ok"], r_ig["failures"])

        # 2. v2-R9-M5: Swapped positional rank host order in /health/load MUST FAIL on BOTH pre & post!
        for on_post in (False, True):
            def _swap_hosts_h(ssh: str, req: dict[str, Any], post_only: bool = on_post) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d and "198.51.100.11" in ssh:
                    tgt = d["post_load"]["body"] if post_only else d["engine_http"]["load"]["body"]
                    tgt["hosts"][0], tgt["hosts"][1] = tgt["hosts"][1], tgt["hosts"][0]
                return d

            r_sw = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_swap_hosts_h), ring_id="ring-a")
            self.assertFalse(r_sw["ok"], f"post={on_post}")
            self.assertTrue(any("rank-ordered configured" in f for f in r_sw["failures"]), r_sw["failures"])

        # 3. v2-R9-M2: Malformed /workers envelopes & nonzero dr-admin.py / inspect-safety-store exits MUST NEVER
        #    echo raw payload or stderr/stdout canaries into status OR verify JSON!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            canary_m2 = "CANARY_SECRET_DR_ADMIN_ERR_551"
            for case_lbl, script_body, expect_werr in (
                ("malformed_workers_non_list", f"import json; print(json.dumps({{'workers': {canary_m2!r}}}))", "malformed_workers_envelope"),
                ("malformed_workers_array_top", f"import json; print(json.dumps([{canary_m2!r}]))", "malformed_workers_envelope"),
                ("malformed_workers_non_dict_elem", f"import json; print(json.dumps({{'workers': [{canary_m2!r}]}}))", "malformed_workers_envelope"),
                ("nonzero_dr_admin_stderr", f"import sys; sys.stderr.write('trace {canary_m2}\\n'); sys.exit(7)", "dr_admin_exit_7"),
                ("bad_json_dr_admin", f"print('not-json-{canary_m2}')", "bad_json"),
            ):
                f_dr = tdir / f"dr_{case_lbl}.py"
                f_dr.write_text(script_body + "\n", encoding="utf-8")
                f_rb = tdir / f"rb_{case_lbl}.sh"
                f_rb.write_text(f"#!/bin/sh\necho 'inspect_err {canary_m2}' >&2\nexit 9\n", encoding="utf-8")
                os.chmod(f_rb, 0o755)
                for pm in ("status", "verify"):
                    p_m2 = subprocess.run(
                        [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                        input=json.dumps({
                            "mode": pm, "units": [], "symlinks": [],
                            "router": {
                                "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                                "expected_worker_models": {"ring-a": ["deepseek-v4.1-flash"]},
                                "dr_admin": str(f_dr), "cp_keys": str(tdir / "no-cp"),
                                "client_keys": str(tdir / "no-ck"), "router_bin": str(f_rb),
                                "state_path": str(tdir / "s.db"),
                            },
                        }),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(p_m2.returncode, 0, (case_lbl, pm, p_m2.stderr))
                    self.assertNotIn(canary_m2, p_m2.stdout + p_m2.stderr, (case_lbl, pm))
                    rd_m2 = json.loads(p_m2.stdout)["router"]
                    self.assertNotIn("workers", rd_m2, (case_lbl, pm))
                    self.assertEqual(rd_m2["workers_error"], expect_werr, (case_lbl, pm))
                    self.assertEqual(rd_m2["safety_store_error"], "inspect_safety_store_exit_9", (case_lbl, pm))

        # 4. v2-R9-M3: ds-diag-expire.{timer,service} strict UnitFileState, scheduling, explicit success,
        #    sweep recency (<=900s), AND bounded first-activation grace (<=180s)!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            diag_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8").replace(
                'diag_capture_dir = ""',
                'diag_capture_dir = "/var/log/ds41-diag"\ndiag_capture_ttl_hours = 24',
            )
            diag_cfg = ds_fleet.load_and_validate_config(_write_toml(tdir, "diag_v3.toml", diag_txt), self.reg)

            def _diag_base(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, cfg_override=diag_cfg)
                if "router" in d:
                    d["router"]["diag_runtime"]["cmdline_capture_dir"] = "/var/log/ds41-diag"
                    d["router"]["diag_runtime"]["cmdline_ttl_hours"] = "24"
                    d["router"]["diag_runtime"]["cmdline_max_mib"] = "2048"
                return d

            # 4a. Valid freshly-activated timer within 180s first-run grace (never run yet) MUST PASS
            def _diag_grace_ok(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = _diag_base(ssh, req)
                if "router" in d:
                    now_t = d["probe_unix_ts"]
                    d["router"]["diag_expire_audit"]["timer"]["active_enter_unix_s"] = now_t - 60.0
                    d["router"]["diag_expire_audit"]["service"]["last_start_unix_s"] = None
                    d["router"]["diag_expire_audit"]["service"]["last_exit_unix_s"] = None
                return d

            r_gr = ds_fleet.cmd_verify(diag_cfg, self.reg, FakeRunner(_diag_grace_ok))
            self.assertTrue(r_gr["ok"], r_gr["failures"])

            # 4b. Valid in-flight activating sweep (within 900s) MUST PASS
            def _diag_inflight_ok(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = _diag_base(ssh, req)
                if "router" in d:
                    now_t = d["probe_unix_ts"]
                    d["units"]["ds-diag-expire.service"]["ActiveState"] = "activating"
                    d["router"]["diag_expire_audit"]["service"]["active_state"] = "activating"
                    d["router"]["diag_expire_audit"]["service"]["last_start_unix_s"] = now_t - 5.0
                    d["router"]["diag_expire_audit"]["service"]["last_exit_unix_s"] = None
                return d

            r_inf = ds_fleet.cmd_verify(diag_cfg, self.reg, FakeRunner(_diag_inflight_ok))
            self.assertTrue(r_inf["ok"], r_inf["failures"])

            # 4c. Reject every unhealthy / disabled / unscheduled / empty-status / never-run-past-grace / stale-sweep case!
            for d3_lbl, d3_mut, d3_pat in (
                ("timer_disabled", lambda d: (d["units"]["ds-diag-expire.timer"].__setitem__("UnitFileState", "disabled"), d["router"]["diag_expire_audit"]["timer"].__setitem__("unit_file_state", "disabled")), "UnitFileState="),
                ("timer_substate_dead", lambda d: (d["units"]["ds-diag-expire.timer"].__setitem__("SubState", "dead"), d["router"]["diag_expire_audit"]["timer"].__setitem__("sub_state", "dead")), "ActiveState/SubState="),
                ("timer_no_next_elapse", lambda d: (d["router"]["diag_expire_audit"]["timer"].__setitem__("next_elapse_monotonic", "infinity"), d["router"]["diag_expire_audit"]["timer"].__setitem__("next_elapse_realtime", "n/a")), "no scheduled next elapse"),
                ("svc_missing_result", lambda d: d["router"]["diag_expire_audit"]["service"].__setitem__("result", ""), "lacks explicit success status"),
                ("svc_missing_exit_code", lambda d: d["router"]["diag_expire_audit"]["service"].__setitem__("exec_main_status", None), "lacks explicit success status"),
                ("svc_never_ran_past_grace", lambda d: (d["router"]["diag_expire_audit"]["timer"].__setitem__("active_enter_unix_s", d["probe_unix_ts"] - 240.0), d["router"]["diag_expire_audit"]["service"].__setitem__("last_exit_unix_s", None), d["router"]["diag_expire_audit"]["service"].__setitem__("last_start_unix_s", None)), "never completed a sweep"),
                ("svc_stale_sweep", lambda d: d["router"]["diag_expire_audit"]["service"].__setitem__("last_exit_unix_s", d["probe_unix_ts"] - 1000.0), "last completed sweep is stale"),
                ("svc_missing_all_timestamps", lambda d: (d["router"]["diag_expire_audit"]["timer"].__setitem__("active_enter_unix_s", None), d["router"]["diag_expire_audit"]["service"].__setitem__("last_exit_unix_s", None), d["router"]["diag_expire_audit"]["service"].__setitem__("last_start_unix_s", None)), "lacks valid ActiveEnterTimestamp"),
            ):
                def _d3_bad(ssh: str, req: dict[str, Any], fn: Any = d3_mut) -> dict[str, Any]:
                    d = _diag_base(ssh, req)
                    if "router" in d:
                        fn(d)
                    return d

                r_d3 = ds_fleet.cmd_verify(diag_cfg, self.reg, FakeRunner(_d3_bad))
                self.assertFalse(r_d3["ok"], d3_lbl)
                self.assertTrue(any(d3_pat in f for f in r_d3["failures"]), (d3_lbl, r_d3["failures"]))

        # 5. v2-R9-M7: Transactional atomic cmd_init_keys (mid-write failure preserves previous consistent generation,
        #    --force refuses unrelated files / non-keys directories, and concurrent creation is protected!)
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            kdir = tdir / "keys-atomic"
            res_k1 = ds_fleet.cmd_init_keys(self.cfg, kdir)
            self.assertTrue(res_k1["ok"])
            snap_before = {p.name: p.read_bytes() for p in sorted(kdir.iterdir())}

            # 5a. Crash mid-write during --force regeneration -> MUST preserve exact previous generation & clean up staging!
            real_wfs = ds_fleet._write_file_secure_with_id
            w_calls = {"n": 0}

            def _fail_second_write(*a: Any, **kw: Any) -> tuple[str, tuple[int, int]]:
                w_calls["n"] += 1
                if w_calls["n"] == 2:
                    raise OSError("simulated disk full mid-rotation")
                return real_wfs(*a, **kw)

            with mock.patch("ds_fleet._write_file_secure_with_id", side_effect=_fail_second_write):
                with self.assertRaisesRegex(OSError, "simulated disk full"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir, force=True)
            snap_after = {p.name: p.read_bytes() for p in sorted(kdir.iterdir())}
            self.assertEqual(snap_after, snap_before)
            self.assertEqual([p.name for p in tdir.iterdir() if p.name.startswith(".ds41-keys-")], [])

            # 5b. --force MUST refuse non-keys directory (e.g. rendered bundle or dir with unrelated file) untouched!
            non_keys = tdir / "non-keys-dir"
            non_keys.mkdir()
            (non_keys / "unrelated.txt").write_text("keep-safe", encoding="utf-8")
            with self.assertRaisesRegex(ds_fleet.FleetError, "non-keys directory"):
                ds_fleet.cmd_init_keys(self.cfg, non_keys, force=True)
            self.assertEqual((non_keys / "unrelated.txt").read_text(encoding="utf-8"), "keep-safe")

            (kdir / "extra-note.txt").write_text("do-not-wipe", encoding="utf-8")
            with self.assertRaisesRegex(ds_fleet.FleetError, "unrelated entry"):
                ds_fleet.cmd_init_keys(self.cfg, kdir, force=True)
            self.assertEqual((kdir / "extra-note.txt").read_text(encoding="utf-8"), "do-not-wipe")
            (kdir / "extra-note.txt").unlink()

            # 5c. Concurrent creation of initially-absent target during staging MUST fail & preserve created files!
            race_k = tdir / "race-keys-absent"
            real_vsk = ds_fleet._verify_staged_keys_dir

            def _create_concurrent_keys(*a: Any, **kw: Any) -> None:
                real_vsk(*a, **kw)
                race_k.mkdir(exist_ok=True)
                (race_k / "precious.key").write_text("preserve-me", encoding="utf-8")

            with mock.patch("ds_fleet._verify_staged_keys_dir", side_effect=_create_concurrent_keys):
                with self.assertRaisesRegex(ds_fleet.FleetError, "concurrent creation"):
                    ds_fleet.cmd_init_keys(self.cfg, race_k, force=False)
            self.assertEqual((race_k / "precious.key").read_text(encoding="utf-8"), "preserve-me")

    def test_redesign_v3_r2_allowlist_sanitization_strict_int_versions_and_atomic_exchange_recovery(self) -> None:
        # 1. v3-R1-M1: Unexpected diagnostic/secret fields inside OTHERWISE VALID dr-admin.py & --inspect-safety-store
        #    responses MUST be stripped in BOTH status and verify modes (zero canary in stdout/stderr)!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            c_top = "CANARY_TOP_DIAG_SECRET_111"
            c_wrk = "CANARY_WORKER_DIAG_SECRET_222"
            c_fnc = "CANARY_FENCE_DIAG_SECRET_333"
            c_sst = "CANARY_STORE_DIAG_SECRET_444"
            f_dr = tdir / "dr_ok_extra.py"
            f_dr.write_text(
                "import json\n"
                f"print(json.dumps({{'router_run_id':'run-ok','debug_secret':{c_top!r},'workers':[{{'id':'ring-a','models':['deepseek-v4.1-flash'],'debug_worker_secret':{c_wrk!r}}}],'endpoint_stop_fences':[{{'worker_id':'ring-a','op_id':'sf-1','extra_fence_secret':{c_fnc!r}}}]}}))\n",
                encoding="utf-8",
            )
            f_rb = tdir / "rb_ok_extra.py"
            f_rb.write_text(
                "#!/usr/bin/env python3\nimport json\n"
                f"print(json.dumps({{'db_exists':True,'safety_store_persistent':True,'safety_store_id':'{'a' * 32}','resolved_db_path':'/var/lib/deepseek-router/router-state.db','raw_secret_dump':{c_sst!r},'records':[{{'secret':{c_sst!r}}}]}}))\n",
                encoding="utf-8",
            )
            os.chmod(f_rb, 0o755)
            for pm in ("status", "verify"):
                p = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": pm, "units": [], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "expected_worker_models": {"ring-a": ["deepseek-v4.1-flash"]},
                            "dr_admin": str(f_dr), "cp_keys": str(tdir / "no-cp"),
                            "client_keys": str(tdir / "no-ck"), "router_bin": str(f_rb),
                            "state_path": "/var/lib/deepseek-router/router-state.db",
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(p.returncode, 0, (pm, p.stderr))
                combined = p.stdout + p.stderr
                for canary in (c_top, c_wrk, c_fnc, c_sst, "debug_secret", "debug_worker_secret", "extra_fence_secret", "raw_secret_dump"):
                    self.assertNotIn(canary, combined, (pm, canary))
                rd = json.loads(p.stdout)["router"]
                self.assertEqual(rd["workers"]["router_run_id"], "run-ok")
                self.assertEqual(rd["workers"]["workers"][0]["id"], "ring-a")
                self.assertEqual(rd["safety_store"]["safety_store_id"], "a" * 32)

        # 2. v3-R1-M3: Floating-point equivalents (2.0 / 0.0) & bools for integer version/switch attestations
        #    MUST be rejected on BOTH pre-probe and post-probe!
        for fl_lbl, fl_mut, on_post, fl_pat in (
            ("schema_version_float_pre", lambda b: b.__setitem__("schema_version", 2.0), False, "schema_version=2.0"),
            ("schema_version_float_post", lambda b: b.__setitem__("schema_version", 2.0), True, "schema_version=2.0"),
            ("rdp_contract_float_pre", lambda b: b.__setitem__("rdp_selector_contract", 2.0), False, "rdp_selector_contract=2.0"),
            ("rdp_contract_float_post", lambda b: b.__setitem__("rdp_selector_contract", 2.0), True, "rdp_selector_contract=2.0"),
            ("reuse_exact_float_pre", lambda b: b["sched_switches"].__setitem__("reuse_exact", 0.0), False, "reuse_exact=0.0"),
            ("reuse_exact_bool_post", lambda b: b["sched_switches"].__setitem__("reuse_exact", False), True, "reuse_exact=False"),
        ):
            def _flt_h(ssh: str, req: dict[str, Any], fn: Any = fl_mut, post_only: bool = on_post) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d and "198.51.100.11" in ssh:
                    tgt = d["post_load"]["body"] if post_only else d["engine_http"]["load"]["body"]
                    fn(tgt)
                return d

            r_flt = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_flt_h), ring_id="ring-a")
            self.assertFalse(r_flt["ok"], fl_lbl)
            self.assertTrue(any(fl_pat in f for f in r_flt["failures"]), (fl_lbl, r_flt["failures"]))

        # 3. v3-R1-H5 + M2: Atomic directory exchange (zero missing window), fallback crash recovery after displacement,
        #    AND strict manifest marker / fleet / allowed-filename enforcement on --force!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            kdir = tdir / "keys-exch"
            r1 = ds_fleet.cmd_init_keys(self.cfg, kdir)
            self.assertTrue(r1["ok"])
            old_ino = os.lstat(kdir).st_ino
            snap_gen1 = {p.name: p.read_bytes() for p in sorted(kdir.iterdir())}

            # 3a. Live OS atomic exchange (renamex_np on macOS / renameat2 on Linux) replaces inode atomically
            r2 = ds_fleet.cmd_init_keys(self.cfg, kdir, force=True)
            self.assertTrue(r2["ok"])
            self.assertNotEqual(os.lstat(kdir).st_ino, old_ino)
            snap_gen2 = {p.name: p.read_bytes() for p in sorted(kdir.iterdir())}
            self.assertNotEqual(snap_gen2["lane.api-key"], snap_gen1["lane.api-key"])

            # 3b. Fallback path (ENOSYS): simulate SIGKILL right after displacing kdir -> .keys-exch.ds41-keys-prev
            #     and verify deterministic auto-recovery restores exact gen2 on next invocation!
            prev_path = tdir / ".keys-exch.ds41-keys-prev"
            real_rename = os.rename
            killed = {"done": False}

            def _kill_after_displace(src: Any, dst: Any) -> None:
                real_rename(src, dst)
                if not killed["done"] and pathlib.Path(dst) == prev_path:
                    killed["done"] = True
                    raise BaseException("simulated_sigkill_after_displacement")

            with mock.patch("ds_fleet._atomic_exchange_dirs", return_value=False), \
                 mock.patch("ds_fleet.os.rename", side_effect=_kill_after_displace):
                with self.assertRaises(BaseException):
                    ds_fleet.cmd_init_keys(self.cfg, kdir, force=True)
            # kdir is absent, prev_path holds gen2 (just as after SIGKILL!)
            self.assertFalse(kdir.exists())
            self.assertTrue(prev_path.is_dir())

            # Next invocation with force=False deterministically recovers gen2 back to kdir and refuses overwrite!
            with self.assertRaisesRegex(ds_fleet.FleetError, "--force"):
                ds_fleet.cmd_init_keys(self.cfg, kdir, force=False)
            self.assertTrue(kdir.is_dir())
            self.assertFalse(prev_path.exists())
            self.assertEqual({p.name: p.read_bytes() for p in sorted(kdir.iterdir())}, snap_gen2)

            # 3c. Strict manifest guard on --force: reject missing marker, wrong fleet, and unsupported filename!
            for m_lbl, m_patch, m_pat in (
                ("missing_marker", lambda m: m.pop("keys_bundle_marker", None), "keys_bundle_marker"),
                ("wrong_fleet", lambda m: m.__setitem__("fleet", "other-fleet"), "belongs to fleet"),
                ("unsupported_file", lambda m: m["files"].__setitem__("notes.txt", {"sha256": "0" * 64, "mode": "0600"}), "unsupported filename"),
            ):
                bad_d = tdir / f"bad_keys_{m_lbl}"
                ds_fleet.cmd_init_keys(self.cfg, bad_d)
                mp = bad_d / "keys-manifest.json"
                mdoc = json.loads(mp.read_text(encoding="utf-8"))
                m_patch(mdoc)
                mp.write_text(json.dumps(mdoc), encoding="utf-8")
                if m_lbl == "unsupported_file":
                    (bad_d / "notes.txt").write_text("precious", encoding="utf-8")
                with self.assertRaisesRegex(ds_fleet.FleetError, m_pat, msg=m_lbl):
                    ds_fleet.cmd_init_keys(self.cfg, bad_d, force=True)
                self.assertTrue((bad_d / "lane.api-key").is_file(), m_lbl)

    def test_redesign_v3_r3_exchange_race_fsync_err_sibling_live_load_and_worker_counter_types(self) -> None:
        import errno as _errno

        # 1. v3-R2-H1: Concurrent substitution OR concurrent unrelated file drop right before atomic exchange
        #    MUST NOT delete the substituted/modified directory and MUST fail closed restoring it!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            kdir = tdir / "keys-race"
            ds_fleet.cmd_init_keys(self.cfg, kdir)

            # 1a. External actor substitutes kdir with a completely unrelated directory right before _atomic_exchange_dirs!
            precious_dir = tdir / "precious-substituted"
            precious_dir.mkdir()
            (precious_dir / "user_data.txt").write_text("DO_NOT_DELETE", encoding="utf-8")
            real_exch = ds_fleet._atomic_exchange_dirs
            did_sub = {"done": False}

            def _sub_before_exchange(src: pathlib.Path, dst: pathlib.Path) -> bool:
                if not did_sub["done"] and dst == kdir:
                    did_sub["done"] = True
                    os.rename(kdir, tdir / "orig-moved-aside")
                    os.rename(precious_dir, kdir)
                return real_exch(src, dst)

            with mock.patch("ds_fleet._atomic_exchange_dirs", side_effect=_sub_before_exchange):
                with self.assertRaisesRegex(ds_fleet.FleetError, "replaced concurrently before atomic exchange"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir, force=True)
            # Substituted directory was restored intact at kdir and NOT deleted!
            self.assertEqual((kdir / "user_data.txt").read_text(encoding="utf-8"), "DO_NOT_DELETE")

            # 1b. Concurrent unrelated file dropped into kdir right before _atomic_exchange_dirs -> restored & preserved!
            kdir2 = tdir / "keys-drop-race"
            ds_fleet.cmd_init_keys(self.cfg, kdir2)
            did_drop = {"done": False}

            def _drop_before_exchange(src: pathlib.Path, dst: pathlib.Path) -> bool:
                if not did_drop["done"] and dst == kdir2:
                    did_drop["done"] = True
                    (kdir2 / "concurrent_note.txt").write_text("KEEP_ME", encoding="utf-8")
                return real_exch(src, dst)

            with mock.patch("ds_fleet._atomic_exchange_dirs", side_effect=_drop_before_exchange):
                with self.assertRaisesRegex(ds_fleet.FleetError, "unrelated entry"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir2, force=True)
            self.assertEqual((kdir2 / "concurrent_note.txt").read_text(encoding="utf-8"), "KEEP_ME")

            # 2. v3-R2-M1: _fsync_dir MUST propagate real EIO failures (both before AND after exchange, preserving
            #    displaced previous generation when post-exchange parent fsync fails!) while tolerating EINVAL!
            kdir3 = tdir / "keys-fsync"
            ds_fleet.cmd_init_keys(self.cfg, kdir3)
            snap_before = {p.name: p.read_bytes() for p in sorted(kdir3.iterdir())}

            # 2a. Failure BEFORE exchange (descriptor-pinned staging dir fsync inside _verify_staged_keys_dir) -> raises EIO & leaves kdir3 untouched!
            real_fsync_fd = ds_fleet._fsync_fd_strict
            stage_dir_eio_fired = {"done": False}

            def _fail_stage_dir_fd_fsync(fd: int) -> None:
                if not stage_dir_eio_fired["done"] and stat.S_ISDIR(os.fstat(fd).st_mode):
                    stage_dir_eio_fired["done"] = True
                    raise OSError(_errno.EIO, "stage dir fd fsync io error")
                real_fsync_fd(fd)

            with mock.patch("ds_fleet._fsync_fd_strict", side_effect=_fail_stage_dir_fd_fsync):
                with self.assertRaisesRegex(OSError, "stage dir fd fsync io error"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir3, force=True)
            self.assertTrue(stage_dir_eio_fired["done"])
            self.assertEqual({p.name: p.read_bytes() for p in sorted(kdir3.iterdir())}, snap_before)

            # 2b. Failure AFTER exchange (parent dir fsync on tdir) -> raises EIO and preserves displaced old dir untouched!
            real_fsync_dir = ds_fleet._fsync_dir
            parent_eio_fired = {"done": False}

            def _fail_post_exchange_fsync(p: pathlib.Path) -> None:
                if p == tdir and not parent_eio_fired["done"]:
                    parent_eio_fired["done"] = True
                    raise OSError(_errno.EIO, "parent fsync io error after exchange")
                real_fsync_dir(p)

            with mock.patch("ds_fleet._fsync_dir", side_effect=_fail_post_exchange_fsync):
                with self.assertRaisesRegex(OSError, "parent fsync io error"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir3, force=True)
            self.assertTrue(parent_eio_fired["done"])
            # Displaced old generation in .ds41-keys-* was NOT deleted when durability confirmation failed!
            leftover = [p for p in tdir.iterdir() if p.name.startswith(".ds41-keys-")]
            self.assertEqual(len(leftover), 1, leftover)
            self.assertEqual({p.name: p.read_bytes() for p in sorted(leftover[0].iterdir())}, snap_before)

            # 2c. Real _fsync_dir propagates EIO directly from os.fsync while tolerating EINVAL!
            with mock.patch("ds_fleet.os.fsync", side_effect=OSError(_errno.EIO, "disk failure")):
                with self.assertRaises(OSError):
                    ds_fleet._fsync_dir(kdir3)
            with mock.patch("ds_fleet.os.fsync", side_effect=OSError(_errno.EINVAL, "unsupported")):
                ds_fleet._fsync_dir(kdir3)

        # 3. v3-R2-H3: Off-pool verification MUST inspect live surviving sibling /health/load (current rdp_allow &
        #    rank freshness) — a sibling retaining instance/models/v2 handshake & historical coverage_snapshot
        #    while dropping tier 1.0 in live /health/load MUST FAIL!
        with tempfile.TemporaryDirectory() as td:
            rdp_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8").replace(
                "[rings.rdp]\nenabled = false",
                '[rings.rdp]\nenabled = true\npack_path = "/srv/models/rdp/adapter.dsrdp"\nparts = "attn"\nverified_tiers = [0.0, 1.0]',
            )
            rdp_cfg = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "rdp_sib.toml", rdp_txt), self.reg)

            def _off_pool_rdp_sib(ssh: str, req: dict[str, Any], *, drop_sib_tier: bool = False, stale_sib_rank: bool = False) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a", cfg_override=rdp_cfg)
                if "router" in d:
                    d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                    live_f = {
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-sib-live",
                        "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True,
                        "coverage_verified": True, "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }
                    d["router"]["workers"]["endpoint_stop_fences"] = [live_f]
                    d["router"]["safety_store"]["active_stop_fences"] = [
                        {**{k: v for k, v in live_f.items() if k != "clearing_by"}, "active": True}
                    ]
                if "198.51.100.21" in ssh and "engine_http" in d:
                    if drop_sib_tier:
                        d["engine_http"]["load"]["body"]["rdp_allow"] = [0.0]
                        d["post_load"]["body"]["rdp_allow"] = [0.0]
                    if stale_sib_rank:
                        d["engine_http"]["load"]["body"]["hosts"][0]["fresh"] = False
                return d

            r_sib_ok = ds_fleet.cmd_verify(
                rdp_cfg, self.reg, FakeRunner(lambda s, q: _off_pool_rdp_sib(s, q)),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-sib-live",
            )
            self.assertTrue(r_sib_ok["ok"], r_sib_ok["failures"])

            r_sib_drop = ds_fleet.cmd_verify(
                rdp_cfg, self.reg, FakeRunner(lambda s, q: _off_pool_rdp_sib(s, q, drop_sib_tier=True)),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-sib-live",
            )
            self.assertFalse(r_sib_drop["ok"])
            self.assertTrue(any("ring-b: sibling /health/load rdp_allow=" in f for f in r_sib_drop["failures"]), r_sib_drop["failures"])

            r_sib_stale = ds_fleet.cmd_verify(
                rdp_cfg, self.reg, FakeRunner(lambda s, q: _off_pool_rdp_sib(s, q, stale_sib_rank=True)),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-sib-live",
            )
            self.assertFalse(r_sib_stale["ok"])
            self.assertTrue(any("snapshot not fresh" in f for f in r_sib_stale["failures"]), r_sib_stale["failures"])

        # 4. v3-R2-M7: Router worker counter & contract fields MUST reject booleans and floats EVEN on RDP-disabled rings,
        #    and _REMOTE_PROBE_PY projection must sanitize malformed bool/float counters to None!
        for w_lbl, w_field, w_val in (
            ("active_slots_bool", "active_slots", True),
            ("active_slots_float", "active_slots", 1.0),
            ("queued_reqs_bool", "queued_reqs", False),
            ("queued_reqs_float", "queued_reqs", 0.0),
            ("max_slots_float", "max_slots", 32.0),
            ("rdp_contract_float_rdp_off", "rdp_selector_contract", 2.0),
            ("rdp_contract_bool_rdp_off", "rdp_selector_contract", True),
            ("last_confirmed_contract_float_rdp_off", "last_confirmed_rdp_selector_contract", 2.0),
        ):
            def _bad_w_ctr(ssh: str, req: dict[str, Any], fld: str = w_field, val: Any = w_val) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["workers"]["workers"][0][fld] = val
                return d

            r_wc = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_bad_w_ctr), ring_id="ring-a")
            self.assertFalse(r_wc["ok"], w_lbl)
            self.assertTrue(any(f"/workers.{w_field}=" in f for f in r_wc["failures"]), (w_lbl, r_wc["failures"]))

        # Verify _REMOTE_PROBE_PY projection strips bool/float worker counters to None in status mode too
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            f_dr_bad = tdir / "dr_bad_types.py"
            f_dr_bad.write_text(
                "import json\n"
                "print(json.dumps({'router_run_id':'run-1','workers':[{'id':'ring-a','active_slots':True,'queued_reqs':1.5,'rdp_selector_contract':2.0,'last_confirmed_rdp_selector_contract':False,'models':['deepseek-v4.1-flash']}]}))\n",
                encoding="utf-8",
            )
            p_proj = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "status", "units": [], "symlinks": [],
                    "router": {
                        "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                        "expected_worker_models": {"ring-a": ["deepseek-v4.1-flash"]},
                        "dr_admin": str(f_dr_bad), "cp_keys": str(tdir / "no-cp"),
                        "client_keys": str(tdir / "no-ck"), "router_bin": str(tdir / "no-rb"),
                        "state_path": str(tdir / "s.db"),
                    },
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_proj.returncode, 0, p_proj.stderr)
            w0 = json.loads(p_proj.stdout)["router"]["workers"]["workers"][0]
            for fld in ("active_slots", "queued_reqs", "rdp_selector_contract", "last_confirmed_rdp_selector_contract"):
                self.assertIsNone(w0[fld], (fld, w0))

    def test_redesign_v3_r4_post_validation_retire_source_sub_empty_recovery_and_three_ring_sibling(self) -> None:
        # 1. v3-R3-H1: Post-validation concurrent file drop AND directory substitution during post-exchange
        #    _fsync_dir MUST NOT delete the dropped file or substituted directory!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            kdir = tdir / "keys-postval-drop"
            ds_fleet.cmd_init_keys(self.cfg, kdir)

            # 1a. Drop an unrelated file into displaced tmp_dir DURING post-exchange _fsync_dir -> MUST survive!
            real_fsync = ds_fleet._fsync_dir
            fs_n = {"c": 0}
            dropped_at: list[pathlib.Path] = []

            def _drop_during_post_exchange_fsync(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    fs_n["c"] += 1
                    # Call 1 on parent tdir is immediately after atomic exchange (before _safe_retire_keys_dir)!
                    if fs_n["c"] == 1:
                        tmps = [x for x in tdir.iterdir() if x.name.startswith(".ds41-keys-")]
                        if tmps:
                            (tmps[0] / "late_drop.txt").write_text("SURVIVE_DROP", encoding="utf-8")
                            dropped_at.append(tmps[0])

            with mock.patch("ds_fleet._fsync_dir", side_effect=_drop_during_post_exchange_fsync):
                with self.assertRaisesRegex(ds_fleet.FleetError, "unexpected entry"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir, force=True)
            self.assertEqual(len(dropped_at), 1)
            self.assertEqual((dropped_at[0] / "late_drop.txt").read_text(encoding="utf-8"), "SURVIVE_DROP")

            # 1b. Substitute displaced tmp_dir pathname with an unrelated dir DURING post-exchange _fsync_dir -> MUST survive!
            kdir_sub = tdir / "keys-postval-sub"
            ds_fleet.cmd_init_keys(self.cfg, kdir_sub)
            victim_dir = tdir / "victim-late-sub"
            victim_dir.mkdir()
            (victim_dir / "precious.txt").write_text("SURVIVE_SUB", encoding="utf-8")
            fs_n2 = {"c": 0}
            subbed_at: list[pathlib.Path] = []

            def _sub_tmp_during_post_exchange_fsync(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    fs_n2["c"] += 1
                    if fs_n2["c"] == 1:
                        tmps = [x for x in tdir.iterdir() if x.name.startswith(".ds41-keys-") and x not in dropped_at]
                        if tmps:
                            os.rename(tmps[0], tdir / "old-displaced-aside")
                            os.rename(victim_dir, tmps[0])
                            subbed_at.append(tmps[0])

            with mock.patch("ds_fleet._fsync_dir", side_effect=_sub_tmp_during_post_exchange_fsync):
                with self.assertRaisesRegex(ds_fleet.FleetError, "inode mismatch"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_sub, force=True)
            self.assertEqual(len(subbed_at), 1)
            self.assertEqual((subbed_at[0] / "precious.txt").read_text(encoding="utf-8"), "SURVIVE_SUB")

            # 2. v3-R3-H2: Concurrent substitution of exchange SOURCE tmp_dir right before _atomic_exchange_dirs
            #    MUST fail closed and preserve BOTH directories (including valid previous generation)!
            kdir_src = tdir / "keys-src-sub"
            ds_fleet.cmd_init_keys(self.cfg, kdir_src)
            snap_orig = {p.name: p.read_bytes() for p in sorted(kdir_src.iterdir())}
            rogue_src = tdir / "rogue-source"
            rogue_src.mkdir()
            (rogue_src / "rogue.txt").write_text("ROGUE", encoding="utf-8")
            real_exch = ds_fleet._atomic_exchange_dirs
            did_src_sub = {"done": False}
            swapped_src_path: list[pathlib.Path] = []

            def _sub_source_before_exchange(src: pathlib.Path, dst: pathlib.Path) -> bool:
                if not did_src_sub["done"] and dst == kdir_src:
                    did_src_sub["done"] = True
                    os.rename(src, tdir / "real-stage-aside")
                    os.rename(rogue_src, src)
                    swapped_src_path.append(src)
                return real_exch(src, dst)

            with mock.patch("ds_fleet._atomic_exchange_dirs", side_effect=_sub_source_before_exchange):
                with self.assertRaisesRegex(ds_fleet.FleetError, "staging directory was replaced concurrently"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_src, force=True)
            # Valid previous generation (displaced into src) was NOT deleted!
            self.assertEqual(len(swapped_src_path), 1)
            self.assertEqual({p.name: p.read_bytes() for p in sorted(swapped_src_path[0].iterdir())}, snap_orig)

            # 3. v3-R3-H4: Interrupted fallback where out_dir was recreated EMPTY MUST restore backup prev_dir
            #    (NOT discard it!), and incomplete non-empty out_dir MUST refuse & preserve BOTH!
            kdir_rec = tdir / "keys-recreated-empty"
            ds_fleet.cmd_init_keys(self.cfg, kdir_rec)
            snap_rec = {p.name: p.read_bytes() for p in sorted(kdir_rec.iterdir())}
            prev_rec = tdir / ".keys-recreated-empty.ds41-keys-prev"
            os.rename(kdir_rec, prev_rec)
            kdir_rec.mkdir(mode=0o700)  # Recreated empty after SIGKILL!
            with self.assertRaisesRegex(ds_fleet.FleetError, "--force"):
                ds_fleet.cmd_init_keys(self.cfg, kdir_rec, force=False)
            self.assertFalse(prev_rec.exists())
            self.assertEqual({p.name: p.read_bytes() for p in sorted(kdir_rec.iterdir())}, snap_rec)

            # Incomplete non-empty out_dir + valid prev_rec -> MUST refuse and preserve BOTH!
            os.rename(kdir_rec, prev_rec)
            kdir_rec.mkdir(mode=0o700)
            (kdir_rec / "partial.tmp").write_text("partial", encoding="utf-8")
            with self.assertRaisesRegex(ds_fleet.FleetError, "ambiguous recovery state"):
                ds_fleet.cmd_init_keys(self.cfg, kdir_rec, force=True)
            self.assertTrue(prev_rec.is_dir())
            self.assertEqual({p.name: p.read_bytes() for p in sorted(prev_rec.iterdir())}, snap_rec)

        # 4. v3-R3-H5: 3-ring fleet with 1 healthy sibling (ring-b) and 1 malformed registered sibling (ring-c:
        #    missing/invalid last_worker_instance_id, invalid reg_gen, or wrong expected_hosts) MUST FAIL!
        with tempfile.TemporaryDirectory() as td:
            multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
            ring_c_block = """
[[rings]]
id = "ring-c"
topology = "tp4-switched"
profile = "tp4-strict-decode-reuse"
bind_host = "198.51.100.31"
port = 8000
allow_remote_bind = true
max_slots = 32
max_body_mib = 384
model_name = "deepseek-v4.1-flash"
model_aliases = ["deepseek-flash"]
pack_dir = "/srv/models/ds41-pack"
tokenizer_path = "/srv/models/ds41-pack/tokenizer.json"
nvme_kv_root = "/var/cache/ds41-nvme-kv"
nvme_kv_gib = 128
nvme_kv_min_free_gib = 32
api_key_file = "/etc/ds41-fleet/secrets/ring-c.api-key"
admin_sock = "/run/ds41-fleet/ring-c.admin.sock"
maint_file = "/run/ds41-fleet/ring-c.MAINT"
verbs = "rocep1s0f0:5,roceP2p1s0f0:5"
roce_port = 29610

[rings.vision]
mode = "builtin"

[rings.rdp]
enabled = false

[[rings.nodes]]
rank = 0
ssh = "ds41@198.51.100.31"
roce_ip = "203.0.113.31"
load_key = "c1"

[[rings.nodes]]
rank = 1
ssh = "ds41@198.51.100.32"
roce_ip = "203.0.113.32"
load_key = "c2"

[[rings.nodes]]
rank = 2
ssh = "ds41@198.51.100.33"
roce_ip = "203.0.113.33"
load_key = "c3"

[[rings.nodes]]
rank = 3
ssh = "ds41@198.51.100.34"
roce_ip = "203.0.113.34"
load_key = "c4"
"""
            cfg3 = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "three_r4.toml", multi_txt + ring_c_block), self.reg)
            for s3_lbl, s3_mut, s3_pat in (
                ("missing_instance_id", lambda w: w.__setitem__("last_worker_instance_id", None), "missing valid 32-hex last_worker_instance_id"),
                ("bad_reg_gen_neg", lambda w: w.__setitem__("reg_gen", -1), "missing valid positive reg_gen"),
                ("bad_reg_gen_zero", lambda w: w.__setitem__("reg_gen", 0), "missing valid positive reg_gen"),
                ("wrong_expected_hosts", lambda w: w.__setitem__("expected_hosts", ["c1", "c2", "c3", "wrong"]), "expected_hosts="),
                ("wrong_url", lambda w: w.__setitem__("url", "http://198.51.100.99:8000"), "url="),
                ("url_with_userinfo", lambda w: w.__setitem__("url", "http://user@198.51.100.31:8000"), "invalid or != expected"),
                ("url_with_path_query", lambda w: w.__setitem__("url", "http://198.51.100.31:8000/extra?q=1"), "invalid or != expected"),
                ("url_missing_port", lambda w: w.__setitem__("url", "http://198.51.100.31"), "invalid or != expected"),
                ("url_trailing_qmark", lambda w: w.__setitem__("url", "http://198.51.100.31:8000?"), "invalid or != expected"),
                ("url_trailing_hash", lambda w: w.__setitem__("url", "http://198.51.100.31:8000#"), "invalid or != expected"),
                ("url_nonnumeric_port", lambda w: w.__setitem__("url", "http://198.51.100.31:abc"), "invalid or != expected"),
                ("url_port_overflow", lambda w: w.__setitem__("url", "http://198.51.100.31:99999"), "invalid or != expected"),
                ("url_port_zero", lambda w: w.__setitem__("url", "http://198.51.100.31:0"), "invalid or != expected"),
                ("url_https_scheme", lambda w: w.__setitem__("url", "https://198.51.100.31:8000"), "invalid or != expected"),
            ):
                def _three_ring_bad_sib(ssh: str, req: dict[str, Any], fn: Any = s3_mut) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a", cfg_override=cfg3)
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        for w in d["router"]["workers"]["workers"]:
                            if w["id"] == "ring-c":
                                fn(w)
                        fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-3r4", "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True, "coverage_verified": True, "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                        d["router"]["safety_store"]["active_stop_fences"] = [
                            {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}
                        ]
                    return d

                r_3s = ds_fleet.cmd_verify(
                    cfg3, self.reg, FakeRunner(_three_ring_bad_sib),
                    ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-3r4",
                )
                self.assertFalse(r_3s["ok"], s3_lbl)
                self.assertTrue(any(s3_pat in f for f in r_3s["failures"]), (s3_lbl, r_3s["failures"]))

    def test_redesign_v3_r5_subset_recovery_empty_backup_post_fsync_pub_verified_retire_render_race_and_inpool_url(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)

            # 1. v3-R4-H1: Recovery MUST reject incomplete subset key generation (missing router keys on a router-enabled
            #    fleet) AND wrong dir/manifest permissions, preserving the complete backup prev_dir untouched!
            kdir_sub = tdir / "keys-subset"
            ds_fleet.cmd_init_keys(self.cfg, kdir_sub)
            snap_complete = {p.name: p.read_bytes() for p in sorted(kdir_sub.iterdir())}
            prev_sub = tdir / ".keys-subset.ds41-keys-prev"
            os.rename(kdir_sub, prev_sub)

            kdir_sub.mkdir(mode=0o700)
            os.chmod(kdir_sub, 0o700)
            lane_b = b"subset-only-lane-key\n"
            (kdir_sub / "lane.api-key").write_bytes(lane_b)
            os.chmod(kdir_sub / "lane.api-key", 0o600)
            lane_sha = hashlib.sha256(lane_b).hexdigest()
            sub_manifest = {
                "schema_version": 1,
                "keys_bundle_marker": ds_fleet._KEYS_BUNDLE_MARKER,
                "fleet": self.cfg["fleet"]["name"],
                "files": {"lane.api-key": {"sha256": lane_sha, "sha256_16": lane_sha[:16], "mode": "0600"}},
            }
            (kdir_sub / "keys-manifest.json").write_text(json.dumps(sub_manifest), encoding="utf-8")
            os.chmod(kdir_sub / "keys-manifest.json", 0o600)

            for force_flag in (False, True):
                with self.assertRaisesRegex(ds_fleet.FleetError, "ambiguous recovery state"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_sub, force=force_flag)
                self.assertTrue(prev_sub.is_dir())
                self.assertEqual({p.name: p.read_bytes() for p in sorted(prev_sub.iterdir())}, snap_complete)

            # Wrong permissions (0755 dir OR 0644 manifest) on otherwise-complete out_dir MUST NOT retire prev_dir!
            kdir_perm = tdir / "keys-badperm"
            ds_fleet.cmd_init_keys(self.cfg, kdir_perm)
            prev_perm = tdir / ".keys-badperm.ds41-keys-prev"
            shutil.copytree(kdir_perm, prev_perm)
            os.chmod(prev_perm, 0o700)
            for p in prev_perm.iterdir():
                os.chmod(p, 0o600)
            os.chmod(kdir_perm, 0o755)
            with self.assertRaisesRegex(ds_fleet.FleetError, "ambiguous recovery state"):
                ds_fleet.cmd_init_keys(self.cfg, kdir_perm, force=True)
            self.assertTrue(prev_perm.is_dir())
            os.chmod(kdir_perm, 0o700)
            os.chmod(kdir_perm / "keys-manifest.json", 0o644)
            with self.assertRaisesRegex(ds_fleet.FleetError, "ambiguous recovery state"):
                ds_fleet.cmd_init_keys(self.cfg, kdir_perm, force=True)
            self.assertTrue(prev_perm.is_dir())

            # 2. v3-R4-M1: Interrupted fallback where out_dir is complete & verified and prev_dir is EMPTY (originally-empty
            #    destination displaced during fallback) MUST cleanly retire empty prev_dir and unblock recovery!
            kdir_emp = tdir / "keys-empty-prev"
            ds_fleet.cmd_init_keys(self.cfg, kdir_emp)
            snap_emp = {p.name: p.read_bytes() for p in sorted(kdir_emp.iterdir())}
            prev_emp = tdir / ".keys-empty-prev.ds41-keys-prev"
            prev_emp.mkdir(mode=0o700)
            with self.assertRaisesRegex(ds_fleet.FleetError, "--force"):
                ds_fleet.cmd_init_keys(self.cfg, kdir_emp, force=False)
            self.assertFalse(prev_emp.exists())
            self.assertEqual({p.name: p.read_bytes() for p in sorted(kdir_emp.iterdir())}, snap_emp)

            prev_emp.mkdir(mode=0o700)
            r_emp_rot = ds_fleet.cmd_init_keys(self.cfg, kdir_emp, force=True)
            self.assertTrue(r_emp_rot["ok"])
            self.assertFalse(prev_emp.exists())

            # 3. v3-R4-H2: Post-fsync substitution & modification of published out_dir right before retirement MUST fail
            #    and preserve the displaced previous generation untouched in BOTH atomic-exchange AND fallback paths!
            kdir_pub = tdir / "keys-pub-sub"
            ds_fleet.cmd_init_keys(self.cfg, kdir_pub)
            snap_pub_orig = {p.name: p.read_bytes() for p in sorted(kdir_pub.iterdir())}
            real_fsync = ds_fleet._fsync_dir

            # 3a. Atomic exchange path: substitute published out_dir during post-exchange parent fsync (call 3)
            fs_c1 = {"n": 0}
            rogue_pub = tdir / "rogue-pub-dir"
            rogue_pub.mkdir(mode=0o700)
            (rogue_pub / "rogue.txt").write_text("ROGUE_PUB", encoding="utf-8")

            def _sub_pub_exch(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    fs_c1["n"] += 1
                    if fs_c1["n"] == 1:
                        os.rename(kdir_pub, tdir / "pub-moved-aside-1")
                        os.rename(rogue_pub, kdir_pub)

            before_tmps = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-keys-")}
            with mock.patch("ds_fleet._fsync_dir", side_effect=_sub_pub_exch):
                with self.assertRaisesRegex(ds_fleet.FleetError, "published keys directory was replaced"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_pub, force=True)
            self.assertGreaterEqual(fs_c1["n"], 1)
            new_tmps = [x for x in tdir.iterdir() if x.name.startswith(".ds41-keys-") and x.name not in before_tmps]
            self.assertEqual(len(new_tmps), 1, new_tmps)
            self.assertEqual({p.name: p.read_bytes() for p in sorted(new_tmps[0].iterdir())}, snap_pub_orig)

            # 3b. Atomic exchange path: modify file in published out_dir during post-exchange parent fsync (tdir call 1)
            kdir_pub_mod = tdir / "keys-pub-mod"
            ds_fleet.cmd_init_keys(self.cfg, kdir_pub_mod)
            snap_mod_orig = {p.name: p.read_bytes() for p in sorted(kdir_pub_mod.iterdir())}
            fs_c2 = {"n": 0}

            def _mod_pub_exch(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    fs_c2["n"] += 1
                    if fs_c2["n"] == 1:
                        (kdir_pub_mod / "lane.api-key").write_text("tampered-post-fsync\n", encoding="utf-8")

            before_tmps2 = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-keys-")}
            with mock.patch("ds_fleet._fsync_dir", side_effect=_mod_pub_exch):
                with self.assertRaisesRegex(ds_fleet.FleetError, "SHA-256 mismatch"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_pub_mod, force=True)
            self.assertGreaterEqual(fs_c2["n"], 1)
            new_tmps2 = [x for x in tdir.iterdir() if x.name.startswith(".ds41-keys-") and x.name not in before_tmps2]
            self.assertEqual(len(new_tmps2), 1, new_tmps2)
            self.assertEqual({p.name: p.read_bytes() for p in sorted(new_tmps2[0].iterdir())}, snap_mod_orig)

            # 3c. Fallback path (ENOSYS): substitute published out_dir during post-publish parent fsync (tdir call 2)
            kdir_fb = tdir / "keys-pub-fb"
            ds_fleet.cmd_init_keys(self.cfg, kdir_fb)
            snap_fb_orig = {p.name: p.read_bytes() for p in sorted(kdir_fb.iterdir())}
            prev_fb = tdir / ".keys-pub-fb.ds41-keys-prev"
            rogue_fb = tdir / "rogue-pub-fb"
            rogue_fb.mkdir(mode=0o700)
            fs_c3 = {"n": 0}

            def _sub_pub_fb(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    fs_c3["n"] += 1
                    # tdir Call 1 = parent after displace, tdir Call 2 = parent after publish!
                    if fs_c3["n"] == 2:
                        os.rename(kdir_fb, tdir / "pub-moved-aside-fb")
                        os.rename(rogue_fb, kdir_fb)

            with mock.patch("ds_fleet._atomic_exchange_dirs", return_value=False), \
                 mock.patch("ds_fleet._fsync_dir", side_effect=_sub_pub_fb):
                with self.assertRaisesRegex(ds_fleet.FleetError, "published keys directory was replaced"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_fb, force=True)
            self.assertGreaterEqual(fs_c3["n"], 2)
            self.assertTrue(prev_fb.is_dir())
            self.assertEqual({p.name: p.read_bytes() for p in sorted(prev_fb.iterdir())}, snap_fb_orig)

            # 4. v3-R4-H3: Content-verified key retirement preserves replaced files under recognized names (all-or-nothing!),
            #    and staging cleanup NEVER deletes unowned '.tmp.' dotfiles!
            kdir_rep = tdir / "keys-retire-rep"
            ds_fleet.cmd_init_keys(self.cfg, kdir_rep)
            snap_rep_lane = (kdir_rep / "lane.api-key").read_bytes()
            fs_c4 = {"n": 0}
            rep_tmp: list[pathlib.Path] = []
            before_tmps3 = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-keys-")}

            def _tamper_retiring_key(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    fs_c4["n"] += 1
                    if fs_c4["n"] == 1:
                        tmps = [x for x in tdir.iterdir() if x.name.startswith(".ds41-keys-") and x.name not in before_tmps3]
                        if tmps:
                            (tmps[0] / "router-cp-keys").write_text("USER_REPLACED_SECRET_DATA\n", encoding="utf-8")
                            rep_tmp.append(tmps[0])

            with mock.patch("ds_fleet._fsync_dir", side_effect=_tamper_retiring_key):
                with self.assertRaisesRegex(ds_fleet.FleetError, "modified/replaced file"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_rep, force=True)
            self.assertEqual(len(rep_tmp), 1)
            # BOTH the replaced router-cp-keys AND the unmodified lane.api-key survived (all-or-nothing pre-check)!
            self.assertEqual((rep_tmp[0] / "router-cp-keys").read_text(encoding="utf-8"), "USER_REPLACED_SECRET_DATA\n")
            self.assertEqual((rep_tmp[0] / "lane.api-key").read_bytes(), snap_rep_lane)

            # Unowned '.tmp.' dotfile dropped into staging dir before staging failure MUST survive _safe_cleanup_own_stage_dir!
            kdir_unown = tdir / "keys-stage-unowned"
            unowned_stage: list[pathlib.Path] = []

            def _drop_unowned_tmp_and_fail(stage_dir: pathlib.Path, *a: Any, **kw: Any) -> None:
                (stage_dir / ".user.tmp.keep").write_text("UNOWNED_DOT_TMP", encoding="utf-8")
                unowned_stage.append(stage_dir)
                raise ds_fleet.FleetError("forced_stage_abort")

            with mock.patch("ds_fleet._verify_staged_keys_dir", side_effect=_drop_unowned_tmp_and_fail):
                with self.assertRaisesRegex(ds_fleet.FleetError, "forced_stage_abort"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_unown)
            self.assertEqual(len(unowned_stage), 1)
            self.assertEqual((unowned_stage[0] / ".user.tmp.keep").read_text(encoding="utf-8"), "UNOWNED_DOT_TMP")

            # 5. v3-R4-H6: cmd_render non-recursive dir_fd + SHA256SUMS retirement preserves late dropped files,
            #    modified displaced files, displaced generation on post-fsync out_dir substitution, and unowned staging files!
            rdir1 = tdir / "render-late-drop"
            ds_fleet.cmd_render(self.cfg, self.reg, rdir1, release_id="v1.0.0", safety_store_id="a" * 32)
            r_man_orig = (rdir1 / "manifest.json").read_bytes()
            before_r1 = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-render-")}
            r_fs1 = {"n": 0}
            r_baks1: list[pathlib.Path] = []

            def _render_drop_in_bak(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    r_fs1["n"] += 1
                    # Call 1 on parent tdir = right after atomic exchange, before post-fsync check & _safe_retire_bundle_dir!
                    if r_fs1["n"] == 1:
                        baks = [x for x in tdir.iterdir() if x.name.startswith(".ds41-render-") and x.name not in before_r1]
                        if baks:
                            (baks[0] / "hosts" / "late_user_note.txt").write_text("KEEP_RENDER_DROP", encoding="utf-8")
                            r_baks1.append(baks[0])

            with mock.patch("ds_fleet._fsync_dir", side_effect=_render_drop_in_bak):
                with self.assertRaisesRegex(ds_fleet.FleetError, "unexpected entry"):
                    ds_fleet.cmd_render(self.cfg, self.reg, rdir1, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertGreaterEqual(r_fs1["n"], 1)
            self.assertEqual(len(r_baks1), 1)
            self.assertEqual((r_baks1[0] / "hosts" / "late_user_note.txt").read_text(encoding="utf-8"), "KEEP_RENDER_DROP")
            self.assertEqual((r_baks1[0] / "manifest.json").read_bytes(), r_man_orig)

            # 5b. Modified file inside displaced dir during post-publish fsync -> ALL displaced files preserved!
            rdir2 = tdir / "render-mod-bak"
            ds_fleet.cmd_render(self.cfg, self.reg, rdir2, release_id="v1.0.0", safety_store_id="a" * 32)
            r_sums_orig = (rdir2 / "SHA256SUMS").read_bytes()
            before_r2 = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-render-")}
            r_fs2 = {"n": 0}
            r_baks2: list[pathlib.Path] = []
            r_mod_rel = "hosts/198.51.100.11/host-credit.env"

            def _render_mod_bak(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    r_fs2["n"] += 1
                    if r_fs2["n"] == 1:
                        baks = [x for x in tdir.iterdir() if x.name.startswith(".ds41-render-") and x.name not in before_r2]
                        if baks:
                            (baks[0] / r_mod_rel).write_text("# user replaced file\n", encoding="utf-8")
                            r_baks2.append(baks[0])

            with mock.patch("ds_fleet._fsync_dir", side_effect=_render_mod_bak):
                with self.assertRaisesRegex(ds_fleet.FleetError, "modified/replaced file"):
                    ds_fleet.cmd_render(self.cfg, self.reg, rdir2, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertGreaterEqual(r_fs2["n"], 1)
            self.assertEqual(len(r_baks2), 1)
            self.assertEqual((r_baks2[0] / r_mod_rel).read_text(encoding="utf-8"), "# user replaced file\n")
            self.assertEqual((r_baks2[0] / "SHA256SUMS").read_bytes(), r_sums_orig)

            # 5c. Post-fsync substitution of published render out_dir -> preserves displaced generation untouched!
            rdir3 = tdir / "render-pub-sub"
            ds_fleet.cmd_render(self.cfg, self.reg, rdir3, release_id="v1.0.0", safety_store_id="a" * 32)
            r_man3_orig = (rdir3 / "manifest.json").read_bytes()
            before_r3 = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-render-")}
            rogue_rpub = tdir / "rogue-render-pub"
            rogue_rpub.mkdir()
            r_fs3 = {"n": 0}

            def _render_sub_pub(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    r_fs3["n"] += 1
                    if r_fs3["n"] == 1:
                        os.rename(rdir3, tdir / "rpub-moved-aside")
                        os.rename(rogue_rpub, rdir3)

            with mock.patch("ds_fleet._fsync_dir", side_effect=_render_sub_pub):
                with self.assertRaisesRegex(ds_fleet.FleetError, "published bundle directory was replaced"):
                    ds_fleet.cmd_render(self.cfg, self.reg, rdir3, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertGreaterEqual(r_fs3["n"], 1)
            r_baks3 = [x for x in tdir.iterdir() if x.name.startswith(".ds41-render-") and x.name not in before_r3]
            self.assertEqual(len(r_baks3), 1)
            self.assertEqual((r_baks3[0] / "manifest.json").read_bytes(), r_man3_orig)

            # 5d. Unowned file in render staging dir survives _safe_cleanup_own_render_stage_dir!
            rdir4 = tdir / "render-stage-unowned"
            r_stage_seen: list[pathlib.Path] = []
            real_verify_rb = ds_fleet.verify_rendered_bundle

            def _render_drop_unowned_and_fail(p: pathlib.Path) -> dict[str, Any]:
                real_verify_rb(p)
                (p / "unowned_keep.txt").write_text("KEEP_STAGE_RENDER", encoding="utf-8")
                r_stage_seen.append(p)
                raise ds_fleet.FleetError("forced_render_stage_abort")

            with mock.patch("ds_fleet.verify_rendered_bundle", side_effect=_render_drop_unowned_and_fail):
                with self.assertRaisesRegex(ds_fleet.FleetError, "forced_render_stage_abort"):
                    ds_fleet.cmd_render(self.cfg, self.reg, rdir4, release_id="v1.0.0", safety_store_id="a" * 32)
            self.assertEqual(len(r_stage_seen), 1)
            self.assertEqual((r_stage_seen[0] / "unowned_keep.txt").read_text(encoding="utf-8"), "KEEP_STAGE_RENDER")

        # 6. v3-R4-M2: In-pool ring-a validation MUST also reject reg_gen == 0 and malformed URL shapes!
        for ip_lbl, ip_mut, ip_pat in (
            ("inpool_reg_gen_zero", lambda w: w.__setitem__("reg_gen", 0), "missing valid positive reg_gen"),
            ("inpool_url_userinfo", lambda w: w.__setitem__("url", "http://user@198.51.100.11:8000"), "invalid or != expected"),
            ("inpool_url_path_query", lambda w: w.__setitem__("url", "http://198.51.100.11:8000/v1?x=1"), "invalid or != expected"),
            ("inpool_url_no_port", lambda w: w.__setitem__("url", "http://198.51.100.11"), "invalid or != expected"),
            ("inpool_url_trailing_qmark", lambda w: w.__setitem__("url", "http://198.51.100.11:8000?"), "invalid or != expected"),
            ("inpool_url_trailing_hash", lambda w: w.__setitem__("url", "http://198.51.100.11:8000#"), "invalid or != expected"),
            ("inpool_url_nonnumeric_port", lambda w: w.__setitem__("url", "http://198.51.100.11:abc"), "invalid or != expected"),
            ("inpool_url_port_overflow", lambda w: w.__setitem__("url", "http://198.51.100.11:99999"), "invalid or != expected"),
            ("inpool_url_https_scheme", lambda w: w.__setitem__("url", "https://198.51.100.11:8000"), "invalid or != expected"),
        ):
            def _bad_inpool_w(ssh: str, req: dict[str, Any], fn: Any = ip_mut) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    for w in d["router"]["workers"]["workers"]:
                        if w["id"] == "ring-a":
                            fn(w)
                return d

            r_ip = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_bad_inpool_w), ring_id="ring-a")
            self.assertFalse(r_ip["ok"], ip_lbl)
            self.assertTrue(any(ip_pat in f for f in r_ip["failures"]), (ip_lbl, r_ip["failures"]))

        # 7. v3-R4-H4: Compile and execute embedded Python runbook snippets in docs/deployment.md under BOTH
        #    normal python3 and python3 -O when the merged production deployment runbook is present!
        dep_doc_path = DEPLOY_DIR.parent / "docs" / "deployment.md"
        if dep_doc_path.is_file():
            dep_txt = dep_doc_path.read_text(encoding="utf-8")
            if 'PINNED_ID="$(python3 -c' in dep_txt:
                m_pin = re.search(r"PINNED_ID=\"\$\(python3 -c '\n(.*?)\n' \"\$INIT_JSON\"", dep_txt, re.S)
                self.assertIsNotNone(m_pin, "PINNED_ID python3 snippet missing from docs/deployment.md")
                assert m_pin is not None
                pin_code = m_pin.group(1)
                compile(pin_code, str(dep_doc_path), "exec")
                good_id = "0123456789abcdef0123456789abcdef"
                good_op = "init-v100-test-op"
                good_init = json.dumps({"safety_store_id": good_id, "store_init_op_id": good_op})
                good_insp = json.dumps({"safety_store_id": good_id, "store_init_op_id": good_op})
                bad_id = json.dumps({"safety_store_id": "fedcba9876543210fedcba9876543210", "store_init_op_id": good_op})
                bad_op = json.dumps({"safety_store_id": good_id, "store_init_op_id": "init-v100-other"})
                for py_flags in ([], ["-O"]):
                    p_ok = subprocess.run(
                        [sys.executable, *py_flags, "-c", pin_code, good_init, good_insp, good_op],
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertEqual(p_ok.returncode, 0, (py_flags, p_ok.stderr))
                    self.assertEqual(p_ok.stdout.strip(), good_id)
                    p_bid = subprocess.run(
                        [sys.executable, *py_flags, "-c", pin_code, good_init, bad_id, good_op],
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertNotEqual(p_bid.returncode, 0, py_flags)
                    self.assertIn("safety_store_id mismatch", p_bid.stderr)
                    p_bop = subprocess.run(
                        [sys.executable, *py_flags, "-c", pin_code, good_init, bad_op, good_op],
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertNotEqual(p_bop.returncode, 0, py_flags)
                    self.assertIn("store_init_op_id mismatch", p_bop.stderr)

                m_ex = re.search(r"SAFETY_STORE_ID=\"\$\(.*?python3 -c '([^']+)'", dep_txt, re.S)
                self.assertIsNotNone(m_ex, "SAFETY_STORE_ID python3 snippet missing from docs/deployment.md")
                assert m_ex is not None
                ex_code = m_ex.group(1)
                compile(ex_code, str(dep_doc_path), "exec")
                p_ex_ok = subprocess.run(
                    [sys.executable, "-O", "-c", ex_code],
                    input=f"/opt/bin/deepseek-router --require-existing-safety-store-id {good_id}\n",
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(p_ex_ok.returncode, 0, p_ex_ok.stderr)
                self.assertEqual(p_ex_ok.stdout.strip(), good_id)
                p_ex_bad = subprocess.run(
                    [sys.executable, "-O", "-c", ex_code],
                    input="/opt/bin/deepseek-router --state-path /var/lib/deepseek-router/router-state.db\n",
                    capture_output=True, text=True, timeout=10,
                )
                self.assertNotEqual(p_ex_bad.returncode, 0)

    def test_redesign_v3_r6_exact_pub_inventory_consistent_bundle_sub_missing_retire_empty_prev_and_fstat_ownership(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            real_fsync = ds_fleet._fsync_dir

            # 1. v3-R5-H1: Extra file OR symlink introduced into published out_dir during post-fsync window MUST fail
            #    exact-inventory verification AND preserve displaced previous generation in BOTH exchange & fallback paths!
            for is_fallback in (False, True):
                for kind in ("extra_file", "extra_symlink"):
                    kdir = tdir / f"keys-extra-{int(is_fallback)}-{kind}"
                    ds_fleet.cmd_init_keys(self.cfg, kdir)
                    snap_orig = {p.name: p.read_bytes() for p in sorted(kdir.iterdir())}
                    prev_p = tdir / f".{kdir.name}.ds41-keys-prev"
                    before_tmps = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-keys-")}
                    fs_c = {"n": 0}
                    trigger_n = 2 if is_fallback else 1

                    def _inject_extra(p: pathlib.Path, c: dict[str, int] = fs_c, tn: int = trigger_n, kd: pathlib.Path = kdir, k: str = kind) -> None:
                        real_fsync(p)
                        if p == tdir:
                            c["n"] += 1
                            if c["n"] == tn:
                                if k == "extra_file":
                                    (kd / "rogue.txt").write_text("EXTRA", encoding="utf-8")
                                else:
                                    (kd / "rogue.lnk").symlink_to(tdir)

                    patches = [mock.patch("ds_fleet._fsync_dir", side_effect=_inject_extra)]
                    if is_fallback:
                        patches.append(mock.patch("ds_fleet._atomic_exchange_dirs", return_value=False))
                    with patches[0]:
                        if is_fallback:
                            with patches[1]:
                                with self.assertRaisesRegex(ds_fleet.FleetError, "inventory mismatch"):
                                    ds_fleet.cmd_init_keys(self.cfg, kdir, force=True)
                        else:
                            with self.assertRaisesRegex(ds_fleet.FleetError, "inventory mismatch"):
                                ds_fleet.cmd_init_keys(self.cfg, kdir, force=True)
                    if is_fallback:
                        self.assertTrue(prev_p.is_dir(), (is_fallback, kind))
                        self.assertEqual({p.name: p.read_bytes() for p in sorted(prev_p.iterdir())}, snap_orig)
                    else:
                        new_tmps = [x for x in tdir.iterdir() if x.name.startswith(".ds41-keys-") and x.name not in before_tmps]
                        self.assertEqual(len(new_tmps), 1, (is_fallback, kind, new_tmps))
                        self.assertEqual({p.name: p.read_bytes() for p in sorted(new_tmps[0].iterdir())}, snap_orig)

            # 2. v3-R5-H2: Replacing a rendered file AND updating SHA256SUMS inside published out_dir to stay internally
            #    consistent (OR emptying SHA256SUMS) MUST FAIL exact in-memory verification and preserve displaced dir!
            rdir_c = tdir / "render-consistent-tamper"
            ds_fleet.cmd_render(self.cfg, self.reg, rdir_c, release_id="v1.0.0", safety_store_id="a" * 32)
            r_orig_man = (rdir_c / "manifest.json").read_bytes()
            before_rc = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-render-")}
            r_fs_c = {"n": 0}

            def _tamper_consistent_bundle(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    r_fs_c["n"] += 1
                    if r_fs_c["n"] == 1:
                        target_rel = "hosts/198.51.100.11/host-credit.env"
                        new_body = b"# silently rewritten worker config\n"
                        (rdir_c / target_rel).write_bytes(new_body)
                        new_dig = hashlib.sha256(new_body).hexdigest()
                        lines = []
                        for ln in (rdir_c / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
                            if ln.endswith(f"  {target_rel}"):
                                lines.append(f"{new_dig}  {target_rel}")
                            else:
                                lines.append(ln)
                        (rdir_c / "SHA256SUMS").write_text("\n".join(lines) + "\n", encoding="utf-8")

            with mock.patch("ds_fleet._fsync_dir", side_effect=_tamper_consistent_bundle):
                with self.assertRaisesRegex(ds_fleet.FleetError, "SHA256SUMS bytes mismatch"):
                    ds_fleet.cmd_render(self.cfg, self.reg, rdir_c, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertGreaterEqual(r_fs_c["n"], 1)
            baks_c = [x for x in tdir.iterdir() if x.name.startswith(".ds41-render-") and x.name not in before_rc]
            self.assertEqual(len(baks_c), 1)
            self.assertEqual((baks_c[0] / "manifest.json").read_bytes(), r_orig_man)

            # Empty SHA256SUMS with all files removed MUST be rejected by verify_rendered_bundle!
            empty_sums_dir = tdir / "empty-sums-bundle"
            empty_sums_dir.mkdir()
            (empty_sums_dir / "SHA256SUMS").write_text("", encoding="utf-8")
            with self.assertRaisesRegex(ds_fleet.FleetError, "empty or missing manifest.json"):
                ds_fleet.verify_rendered_bundle(empty_sums_dir)

            # 3. v3-R5-M1: Missing late-sorting file in displaced dir MUST fail pre-walk BEFORE unlinking ANY earlier file!
            rdir_m = tdir / "render-missing-late"
            ds_fleet.cmd_render(self.cfg, self.reg, rdir_m, release_id="v1.0.0", safety_store_id="a" * 32)
            # Capture EVERY remaining file under hosts/ before tampering
            hosts_files_before = sorted(
                p.relative_to(rdir_m).as_posix() for p in (rdir_m / "hosts").rglob("*") if p.is_file()
            )
            self.assertGreater(len(hosts_files_before), 5)
            before_rm = {x.name for x in tdir.iterdir() if x.name.startswith(".ds41-render-")}
            # Delete a late-sorting file inside displaced dir during post-publish fsync (sorts AFTER hosts/!)
            r_fs_m = {"n": 0}
            baks_m_seen: list[pathlib.Path] = []

            def _delete_late_file_in_bak(p: pathlib.Path) -> None:
                real_fsync(p)
                if p == tdir:
                    r_fs_m["n"] += 1
                    if r_fs_m["n"] == 1:
                        baks = [x for x in tdir.iterdir() if x.name.startswith(".ds41-render-") and x.name not in before_rm]
                        if baks:
                            # Remove the lexicographically LAST file in hosts/ while keeping manifest.json valid!
                            last_rel = hosts_files_before[-1]
                            (baks[0] / last_rel).unlink()
                            baks_m_seen.append(baks[0])

            with mock.patch("ds_fleet._fsync_dir", side_effect=_delete_late_file_in_bak):
                with self.assertRaisesRegex(ds_fleet.FleetError, "missing SHA256SUMS entry"):
                    ds_fleet.cmd_render(self.cfg, self.reg, rdir_m, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertGreaterEqual(r_fs_m["n"], 1)
            self.assertEqual(len(baks_m_seen), 1)
            # EVERY single remaining earlier-sorting file in backup_dir MUST survive untouched!
            for rel_keep in hosts_files_before[:-1]:
                self.assertTrue((baks_m_seen[0] / rel_keep).is_file(), f"earlier file {rel_keep} was deleted!")
            self.assertTrue((baks_m_seen[0] / "manifest.json").is_file())
            self.assertTrue((baks_m_seen[0] / "SHA256SUMS").is_file())

            # 4. v3-R5-M2: Interrupted fallback immediately after displacing an originally-empty destination
            #    (out_dir absent, prev_dir empty) MUST recover cleanly on BOTH force=False AND force=True!
            for force_flag in (False, True):
                kdir_ep = tdir / f"keys-absent-empty-prev-{int(force_flag)}"
                prev_ep = tdir / f".{kdir_ep.name}.ds41-keys-prev"
                prev_ep.mkdir(mode=0o700)
                self.assertFalse(kdir_ep.exists())
                res_ep = ds_fleet.cmd_init_keys(self.cfg, kdir_ep, force=force_flag)
                self.assertTrue(res_ep["ok"], force_flag)
                self.assertFalse(prev_ep.exists())
                self.assertTrue((kdir_ep / "lane.api-key").is_file())
                self.assertTrue((kdir_ep / "keys-manifest.json").is_file())

            # Also: both out_dir empty AND prev_dir empty -> recovers cleanly!
            kdir_both_e = tdir / "keys-both-empty"
            prev_both_e = tdir / ".keys-both-empty.ds41-keys-prev"
            kdir_both_e.mkdir(mode=0o700)
            prev_both_e.mkdir(mode=0o700)
            res_be = ds_fleet.cmd_init_keys(self.cfg, kdir_both_e, force=False)
            self.assertTrue(res_be["ok"])
            self.assertFalse(prev_both_e.exists())

            # 5. v3-R5-M3: Replacement of a generated file immediately after os.replace inside _write_file_secure_with_id
            #    MUST fail closed AND cleanup MUST NOT delete the replacement file (BOTH init-keys & render)!
            real_replace = os.replace
            replaced_key_path: list[pathlib.Path] = []
            did_rep_k = {"done": False}

            def _swap_after_key_write(src: Any, dst: Any) -> None:
                real_replace(src, dst)
                dp = pathlib.Path(dst)
                if not did_rep_k["done"] and dp.name == "lane.api-key" and ".ds41-keys-" in str(dp.parent):
                    did_rep_k["done"] = True
                    dp.unlink()
                    dp.write_text("USER_REPLACEMENT_KEY_FILE\n", encoding="utf-8")
                    replaced_key_path.append(dp)

            kdir_wrep = tdir / "keys-write-replace"
            with mock.patch("ds_fleet.os.replace", side_effect=_swap_after_key_write):
                with self.assertRaisesRegex(ds_fleet.FleetError, "replaced concurrently during write"):
                    ds_fleet.cmd_init_keys(self.cfg, kdir_wrep)
            self.assertEqual(len(replaced_key_path), 1)
            self.assertEqual(replaced_key_path[0].read_text(encoding="utf-8"), "USER_REPLACEMENT_KEY_FILE\n")

            replaced_ren_path: list[pathlib.Path] = []
            did_rep_r = {"done": False}

            def _swap_after_render_write(src: Any, dst: Any) -> None:
                real_replace(src, dst)
                dp = pathlib.Path(dst)
                if not did_rep_r["done"] and dp.name == "host-credit.env" and ".ds41-render-" in str(dp):
                    did_rep_r["done"] = True
                    dp.unlink()
                    dp.write_text("# USER_REPLACEMENT_RENDER_FILE\n", encoding="utf-8")
                    replaced_ren_path.append(dp)

            rdir_wrep = tdir / "render-write-replace"
            with mock.patch("ds_fleet.os.replace", side_effect=_swap_after_render_write):
                with self.assertRaisesRegex(ds_fleet.FleetError, "replaced concurrently during write"):
                    ds_fleet.cmd_render(self.cfg, self.reg, rdir_wrep, release_id="v1.0.0", safety_store_id="a" * 32)
            self.assertEqual(len(replaced_ren_path), 1)
            self.assertEqual(replaced_ren_path[0].read_text(encoding="utf-8"), "# USER_REPLACEMENT_RENDER_FILE\n")

    def test_redesign_v3_r7_first_pub_keys_verify_strict_fence_pending_endpoints_and_scoped_ipv6(self) -> None:
        # 1. v3-R6-H3: First-time key publication (initially absent out_dir) MUST run post-fsync descriptor-pinned
        #    verification and detect extra file, digest modification, mode drift, and dir substitution!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            real_fsync = ds_fleet._fsync_dir
            for fp_lbl, fp_mut, fp_pat in (
                ("extra_file", lambda kd: (kd / "extra.txt").write_text("EXTRA", encoding="utf-8"), "inventory mismatch"),
                ("digest_tamper", lambda kd: (kd / "lane.api-key").write_text("tampered\n", encoding="utf-8"), "SHA-256 mismatch"),
                ("mode_drift", lambda kd: os.chmod(kd / "lane.api-key", 0o644), "regular/0600 audit"),
                (
                    "dir_sub",
                    lambda kd: (
                        os.rename(kd, tdir / f"{kd.name}-moved"),
                        kd.mkdir(mode=0o700),
                    ),
                    "identity mismatch",
                ),
            ):
                kdir_fp = tdir / f"keys-firstpub-{fp_lbl}"
                self.assertFalse(kdir_fp.exists())
                fs_fp = {"n": 0}

                def _mutate_first_pub(p: pathlib.Path, c: dict[str, int] = fs_fp, kd: pathlib.Path = kdir_fp, fn: Any = fp_mut) -> None:
                    real_fsync(p)
                    if p == tdir:
                        c["n"] += 1
                        # Call 1 on parent tdir = right after os.rename(tmp_dir, out_dir)!
                        if c["n"] == 1:
                            fn(kd)

                with mock.patch("ds_fleet._fsync_dir", side_effect=_mutate_first_pub):
                    with self.assertRaisesRegex(ds_fleet.FleetError, fp_pat, msg=fp_lbl):
                        ds_fleet.cmd_init_keys(self.cfg, kdir_fp)
                self.assertGreaterEqual(fs_fp["n"], 1, fp_lbl)

        # 2. v3-R6-H4 + M1: Off-pool verification MUST strictly validate live fence endpoints, durable fence endpoints,
        #    and pending_add_endpoints (rejecting /path, query, out-of-range port, AND scoped IPv6) BEFORE any rank probes!
        def _off_pool_base_r7(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
            if "router" in d:
                d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                fa = {
                    "worker_id": "ring-a",
                    "endpoint": "http://198.51.100.11:8000",
                    "op_id": "sf-r7",
                    "fence_gen": 2,
                    "auth_mode": "coverage_verified",
                    "removal_committed": True,
                    "coverage_verified": True,
                    "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                d["router"]["safety_store"]["active_stop_fences"] = [
                    {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}
                ]
            return d

        for ep_lbl, ep_mut, ep_pat in (
            (
                "live_fence_path",
                lambda d: d["router"]["workers"]["endpoint_stop_fences"][0].__setitem__("endpoint", "http://198.51.100.11:8000/path"),
                "malformed endpoint",
            ),
            (
                "live_fence_port_overflow",
                lambda d: d["router"]["workers"]["endpoint_stop_fences"][0].__setitem__("endpoint", "http://198.51.100.11:99999"),
                "malformed endpoint",
            ),
            (
                "live_fence_scoped_ipv6",
                lambda d: d["router"]["workers"]["endpoint_stop_fences"][0].__setitem__("endpoint", "http://[::ffff:198.51.100.11%eth0]:8000"),
                "malformed endpoint",
            ),
            (
                "durable_fence_path",
                lambda d: d["router"]["safety_store"]["active_stop_fences"][0].__setitem__("endpoint", "http://198.51.100.11:8000/path"),
                "malformed endpoint",
            ),
            (
                "durable_fence_port_overflow",
                lambda d: d["router"]["safety_store"]["active_stop_fences"][0].__setitem__("endpoint", "http://198.51.100.11:99999"),
                "malformed endpoint",
            ),
            (
                "durable_fence_scoped_ipv6",
                lambda d: d["router"]["safety_store"]["active_stop_fences"][0].__setitem__("endpoint", "http://[::ffff:198.51.100.11%eth0]:8000"),
                "malformed endpoint",
            ),
            (
                "pending_add_port_overflow",
                lambda d: d["router"]["workers"].__setitem__("pending_add_endpoints", ["http://198.51.100.11:99999"]),
                "pending_add_endpoints contains malformed endpoint",
            ),
            (
                "pending_add_path",
                lambda d: d["router"]["workers"].__setitem__("pending_add_endpoints", ["http://198.51.100.11:8000/extra"]),
                "pending_add_endpoints contains malformed endpoint",
            ),
            (
                "pending_add_scoped_ipv6",
                lambda d: d["router"]["workers"].__setitem__("pending_add_endpoints", ["http://[::ffff:198.51.100.11%eth0]:8000"]),
                "pending_add_endpoints contains malformed endpoint",
            ),
        ):
            def _bad_ep_runner(ssh: str, req: dict[str, Any], fn: Any = ep_mut) -> dict[str, Any]:
                d = _off_pool_base_r7(ssh, req)
                if "router" in d:
                    fn(d)
                return d

            fr = FakeRunner(_bad_ep_runner)
            res_ep = ds_fleet.cmd_verify(
                self.cfg, self.reg, fr,
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-r7",
            )
            self.assertFalse(res_ep["ok"], ep_lbl)
            self.assertTrue(any(ep_pat in f for f in res_ep["failures"]), (ep_lbl, res_ep["failures"]))
            # Structured failure MUST abort BEFORE issuing ANY rank probes!
            rank_calls = [ssh for ssh, _ in fr.calls if "198.51.100.10" not in ssh]
            self.assertEqual(rank_calls, [], (ep_lbl, rank_calls))

        # 3. v3-R6-M1: Scoped IPv6 literals MUST be rejected in bind_host/data_host/admin_host config validation AND
        #    in-pool / sibling worker URLs!
        multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            for idx, (old_s, new_s) in enumerate((
                ('bind_host = "198.51.100.11"', 'bind_host = "fe80::1%eth0"'),
                ('bind_host = "198.51.100.11"', 'bind_host = "::ffff:198.51.100.11%eth0"'),
                ('data_host = "0.0.0.0"', 'data_host = "fe80::1%eth0"'),
                ('admin_host = "127.0.0.1"', 'admin_host = "::1%lo0"'),
            )):
                bad_sc = multi_txt.replace(old_s, new_s, 1)
                self.assertNotEqual(bad_sc, multi_txt)
                with self.assertRaisesRegex(ds_fleet.FleetError, "scoped IPv6"):
                    ds_fleet.load_and_validate_config(_write_toml(tdir, f"scoped_{idx}.toml", bad_sc), self.reg)

        for sc_lbl, sc_url in (
            ("inpool_scoped_v4mapped", "http://[::ffff:198.51.100.11%eth0]:8000"),
            ("inpool_scoped_native", "http://[fe80::1%eth0]:8000"),
        ):
            def _sc_inpool(ssh: str, req: dict[str, Any], u: str = sc_url) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    for w in d["router"]["workers"]["workers"]:
                        if w["id"] == "ring-a":
                            w["url"] = u
                return d

            r_sci = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_sc_inpool), ring_id="ring-a")
            self.assertFalse(r_sci["ok"], sc_lbl)
            self.assertTrue(any("invalid or != expected" in f for f in r_sci["failures"]), (sc_lbl, r_sci["failures"]))

    def test_redesign_v3_r8_remote_probe_no_endpoint_truncation_and_runbook_guard_consistency(self) -> None:
        # 1. v3-R7-M2: Execute the ACTUAL _REMOTE_PROBE_PY sanitizer on >256-char zero-padded-port URLs ending at
        #    character 256 followed by `?secret=CANARY_TRUNC_999` across live fence, durable fence, pending_add_endpoints,
        #    and workers[].url — MUST NOT truncate to a valid URL, MUST NOT leak the canary, MUST fail cmd_verify cleanly,
        #    and MUST issue ZERO rank probes!
        canary_q = "CANARY_TRUNC_999"
        base_prefix = "http://198.51.100.11:"
        pad_zeros = "0" * (256 - len(base_prefix) - len("8000"))
        overlen_url = f"{base_prefix}{pad_zeros}8000?secret={canary_q}"
        self.assertEqual(len(overlen_url[:256]), 256)
        self.assertEqual(overlen_url[:256], f"{base_prefix}{pad_zeros}8000")

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            state_db = tdir / "router-state.db"
            state_db.write_bytes(b"sqlite")

            def _run_real_probe(w_doc: dict[str, Any], ss_doc: dict[str, Any]) -> dict[str, Any]:
                f_dr = tdir / "dr_trunc.py"
                f_dr.write_text(f"import json\nprint(json.dumps({w_doc!r}))\n", encoding="utf-8")
                f_rb = tdir / "rb_trunc.py"
                f_rb.write_text(
                    "#!/usr/bin/env python3\nimport json, sys\n"
                    f"print(json.dumps({ss_doc!r}))\n",
                    encoding="utf-8",
                )
                os.chmod(f_rb, 0o755)
                proc = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "verify", "units": [], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "dr_admin": str(f_dr), "router_bin": str(f_rb),
                            "cp_keys": str(tdir / "no-cp"), "client_keys": str(tdir / "no-ck"),
                            "state_path": str(state_db),
                            "workers_env_file": str(tdir / "no-wenv"),
                            "host_credit_env_file": str(tdir / "no-hc"),
                            "lane_key_env": str(tdir / "no-lk"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertNotIn(canary_q, proc.stdout + proc.stderr)
                return json.loads(proc.stdout)["router"]

            base_w_off = {
                "router_run_id": "run-r8", "draining": False, "ephemeral_state": False,
                "safety_store_persistent": True, "safety_store_dirty": False, "clean_shutdown_allowed": True,
                "safety_store_id": self.ssid, "admit_generation": 1, "inventory_epoch": 2,
                "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0, "in_flight_admin_writes": 0,
                "allowed_worker_urls": ["http://198.51.100.11:8000", "http://198.51.100.21:8000"],
                "pending_delete_workers": [], "pending_add_ids": [], "pending_add_endpoints": [],
                "unsettled_worker_writes": [], "quarantined_startup_workers": [],
                "endpoint_stop_fences": [{
                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-r8",
                    "fence_gen": 2, "removal_committed": True, "coverage_verified": True,
                    "auth_mode": "coverage_verified", "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }],
                "workers": [{
                    "id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 1, "committed_reg_epoch": 1, "state": "healthy",
                    "eligible": True, "routable_cold": True, "last_worker_instance_id": "b" * 32,
                    "expected_hosts": ["b1", "b2", "b3", "b4"],
                    "models": ["deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"],
                }],
            }
            base_ss_off = {
                "db_exists": True, "safety_store_persistent": True, "safety_store_id": self.ssid,
                "resolved_db_path": str(state_db), "active_run": 1, "store_lock_uncontested": False,
                "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
                "pending_admit_records": [],
                "records": [{
                    "worker_id": "ring-b", "url": "http://198.51.100.21:8000",
                    "committed_registered": True, "committed_reg_epoch": 1, "coverage_rev": 1,
                    "pending_admit_op": None, "pending_admit_run_id": None,
                }],
                "active_stop_fences": [{
                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-r8",
                    "fence_gen": 2, "removal_committed": True, "coverage_verified": True,
                    "auth_mode": "coverage_verified", "active": True,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }],
            }

            for trunc_lbl, mut_w, mut_ss, exp_pat in (
                (
                    "live_fence_overlength",
                    lambda w: w["endpoint_stop_fences"][0].__setitem__("endpoint", overlen_url),
                    lambda s: None,
                    "malformed endpoint",
                ),
                (
                    "durable_fence_overlength",
                    lambda w: None,
                    lambda s: s["active_stop_fences"][0].__setitem__("endpoint", overlen_url),
                    "malformed endpoint",
                ),
                (
                    "pending_add_overlength",
                    lambda w: w.__setitem__("pending_add_endpoints", [overlen_url]),
                    lambda s: None,
                    "pending_add_endpoints contains malformed endpoint",
                ),
                (
                    "sibling_url_overlength",
                    lambda w: w["workers"][0].__setitem__("url", overlen_url),
                    lambda s: None,
                    "invalid or != expected",
                ),
            ):
                w_in = json.loads(json.dumps(base_w_off))
                s_in = json.loads(json.dumps(base_ss_off))
                mut_w(w_in)
                mut_ss(s_in)
                proj_r = _run_real_probe(w_in, s_in)
                self.assertIn(f"<overlength_endpoint_len_{len(overlen_url)}>", json.dumps(proj_r), trunc_lbl)

                def _feed_proj(ssh: str, req: dict[str, Any], pr: dict[str, Any] = proj_r) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [
                            w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"
                        ]
                        d["router"]["workers"]["endpoint_stop_fences"] = pr["workers"]["endpoint_stop_fences"]
                        d["router"]["workers"]["pending_add_endpoints"] = pr["workers"]["pending_add_endpoints"]
                        if trunc_lbl == "sibling_url_overlength":
                            d["router"]["workers"]["workers"][0]["url"] = pr["workers"]["workers"][0]["url"]
                        d["router"]["safety_store"]["active_stop_fences"] = pr["safety_store"]["active_stop_fences"]
                    return d

                fr_tr = FakeRunner(_feed_proj)
                res_tr = ds_fleet.cmd_verify(
                    self.cfg, self.reg, fr_tr,
                    ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-r8",
                )
                self.assertFalse(res_tr["ok"], trunc_lbl)
                self.assertTrue(any(exp_pat in f for f in res_tr["failures"]), (trunc_lbl, res_tr["failures"]))
                rank_calls = [ssh for ssh, _ in fr_tr.calls if "198.51.100.10" not in ssh]
                self.assertEqual(rank_calls, [], (trunc_lbl, rank_calls))

    def test_redesign_v3_r9_multi_ring_also_excluded_guard_endpoints_and_b2_runbook(self) -> None:
        # 1. v3-R8-H3: Case 0 multi-ring progressive recovery with --also-excluded-ring:
        #    (a) 2-ring fleet where BOTH ring-a AND ring-b have committed maintenance stop fences (zero survivors,
        #        --bootstrap-empty unit, empty WORKERS_JSON=[], 503 empty-pool /readiness) MUST PASS!
        def _two_ring_both_fenced(
            ssh: str,
            req: dict[str, Any],
            *,
            ring_b_registered: bool = False,
            ring_b_missing_fence: bool = False,
            ring_b_unsettled: bool = False,
        ) -> dict[str, Any]:
            d = self._verify_ok_handler(ssh, req)
            if "router" in d:
                _, w_empty = ds_fleet.build_router_workers(self.cfg, bootstrap_empty=True)
                d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(w_empty, separators=(",", ":"))
                want_be_unit = ds_fleet.render_router_systemd_unit(self.cfg, bootstrap_empty=True, safety_store_id=self.ssid)
                d["router"]["startup_membership"]["fragment_sha256"] = hashlib.sha256(want_be_unit.encode("utf-8")).hexdigest()
                d["router"]["startup_membership"]["has_bootstrap_empty_arg"] = True
                d["router"]["readiness"] = {"status": 503, "body": {"status": "not_ready", "draining": False, "eligible": 0, "total": 0}}
                if not ring_b_registered:
                    d["router"]["workers"]["workers"] = []
                else:
                    d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] == "ring-b"]
                for _c0_rec in d["router"]["safety_store"]["records"]:
                    if _c0_rec.get("worker_id") == "ring-a":
                        _c0_rec["committed_registered"] = False
                    elif _c0_rec.get("worker_id") == "ring-b":
                        _c0_rec["committed_registered"] = bool(ring_b_registered)
                fa = {
                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-a-case0",
                    "fence_gen": 2, "auth_mode": "maintenance_force_lease", "removal_committed": True,
                    "coverage_verified": False, "clearing_by": None,"auth_source": "allow_maintenance_drain", "auth_drain_owner": "ops-maint", "auth_drain_gen": 2, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                fb = {
                    "worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000", "op_id": "sf-b-case0",
                    "fence_gen": 3, "auth_mode": "maintenance_force_lease", "removal_committed": True,
                    "coverage_verified": False, "clearing_by": None,"auth_source": "allow_maintenance_drain", "auth_drain_owner": "ops-maint", "auth_drain_gen": 2, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                }
                fences_l = [fa] if ring_b_missing_fence else [fa, fb]
                d["router"]["workers"]["endpoint_stop_fences"] = fences_l
                d["router"]["safety_store"]["active_stop_fences"] = [
                    {**{k: v for k, v in f.items() if k != "clearing_by"}, "active": True} for f in fences_l
                ]
                if ring_b_unsettled:
                    d["router"]["workers"]["unsettled_worker_writes"] = [{
                        "kind": "pending_fence_op", "worker_id": "ring-b",
                        "url": "http://198.51.100.21:8000", "reason": "unresolved_finalize_stop_fence",
                    }]
            return d

        r_both_ok = ds_fleet.cmd_verify(
            self.cfg, self.reg, FakeRunner(_two_ring_both_fenced),
            ring_id="ring-a", off_pool=True, also_excluded_rings=["ring-b"],
            expected_stop_fence_op_id="sf-a-case0", allow_maintenance_fence=True,
            expected_safety_store_id=self.ssid,
        )
        self.assertTrue(r_both_ok["ok"], r_both_ok["failures"])

        # CLI --also-excluded-ring works end-to-end too!
        cli_out, cli_err = io.StringIO(), io.StringIO()
        with redirect_stdout(cli_out), redirect_stderr(cli_err):
            rc_cli_ex = ds_fleet.main(
                [
                    "--config", str(DEPLOY_DIR / "multi-ring.toml.example"),
                    "verify", "--ring", "ring-a", "--off-pool",
                    "--also-excluded-ring", "ring-b",
                    "--expected-stop-fence-op-id", "sf-a-case0",
                    "--allow-maintenance-fence",
                    "--expected-safety-store-id", self.ssid,
                ],
                runner=FakeRunner(_two_ring_both_fenced),
            )
        self.assertEqual(rc_cli_ex, 0, cli_err.getvalue() + cli_out.getvalue())

        # Negative guards on --also-excluded-ring: still registered, missing fence, unsettled writes -> ALL FAIL!
        for neg_lbl, kw_neg, pat_neg in (
            ("also_excl_still_registered", {"ring_b_registered": True}, "--also-excluded-ring 'ring-b' is still registered"),
            ("also_excl_missing_fence", {"ring_b_missing_fence": True}, "--also-excluded-ring 'ring-b' expected 1 active committed stop fence"),
            ("also_excl_unsettled", {"ring_b_unsettled": True}, "--also-excluded-ring 'ring-b' has unresolved unsettled_worker_writes"),
        ):
            r_neg = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(lambda s, q, kw=kw_neg: _two_ring_both_fenced(s, q, **kw)),
                ring_id="ring-a", off_pool=True, also_excluded_rings=["ring-b"],
                expected_stop_fence_op_id="sf-a-case0", allow_maintenance_fence=True,
                expected_safety_store_id=self.ssid,
            )
            self.assertFalse(r_neg["ok"], neg_lbl)
            self.assertTrue(any(pat_neg in f for f in r_neg["failures"]), (neg_lbl, r_neg["failures"]))

        # Invalid --also-excluded-ring flags fail cleanly
        with self.assertRaisesRegex(ds_fleet.FleetError, "requires --off-pool"):
            ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_two_ring_both_fenced), ring_id="ring-a", also_excluded_rings=["ring-b"])
        with self.assertRaisesRegex(ds_fleet.FleetError, "duplicates --ring"):
            ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_two_ring_both_fenced), ring_id="ring-a", off_pool=True, also_excluded_rings=["ring-a"])

        # (b) 3-ring fleet with ring-a & ring-b both excluded and ring-c surviving (ordinary unit + 200 ready + live sibling ring-c)!
        with tempfile.TemporaryDirectory() as td:
            multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
            ring_c_blk = """
[[rings]]
id = "ring-c"
topology = "tp4-switched"
profile = "tp4-strict-decode-reuse"
bind_host = "198.51.100.31"
port = 8000
allow_remote_bind = true
max_slots = 32
max_body_mib = 384
model_name = "deepseek-v4.1-flash"
model_aliases = ["deepseek-flash"]
pack_dir = "/srv/models/ds41-pack"
tokenizer_path = "/srv/models/ds41-pack/tokenizer.json"
nvme_kv_root = "/var/cache/ds41-nvme-kv"
nvme_kv_gib = 128
nvme_kv_min_free_gib = 32
api_key_file = "/etc/ds41-fleet/secrets/ring-c.api-key"
admin_sock = "/run/ds41-fleet/ring-c.admin.sock"
maint_file = "/run/ds41-fleet/ring-c.MAINT"
verbs = "rocep1s0f0:5,roceP2p1s0f0:5"
roce_port = 29610

[rings.vision]
mode = "builtin"

[rings.rdp]
enabled = false

[[rings.nodes]]
rank = 0
ssh = "ds41@198.51.100.31"
roce_ip = "203.0.113.31"
load_key = "c1"

[[rings.nodes]]
rank = 1
ssh = "ds41@198.51.100.32"
roce_ip = "203.0.113.32"
load_key = "c2"

[[rings.nodes]]
rank = 2
ssh = "ds41@198.51.100.33"
roce_ip = "203.0.113.33"
load_key = "c3"

[[rings.nodes]]
rank = 3
ssh = "ds41@198.51.100.34"
roce_ip = "203.0.113.34"
load_key = "c4"
"""
            cfg3 = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td), "three_r9.toml", multi_txt + ring_c_blk), self.reg)

            def _three_ring_two_fenced(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, cfg_override=cfg3)
                if "router" in d:
                    _, w_c_only = ds_fleet.build_router_workers(cfg3, exclude_rings={"ring-a", "ring-b"})
                    d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(w_c_only, separators=(",", ":"))
                    d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] == "ring-c"]
                    for _r3_rec in d["router"]["safety_store"]["records"]:
                        if _r3_rec.get("worker_id") in ("ring-a", "ring-b"):
                            _r3_rec["committed_registered"] = False
                    fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-3a", "fence_gen": 2, "auth_mode": "coverage_verified", "removal_committed": True, "coverage_verified": True, "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                    fb = {"worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000", "op_id": "sf-3b", "fence_gen": 3, "auth_mode": "coverage_verified", "removal_committed": True, "coverage_verified": True, "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                    d["router"]["workers"]["endpoint_stop_fences"] = [fa, fb]
                    d["router"]["safety_store"]["active_stop_fences"] = [
                        {**{k: v for k, v in f.items() if k != "clearing_by"}, "active": True} for f in (fa, fb)
                    ]
                return d

            r_3ok = ds_fleet.cmd_verify(
                cfg3, self.reg, FakeRunner(_three_ring_two_fenced),
                ring_id="ring-a", off_pool=True, also_excluded_rings=["ring-b"],
                expected_stop_fence_op_id="sf-3a",
            )
            self.assertTrue(r_3ok["ok"], r_3ok["failures"])

        # 2. v3-R8-M2: Different-ID records with >256-char zero-padded-port endpoints projected by the ACTUAL
        #    _REMOTE_PROBE_PY across quarantined_startup_workers, unsettled_worker_writes, and pending_admit_records
        #    MUST be rejected BEFORE target matching and BEFORE issuing ANY rank probes!
        base_pfx = "http://198.51.100.11:"
        pad_z = "0" * (260 - len(base_pfx) - len("8000"))
        overlen_g = f"{base_pfx}{pad_z}8000"
        self.assertEqual(len(overlen_g), 260)

        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            sdb = tdir / "state.db"
            sdb.write_bytes(b"sqlite")
            for g_lbl, g_field, g_in_ss, g_pat in (
                ("quarantined_diff_id_overlen", "quarantined_startup_workers", False, "quarantined_startup_workers contains malformed"),
                ("unsettled_diff_id_overlen", "unsettled_worker_writes", False, "unsettled_worker_writes contains malformed"),
                ("pending_admit_diff_id_overlen", "pending_admit_records", True, "pending_admit_records contains malformed"),
            ):
                w_raw = {
                    "router_run_id": "run-r9", "draining": False, "ephemeral_state": False,
                    "safety_store_persistent": True, "safety_store_dirty": False, "clean_shutdown_allowed": True,
                    "safety_store_id": self.ssid, "admit_generation": 1, "inventory_epoch": 2,
                    "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0, "in_flight_admin_writes": 0,
                    "allowed_worker_urls": ["http://198.51.100.11:8000", "http://198.51.100.21:8000"],
                    "pending_delete_workers": [], "pending_add_ids": [], "pending_add_endpoints": [],
                    "unsettled_worker_writes": [], "quarantined_startup_workers": [],
                    "endpoint_stop_fences": [{
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-r9",
                        "fence_gen": 2, "removal_committed": True, "coverage_verified": True,
                        "auth_mode": "coverage_verified", "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }],
                    "workers": [{
                        "id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 1, "committed_reg_epoch": 1, "state": "healthy",
                        "eligible": True, "routable_cold": True, "last_worker_instance_id": "b" * 32,
                        "expected_hosts": ["b1", "b2", "b3", "b4"],
                        "models": ["deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"],
                    }],
                }
                ss_raw = {
                    "db_exists": True, "safety_store_persistent": True, "safety_store_id": self.ssid,
                    "resolved_db_path": str(sdb), "active_run": 1, "store_lock_uncontested": False,
                    "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
                    "pending_admit_records": [],
                    "records": [{
                        "worker_id": "ring-b", "url": "http://198.51.100.21:8000",
                        "committed_registered": True, "committed_reg_epoch": 1, "coverage_rev": 1,
                        "pending_admit_op": None, "pending_admit_run_id": None,
                    }],
                    "active_stop_fences": [{
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-r9",
                        "fence_gen": 2, "removal_committed": True, "coverage_verified": True,
                        "auth_mode": "coverage_verified", "active": True,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }],
                }
                diff_id_rec = {"worker_id": "other-ring-alias", "url": overlen_g, "endpoint": overlen_g, "kind": "worker_state", "reason": "safety_uncommitted"}
                if g_in_ss:
                    ss_raw[g_field] = [diff_id_rec]
                else:
                    w_raw[g_field] = [diff_id_rec]

                f_dr = tdir / f"dr_{g_lbl}.py"
                f_dr.write_text(f"import json\nprint(json.dumps({w_raw!r}))\n", encoding="utf-8")
                f_rb = tdir / f"rb_{g_lbl}.py"
                f_rb.write_text(f"#!/usr/bin/env python3\nimport json\nprint(json.dumps({ss_raw!r}))\n", encoding="utf-8")
                os.chmod(f_rb, 0o755)
                proc = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "verify", "units": [], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "dr_admin": str(f_dr), "router_bin": str(f_rb),
                            "cp_keys": str(tdir / "no-cp"), "client_keys": str(tdir / "no-ck"),
                            "state_path": str(sdb), "workers_env_file": str(tdir / "no-wenv"),
                            "host_credit_env_file": str(tdir / "no-hc"), "lane_key_env": str(tdir / "no-lk"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                proj_g = json.loads(proc.stdout)["router"]

                def _feed_g(ssh: str, req: dict[str, Any], pr: dict[str, Any] = proj_g) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        d["router"]["workers"]["endpoint_stop_fences"] = pr["workers"]["endpoint_stop_fences"]
                        d["router"]["workers"]["quarantined_startup_workers"] = pr["workers"]["quarantined_startup_workers"]
                        d["router"]["workers"]["unsettled_worker_writes"] = pr["workers"]["unsettled_worker_writes"]
                        d["router"]["safety_store"]["active_stop_fences"] = pr["safety_store"]["active_stop_fences"]
                        d["router"]["safety_store"]["pending_admit_records"] = pr["safety_store"]["pending_admit_records"]
                    return d

                fr_g = FakeRunner(_feed_g)
                res_g = ds_fleet.cmd_verify(
                    self.cfg, self.reg, fr_g,
                    ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-r9",
                )
                self.assertFalse(res_g["ok"], g_lbl)
                self.assertTrue(any(g_pat in f for f in res_g["failures"]), (g_lbl, res_g["failures"]))
                rank_calls = [ssh for ssh, _ in fr_g.calls if "198.51.100.10" not in ssh]
                self.assertEqual(rank_calls, [], (g_lbl, rank_calls))

    def test_redesign_v3_r10_endpoint_aliases_missing_null_guards_malformed_pending_add_nested_fsync_and_runbook_flows(self) -> None:
        """v3-R9 fixes:
        1. R9-H5: Different-ID canonical endpoint aliases in live /workers.workers rejected for BOTH --ring AND
           --also-excluded-ring with ZERO rank probes!
        2. R9-M1: Absent, null, and conflicting (endpoint != url) guard endpoints rejected through ACTUAL
           _REMOTE_PROBE_PY across quarantined_startup_workers, pending_admit_records, endpoint_stop_fences,
           active_stop_fences, and scoped unsettled_worker_writes; legitimate retired_worker_gate_uncommitted
           (url=None + worker_id) allowed vs unscoped admin_write_in_flight rejected; ZERO rank probes!
        3. R9-M2: Multi-ring --also-excluded-ring with malformed pending_add_ids returns structured failure
           (NO UnboundLocalError traceback!) and ZERO rank probes!
        4. R9-M3: cmd_render fsyncs EVERY nested staging directory bottom-up and propagates nested dir EIO
           BEFORE displacing or retiring an existing valid bundle!
        5. R9-H2, R9-H3, R9-M4: Section-scoped runbook checks on docs/recovery.md & docs/deployment.md covering
           complete 3-prong Case 0 predicate (incl. live-vs-disk disagreement), Case 0 drain-lease reuse across
           Path 0/B + undrain under external traffic hold before Path C, and progressive REMAINING_EXCLUDED_RINGS
           startup membership restoration (both zero-survivor and partial-survivor transitions)!
        """
        import copy as _copy

        # 1. R9-H5: Canonical endpoint aliases in /workers.workers for BOTH --ring AND --also-excluded-ring
        #    AND 2. R9-M2: Malformed pending_add_ids on multi-ring --also-excluded-ring (NO UnboundLocalError!)
        with tempfile.TemporaryDirectory() as td3:
            multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
            ring_c_blk = """
[[rings]]
id = "ring-c"
topology = "tp4-switched"
profile = "tp4-strict-decode-reuse"
bind_host = "198.51.100.31"
port = 8000
allow_remote_bind = true
max_slots = 32
max_body_mib = 384
model_name = "deepseek-v4.1-flash"
model_aliases = ["deepseek-flash"]
pack_dir = "/srv/models/ds41-pack"
tokenizer_path = "/srv/models/ds41-pack/tokenizer.json"
nvme_kv_root = "/var/cache/ds41-nvme-kv"
nvme_kv_gib = 128
nvme_kv_min_free_gib = 32
api_key_file = "/etc/ds41-fleet/secrets/ring-c.api-key"
admin_sock = "/run/ds41-fleet/ring-c.admin.sock"
maint_file = "/run/ds41-fleet/ring-c.MAINT"
verbs = "rocep1s0f0:5,roceP2p1s0f0:5"
roce_port = 29610

[rings.vision]
mode = "builtin"

[[rings.nodes]]
rank = 0
ssh = "ds41@198.51.100.31"
roce_ip = "203.0.113.31"
load_key = "c1"

[[rings.nodes]]
rank = 1
ssh = "ds41@198.51.100.32"
roce_ip = "203.0.113.32"
load_key = "c2"

[[rings.nodes]]
rank = 2
ssh = "ds41@198.51.100.33"
roce_ip = "203.0.113.33"
load_key = "c3"

[[rings.nodes]]
rank = 3
ssh = "ds41@198.51.100.34"
roce_ip = "203.0.113.34"
load_key = "c4"
"""
            cfg3 = ds_fleet.load_and_validate_config(_write_toml(pathlib.Path(td3), "three_r10.toml", multi_txt + ring_c_blk), self.reg)

            def make_3ring_base(
                alias_on: str | None = None,
                malformed_pending_add_ids: bool = False,
            ) -> Any:
                def h(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, cfg_override=cfg3)
                    if "router" in d:
                        _, w_c_only = ds_fleet.build_router_workers(cfg3, exclude_rings={"ring-a", "ring-b"})
                        d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(w_c_only, separators=(",", ":"))
                        live_ws = [w for w in d["router"]["workers"]["workers"] if w["id"] == "ring-c"]
                        w_c = live_ws[0]
                        if alias_on == "ring-a":
                            live_ws.append({**w_c, "id": "rogue-alias-a", "url": "http://198.51.100.11:8000"})
                        elif alias_on == "ring-b":
                            live_ws.append({**w_c, "id": "rogue-alias-b", "url": "http://198.51.100.21:8000"})
                        fa = {
                            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000",
                            "op_id": "sf-a-r10", "fence_gen": 2, "removal_committed": True,
                            "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                        }
                        fb = {
                            "worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000",
                            "op_id": "sf-b-r10", "fence_gen": 3, "removal_committed": True,
                            "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                        }
                        d["router"]["workers"]["workers"] = live_ws
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa, fb]
                        if malformed_pending_add_ids:
                            d["router"]["workers"]["pending_add_ids"] = "malformed-not-a-list"
                            d["router"]["workers"]["pending_add_endpoints"] = []
                        d["router"]["safety_store"]["active_stop_fences"] = [
                            {**{k: v for k, v in f.items() if k != "clearing_by"}, "active": True} for f in (fa, fb)
                        ]
                    return d
                return h

            for al_lbl, al_target, want_pat in (
                ("target_alias", "ring-a", "--off-pool ring 'ring-a' endpoint 'http://198.51.100.11:8000' is still registered in /workers under alias worker_id(s) ['<unconfigured_id_sha16:"),
                ("also_excl_alias", "ring-b", "--also-excluded-ring 'ring-b' endpoint 'http://198.51.100.21:8000' is still registered in /workers under alias worker_id(s) ['<unconfigured_id_sha16:"),
            ):
                fr_al = FakeRunner(make_3ring_base(alias_on=al_target))
                res_al = ds_fleet.cmd_verify(
                    cfg3, self.reg, fr_al,
                    ring_id="ring-a", off_pool=True, also_excluded_rings=["ring-b"],
                    expected_stop_fence_op_id="sf-a-r10",
                )
                self.assertFalse(res_al["ok"], al_lbl)
                self.assertTrue(any(want_pat in f for f in res_al["failures"]), (al_lbl, res_al["failures"]))
                self.assertNotIn("rogue-alias-", json.dumps(res_al), al_lbl)
                rank_calls = [ssh for ssh, _ in fr_al.calls if "198.51.100.10" not in ssh]
                self.assertEqual(rank_calls, [], (al_lbl, rank_calls))

            fr_m2 = FakeRunner(make_3ring_base(malformed_pending_add_ids=True))
            res_m2 = ds_fleet.cmd_verify(
                cfg3, self.reg, fr_m2,
                ring_id="ring-a", off_pool=True, also_excluded_rings=["ring-b"],
                expected_stop_fence_op_id="sf-a-r10",
            )
            self.assertFalse(res_m2["ok"])
            self.assertTrue(any("missing or malformed pending_add_ids" in f for f in res_m2["failures"]), res_m2["failures"])
            self.assertEqual([ssh for ssh, _ in fr_m2.calls if "198.51.100.10" not in ssh], [])

        # 3. R9-M1: Missing, null, and conflicting guard endpoints routed through ACTUAL _REMOTE_PROBE_PY!
        with tempfile.TemporaryDirectory() as td_m1:
            tdir_m1 = pathlib.Path(td_m1)
            sdb_m1 = tdir_m1 / "state.db"
            sdb_m1.write_bytes(b"sqlite")

            for g_lbl, mut_w, mut_ss, want_ok, want_pat in (
                (
                    "quarantine_missing_url",
                    {"quarantined_startup_workers": [{"worker_id": "other-x", "committed_reg_epoch": 1}]},
                    {}, False, "/workers.quarantined_startup_workers entry missing required non-null url/endpoint",
                ),
                (
                    "quarantine_null_url",
                    {"quarantined_startup_workers": [{"worker_id": "other-x", "url": None}]},
                    {}, False, "/workers.quarantined_startup_workers contains explicit null url",
                ),
                (
                    "quarantine_conflicting_ep_url",
                    {"quarantined_startup_workers": [{"worker_id": "other-x", "url": "http://198.51.100.88:8000", "endpoint": "http://198.51.100.89:8000"}]},
                    {}, False, "contains conflicting endpoint=",
                ),
                (
                    "pending_admit_missing_url",
                    {},
                    {"pending_admit_records": [{"worker_id": "other-x", "pending_admit_op": "ad-1"}]},
                    False, "--inspect-safety-store pending_admit_records entry missing required non-null url/endpoint",
                ),
                (
                    "pending_admit_null_url",
                    {},
                    {"pending_admit_records": [{"worker_id": "other-x", "url": None, "pending_admit_op": "ad-1"}]},
                    False, "--inspect-safety-store pending_admit_records contains explicit null url",
                ),
                (
                    "scoped_unsettled_missing_url",
                    {"unsettled_worker_writes": [{"kind": "pending_admit", "worker_id": "other-x", "op_id": "ad-2"}]},
                    {}, False, "/workers.unsettled_worker_writes scoped entry (kind='pending_admit') missing required non-null url/endpoint",
                ),
                (
                    "unscoped_admin_write_in_flight_rejected",
                    {"unsettled_worker_writes": [{"kind": "admin_write_in_flight", "worker_id": None, "url": None, "reason": "unscoped_admin_write"}]},
                    {}, False, "unscoped admin_write_in_flight",
                ),
                (
                    "retired_worker_gate_uncommitted_null_url_missing_wid",
                    {"unsettled_worker_writes": [{"kind": "retired_worker_gate_uncommitted", "worker_id": None, "url": None}]},
                    {}, False, "retired_worker_gate_uncommitted missing both endpoint and worker_id",
                ),
                (
                    "retired_worker_gate_uncommitted_other_wid_null_url_allowed",
                    {"unsettled_worker_writes": [{"kind": "retired_worker_gate_uncommitted", "worker_id": "unrelated-retired", "url": None, "reason": "safety_write_gate_uncommitted"}]},
                    {}, True, "",
                ),
            ):
                base_w = {
                    "router_run_id": "run-m1", "draining": False, "ephemeral_state": False,
                    "safety_store_persistent": True, "safety_store_dirty": False,
                    "clean_shutdown_allowed": True, "safety_store_id": self.ssid,
                    "admit_generation": 1, "inventory_epoch": 2,
                    "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0, "in_flight_admin_writes": 0,
                    "allowed_worker_urls": ["http://198.51.100.11:8000", "http://198.51.100.21:8000"],
                    "pending_add_ids": [], "pending_add_endpoints": [], "pending_delete_workers": [],
                    "endpoint_stop_fences": [{
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000",
                        "op_id": "sf-m1", "fence_gen": 2, "removal_committed": True,
                        "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }],
                    "unsettled_worker_writes": [], "quarantined_startup_workers": [],
                    "workers": [{
                        "id": "ring-b", "url": "http://198.51.100.21:8000",
                        "expected_hosts": ["b1", "b2", "b3", "b4"],
                        "eligible": True, "routable_cold": True, "state": "healthy", "maint": False,
                        "models": ["deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"],
                        "reg_gen": 1, "last_worker_instance_id": "b" * 32,
                    }],
                }
                base_w.update(mut_w)
                base_ss = {
                    "db_exists": True, "safety_store_persistent": True, "active_run": 1,
                    "store_lock_uncontested": False, "unclean_crash_epoch": 0,
                    "unclean_coverage_reconciled_epoch": 0, "safety_store_id": self.ssid,
                    "resolved_db_path": str(sdb_m1),
                    "active_stop_fences": [{
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000",
                        "op_id": "sf-m1", "fence_gen": 2, "removal_committed": True,
                        "coverage_verified": True, "auth_mode": "coverage_verified", "active": True,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }],
                    "pending_admit_records": [],
                }
                base_ss.update(mut_ss)
                f_dr = tdir_m1 / f"dr_{g_lbl}.py"
                f_dr.write_text(f"import json\nprint(json.dumps({base_w!r}))\n", encoding="utf-8")
                f_rb = tdir_m1 / f"rb_{g_lbl}.py"
                f_rb.write_text(f"#!/usr/bin/env python3\nimport json\nprint(json.dumps({base_ss!r}))\n", encoding="utf-8")
                os.chmod(f_rb, 0o755)
                proc = subprocess.run(
                    [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                    input=json.dumps({
                        "mode": "verify", "units": [], "symlinks": [],
                        "router": {
                            "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                            "dr_admin": str(f_dr), "router_bin": str(f_rb),
                            "cp_keys": str(tdir_m1 / "no-cp"), "client_keys": str(tdir_m1 / "no-ck"),
                            "state_path": str(sdb_m1), "workers_env_file": str(tdir_m1 / "no-wenv"),
                            "host_credit_env_file": str(tdir_m1 / "no-hc"), "lane_key_env": str(tdir_m1 / "no-lk"),
                        },
                    }),
                    capture_output=True, text=True, timeout=15,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr)
                proj = json.loads(proc.stdout)["router"]

                def m1_h(ssh: str, req: dict[str, Any], pr: dict[str, Any] = proj) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        d["router"]["workers"]["endpoint_stop_fences"] = pr["workers"]["endpoint_stop_fences"]
                        d["router"]["workers"]["quarantined_startup_workers"] = pr["workers"]["quarantined_startup_workers"]
                        d["router"]["workers"]["unsettled_worker_writes"] = pr["workers"]["unsettled_worker_writes"]
                        d["router"]["safety_store"]["active_stop_fences"] = pr["safety_store"]["active_stop_fences"]
                        d["router"]["safety_store"]["pending_admit_records"] = pr["safety_store"]["pending_admit_records"]
                    return d

                fr_m1 = FakeRunner(m1_h)
                res_m1 = ds_fleet.cmd_verify(
                    self.cfg, self.reg, fr_m1,
                    ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-m1",
                )
                if want_ok:
                    self.assertTrue(res_m1["ok"], (g_lbl, res_m1["failures"]))
                else:
                    self.assertFalse(res_m1["ok"], g_lbl)
                    self.assertTrue(any(want_pat in f for f in res_m1["failures"]), (g_lbl, res_m1["failures"]))
                    self.assertEqual([ssh for ssh, _ in fr_m1.calls if "198.51.100.10" not in ssh], [], g_lbl)

        # 4. R9-M3 + v4 descriptor-pinned recursive tree fsync & listdir EIO propagation in BOTH cmd_render & cmd_init_keys!
        with tempfile.TemporaryDirectory() as td_fs:
            out_fs = pathlib.Path(td_fs) / "bundle-nested-fsync"
            ds_fleet.cmd_render(self.cfg, self.reg, out_fs, release_id="v1.0.0", safety_store_id="a" * 32)
            m_pin = json.loads((out_fs / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(m_pin.get("safety_store_id"), "a" * 32)
            self.assertEqual(m_pin.get("router_state_path"), self.cfg["router"]["state_path"])

            # 4a. Instrument descriptor-pinned _fsync_fd_strict by (st_dev, st_ino): verify nested rank0/router/systemd
            #     dir inodes are fsynced strictly BEFORE their staging root inode!
            fsynced_inodes: list[tuple[int, int]] = []
            real_fsync_fd_strict = ds_fleet._fsync_fd_strict

            def _record_fsync_fd(fd: int) -> None:
                st_d = os.fstat(fd)
                if stat.S_ISDIR(st_d.st_mode):
                    fsynced_inodes.append((st_d.st_dev, st_d.st_ino))
                real_fsync_fd_strict(fd)

            with mock.patch("ds_fleet._fsync_fd_strict", side_effect=_record_fsync_fd):
                ds_fleet.cmd_render(self.cfg, self.reg, out_fs, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            pub_root_id = (os.lstat(out_fs).st_dev, os.lstat(out_fs).st_ino)
            pub_r0_id = (
                os.lstat(out_fs / "hosts" / "198.51.100.11" / "rings" / "ring-a" / "rank0").st_dev,
                os.lstat(out_fs / "hosts" / "198.51.100.11" / "rings" / "ring-a" / "rank0").st_ino,
            )
            pub_rt_id = (
                os.lstat(out_fs / "hosts" / "198.51.100.10" / "router").st_dev,
                os.lstat(out_fs / "hosts" / "198.51.100.10" / "router").st_ino,
            )
            pub_sd_id = (
                os.lstat(out_fs / "hosts" / "198.51.100.10" / "systemd").st_dev,
                os.lstat(out_fs / "hosts" / "198.51.100.10" / "systemd").st_ino,
            )
            for nid in (pub_r0_id, pub_rt_id, pub_sd_id, pub_root_id):
                self.assertIn(nid, fsynced_inodes)
            self.assertLess(fsynced_inodes.index(pub_r0_id), fsynced_inodes.index(pub_root_id))
            self.assertLess(fsynced_inodes.index(pub_rt_id), fsynced_inodes.index(pub_root_id))
            self.assertLess(fsynced_inodes.index(pub_sd_id), fsynced_inodes.index(pub_root_id))

            # 4b. Fault-inject EIO on nested dir descriptor fsync -> MUST fail BEFORE displacing existing bundle!
            cur_valid_ino = os.lstat(out_fs).st_ino
            cur_valid_sums = (out_fs / "SHA256SUMS").read_bytes()
            nested_eio_fired = {"done": False}

            def _fail_first_nested_dir_fsync(fd: int) -> None:
                st_d = os.fstat(fd)
                if stat.S_ISDIR(st_d.st_mode) and not nested_eio_fired["done"]:
                    nested_eio_fired["done"] = True
                    raise OSError(errno.EIO, "simulated nested dir fd fsync EIO")
                real_fsync_fd_strict(fd)

            with mock.patch("ds_fleet._fsync_fd_strict", side_effect=_fail_first_nested_dir_fsync):
                with self.assertRaises(OSError) as cm_eio:
                    ds_fleet.cmd_render(self.cfg, self.reg, out_fs, release_id="v1.0.2", safety_store_id="a" * 32, force=True)
            self.assertTrue(nested_eio_fired["done"])
            self.assertEqual(cm_eio.exception.errno, errno.EIO)
            self.assertEqual(os.lstat(out_fs).st_ino, cur_valid_ino)
            self.assertEqual((out_fs / "SHA256SUMS").read_bytes(), cur_valid_sums)
            self.assertEqual([x for x in pathlib.Path(td_fs).iterdir() if ".bak." in x.name], [])

            # 4c. v4-R10-H3 + v4-R1-M5: os.listdir EIO scoped STRICTLY inside _fsync_tree_bottom_up in cmd_render
            #     (NOT triggered earlier during _verify_rendered_bundle_exact!) AND in cmd_init_keys MUST propagate
            #     and preserve previous generation untouched!
            real_listdir = os.listdir
            real_fsync_tree = ds_fleet._fsync_tree_bottom_up
            in_fsync_tree = {"active": False, "entered": False}
            ren_ld_fired = {"done": False}

            def _wrap_fsync_tree(root: pathlib.Path) -> None:
                in_fsync_tree["entered"] = True
                in_fsync_tree["active"] = True
                try:
                    return real_fsync_tree(root)
                finally:
                    in_fsync_tree["active"] = False

            def _fail_render_listdir(fd_or_p: Any) -> list[str]:
                if in_fsync_tree["active"] and isinstance(fd_or_p, int) and not ren_ld_fired["done"]:
                    res_l = real_listdir(fd_or_p)
                    if "env.conf" in res_l:
                        ren_ld_fired["done"] = True
                        raise OSError(errno.EIO, "simulated nested fsync_tree listdir EIO")
                    return res_l
                return real_listdir(fd_or_p)

            with mock.patch("ds_fleet._fsync_tree_bottom_up", side_effect=_wrap_fsync_tree), \
                 mock.patch("ds_fleet.os.listdir", side_effect=_fail_render_listdir):
                with self.assertRaises(OSError) as cm_rld:
                    ds_fleet.cmd_render(self.cfg, self.reg, out_fs, release_id="v1.0.3", safety_store_id="a" * 32, force=True)
            self.assertTrue(in_fsync_tree["entered"])
            self.assertTrue(ren_ld_fired["done"])
            self.assertEqual(cm_rld.exception.errno, errno.EIO)
            self.assertEqual(os.lstat(out_fs).st_ino, cur_valid_ino)
            self.assertEqual((out_fs / "SHA256SUMS").read_bytes(), cur_valid_sums)

            kdir_ld = pathlib.Path(td_fs) / "keys-listdir-eio"
            ds_fleet.cmd_init_keys(self.cfg, kdir_ld)
            kdir_ld_ino = os.lstat(kdir_ld).st_ino
            kdir_ld_snap = {p.name: p.read_bytes() for p in sorted(kdir_ld.iterdir())}
            key_ld_fired = {"done": False}

            def _fail_keys_listdir(fd_or_p: Any) -> list[str]:
                if isinstance(fd_or_p, int) and not key_ld_fired["done"]:
                    res_l = real_listdir(fd_or_p)
                    if "lane.api-key" in res_l and "keys-manifest.json" in res_l:
                        key_ld_fired["done"] = True
                        raise OSError(errno.EIO, "simulated keys listdir EIO")
                    return res_l
                return real_listdir(fd_or_p)

            with mock.patch("ds_fleet.os.listdir", side_effect=_fail_keys_listdir):
                with self.assertRaises(OSError) as cm_kld:
                    ds_fleet.cmd_init_keys(self.cfg, kdir_ld, force=True)
            self.assertTrue(key_ld_fired["done"])
            self.assertEqual(cm_kld.exception.errno, errno.EIO)
            self.assertEqual(os.lstat(kdir_ld).st_ino, kdir_ld_ino)
            self.assertEqual({p.name: p.read_bytes() for p in sorted(kdir_ld.iterdir())}, kdir_ld_snap)

            # 4d. Symlink inside staging tree MUST be rejected explicitly by _fsync_tree_bottom_up (never silently skipped!)
            sym_tree = pathlib.Path(td_fs) / "sym-tree"
            (sym_tree / "sub").mkdir(parents=True)
            (sym_tree / "sub" / "bad-link").symlink_to(out_fs)
            with self.assertRaisesRegex(ds_fleet.FleetError, "refusing symlink entry"):
                ds_fleet._fsync_tree_bottom_up(sym_tree)

            # 4e. v4-R1-M2 + v4-R4-M2: Absent-target no-replace publication MUST NOT overwrite a concurrent empty dir,
            #     AND forced replacement MUST use kernel atomic directory exchange (_atomic_exchange_dirs) with ZERO
            #     missing-destination crash window (swapping back on concurrent substitution, failing closed on unsupported FS)!
            real_nr_ren = ds_fleet._atomic_noreplace_rename_dir
            real_exch_ren = ds_fleet._atomic_exchange_dirs
            out_race_abs = pathlib.Path(td_fs) / "render-noreplace-absent"
            conc_abs_ino: list[int] = []

            def _inject_empty_dir_absent(src: pathlib.Path, dst: pathlib.Path) -> None:
                if dst == out_race_abs and not conc_abs_ino:
                    dst.mkdir(mode=0o755)
                    conc_abs_ino.append(os.lstat(dst).st_ino)
                return real_nr_ren(src, dst)

            with mock.patch("ds_fleet._atomic_noreplace_rename_dir", side_effect=_inject_empty_dir_absent):
                with self.assertRaisesRegex(ds_fleet.FleetError, "concurrent creation detected"):
                    ds_fleet.cmd_render(self.cfg, self.reg, out_race_abs, release_id="v1.0.0", safety_store_id="a" * 32)
            self.assertEqual(len(conc_abs_ino), 1)
            self.assertTrue(out_race_abs.is_dir())
            self.assertEqual(os.lstat(out_race_abs).st_ino, conc_abs_ino[0])
            self.assertEqual(list(out_race_abs.iterdir()), [])

            # Forced atomic exchange: normal upgrade replaces in a single atomic swap and retires displaced generation
            out_exch_frc = pathlib.Path(td_fs) / "render-exchange-force"
            ds_fleet.cmd_render(self.cfg, self.reg, out_exch_frc, release_id="v1.0.0", safety_store_id="a" * 32)
            orig_exch_ino = os.lstat(out_exch_frc).st_ino
            ds_fleet.cmd_render(self.cfg, self.reg, out_exch_frc, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertTrue(out_exch_frc.is_dir())
            self.assertNotEqual(os.lstat(out_exch_frc).st_ino, orig_exch_ino)
            self.assertEqual(json.loads((out_exch_frc / "manifest.json").read_text())["release_id"], "v1.0.1")
            self.assertEqual([x for x in pathlib.Path(td_fs).iterdir() if x.name.startswith(".render-exchange-force.")], [])

            # Forced atomic exchange: concurrent directory substitution right before exchange -> atomically swapped back!
            out_sub_frc = pathlib.Path(td_fs) / "render-exchange-sub-force"
            ds_fleet.cmd_render(self.cfg, self.reg, out_sub_frc, release_id="v1.0.0", safety_store_id="a" * 32)
            foreign_marker = "FOREIGN_DIR_PRESERVED_R4"
            swapped_once: list[int] = []

            def _sub_before_render_exch(src: pathlib.Path, dst: pathlib.Path) -> bool:
                if dst == out_sub_frc and not swapped_once:
                    old_m = out_sub_frc.parent / "old-moved-away"
                    os.rename(out_sub_frc, old_m)
                    out_sub_frc.mkdir(mode=0o755)
                    (out_sub_frc / "foreign.txt").write_text(foreign_marker, encoding="utf-8")
                    swapped_once.append(os.lstat(out_sub_frc).st_ino)
                return real_exch_ren(src, dst)

            with mock.patch("ds_fleet._atomic_exchange_dirs", side_effect=_sub_before_render_exch):
                with self.assertRaisesRegex(ds_fleet.FleetError, "replaced concurrently"):
                    ds_fleet.cmd_render(self.cfg, self.reg, out_sub_frc, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertEqual(len(swapped_once), 1)
            self.assertTrue(out_sub_frc.is_dir())
            self.assertEqual(os.lstat(out_sub_frc).st_ino, swapped_once[0])
            self.assertEqual((out_sub_frc / "foreign.txt").read_text(encoding="utf-8"), foreign_marker)

            out_unsup_nr = pathlib.Path(td_fs) / "render-noreplace-unsup"
            with mock.patch(
                "ds_fleet._atomic_noreplace_rename_dir",
                side_effect=ds_fleet.FleetError("filesystem does not support atomic no-replace directory rename"),
            ):
                with self.assertRaisesRegex(ds_fleet.FleetError, "atomic no-replace directory rename"):
                    ds_fleet.cmd_render(self.cfg, self.reg, out_unsup_nr, release_id="v1.0.0", safety_store_id="a" * 32)
            self.assertFalse(out_unsup_nr.exists())

            # R4-M2: Forced replacement on filesystem lacking atomic directory exchange MUST fail closed BEFORE touching out_dir!
            out_unsup_frc = pathlib.Path(td_fs) / "render-exchange-unsup-force"
            ds_fleet.cmd_render(self.cfg, self.reg, out_unsup_frc, release_id="v1.0.0", safety_store_id="a" * 32)
            orig_uf_ino = os.lstat(out_unsup_frc).st_ino
            orig_uf_sums = (out_unsup_frc / "SHA256SUMS").read_bytes()
            with mock.patch("ds_fleet._atomic_exchange_dirs", return_value=False):
                with self.assertRaisesRegex(ds_fleet.FleetError, "atomic directory exchange"):
                    ds_fleet.cmd_render(self.cfg, self.reg, out_unsup_frc, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertTrue(out_unsup_frc.is_dir())
            self.assertEqual(os.lstat(out_unsup_frc).st_ino, orig_uf_ino)
            self.assertEqual((out_unsup_frc / "SHA256SUMS").read_bytes(), orig_uf_sums)
            self.assertEqual([x for x in pathlib.Path(td_fs).iterdir() if x.name.startswith(".render-exchange-unsup-force.")], [])

            # R5b-M4: Mocked successful initial atomic exchange followed by False on swap-back restoration
            # (BOTH concurrent substitution path AND failed _assert_safe_render_target path) MUST report uncertain
            # publication outcome with preserved displaced path and MUST NOT delete the displaced directory!
            out_sb_fail = pathlib.Path(td_fs) / "render-exchange-swapback-false"
            ds_fleet.cmd_render(self.cfg, self.reg, out_sb_fail, release_id="v1.0.0", safety_store_id="a" * 32)
            foreign_marker_m4 = "FOREIGN_DIR_M4_PRESERVED"
            sb_calls = {"n": 0}

            def _sub_then_false_swapback(src: pathlib.Path, dst: pathlib.Path) -> bool:
                sb_calls["n"] += 1
                if sb_calls["n"] == 1:
                    os.rename(out_sb_fail, out_sb_fail.parent / "old-m4-moved-away")
                    out_sb_fail.mkdir(mode=0o755)
                    (out_sb_fail / "foreign_m4.txt").write_text(foreign_marker_m4, encoding="utf-8")
                    return real_exch_ren(src, dst)
                return False

            with mock.patch("ds_fleet._atomic_exchange_dirs", side_effect=_sub_then_false_swapback):
                with self.assertRaises(ds_fleet.FleetError) as cm_m4:
                    ds_fleet.cmd_render(self.cfg, self.reg, out_sb_fail, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertIn("publication outcome uncertain", str(cm_m4.exception))
            self.assertIn("displaced directory preserved at", str(cm_m4.exception))
            preserved_m4 = [x for x in pathlib.Path(td_fs).iterdir() if x.is_dir() and x.name.startswith(".ds41-render-")]
            self.assertEqual(len(preserved_m4), 1, preserved_m4)
            self.assertEqual((preserved_m4[0] / "foreign_m4.txt").read_text(encoding="utf-8"), foreign_marker_m4)
            shutil.rmtree(preserved_m4[0])

            out_safe_sb_fail = pathlib.Path(td_fs) / "render-exchange-safe-swapback-false"
            ds_fleet.cmd_render(self.cfg, self.reg, out_safe_sb_fail, release_id="v1.0.0", safety_store_id="a" * 32)
            orig_safe_sums = (out_safe_sb_fail / "SHA256SUMS").read_bytes()
            safe_calls = {"n": 0}
            exch_calls2 = {"n": 0}
            real_assert_safe = ds_fleet._assert_safe_render_target

            def _fail_second_safe_check(path: pathlib.Path, *, force: bool) -> None:
                safe_calls["n"] += 1
                if safe_calls["n"] == 2:
                    raise ds_fleet.FleetError("simulated displaced dir safety check failure")
                return real_assert_safe(path, force=force)

            def _ok_then_false_exch(src: pathlib.Path, dst: pathlib.Path) -> bool:
                exch_calls2["n"] += 1
                if exch_calls2["n"] == 1:
                    return real_exch_ren(src, dst)
                return False

            with mock.patch("ds_fleet._assert_safe_render_target", side_effect=_fail_second_safe_check):
                with mock.patch("ds_fleet._atomic_exchange_dirs", side_effect=_ok_then_false_exch):
                    with self.assertRaises(ds_fleet.FleetError) as cm_m4b:
                        ds_fleet.cmd_render(self.cfg, self.reg, out_safe_sb_fail, release_id="v1.0.1", safety_store_id="a" * 32, force=True)
            self.assertIn("publication outcome uncertain", str(cm_m4b.exception))
            self.assertIn("displaced directory preserved at", str(cm_m4b.exception))
            preserved_m4b = [x for x in pathlib.Path(td_fs).iterdir() if x.is_dir() and x.name.startswith(".ds41-render-")]
            self.assertEqual(len(preserved_m4b), 1, preserved_m4b)
            self.assertEqual((preserved_m4b[0] / "SHA256SUMS").read_bytes(), orig_safe_sums)
            shutil.rmtree(preserved_m4b[0])

            # v4-R2-M3: bootstrap_empty=True with a non-empty PARTIAL exclude_rings set MUST be rejected!
            with self.assertRaisesRegex(ds_fleet.FleetError, "partial --exclude-ring"):
                ds_fleet.build_router_workers(self.cfg, bootstrap_empty=True, exclude_rings={"ring-a"})
            with self.assertRaisesRegex(ds_fleet.FleetError, "partial --exclude-ring"):
                ds_fleet.cmd_render(
                    self.cfg, self.reg, pathlib.Path(td_fs) / "render-partial-bs",
                    release_id="v1.0.0", safety_store_id="a" * 32, bootstrap_empty=True, exclude_rings=["ring-a"],
                )

        # 5. v4.2 Single-Source-of-Truth Runbook Contract, VERBATIM `bash -n` (ZERO placeholder rewriting!), AND
        #    executable `python3` + `python3 -O` tests of Rule 0.3 & Step 3d Python gates (docs/recovery.md & docs/deployment.md)!
        rec_p = DEPLOY_DIR.parent / "docs" / "recovery.md"
        dep_p = DEPLOY_DIR.parent / "docs" / "deployment.md"
        self.assertTrue(rec_p.is_file(), f"missing required runbook: {rec_p}")
        self.assertTrue(dep_p.is_file(), f"missing required runbook: {dep_p}")
        rec_txt = rec_p.read_text(encoding="utf-8")
        dep_txt = dep_p.read_text(encoding="utf-8")
        self.assertIn("## 0. Router Safety & Incident Invariants", rec_txt)
        for tok in (
            "Hard-Stop Store-Identity Mismatch",
            "Bounded Transient Wait & Storage-Failure Escalation",
            "safety_store_dirty",
            "unflushed_credit_debt_urls",
            "unresolved_named_prepub_reservation",
            "Reservation-Only Override Branch",
            "unresolved_quarantine_recovery",
            "forbid_clean_shutdown == true",
            "two consecutive settled snapshots",
            "Positive Live+Durable Restoration Gate",
            "mktemp -d /tmp/ds41-bundle.XXXXXX",
            "safety_store_id mismatch",
            "router_state_path mismatch",
            "WENV_DEST",
            "install_map",
            "EnvironmentFiles",
            "CONFIRMED_FULL_RESTORE",
            "Lease Branch A",
            "Lease Branch B",
            "Shared 5-Counter Quiescence & Ownership Gate",
            "independent external traffic hold",
            "Executable settlement, store-identity & fence-parity gate",
            "last_eligible_before_drain",
            "cumulative_protected_tiers",
            "cumulative_had_confirmed_v2",
            "DropInPaths",
            '${DRAIN_OWNER:?}',
            '${DRAIN_GEN:?}',
            "endpoint_fence_gens",
            "--also-excluded-ring",
        ):
            self.assertIn(tok, rec_txt, f"docs/recovery.md missing v4.2 token: {tok}")
        for tok in (
            "Recovery §0",
            "Recovery §0 Rule 0.1",
            "Recovery §0 Rule 0.2",
            "Recovery §0 Rule 0.3",
            "safety_store_dirty == false",
            "CONFIRMED_FULL_RESTORE",
            "unresolved_quarantine_recovery",
            "live-versus-disk safety-store disagreement",
            "delete_generation > $ORIG_DEL_GEN",
        ):
            self.assertIn(tok, dep_txt, f"docs/deployment.md missing v4.2 token: {tok}")

        # Verify EVERY extracted bash code block in BOTH docs passes VERBATIM `bash -n` (ZERO placeholder rewriting!)
        for doc_lbl, doc_txt in (("recovery.md", rec_txt), ("deployment.md", dep_txt)):
            d_lines = doc_txt.splitlines()
            blocks: list[str] = []
            li = 0
            while li < len(d_lines):
                mb = re.match(r"^(\s*)```bash\s*$", d_lines[li])
                if mb:
                    ind = mb.group(1)
                    b_lines: list[str] = []
                    li += 1
                    while li < len(d_lines) and not re.match(r"^\s*```\s*$", d_lines[li]):
                        b_lines.append(d_lines[li][len(ind):] if d_lines[li].startswith(ind) else d_lines[li])
                        li += 1
                    blocks.append("\n".join(b_lines))
                li += 1
            self.assertGreater(len(blocks), 0, doc_lbl)
            for bi, blk in enumerate(blocks, 1):
                p_bn = subprocess.run(["bash", "-n"], input=blk, text=True, capture_output=True, timeout=10)
                self.assertEqual(p_bn.returncode, 0, f"{doc_lbl} bash block #{bi} VERBATIM bash -n error: {p_bn.stderr}\n{blk}")

        # Execute ALL 6 ACTUAL extracted Python heredocs from docs/recovery.md (+ deploy/recovery_guard.py + clean-host loaded-unit check in docs/deployment.md)
        # under BOTH python3 AND python3 -O!
        py_heredocs = re.findall(r"<<'PY'\n(.*?)\nPY", rec_txt, re.S)
        self.assertEqual(len(py_heredocs), 6, f"expected 6 Python heredocs (Rule 0.3 x3, Step 3d x2, Step B3 live-load fetcher x1), got {len(py_heredocs)}")
        for idx_h, hcode in enumerate(py_heredocs):
            self.assertNotRegex(hcode, r"(?m)^\s*assert\b", f"recovery.md Python heredoc #{idx_h} MUST NOT use assert")
        rg_p = DEPLOY_DIR / "recovery_guard.py"
        self.assertTrue(rg_p.is_file(), f"missing unified recovery guard: {rg_p}")
        self.assertNotRegex(rg_p.read_text(encoding="utf-8"), r"(?m)^\s*assert\b", "deploy/recovery_guard.py MUST NOT use assert")
        self.assertIn("python3 deploy/recovery_guard.py check-b3", rec_txt)
        self.assertIn("python3 deploy/recovery_guard.py build-path-c", rec_txt)

        # Verify Rule 0.3 uses mktemp (no fixed .tmp overwrite!) AND invokes verify_loaded_router_unit BEFORE installing empty workers.env!
        self.assertIn('mktemp "${dst}.ds41tx.XXXXXX"', rec_txt)
        self.assertNotIn('${WENV_DEST}.tmp', rec_txt)
        self.assertNotIn('/etc/systemd/system/deepseek-router.service.tmp', rec_txt)
        m_empty_br = re.search(r'if \[ "\$EXPECT_BOOTSTRAP_EMPTY" = "true" \]; then(.*?)else', rec_txt, re.S)
        self.assertIsNotNone(m_empty_br)
        assert m_empty_br is not None
        eb_txt = m_empty_br.group(1)
        self.assertIn("verify_loaded_router_unit", eb_txt)
        self.assertLess(eb_txt.index("verify_loaded_router_unit"), eb_txt.index('atomic_install_root_0644 "$WENV_SRC" "$WENV_DEST"'))
        # Verify Path C pure reservation-only branch does NOT run Step B3 while mixed/unclean durable batches DO!
        self.assertIn("Do **NOT** run Path B Step B3", rec_txt)
        self.assertIn("--b3-attestation-json", rec_txt)

        # 5a. Rule 0.3 exclusion parser: '[ ]' bypass with CONFIRMED_FULL_RESTORE=no MUST FAIL under python3 & python3 -O!
        excl_parser_py = py_heredocs[0]
        for py_fl in ([], ["-O"]):
            for bad_raw, bad_cf in (("[ ]", "no"), ("[\n]", "no"), ("[]", "no"), ("[not-json", "yes"), ('["a","a"]', "yes"), ('[""]', "yes")):
                pr_bad = subprocess.run([sys.executable, *py_fl, "-c", excl_parser_py, bad_raw, bad_cf], capture_output=True, text=True, timeout=10)
                self.assertNotEqual(pr_bad.returncode, 0, (py_fl, bad_raw, bad_cf))
            pr_ok1 = subprocess.run([sys.executable, *py_fl, "-c", excl_parser_py, "[ ]", "yes"], capture_output=True, text=True, timeout=10)
            self.assertEqual(pr_ok1.returncode, 0, (py_fl, pr_ok1.stderr))
            self.assertEqual(pr_ok1.stdout.strip(), "")
            pr_ok2 = subprocess.run([sys.executable, *py_fl, "-c", excl_parser_py, '["ring-b","ring-a"]', "no"], capture_output=True, text=True, timeout=10)
            self.assertEqual(pr_ok2.returncode, 0, (py_fl, pr_ok2.stderr))
            self.assertEqual(pr_ok2.stdout.splitlines(), ["ring-a", "ring-b"])

        # 5b. Rule 0.3 manifest + workers.json + ExecStart + install_map WENV_DEST verifier AND strict loaded systemd verifier
        #     (+ deployment.md clean-host loaded-unit verifier!) under BOTH python3 AND python3 -O!
        manifest_ver_py = py_heredocs[1]
        loaded_unit_ver_py = py_heredocs[2]
        dep_heredocs = re.findall(r"<<'PY'\n(.*?)\nPY", dep_txt, re.S)
        self.assertEqual(len(dep_heredocs), 1, "expected 1 strict loaded-unit heredoc in docs/deployment.md")
        dep_loaded_ver_py = dep_heredocs[0]
        self.assertNotRegex(dep_loaded_ver_py, r"(?m)^\s*assert\b")

        with tempfile.TemporaryDirectory() as td_r03:
            custom_toml_src = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8").replace(
                'workers_env_file = "/etc/ds41-fleet/router-workers.env"',
                'workers_env_file = "/etc/custom-fleet/router-w.env"',
            )
            custom_toml_p = pathlib.Path(td_r03) / "custom-fleet.toml"
            custom_toml_p.write_text(custom_toml_src, encoding="utf-8")
            custom_cfg = ds_fleet.load_and_validate_config(custom_toml_p, self.reg)
            b_r03 = pathlib.Path(td_r03) / "bundle-custom"
            ds_fleet.cmd_render(custom_cfg, self.reg, b_r03, release_id="v1.0.1", safety_store_id=self.ssid, exclude_rings=["ring-a"])
            unit_p_r03 = b_r03 / "hosts" / "198.51.100.10" / "systemd" / "deepseek-router.service"
            unit_lns_r03 = unit_p_r03.read_text(encoding="utf-8").splitlines()
            want_exec_str = [ln[len("ExecStart="):].strip() for ln in unit_lns_r03 if ln.startswith("ExecStart=")][0]
            want_env_ls = [ln[len("EnvironmentFile="):].strip() for ln in unit_lns_r03 if ln.startswith("EnvironmentFile=")]
            ok_systemd_exec = f"{{ path=/opt/ds41-fleet/router/current/bin/deepseek-router ; argv[]={want_exec_str} ; ignore_errors=no }}"
            ok_systemd_envf = " ".join(f"{ef} (ignore_errors=no)" for ef in want_env_ls)

            for py_fl in ([], ["-O"]):
                pr_mv_ok = subprocess.run(
                    [sys.executable, *py_fl, "-c", manifest_ver_py, str(b_r03), str(custom_toml_p), '["ring-a"]', "false", self.ssid, custom_cfg["router"]["state_path"], "198.51.100.10"],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(pr_mv_ok.returncode, 0, (py_fl, pr_mv_ok.stderr))
                self.assertEqual(pr_mv_ok.stdout.strip(), "/etc/custom-fleet/router-w.env")
                for bad_args in (
                    [str(b_r03), str(custom_toml_p), '["ring-a"]', "false", self.ssid, "/var/lib/wrong.db", "198.51.100.10"],
                    [str(b_r03), str(custom_toml_p), '["ring-a"]', "false", "f" * 32, custom_cfg["router"]["state_path"], "198.51.100.10"],
                    [str(b_r03), str(custom_toml_p), "[]", "false", self.ssid, custom_cfg["router"]["state_path"], "198.51.100.10"],
                    [str(b_r03), str(custom_toml_p), '["ring-a"]', "true", self.ssid, custom_cfg["router"]["state_path"], "198.51.100.10"],
                ):
                    pr_mv_bad = subprocess.run([sys.executable, *py_fl, "-c", manifest_ver_py, *bad_args], capture_output=True, text=True, timeout=10)
                    self.assertNotEqual(pr_mv_bad.returncode, 0, (py_fl, bad_args))

                # Post-install loaded unit verifier (py_heredocs[2]) + deployment.md clean-host verifier!
                pr_lu_ok = subprocess.run(
                    [sys.executable, *py_fl, "-c", loaded_unit_ver_py, str(unit_p_r03), ok_systemd_exec, ok_systemd_envf, "", self.ssid, custom_cfg["router"]["state_path"], "/etc/custom-fleet/router-w.env", "false"],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(pr_lu_ok.returncode, 0, (py_fl, pr_lu_ok.stderr))
                pr_dep_ok = subprocess.run(
                    [sys.executable, *py_fl, "-c", dep_loaded_ver_py, str(unit_p_r03), ok_systemd_exec, ok_systemd_envf, "", self.ssid],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertEqual(pr_dep_ok.returncode, 0, (py_fl, pr_dep_ok.stderr))
                # Reject wrong path=, appended semicolon suffix, suffix-tampered --state-path, extra --workers-json,
                # optional env file, extra env file, AND DropInPaths!
                for bad_exec, bad_envf, bad_drop in (
                    (ok_systemd_exec.replace("path=/opt/ds41-fleet/router/current/bin/deepseek-router", "path=/tmp/evil-router"), ok_systemd_envf, ""),
                    (ok_systemd_exec.replace("ignore_errors=no }", "ignore_errors=no ; rogue_field=1 }"), ok_systemd_envf, ""),
                    (ok_systemd_exec.replace("router-state.db", "router-state.db.evil"), ok_systemd_envf, ""),
                    (ok_systemd_exec.replace(" ; ignore_errors=no", " --workers-json [] ; ignore_errors=no"), ok_systemd_envf, ""),
                    (ok_systemd_exec, ok_systemd_envf.replace("(ignore_errors=no)", "(ignore_errors=yes)", 1), ""),
                    (ok_systemd_exec, ok_systemd_envf + " /etc/override.env (ignore_errors=no)", ""),
                    (ok_systemd_exec, ok_systemd_envf, "/etc/systemd/system/deepseek-router.service.d/override.conf"),
                ):
                    pr_lu_bad = subprocess.run(
                        [sys.executable, *py_fl, "-c", loaded_unit_ver_py, str(unit_p_r03), bad_exec, bad_envf, bad_drop, self.ssid, custom_cfg["router"]["state_path"], "/etc/custom-fleet/router-w.env", "false"],
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertNotEqual(pr_lu_bad.returncode, 0, (py_fl, bad_exec, bad_envf, bad_drop))
                    pr_dep_bad = subprocess.run(
                        [sys.executable, *py_fl, "-c", dep_loaded_ver_py, str(unit_p_r03), bad_exec, bad_envf, bad_drop, self.ssid],
                        capture_output=True, text=True, timeout=10,
                    )
                    self.assertNotEqual(pr_dep_bad.returncode, 0, (py_fl, bad_exec, bad_envf, bad_drop))

        # 5c. Step 3d settlement, store-identity & fence-binding gate (py_heredocs[3]) + post-undrain gate (py_heredocs[4])
        #     fed REAL dr-admin.py --structured envelopes under BOTH python3 AND python3 -O (incl. H6 absent clearing_by/fence_gen)!
        step3d_gate_py = py_heredocs[3]
        step3d_post_py = py_heredocs[4]
        def _wrap_env(body: dict[str, Any], status: int = 200) -> str:
            return json.dumps({"http_status": status, "headers": {}, "body": body, "raw": json.dumps(body)})

        ok_dr_b = {"draining": True, "owner": "op-1", "generation": 7, "router_run_id": "run-3d", "safety_store_id": self.ssid, "rollback_sealed": False, "active_requests": 0, "active_streams": 0, "parse_inflight": 0, "upstream_inflight": 0, "pending_settlement": 0}
        ok_lf0 = {
            "worker_id": "ring-a", "op_id": "sf-3d", "endpoint": "http://198.51.100.11:8000", "fence_gen": 2,
            "removal_committed": True, "coverage_verified": False,
            "auth_mode": "maintenance_force_lease", "auth_source": "allow_maintenance_drain", "clearing_by": None,
            "auth_drain_owner": "op-1", "auth_drain_gen": 7, "committed_reg_epoch": 1, "committed_run_id": "run-3d",
        }
        ok_df0 = {
            "worker_id": "ring-a", "op_id": "sf-3d", "endpoint": "http://198.51.100.11:8000", "fence_gen": 2,
            "active": True, "removal_committed": True, "coverage_verified": False,
            "auth_mode": "maintenance_force_lease", "auth_source": "allow_maintenance_drain",
            "auth_drain_owner": "op-1", "auth_drain_gen": 7, "committed_reg_epoch": 1, "committed_run_id": "run-3d",
        }
        ok_wk_b = {
            "router_run_id": "run-3d", "safety_store_id": self.ssid, "in_flight_admin_writes": 0,
            "clean_shutdown_allowed": True, "safety_store_dirty": False, "unsettled_worker_writes": [], "workers": [],
            "endpoint_stop_fences": [ok_lf0],
        }
        ok_st_b = {
            "db_exists": True, "safety_store_persistent": True, "active_run": True, "store_lock_uncontested": False,
            "safety_store_id": self.ssid, "resolved_db_path": "/var/lib/deepseek-router/router-state.db",
            "active_stop_fences": [ok_df0],
            "records": [{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "committed_registered": False, "committed_reg_epoch": 1, "pending_admit_op": None}],
            "pending_admit_records": [],
        }
        lf_no_cb = {k: v for k, v in ok_lf0.items() if k != "clearing_by"}
        lf_no_fg = {k: v for k, v in ok_lf0.items() if k != "fence_gen"}
        df_no_fg = {k: v for k, v in ok_df0.items() if k != "fence_gen"}
        st_no_recs = {k: v for k, v in ok_st_b.items() if k != "records"}
        st_no_par = {k: v for k, v in ok_st_b.items() if k != "pending_admit_records"}
        for py_fl in ([], ["-O"]):
            pr_3d_ok = subprocess.run(
                [sys.executable, *py_fl, "-c", step3d_gate_py, _wrap_env(ok_dr_b), _wrap_env(ok_wk_b), json.dumps(ok_st_b), "op-1", "7", "run-3d", "sf-3d", self.ssid, "/var/lib/deepseek-router/router-state.db", "http://198.51.100.11:8000"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(pr_3d_ok.returncode, 0, (py_fl, pr_3d_ok.stderr))
            pr_3d_bare = subprocess.run(
                [sys.executable, *py_fl, "-c", step3d_gate_py, json.dumps(ok_dr_b), json.dumps(ok_wk_b), json.dumps(ok_st_b), "op-1", "7", "run-3d", "sf-3d", self.ssid, "/var/lib/deepseek-router/router-state.db", "http://198.51.100.11:8000"],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(pr_3d_bare.returncode, 0, py_fl)
            for dr_s, wk_s, st_s in (
                (_wrap_env(ok_dr_b, status=500), _wrap_env(ok_wk_b), json.dumps(ok_st_b)),
                (_wrap_env({**ok_dr_b, "pending_settlement": 1}), _wrap_env(ok_wk_b), json.dumps(ok_st_b)),
                (_wrap_env({**ok_dr_b, "generation": True}), _wrap_env(ok_wk_b), json.dumps(ok_st_b)),
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "safety_store_dirty": True}), json.dumps(ok_st_b)),
                (_wrap_env(ok_dr_b), _wrap_env(ok_wk_b), json.dumps({**ok_st_b, "safety_store_id": "f" * 32})),
                (_wrap_env(ok_dr_b), _wrap_env(ok_wk_b), json.dumps({**ok_st_b, "resolved_db_path": "/var/lib/other.db"})),
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "endpoint_stop_fences": [{**ok_lf0, "auth_drain_owner": "other"}]}), json.dumps(ok_st_b)),
                # Contradictory fence metadata & missing durable inventories in Step 3d MUST ALL FAIL!
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "endpoint_stop_fences": [{**ok_lf0, "coverage_verified": True}]}), json.dumps({**ok_st_b, "active_stop_fences": [{**ok_df0, "coverage_verified": True}]})),
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "endpoint_stop_fences": [{**ok_lf0, "auth_source": "coverage_verified"}]}), json.dumps({**ok_st_b, "active_stop_fences": [{**ok_df0, "auth_source": "coverage_verified"}]})),
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "endpoint_stop_fences": [{**ok_lf0, "committed_reg_epoch": 9}]}), json.dumps({**ok_st_b, "active_stop_fences": [{**ok_df0, "committed_reg_epoch": 9}]})),
                (_wrap_env(ok_dr_b), _wrap_env(ok_wk_b), json.dumps(st_no_recs)),
                (_wrap_env(ok_dr_b), _wrap_env(ok_wk_b), json.dumps(st_no_par)),
                (_wrap_env(ok_dr_b), _wrap_env(ok_wk_b), json.dumps({**ok_st_b, "db_exists": False})),
                (_wrap_env(ok_dr_b), _wrap_env(ok_wk_b), json.dumps({**ok_st_b, "records": [{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "committed_registered": True, "committed_reg_epoch": 1, "pending_admit_op": None}]})),
                # v4-R3-H6: omitted clearing_by, omitted fence_gen on BOTH, bool fence_gen, zero fence_gen MUST ALL FAIL!
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "endpoint_stop_fences": [lf_no_cb]}), json.dumps(ok_st_b)),
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "endpoint_stop_fences": [lf_no_fg]}), json.dumps({**ok_st_b, "active_stop_fences": [df_no_fg]})),
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "endpoint_stop_fences": [{**ok_lf0, "fence_gen": True}]}), json.dumps({**ok_st_b, "active_stop_fences": [{**ok_df0, "fence_gen": True}]})),
                (_wrap_env(ok_dr_b), _wrap_env({**ok_wk_b, "endpoint_stop_fences": [{**ok_lf0, "fence_gen": 0}]}), json.dumps({**ok_st_b, "active_stop_fences": [{**ok_df0, "fence_gen": 0}]})),
            ):
                pr_3d_bad = subprocess.run(
                    [sys.executable, *py_fl, "-c", step3d_gate_py, dr_s, wk_s, st_s, "op-1", "7", "run-3d", "sf-3d", self.ssid, "/var/lib/deepseek-router/router-state.db", "http://198.51.100.11:8000"],
                    capture_output=True, text=True, timeout=10,
                )
                self.assertNotEqual(pr_3d_bad.returncode, 0, py_fl)

            pr_post_ok = subprocess.run(
                [sys.executable, *py_fl, "-c", step3d_post_py, _wrap_env({"draining": False, "router_run_id": "run-3d", "safety_store_id": self.ssid}), "run-3d", self.ssid],
                capture_output=True, text=True, timeout=10,
            )
            self.assertEqual(pr_post_ok.returncode, 0, (py_fl, pr_post_ok.stderr))
            pr_post_bad = subprocess.run(
                [sys.executable, *py_fl, "-c", step3d_post_py, _wrap_env({"draining": True, "router_run_id": "run-3d", "safety_store_id": self.ssid}), "run-3d", self.ssid],
                capture_output=True, text=True, timeout=10,
            )
            self.assertNotEqual(pr_post_bad.returncode, 0, py_fl)

        # 5d. Step B3 fail-fast refresh + lease/store/db + post-B2 finalized live+durable fence parity + target exclusion
        #     + exact engine.rs:7490-7560 rank freshness + exact engine.rs:5731-5741 live tier gate via deploy/recovery_guard.py
        #     under BOTH python3 & python3 -O!
        rg_script = str(DEPLOY_DIR / "recovery_guard.py")
        b3_now = time.time()
        b3_ref_ok = _wrap_env({"ok": True, "router_run_id": "run-b3", "inventory_epoch": 3, "refreshed_workers": ["ring-b"]})
        b3_ref_409 = _wrap_env({"error": "drain_lease_mismatch"}, status=409)
        b3_ref_missing_sib = _wrap_env({"ok": True, "router_run_id": "run-b3", "inventory_epoch": 3, "refreshed_workers": []})
        b3_ref_inv_drift = _wrap_env({"ok": True, "router_run_id": "run-b3", "inventory_epoch": 4, "refreshed_workers": ["ring-b"]})
        b3_dr_ok = _wrap_env({"draining": True, "owner": "op-b3", "generation": 5, "router_run_id": "run-b3", "safety_store_id": self.ssid, "active_requests": 0, "active_streams": 0, "parse_inflight": 0, "upstream_inflight": 0, "pending_settlement": 0})
        b3_fence_live = {
            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-b2-1",
            "fence_gen": 2, "removal_committed": True, "coverage_verified": False,
            "auth_mode": "maintenance_force_lease", "auth_source": "allow_maintenance_drain",
            "auth_drain_owner": "op-b3", "auth_drain_gen": 5,
            "committed_reg_epoch": 1, "committed_run_id": "run-b3", "clearing_by": None,
        }
        b3_fence_dur = {**{k: v for k, v in b3_fence_live.items() if k != "clearing_by"}, "active": True}
        b3_sib_dur_v2 = {
            "worker_id": "ring-b", "url": "http://198.51.100.21:8000",
            "committed_registered": True, "committed_reg_epoch": 2, "coverage_rev": 1,
            "pending_admit_op": None, "pending_admit_run_id": None,
            "last_eligible_before_drain": True, "cumulative_need_auth": False,
            "cumulative_protected_tiers": [], "cumulative_had_confirmed_v2": True,
            "last_confirmed_rdp_selector_contract": 2,
        }
        b3_sib_dur_tier = {**b3_sib_dur_v2, "cumulative_protected_tiers": [1.0]}
        b3_st_v2 = {
            "db_exists": True, "safety_store_persistent": True, "active_run": True, "store_lock_uncontested": False,
            "safety_store_id": self.ssid, "resolved_db_path": "/var/lib/deepseek-router/router-state.db",
            "pending_admit_records": [], "active_stop_fences": [b3_fence_dur],
            "records": [{
                "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
                "committed_registered": False, "committed_reg_epoch": 1, "coverage_rev": 1,
                "pending_admit_op": None, "pending_admit_run_id": None,
                "last_eligible_before_drain": True, "cumulative_need_auth": True,
                "cumulative_protected_tiers": [], "cumulative_had_confirmed_v2": True,
                "last_confirmed_rdp_selector_contract": 2,
            }, b3_sib_dur_v2],
        }
        b3_st_tier = {
            "db_exists": True, "safety_store_persistent": True, "active_run": True, "store_lock_uncontested": False,
            "safety_store_id": self.ssid, "resolved_db_path": "/var/lib/deepseek-router/router-state.db",
            "pending_admit_records": [], "active_stop_fences": [b3_fence_dur],
            "records": [{
                "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
                "committed_registered": False, "committed_reg_epoch": 1, "coverage_rev": 1,
                "pending_admit_op": None, "pending_admit_run_id": None,
                "last_eligible_before_drain": True, "cumulative_need_auth": True,
                "cumulative_protected_tiers": [1.0], "cumulative_had_confirmed_v2": True,
                "last_confirmed_rdp_selector_contract": 2,
            }, b3_sib_dur_tier],
        }
        b3_sib_ok = {
            "id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 2,
            "expected_hosts": ["b1", "b2", "b3", "b4"],
            "eligible": True, "routable_cold": True, "maint": False, "zero_capacity_latched": False,
            "load_stale": False, "uncertain_safety": False, "uncertain_tier_safety": False,
            "v2_transport_verified": True, "v2_handshake_transport_veto": False,
            "rdp_selector_contract": 2, "has_seen_authoritative_rdp_allow": True,
            "last_worker_instance_id": "b" * 32, "coverage_snapshot": {"protected_tiers": [1.0]},
        }

        def _b3_wk(sib_mut: dict[str, Any] | None = None, *, include_fence: bool = True, **top_ov: Any) -> str:
            sib = dict(b3_sib_ok)
            if sib_mut:
                sib.update(sib_mut)
            doc = {
                "router_run_id": "run-b3", "safety_store_id": self.ssid, "safety_store_dirty": False,
                "draining": True, "inventory_epoch": 3, "unsettled_worker_writes": [],
                "endpoint_stop_fences": ([b3_fence_live] if include_fence else []),
                "workers": [sib],
            }
            doc.update(top_ov)
            return _wrap_env(doc)

        def _run_b3_post_b2(
            py_fl: list[str],
            ref_s: str, dr_s: str, wpre_s: str, wpost_s: str, st_obj: dict[str, Any], ld_obj: dict[str, Any],
            *, mem_floor: str = "4.0", op_id: str = "sf-b2-1", fgen: str = "2",
            tid: str = "ring-a", turl: str = "http://198.51.100.11:8000", approved: str = "no",
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    sys.executable, *py_fl, rg_script, "check-b3",
                    "--mode", "post-b2-fence",
                    "--refresh-json", ref_s,
                    "--drain-json", dr_s,
                    "--workers-pre-json", wpre_s,
                    "--workers-post-json", wpost_s,
                    "--safety-store-json", json.dumps(st_obj),
                    "--live-loads-json", json.dumps(ld_obj),
                    "--drain-owner", "op-b3",
                    "--drain-gen", "5",
                    "--router-run-id", "run-b3",
                    "--safety-store-id", self.ssid,
                    "--state-path", "/var/lib/deepseek-router/router-state.db",
                    "--load-stale-secs", "10.0",
                    "--mem-low-hard-gib", mem_floor,
                    "--approved-reduced-coverage", approved,
                    "--target-id", tid,
                    "--target-url", turl,
                    "--expected-stop-fence-op-id", op_id,
                    "--expected-fence-gen", fgen,
                ],
                capture_output=True, text=True, timeout=10,
            )

        def _run_b3_batch(
            py_fl: list[str],
            ref_s: str, dr_s: str, wpre_s: str, wpost_s: str, st_obj: dict[str, Any], ld_obj: dict[str, Any],
            planned_s: str, *, run_id: str = "run-b3", approved: str = "no",
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    sys.executable, *py_fl, rg_script, "check-b3",
                    "--mode", "path-c-batch",
                    "--refresh-json", ref_s,
                    "--drain-json", dr_s,
                    "--workers-pre-json", wpre_s,
                    "--workers-post-json", wpost_s,
                    "--safety-store-json", json.dumps(st_obj),
                    "--live-loads-json", json.dumps(ld_obj),
                    "--drain-owner", "op-b3",
                    "--drain-gen", "5",
                    "--router-run-id", run_id,
                    "--safety-store-id", self.ssid,
                    "--state-path", "/var/lib/deepseek-router/router-state.db",
                    "--load-stale-secs", "10.0",
                    "--mem-low-hard-gib", "4.0",
                    "--approved-reduced-coverage", approved,
                    "--planned-targets-json", planned_s,
                ],
                capture_output=True, text=True, timeout=10,
            )

        def _run_path_c(
            py_fl: list[str],
            dr_s: str, wk_s: str, st_obj: dict[str, Any], targets_s: str, allow_maint: str,
            *, run_id: str = "run-pc", approved_dt: str = "no", approved_rc: str = "no", b3_att: str = "",
        ) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [
                    sys.executable, *py_fl, rg_script, "build-path-c",
                    "--drain-json", dr_s,
                    "--workers-json", wk_s,
                    "--safety-store-json", json.dumps(st_obj),
                    "--router-run-id", run_id,
                    "--safety-store-id", self.ssid,
                    "--state-path", "/var/lib/deepseek-router/router-state.db",
                    "--targets-json", targets_s,
                    "--allow-maint-override", allow_maint,
                    "--approved-downtime", approved_dt,
                    "--approved-reduced-coverage", approved_rc,
                    "--b3-attestation-json", b3_att,
                ],
                capture_output=True, text=True, timeout=10,
            )

        def _b3_ld(
            *,
            rdp_allow: list[float] | None = None,
            omit_rdp_allow: bool = False,
            at_offset: float = -1.0,
            fresh: bool = True,
            engine_stats: str = "live",
            hdr_wi: str = "b" * 32,
            host_keys: list[str] = ["b1", "b2", "b3", "b4"],
            include_hosts: bool = True,
            rsc: int = 2,
            mem_avail_gib: float = 16.0,
            mem_credit_gib: float = 4.0,
            max_slots: Any = 16,
            active_slots: Any = 0,
            queued_reqs: Any = 0,
            engine_gen: Any = "0000000000000001",
            omit_fields: tuple[str, ...] = (),
        ) -> dict[str, Any]:
            body: dict[str, Any] = {
                "schema_version": 2,
                "engine_load_supported": True,
                "maint": False,
                "engine_stats": engine_stats,
                "credit_unverified": False,
                "worker_instance_id": "b" * 32,
                "rdp_selector_contract": rsc,
                "max_slots": max_slots,
                "active_slots": active_slots,
                "queued_reqs": queued_reqs,
                "engine_gen": engine_gen,
                "min_mem_credit_gib": mem_credit_gib,
            }
            if not omit_rdp_allow:
                body["rdp_allow"] = list([0.0, 1.0] if rdp_allow is None else rdp_allow)
            for fk in omit_fields:
                body.pop(fk, None)
            if include_hosts:
                body["hosts"] = [
                    {"host": hk, "fresh": fresh, "at": b3_now + at_offset, "mem_avail_gib": mem_avail_gib, "mem_credit_gib": mem_credit_gib}
                    for hk in host_keys
                ]
            return {"ring-b": {"fetch_unix_ts": b3_now, "header_worker_instance_id": hdr_wi, "body": body}}

        b3_wk_ok = _b3_wk()
        b3_ld_ok = _b3_ld()
        b3_ld_withdrawn = _b3_ld(rdp_allow=[0.0])
        b3_ld_ambig = _b3_ld(rdp_allow=[0.0, 1.0, 1.0000005])
        b3_ld_near_only = _b3_ld(rdp_allow=[0.0, 1.0000005])
        b3_ld_8mib = _b3_ld(mem_credit_gib=8.0 / 1024.0)  # 8 MiB < 16 MiB structural cold minimum!
        b3_ld_below_floor = _b3_ld(mem_avail_gib=3.9)     # < 4.0 GiB configured MEM_LOW_HARD_GIB!
        b3_ld_33_tiers = _b3_ld(rdp_allow=[round(i * 0.05, 4) for i in range(33)])  # > MAX_PROBE_RDP_TIERS=32!
        for py_fl in ([], ["-O"]):
            pr_b3_ok = _run_b3_post_b2(py_fl, b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_ok)
            self.assertEqual(pr_b3_ok.returncode, 0, (py_fl, pr_b3_ok.stderr))
            # Reject invalid/zero MEM_LOW_HARD_GIB
            pr_b3_zero_fl = _run_b3_post_b2(py_fl, b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_ok, mem_floor="0.0")
            self.assertNotEqual(pr_b3_zero_fl.returncode, 0, py_fl)
            self.assertIn("invalid MEM_LOW_HARD_GIB", pr_b3_zero_fl.stderr, py_fl)
            # Negative fixtures: failed refresh (409), unrefreshed survivor, inventory_epoch drift, store mismatch,
            # stale survivor, 8 MiB (<16 MiB) credit, below-floor mem_avail_gib, stale rank telemetry,
            # mandatory router v2 load schema, post-check drift, historical-only withdrawn tier,
            # near-equal-only tier (1.0000005), ambiguous tier table ([1.0, 1.0000005]), instance drift, non-v2 survivor!
            for ref_i, dr_i, wpre_i, wpost_i, st_i, ld_i, want_err in (
                (b3_ref_409, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_ok, "refresh-drained-probes --structured envelope"),
                (b3_ref_missing_sib, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_ok, "was not refreshed by refresh-drained-probes"),
                (b3_ref_inv_drift, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_ok, "inventory_epoch drifted"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, {**b3_st_tier, "safety_store_id": "f" * 32}, b3_ld_ok, "safety_store_id mismatch"),
                (b3_ref_ok, b3_dr_ok, _b3_wk({"load_stale": True}), _b3_wk({"load_stale": True}), b3_st_tier, b3_ld_ok, "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, _b3_wk({"uncertain_tier_safety": True}), b3_st_tier, b3_ld_ok, "safety/staleness degraded"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, _b3_wk({"uncertain_safety": True}), b3_st_tier, b3_ld_ok, "safety/staleness degraded"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, _b3_wk({"load_stale": True}), b3_st_tier, b3_ld_ok, "safety/staleness degraded"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, _b3_wk({"v2_handshake_transport_veto": True}), b3_st_tier, b3_ld_ok, "v2_handshake_transport_veto"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, _b3_wk({"reg_gen": 9}), b3_st_tier, b3_ld_ok, "reg_gen"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_8mib, "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_below_floor, "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(max_slots=0), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(omit_fields=("max_slots",)), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(omit_fields=("active_slots",)), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(omit_fields=("queued_reqs",)), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(omit_fields=("engine_gen",)), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(engine_gen=0), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(engine_gen="0x1"), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, _b3_wk({"expected_hosts": []}), _b3_wk({"expected_hosts": []}), b3_st_tier, _b3_ld(host_keys=["b1", "b2", "b3"]), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, _b3_wk({"expected_hosts": []}), _b3_wk({"expected_hosts": []}), b3_st_tier, _b3_ld(host_keys=["b1", "b2", "b3", "b4", "b5"]), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_v2, b3_ld_33_tiers, "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_33_tiers, "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(at_offset=-60.0), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(at_offset=60.0), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(fresh=False), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(include_hosts=False), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(engine_stats="stale"), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(hdr_wi="c" * 32), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, _b3_ld(host_keys=["b1", "b2", "b3", "wrong"]), "last_eligible_worker"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_withdrawn, "uncovered_protected_tier=1.0"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_near_only, "uncovered_protected_tier=1.0"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, b3_st_tier, b3_ld_ambig, "uncovered_protected_tier=1.0"),
                (b3_ref_ok, b3_dr_ok, b3_wk_ok, _b3_wk({"last_worker_instance_id": "c" * 32}), b3_st_tier, b3_ld_ok, "last_worker_instance_id"),
                (b3_ref_ok, b3_dr_ok, _b3_wk({"v2_transport_verified": False, "rdp_selector_contract": 1}), _b3_wk({"v2_transport_verified": False, "rdp_selector_contract": 1}), b3_st_v2, _b3_ld(rsc=1), "last_v2_rdp_worker"),
            ):
                pr_b3_bad = _run_b3_post_b2(py_fl, ref_i, dr_i, wpre_i, wpost_i, st_i, ld_i)
                self.assertNotEqual(pr_b3_bad.returncode, 0, (py_fl, want_err))
                self.assertIn(want_err, pr_b3_bad.stderr, py_fl)

        # 5e. Unified Path C global multi-op & epoch-0 pre-check + atomic payload builder via deploy/recovery_guard.py
        #     covering single & two-op reservations on same target, multi-target batches, AND
        #     first-admission epoch-0 worker_ext crashes with durable pending_admit_records[] under python3 & python3 -O!
        pc_dr_ok = _wrap_env({"draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid})
        pc_wk_ok = _wrap_env({
            "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
            "inventory_epoch": 3, "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
            "workers": [{"id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 2, "last_worker_instance_id": "b" * 32, "eligible": True, "routable_cold": True, "maint": False, "load_stale": False, "uncertain_safety": False, "uncertain_tier_safety": False, "v2_transport_verified": True, "v2_handshake_transport_veto": False, "rdp_selector_contract": 2, "has_seen_authoritative_rdp_allow": True}],
            "unsettled_worker_writes": [{
                "kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
                "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-resv-1",
            }],
        })
        pc_wk_two_ops = _wrap_env({
            "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
            "inventory_epoch": 3, "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
            "workers": [{"id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 2, "last_worker_instance_id": "b" * 32, "eligible": True, "routable_cold": True, "maint": False, "load_stale": False, "uncertain_safety": False, "uncertain_tier_safety": False, "v2_transport_verified": True, "v2_handshake_transport_veto": False, "rdp_selector_contract": 2, "has_seen_authoritative_rdp_allow": True}],
            "unsettled_worker_writes": [
                {"kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000", "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-resv-a"},
                {"kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000", "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-resv-b"},
            ],
        })
        pc_st_ok = {
            "db_exists": True, "safety_store_persistent": True, "active_run": True, "store_lock_uncontested": False,
            "safety_store_id": self.ssid, "resolved_db_path": "/var/lib/deepseek-router/router-state.db",
            "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0, "unattributable_legacy_safety": False,
            "records": [{"worker_id": "ring-b", "url": "http://198.51.100.21:8000", "committed_registered": True, "committed_reg_epoch": 1, "pending_admit_op": None}],
            "pending_admit_records": [],
            "active_stop_fences": [],
        }
        # First-admission crash WITH durable epoch-0 worker_ext + pending_admit_records[] (router/src/server.rs:14475-14489)
        pc_ep0_rec = {
            "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
            "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0,
            "pending_admit_op": "ad-first-1", "pending_admit_run_id": "run-old",
            "uncertain_safety": False, "uncertain_tier_safety": False,
            "last_eligible_before_drain": False, "cumulative_need_auth": False,
            "cumulative_protected_tiers": [], "cumulative_had_confirmed_v2": False,
            "last_confirmed_rdp_selector_contract": 0,
        }
        pc_st_ep0 = {
            **pc_st_ok,
            "records": [pc_st_ok["records"][0], pc_ep0_rec],
            "pending_admit_records": [{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "pending_admit_op": "ad-first-1", "pending_admit_run_id": "run-old", "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0}],
        }
        pc_wk_ep0 = _wrap_env({
            "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
            "inventory_epoch": 3, "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
            "workers": [{"id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 2, "last_worker_instance_id": "b" * 32, "eligible": True, "routable_cold": True, "maint": False, "load_stale": False, "uncertain_safety": False, "uncertain_tier_safety": False, "v2_transport_verified": True, "v2_handshake_transport_veto": False, "rdp_selector_contract": 2, "has_seen_authoritative_rdp_allow": True}],
            "unsettled_worker_writes": [{
                "kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
                "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-first-1",
            }],
        })
        auth_1 = json.dumps([{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "mode": "reservation_only", "op_ids": ["ad-resv-1"]}])
        auth_2_partial = json.dumps([{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "mode": "reservation_only", "op_ids": ["ad-resv-a"]}])
        auth_2_full = json.dumps([{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "mode": "reservation_only", "op_ids": ["ad-resv-a", "ad-resv-b"]}])
        auth_ep0 = json.dumps([{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "mode": "epoch0_worker_ext", "op_ids": ["ad-first-1"]}])
        b3_pc_ref = _wrap_env({"ok": True, "router_run_id": "run-pc", "inventory_epoch": 3, "refreshed_workers": ["ring-b"]})
        b3_pc_dr = _wrap_env({"draining": True, "owner": "op-b3", "generation": 5, "router_run_id": "run-pc", "safety_store_id": self.ssid, "active_requests": 0, "active_streams": 0, "parse_inflight": 0, "upstream_inflight": 0, "pending_settlement": 0})
        b3_pc_wk_ep0 = _b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=[{
            "kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
            "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-first-1",
        }])
        for py_fl in ([], ["-O"]):
            pr_pc_ok = _run_path_c(py_fl, pc_dr_ok, pc_wk_ok, pc_st_ok, auth_1, "yes")
            self.assertEqual(pr_pc_ok.returncode, 0, (py_fl, pr_pc_ok.stderr))
            pay_1 = json.loads(pr_pc_ok.stdout)
            self.assertTrue(pay_1["allow_maintenance_drain"])
            self.assertEqual(pay_1["authorized_excluded"][0]["authorized_admit_op_ids"], ["ad-resv-1"])
            # Two reservations on same target -> authorizing BOTH emits ONE grouped item with both op IDs!
            pr_pc_2ok = _run_path_c(py_fl, pc_dr_ok, pc_wk_two_ops, pc_st_ok, auth_2_full, "yes")
            self.assertEqual(pr_pc_2ok.returncode, 0, (py_fl, pr_pc_2ok.stderr))
            pay_2 = json.loads(pr_pc_2ok.stdout)
            self.assertEqual(len(pay_2["authorized_excluded"]), 1)
            self.assertEqual(pay_2["authorized_excluded"][0]["authorized_admit_op_ids"], ["ad-resv-a", "ad-resv-b"])
            # First-admission epoch-0 worker_ext crash with durable pending_admit_records[] succeeds on clean
            # epoch WITHOUT allow_maintenance_drain (and requires Step B3 attestation + allow_maintenance_drain=true on unclean epoch)!
            pr_ep0_clean = _run_path_c(py_fl, pc_dr_ok, pc_wk_ep0, pc_st_ep0, auth_ep0, "no")
            self.assertEqual(pr_ep0_clean.returncode, 0, (py_fl, pr_ep0_clean.stderr))
            pay_ep0 = json.loads(pr_ep0_clean.stdout)
            self.assertFalse(pay_ep0["allow_maintenance_drain"])
            self.assertEqual(pay_ep0["authorized_excluded"][0]["target"]["committed_reg_epoch"], 0)
            self.assertEqual(pay_ep0["authorized_excluded"][0]["target"]["stale_pending_admit_op"], "ad-first-1")
            self.assertEqual(pay_ep0["authorized_excluded"][0]["authorized_admit_op_ids"], ["ad-first-1"])
            st_ep0_unclean = {**pc_st_ep0, "unclean_crash_epoch": 2}
            pr_ep0_b3 = _run_b3_batch(py_fl, b3_pc_ref, b3_pc_dr, b3_pc_wk_ep0, b3_pc_wk_ep0, st_ep0_unclean, b3_ld_ok, auth_ep0, run_id="run-pc")
            self.assertEqual(pr_ep0_b3.returncode, 0, (py_fl, pr_ep0_b3.stderr))
            pr_ep0_unclean_ok = _run_path_c(py_fl, pc_dr_ok, pc_wk_ep0, st_ep0_unclean, auth_ep0, "yes", b3_att=pr_ep0_b3.stdout)
            self.assertEqual(pr_ep0_unclean_ok.returncode, 0, (py_fl, pr_ep0_unclean_ok.stderr))
            for dr_c, wk_c, st_c, auth_c, maint_c, want_pc_err in (
                (_wrap_env({"draining": True, "router_run_id": "run-pc", "safety_store_id": self.ssid}), pc_wk_ok, pc_st_ok, auth_1, "yes", "undrained router"),
                (pc_dr_ok, pc_wk_ok, {k: v for k, v in pc_st_ok.items() if k != "records"}, auth_1, "yes", "missing required durable inventory"),
                (pc_dr_ok, pc_wk_ok, {k: v for k, v in pc_st_ok.items() if k != "pending_admit_records"}, auth_1, "yes", "missing required durable inventory"),
                (pc_dr_ok, pc_wk_ok, {k: v for k, v in pc_st_ok.items() if k != "active_stop_fences"}, auth_1, "yes", "missing required durable inventory"),
                (pc_dr_ok, pc_wk_ok, {**pc_st_ok, "records": None}, auth_1, "yes", "missing required durable inventory"),
                (pc_dr_ok, pc_wk_ok, {**pc_st_ok, "db_exists": False}, auth_1, "yes", "missing/non-persistent"),
                (pc_dr_ok, pc_wk_ok, {**pc_st_ok, "active_stop_fences": [{"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000"}]}, auth_1, "yes", "active stop fence"),
                (pc_dr_ok, pc_wk_ok, {**pc_st_ok, "records": [pc_st_ok["records"][0], pc_ep0_rec], "pending_admit_records": pc_st_ep0["pending_admit_records"]}, auth_1, "yes", "durable records[] has an existing row"),
                (pc_dr_ok, pc_wk_ok, {**pc_st_ok, "pending_admit_records": [{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "pending_admit_op": "ad-resv-1", "pending_admit_run_id": "run-old", "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0}]}, auth_1, "yes", "orphan pending_admit_records[]"),
                (pc_dr_ok, pc_wk_two_ops, pc_st_ok, auth_2_partial, "yes", "op_ids mismatch"),
                (pc_dr_ok, pc_wk_ep0, st_ep0_unclean, auth_ep0, "no", "unclean/unverified crash epoch"),
                (pc_dr_ok, pc_wk_ep0, st_ep0_unclean, auth_ep0, "yes", "check-b3 --mode path-c-batch"),
                (pc_dr_ok, pc_wk_ep0, {**pc_st_ep0, "records": [pc_st_ok["records"][0], {**pc_ep0_rec, "committed_reg_epoch": 1}], "pending_admit_records": [{**pc_st_ep0["pending_admit_records"][0], "committed_reg_epoch": 1}]}, auth_ep0, "yes", "previously committed worker must use Path 0/A/B"),
                (pc_dr_ok, _wrap_env({"draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False, "workers": [{"id": "ring-b", "url": "http://198.51.100.21:8000", "eligible": True, "routable_cold": True}], "unsettled_worker_writes": []}), pc_st_ok, auth_1, "yes", "found zero live unsettled_worker_writes"),
                (pc_dr_ok, _wrap_env({"draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False, "workers": [], "unsettled_worker_writes": [{"kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000", "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-resv-1"}]}), pc_st_ok, auth_1, "yes", "unaccounted absent/pending durable records[]"),
                (pc_dr_ok, _wrap_env({"draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False, "workers": [], "unsettled_worker_writes": [{"kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000", "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-resv-1"}]}), {**pc_st_ok, "records": []}, auth_1, "yes", "zero healthy survivors"),
            ):
                pr_pc_bad = _run_path_c(py_fl, dr_c, wk_c, st_c, auth_c, maint_c)
                self.assertNotEqual(pr_pc_bad.returncode, 0, (py_fl, want_pc_err))
                self.assertIn(want_pc_err, pr_pc_bad.stderr, py_fl)

        # 6. v4.2 URL parity (:0 != :80, trailing '/', RFC-3986 reg-name, >256 bound), workers[].endpoint projection
        #    (conflicting / explicit null / malformed <host> / overlength), startup pending_add conflicts, AND
        #    clean_shutdown_allowed == False rejected BEFORE rank probes & smoke in BOTH off-pool AND in-pool modes!
        self.assertEqual(ds_fleet._canonical_endpoint_key("http://198.51.100.11:0"), "http://198.51.100.11:0")
        self.assertEqual(ds_fleet._canonical_endpoint_key("http://198.51.100.11:80"), "http://198.51.100.11:80")
        self.assertNotEqual(
            ds_fleet._canonical_endpoint_key("http://198.51.100.11:0"),
            ds_fleet._canonical_endpoint_key("http://198.51.100.11:80"),
        )
        self.assertEqual(ds_fleet._canonical_endpoint_key("http://198.51.100.11:8000/"), "http://198.51.100.11:8000")

        with tempfile.TemporaryDirectory() as td_v4:
            tdir_v4 = pathlib.Path(td_v4)
            sdb_v4 = tdir_v4 / "state.db"
            sdb_v4.write_bytes(b"sqlite")

            def _assert_no_smoke_calls(calls: list[tuple[str, dict[str, Any]]], ctx: Any) -> None:
                smoke_reqs = [
                    req for _, req in calls
                    if req.get("smoke") or req.get("rdp_smoke")
                    or (req.get("router") or {}).get("smoke")
                    or (req.get("router") or {}).get("rdp_smoke")
                ]
                self.assertEqual(smoke_reqs, [], (ctx, smoke_reqs))

            # 6a. Real _REMOTE_PROBE_PY workers[].endpoint conflict, explicit null, malformed <host>, AND port :0 vs :80 conflict
            #     rejected with ZERO rank probes AND ZERO smoke calls in BOTH off-pool AND in-pool modes!
            for off_m in (False, True):
                for c_lbl, w_mut, want_pat in (
                    (
                        "workers_conflicting_endpoint",
                        {"workers_extra_field": ("endpoint", "http://198.51.100.11:8000")},
                        "contains conflicting endpoint=",
                    ),
                    (
                        "workers_explicit_null_endpoint",
                        {"workers_extra_field": ("endpoint", None)},
                        "contains explicit null endpoint",
                    ),
                    (
                        "workers_malformed_angle_bracket_host",
                        {"workers_extra_field": ("endpoint", "http://bad<host>:8000")},
                        "contains malformed endpoint",
                    ),
                    (
                        "workers_port_0_vs_80_conflict",
                        {"workers_override": ("http://198.51.100.21:0", "http://198.51.100.21:80")},
                        "contains conflicting endpoint=",
                    ),
                    (
                        "clean_shutdown_allowed_false",
                        {"clean_shutdown_allowed": False},
                        "requires clean_shutdown_allowed=true",
                    ),
                    (
                        "startup_pending_add_id_conflict",
                        {"pending_add_ids": ["ring-b"]},
                        "concurrent pending admission",
                    ),
                    (
                        "startup_pending_add_endpoint_alias_conflict",
                        {"pending_add_endpoints": ["http://198.51.100.21:8000"]},
                        "concurrent pending admission",
                    ),
                    (
                        "pending_add_malformed_angle_bracket",
                        {"pending_add_endpoints": ["http://bad<host>:8000"]},
                        "pending_add_endpoints contains malformed endpoint URL",
                    ),
                ):
                    live_w_list = [{
                        "id": "ring-b", "url": "http://198.51.100.21:8000",
                        "expected_hosts": ["b1", "b2", "b3", "b4"],
                        "eligible": True, "routable_cold": True, "state": "healthy", "maint": False,
                        "models": ["deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"],
                        "reg_gen": 1, "committed_reg_epoch": 1, "last_worker_instance_id": "b" * 32,
                    }]
                    if not off_m:
                        live_w_list.insert(0, {
                            "id": "ring-a", "url": "http://198.51.100.11:8000",
                            "expected_hosts": ["a1", "a2", "a3", "a4"],
                            "eligible": True, "routable_cold": True, "state": "healthy", "maint": False,
                            "models": ["deepseek-flash", "deepseek-v4.1-flash", "deepseek-v4.1-flash-1214"],
                            "reg_gen": 1, "committed_reg_epoch": 1, "last_worker_instance_id": "a" * 32,
                        })
                    if "workers_extra_field" in w_mut:
                        fk, fv = w_mut["workers_extra_field"]
                        live_w_list[-1][fk] = fv
                    if "workers_override" in w_mut:
                        u0, e0 = w_mut["workers_override"]
                        live_w_list[-1]["url"] = u0
                        live_w_list[-1]["endpoint"] = e0
                    raw_w_v4 = {
                        "router_run_id": "run-v4", "draining": False, "ephemeral_state": False,
                        "safety_store_persistent": True, "safety_store_dirty": False,
                        "clean_shutdown_allowed": w_mut.get("clean_shutdown_allowed", True),
                        "safety_store_id": self.ssid, "admit_generation": 1, "inventory_epoch": 2,
                        "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0, "in_flight_admin_writes": 0,
                        "allowed_worker_urls": ["http://198.51.100.11:8000", "http://198.51.100.21:8000"],
                        "pending_delete_workers": [],
                        "pending_add_ids": w_mut.get("pending_add_ids", []),
                        "pending_add_endpoints": w_mut.get("pending_add_endpoints", []),
                        "unsettled_worker_writes": [], "quarantined_startup_workers": [],
                        "endpoint_stop_fences": ([{
                            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-v4",
                            "fence_gen": 2, "removal_committed": True, "coverage_verified": True,
                            "auth_mode": "coverage_verified", "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                        }] if off_m else []),
                        "workers": live_w_list,
                    }
                    f_dr_v4 = tdir_v4 / f"dr_{int(off_m)}_{c_lbl}.py"
                    f_dr_v4.write_text(f"import json\nprint(json.dumps({raw_w_v4!r}))\n", encoding="utf-8")
                    f_rb_v4 = tdir_v4 / f"rb_{int(off_m)}_{c_lbl}.py"
                    ss_v4 = {
                        "db_exists": True, "safety_store_persistent": True, "safety_store_id": self.ssid,
                        "resolved_db_path": str(sdb_v4), "active_run": 1, "store_lock_uncontested": False,
                        "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
                        "pending_admit_records": [],
                        "records": [
                            {
                                "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
                                "committed_registered": (not off_m), "committed_reg_epoch": 1, "coverage_rev": 1,
                                "pending_admit_op": None, "pending_admit_run_id": None,
                            },
                            {
                                "worker_id": "ring-b", "url": "http://198.51.100.21:8000",
                                "committed_registered": True, "committed_reg_epoch": 1, "coverage_rev": 1,
                                "pending_admit_op": None, "pending_admit_run_id": None,
                            },
                        ],
                        "active_stop_fences": ([{
                            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-v4",
                            "fence_gen": 2, "removal_committed": True, "coverage_verified": True,
                            "auth_mode": "coverage_verified", "active": True,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                        }] if off_m else []),
                    }
                    f_rb_v4.write_text(f"#!/usr/bin/env python3\nimport json\nprint(json.dumps({ss_v4!r}))\n", encoding="utf-8")
                    os.chmod(f_rb_v4, 0o755)
                    p_v4 = subprocess.run(
                        [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                        input=json.dumps({
                            "mode": "verify", "units": [], "symlinks": [],
                            "router": {
                                "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                                "dr_admin": str(f_dr_v4), "router_bin": str(f_rb_v4),
                                "cp_keys": str(tdir_v4 / "no-cp"), "client_keys": str(tdir_v4 / "no-ck"),
                                "state_path": str(sdb_v4), "workers_env_file": str(tdir_v4 / "no-wenv"),
                                "host_credit_env_file": str(tdir_v4 / "no-hc"), "lane_key_env": str(tdir_v4 / "no-lk"),
                            },
                        }),
                        capture_output=True, text=True, timeout=15,
                    )
                    self.assertEqual(p_v4.returncode, 0, p_v4.stderr)
                    proj_v4 = json.loads(p_v4.stdout)["router"]

                    def _h_v4(ssh: str, req: dict[str, Any], pr: dict[str, Any] = proj_v4, om: bool = off_m) -> dict[str, Any]:
                        d = self._verify_ok_handler(ssh, req, exclude_ring_in_env=("ring-a" if om else None))
                        if "router" in d:
                            # Feed ACTUAL projected workers[] directly (preserving projected endpoint/url/clean_shutdown/pending_add)!
                            d["router"]["workers"]["workers"] = pr["workers"]["workers"]
                            d["router"]["workers"]["clean_shutdown_allowed"] = pr["workers"]["clean_shutdown_allowed"]
                            d["router"]["workers"]["pending_add_ids"] = pr["workers"]["pending_add_ids"]
                            d["router"]["workers"]["pending_add_endpoints"] = pr["workers"]["pending_add_endpoints"]
                            d["router"]["workers"]["endpoint_stop_fences"] = pr["workers"]["endpoint_stop_fences"]
                            d["router"]["safety_store"]["active_stop_fences"] = pr["safety_store"]["active_stop_fences"]
                        return d

                    fr_v4 = FakeRunner(_h_v4)
                    r_v4 = ds_fleet.cmd_verify(
                        self.cfg, self.reg, fr_v4,
                        ring_id=("ring-a" if off_m else None),
                        off_pool=off_m,
                        expected_stop_fence_op_id=("sf-v4" if off_m else None),
                        smoke=True,
                    )
                    self.assertFalse(r_v4["ok"], (off_m, c_lbl))
                    self.assertTrue(any(want_pat in f for f in r_v4["failures"]), (off_m, c_lbl, r_v4["failures"]))
                    # Pre-rank router guard validation MUST abort with ZERO rank probes AND ZERO smoke calls in BOTH modes!
                    rank_calls_v4 = [ssh for ssh, _ in fr_v4.calls if "198.51.100.10" not in ssh]
                    self.assertEqual(rank_calls_v4, [], (off_m, c_lbl, rank_calls_v4))
                    _assert_no_smoke_calls(fr_v4.calls, (off_m, c_lbl))

            # 6b. Positive RFC-3986 authority acceptance parity with router/src/auth.rs:596-669 (trailing-dot DNS,
            #     underscores, trailing '/', explicit :0 in a cleanly retired historical safety_store.records entry
            #     with committed_registered=False & pending_admit_op=None -> MUST NOT false-positive reject!)
            for valid_auth in (
                "http://node1.example.:8000",
                "http://node_1.internal:8000/",
                "http://198.51.100.99:0",
                "http://[::ffff:198.51.100.99]:8000/",
            ):
                self.assertIsNotNone(ds_fleet._validate_strict_worker_url(valid_auth), valid_auth)
                def _h_auth_ok(ssh: str, req: dict[str, Any], va: str = valid_auth) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req)
                    if "router" in d:
                        d["router"]["safety_store"]["records"].append({
                            "worker_id": "unrelated-hist", "url": va,
                            "committed_registered": False, "committed_reg_epoch": 1, "pending_admit_op": None,
                        })
                    return d
                r_aok = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_h_auth_ok))
                self.assertTrue(r_aok["ok"], (valid_auth, r_aok["failures"]))

            # 6c. v4-R1-H4 + M3: Missing startup member in live /workers, absent/uncommitted/mismatched durable
            #     safety_store.records (projected through ACTUAL _REMOTE_PROBE_PY!), AND missing/null/malformed
            #     safety_store_dirty MUST ALL abort at Phase 1 with ZERO rank probes AND ZERO smoke calls!
            for off_m in (False, True):
                for m_lbl, m_fn, m_pat in (
                    (
                        "missing_live_startup_member_ring_b",
                        lambda d, om=off_m: d["router"]["workers"].__setitem__(
                            "workers", [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-b"]
                        ),
                        "startup WORKERS_JSON member 'ring-b'",
                    ),
                    (
                        "empty_durable_records",
                        lambda d, om=off_m: d["router"]["safety_store"].__setitem__("records", []),
                        "missing committed durable registration record",
                    ),
                    (
                        "uncommitted_durable_record",
                        lambda d, om=off_m: d["router"]["safety_store"]["records"][-1].__setitem__("committed_registered", False),
                        "committed_registered=False != true",
                    ),
                    (
                        "mismatched_durable_committed_reg_epoch",
                        lambda d, om=off_m: d["router"]["safety_store"]["records"][-1].__setitem__("committed_reg_epoch", 9),
                        "durable committed_reg_epoch=9 != live committed_reg_epoch=1",
                    ),
                    (
                        "durable_record_pending_admit_op",
                        lambda d, om=off_m: d["router"]["safety_store"]["records"][-1].__setitem__("pending_admit_op", "ad-stale-1"),
                        "missing explicit null pending_admit_op",
                    ),
                    (
                        "durable_record_omitted_pending_admit_op",
                        lambda d, om=off_m: d["router"]["safety_store"]["records"][-1].pop("pending_admit_op", None),
                        "missing explicit null pending_admit_op",
                    ),
                    (
                        "durable_record_malformed_dict_pending_admit_op",
                        lambda d, om=off_m: d["router"]["safety_store"]["records"][-1].__setitem__("pending_admit_op", "<invalid_non_scalar>"),
                        "missing explicit null pending_admit_op",
                    ),
                    (
                        "safety_store_dirty_missing",
                        lambda d, om=off_m: d["router"]["workers"].pop("safety_store_dirty", None),
                        "safety_store_dirty=None != false",
                    ),
                    (
                        "safety_store_dirty_null",
                        lambda d, om=off_m: d["router"]["workers"].__setitem__("safety_store_dirty", None),
                        "safety_store_dirty=None != false",
                    ),
                    (
                        "safety_store_dirty_string_false",
                        lambda d, om=off_m: d["router"]["workers"].__setitem__("safety_store_dirty", "false"),
                        "safety_store_dirty='false' != false",
                    ),
                    (
                        "safety_store_dirty_int_zero",
                        lambda d, om=off_m: d["router"]["workers"].__setitem__("safety_store_dirty", 0),
                        "safety_store_dirty=0 != false",
                    ),
                ):
                    def _h_m4(ssh: str, req: dict[str, Any], fn: Any = m_fn, om: bool = off_m) -> dict[str, Any]:
                        d = self._verify_ok_handler(ssh, req, exclude_ring_in_env=("ring-a" if om else None))
                        if "router" in d:
                            if om:
                                d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                                fa = {
                                    "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-m4",
                                    "fence_gen": 2, "removal_committed": True, "coverage_verified": True,
                                    "auth_mode": "coverage_verified", "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                                }
                                d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                                d["router"]["safety_store"]["active_stop_fences"] = [
                                    {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}
                                ]
                            fn(d)
                        return d

                    fr_m4 = FakeRunner(_h_m4)
                    r_m4 = ds_fleet.cmd_verify(
                        self.cfg, self.reg, fr_m4,
                        ring_id="ring-a", off_pool=off_m,
                        expected_stop_fence_op_id=("sf-m4" if off_m else None),
                        smoke=True,
                    )
                    self.assertFalse(r_m4["ok"], (off_m, m_lbl))
                    self.assertTrue(any(m_pat in f for f in r_m4["failures"]), (off_m, m_lbl, r_m4["failures"]))
                    self.assertEqual([ssh for ssh, _ in fr_m4.calls if "198.51.100.10" not in ssh], [], (off_m, m_lbl))
                    _assert_no_smoke_calls(fr_m4.calls, (off_m, m_lbl))

            # Verify ACTUAL _REMOTE_PROBE_PY projects safety_store.records cleanly AND preserves malformed non-scalar pending_admit_op as sentinel!
            f_dr_pr = tdir_v4 / "dr_rec_proj.py"
            f_dr_pr.write_text('import json\nprint(json.dumps({"workers": []}))\n', encoding="utf-8")
            f_rb_pr = tdir_v4 / "rb_rec_proj.py"
            f_rb_pr.write_text(
                '#!/usr/bin/env python3\nimport json\nprint(json.dumps({'
                '"db_exists": True, "safety_store_persistent": True, "active_run": 1, "store_lock_uncontested": False, '
                '"unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0, '
                f'"safety_store_id": "{self.ssid}", "resolved_db_path": "{sdb_v4}", '
                '"active_stop_fences": [], "pending_admit_records": [], '
                '"records": [{"worker_id": "ring-b", "url": "http://198.51.100.21:8000", '
                '"committed_registered": True, "committed_reg_epoch": 3, "coverage_rev": 2, '
                '"pending_admit_op": None, "pending_admit_run_id": None, "secret_extra": "DROP_ME"}, '
                '{"worker_id": "ring-a", "url": "http://198.51.100.11:8000", '
                '"committed_registered": False, "committed_reg_epoch": 1, "coverage_rev": 1, '
                '"pending_admit_op": {"nested": "bad"}, "pending_admit_run_id": None}]'
                '}))\n',
                encoding="utf-8",
            )
            os.chmod(f_rb_pr, 0o755)
            p_rp = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "verify", "units": [], "symlinks": [],
                    "router": {
                        "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                        "dr_admin": str(f_dr_pr), "router_bin": str(f_rb_pr),
                        "cp_keys": str(tdir_v4 / "no-cp"), "client_keys": str(tdir_v4 / "no-ck"),
                        "state_path": str(sdb_v4), "workers_env_file": str(tdir_v4 / "no-wenv"),
                        "host_credit_env_file": str(tdir_v4 / "no-hc"), "lane_key_env": str(tdir_v4 / "no-lk"),
                    },
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_rp.returncode, 0, p_rp.stderr)
            proj_recs = json.loads(p_rp.stdout)["router"]["safety_store"]["records"]
            self.assertEqual(len(proj_recs), 2)
            self.assertEqual(proj_recs[0]["worker_id"], "ring-b")
            self.assertIs(proj_recs[0]["committed_registered"], True)
            self.assertEqual(proj_recs[0]["committed_reg_epoch"], 3)
            self.assertNotIn("secret_extra", proj_recs[0])
            self.assertEqual(proj_recs[1]["pending_admit_op"], "<invalid_non_scalar>")

            # 6d. v4-R2/R3 regressions: H1 (omitted/malformed pending_admit_op), H2/H3 (full verify/status/preflight redaction),
            #     H6 (excluded durable checks), M2/M3 (real-field Phase 1.5 early-abort with healthy + failing sibling)!
            def _h_inelig_sib(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    for w in d["router"]["workers"]["workers"]:
                        if w["id"] == "ring-b":
                            w["eligible"] = False
                            w["routable_cold"] = False
                            w["state"] = "unhealthy"
                return d

            fr_in = FakeRunner(_h_inelig_sib)
            r_in = ds_fleet.cmd_verify(self.cfg, self.reg, fr_in, ring_id="ring-a", smoke=True)
            self.assertFalse(r_in["ok"])
            self.assertTrue(any("startup WORKERS_JSON member 'ring-b' not eligible/routable_cold" in f for f in r_in["failures"]), r_in["failures"])
            self.assertEqual([ssh for ssh, _ in fr_in.calls if "198.51.100.10" not in ssh], [])
            self.assertEqual([req for _, req in fr_in.calls if req.get("smoke") or req.get("rdp_smoke") or (req.get("router") or {}).get("smoke") or (req.get("router") or {}).get("rdp_smoke")], [])

            for h6_lbl, h6_mut, h6_pat in (
                ("fenced_target_still_committed_registered", lambda recs: recs[0].__setitem__("committed_registered", True), "still durably registered"),
                ("fenced_target_missing_record", lambda recs: recs.pop(0), "missing durable record"),
                ("fenced_target_pending_admit", lambda recs: recs[0].__setitem__("pending_admit_op", "ad-leftover"), "missing explicit null pending_admit_op"),
                ("fenced_target_omitted_pending_admit", lambda recs: recs[0].pop("pending_admit_op", None), "missing explicit null pending_admit_op"),
                ("fenced_target_malformed_pending_admit", lambda recs: recs[0].__setitem__("pending_admit_op", "<invalid_non_scalar>"), "missing explicit null pending_admit_op"),
            ):
                def _h_h6(ssh: str, req: dict[str, Any], fn: Any = h6_mut) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-h6", "fence_gen": 2, "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                        d["router"]["safety_store"]["active_stop_fences"] = [{**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}]
                        fn(d["router"]["safety_store"]["records"])
                    return d

                fr_h6 = FakeRunner(_h_h6)
                r_h6 = ds_fleet.cmd_verify(self.cfg, self.reg, fr_h6, ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-h6", smoke=True)
                self.assertFalse(r_h6["ok"], h6_lbl)
                self.assertTrue(any(h6_pat in f for f in r_h6["failures"]), (h6_lbl, r_h6["failures"]))
                self.assertEqual([ssh for ssh, _ in fr_h6.calls if "198.51.100.10" not in ssh], [], h6_lbl)

            #     - M2/M3: Phase 1.5 early-abort with REAL fixture keys (engine_auth, api_key_file_check, pre_listener/post_listener)
            #       in a 3-ring fleet (ring-a target, ring-b FAILING sibling, ring-c HEALTHY sibling!) asserting exact
            #       failure reasons, successful sibling probe delivery, ZERO target probes, and ZERO smoke payloads!
            multi_src = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
            ring_c_toml = """
[[rings]]
id = "ring-c"
topology = "tp4-switched"
profile = "tp4-strict-decode-reuse"
bind_host = "198.51.100.31"
port = 8000
allow_remote_bind = true
max_slots = 32
max_body_mib = 384
model_name = "deepseek-v4.1-flash"
model_aliases = ["deepseek-flash"]
pack_dir = "/srv/models/ds41-pack"
tokenizer_path = "/srv/models/ds41-pack/tokenizer.json"
nvme_kv_root = "/var/cache/ds41-nvme-kv"
nvme_kv_gib = 128
nvme_kv_min_free_gib = 32
api_key_file = "/etc/ds41-fleet/secrets/ring-c.api-key"
admin_sock = "/run/ds41-fleet/ring-c.admin.sock"
maint_file = "/run/ds41-fleet/ring-c.MAINT"
verbs = "rocep1s0f0:5,roceP2p1s0f0:5"
roce_port = 29610

[rings.vision]
mode = "builtin"

[rings.rdp]
enabled = false

[[rings.nodes]]
rank = 0
ssh = "ds41@198.51.100.31"
roce_ip = "203.0.113.31"
load_key = "c1"

[[rings.nodes]]
rank = 1
ssh = "ds41@198.51.100.32"
roce_ip = "203.0.113.32"
load_key = "c2"

[[rings.nodes]]
rank = 2
ssh = "ds41@198.51.100.33"
roce_ip = "203.0.113.33"
load_key = "c3"

[[rings.nodes]]
rank = 3
ssh = "ds41@198.51.100.34"
roce_ip = "203.0.113.34"
load_key = "c4"
"""
            cfg3_m3 = ds_fleet.load_and_validate_config(_write_toml(tdir_v4, "three_m3.toml", multi_src + ring_c_toml), self.reg)
            for m2_lbl, m2_mut, want_m2_pat in (
                (
                    "sibling_auth_401",
                    lambda d: d["engine_auth"].update({"status": 401, "ok": False, "error": "http_401"}),
                    "authenticated /v1/models",
                ),
                (
                    "sibling_lane_key_mismatch",
                    lambda d: d["api_key_file_check"].__setitem__("secret_sha256", "0" * 64),
                    "lane API key SHA-256",
                ),
                (
                    "sibling_listener_unowned",
                    lambda d: (
                        d["pre_listener"].update({"owned_by_pid": False, "state": "owned_by_other_pid"}),
                        d["post_listener"].update({"owned_by_pid": False, "state": "owned_by_other_pid"}),
                    ),
                    "TCP listener",
                ),
            ):
                sib_probed = {"b": 0, "c": 0}

                def _h_m2(ssh: str, req: dict[str, Any], fn: Any = m2_mut, sp_c: dict[str, int] = sib_probed) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a", cfg_override=cfg3_m3)
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-m2", "fence_gen": 2, "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                        d["router"]["safety_store"]["active_stop_fences"] = [{**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}]
                    elif "198.51.100.21" in ssh:
                        sp_c["b"] += 1
                        fn(d)
                    elif "198.51.100.31" in ssh:
                        sp_c["c"] += 1
                    return d

                fr_m2 = FakeRunner(_h_m2)
                r_m2 = ds_fleet.cmd_verify(cfg3_m3, self.reg, fr_m2, ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-m2", smoke=True)
                self.assertFalse(r_m2["ok"], m2_lbl)
                self.assertEqual(sib_probed["b"], 1, (m2_lbl, sib_probed))
                self.assertEqual(sib_probed["c"], 1, (m2_lbl, sib_probed))
                self.assertTrue(any(want_m2_pat in f for f in r_m2["failures"]), (m2_lbl, r_m2["failures"]))
                self.assertFalse(any("KeyError" in f for f in r_m2["failures"]), (m2_lbl, r_m2["failures"]))
                target_calls_m2 = [ssh for ssh, _ in fr_m2.calls if any(ip in ssh for ip in ("198.51.100.11", "198.51.100.12", "198.51.100.13", "198.51.100.14"))]
                self.assertEqual(target_calls_m2, [], (m2_lbl, target_calls_m2))
                smoke_calls_m2 = [
                    req for _, req in fr_m2.calls
                    if req.get("smoke") or req.get("rdp_smoke") or (req.get("router") or {}).get("smoke") or (req.get("router") or {}).get("rdp_smoke")
                ]
                self.assertEqual(smoke_calls_m2, [], (m2_lbl, smoke_calls_m2))

            #     - H2 + H3: Full serialized CLI JSON stdout+stderr MUST NEVER leak unconfigured IDs/URLs across ALL THREE
            #       commands (verify: allowlist/guard/alias/live-url/records/workers_env; status: workers_env+workers; preflight: router_workers_env.values)!
            canary_id = "UNCONFIGURED_CANARY_ID_777"
            canary_ep = "http://203.0.113.250:9999"
            canary_bad_ep = "http://bad<canary>:9999"

            def _h_h3_verify(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(
                        [{"id": canary_id, "url": canary_ep, "expected_hosts": ["x1"]}], separators=(",", ":")
                    )
                    d["router"]["workers"]["allowed_worker_urls"] = [canary_ep]
                    d["router"]["workers"]["pending_add_endpoints"] = [canary_bad_ep]
                    d["router"]["workers"]["workers"][0]["url"] = canary_ep
                    d["router"]["workers"]["workers"].append({"id": canary_id, "url": "http://198.51.100.11:8000"})
                    d["router"]["workers"]["endpoint_stop_fences"] = [{
                        "worker_id": canary_id, "endpoint": canary_ep, "op_id": "sf-c", "fence_gen": 1,
                        "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }]
                    d["router"]["safety_store"]["active_stop_fences"] = [{
                        "worker_id": canary_id, "endpoint": canary_ep, "op_id": "sf-c", "fence_gen": 1,
                        "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "active": True,"auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1",
                    }]
                    d["router"]["safety_store"]["records"].append({"worker_id": canary_id, "url": canary_bad_ep})
                return d

            h3_out, h3_err = io.StringIO(), io.StringIO()
            with redirect_stdout(h3_out), redirect_stderr(h3_err):
                rc_h3 = ds_fleet.main(
                    ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "verify", "--ring", "ring-a"],
                    runner=FakeRunner(_h_h3_verify),
                )
            self.assertEqual(rc_h3, 1)
            full_v_out = h3_out.getvalue() + h3_err.getvalue()
            for tok_c in (canary_id, canary_ep, canary_bad_ep):
                self.assertNotIn(tok_c, full_v_out)

            # status CLI redaction canary
            st_out, st_err = io.StringIO(), io.StringIO()
            with redirect_stdout(st_out), redirect_stderr(st_err):
                ds_fleet.main(
                    ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "status"],
                    runner=FakeRunner(_h_h3_verify),
                )
            full_st_out = st_out.getvalue() + st_err.getvalue()
            for tok_c in (canary_id, canary_ep, canary_bad_ep):
                self.assertNotIn(tok_c, full_st_out)

            # preflight CLI redaction canary (checks.router_workers_env.values + host_credit_env.values + unexpected_keys!)
            canary_shm = "/dev/shm/CANARY_SECRET_SHM_999"
            canary_key = "CANARY_SECRET_ENV_KEY_888"
            canary_host = "CANARY_UNCONFIGURED_HOST_666"
            canary_db = "/var/tmp/CANARY_SECRET_DB_555.db"
            canary_diag = "/var/tmp/CANARY_SECRET_DIAG_444"
            canary_rd = "CANARY_RAW_READINESS_BODY_333"

            def _h_h3_preflight(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._preflight_ok_handler(ssh, req)
                d["checks"]["host_credit_env"]["values"]["DS41_HOST_CREDIT_SHM"] = canary_shm
                d["checks"]["host_credit_env"]["unexpected_keys"] = [canary_key]
                if req.get("router_workers_env_file"):
                    d["checks"]["router_workers_env"]["values"]["WORKERS_JSON"] = json.dumps(
                        [{"id": canary_id, "url": canary_ep, "expected_hosts": [canary_host]}], separators=(",", ":")
                    )
                    d["checks"]["router_workers_env"]["values"]["ALLOWED_WORKER_URLS"] = canary_ep
                    d["checks"]["router_workers_env"]["unexpected_keys"] = [canary_key]
                return d

            pf_out, pf_err = io.StringIO(), io.StringIO()
            with redirect_stdout(pf_out), redirect_stderr(pf_err):
                rc_pf_c = ds_fleet.main(
                    ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "preflight"],
                    runner=FakeRunner(_h_h3_preflight),
                )
            self.assertEqual(rc_pf_c, 1)
            full_pf_out = pf_out.getvalue() + pf_err.getvalue()
            for tok_pf in (canary_id, canary_ep, canary_shm, canary_key, canary_host):
                self.assertNotIn(tok_pf, full_pf_out)

            # R4-H1: Stop-fence missing clearing_by & non-positive fence_gen (0 / True) MUST abort in Phase 1 with
            # ZERO rank probes and ZERO smoke calls on BOTH target --off-pool AND --also-excluded-ring!
            for sf_lbl, sf_mut, want_sf_pat in (
                ("target_missing_clearing_by", lambda fa, da: fa.pop("clearing_by", None), "missing explicit null clearing_by"),
                ("target_fence_gen_zero", lambda fa, da: (fa.__setitem__("fence_gen", 0), da.__setitem__("fence_gen", 0)), "non-positive fence_gen"),
                ("target_fence_gen_bool", lambda fa, da: (fa.__setitem__("fence_gen", True), da.__setitem__("fence_gen", True)), "non-positive fence_gen"),
            ):
                def _h_sf_r4(ssh: str, req: dict[str, Any], fn: Any = sf_mut) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-r4", "fence_gen": 2, "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                        da = {k: v for k, v in fa.items() if k != "clearing_by"}
                        da["active"] = True
                        fn(fa, da)
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                        d["router"]["safety_store"]["active_stop_fences"] = [da]
                    return d

                fr_sf = FakeRunner(_h_sf_r4)
                r_sf = ds_fleet.cmd_verify(self.cfg, self.reg, fr_sf, ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-r4", smoke=True)
                self.assertFalse(r_sf["ok"], sf_lbl)
                self.assertTrue(any(want_sf_pat in f for f in r_sf["failures"]), (sf_lbl, r_sf["failures"]))
                self.assertEqual([ssh for ssh, _ in fr_sf.calls if "198.51.100.10" not in ssh], [], sf_lbl)

            for ex_lbl, ex_mut, want_ex_pat in (
                ("also_excl_missing_clearing_by", lambda fb, db: fb.pop("clearing_by", None), "missing explicit null clearing_by"),
                ("also_excl_fence_gen_zero", lambda fb, db: (fb.__setitem__("fence_gen", 0), db.__setitem__("fence_gen", 0)), "non-positive fence_gen"),
            ):
                def _h_ex_r4(ssh: str, req: dict[str, Any], fn: Any = ex_mut) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, cfg_override=cfg3_m3)
                    if "router" in d:
                        _, w_c_only = ds_fleet.build_router_workers(cfg3_m3, exclude_rings={"ring-a", "ring-b"})
                        d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(w_c_only, separators=(",", ":"))
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] == "ring-c"]
                        for _rec in d["router"]["safety_store"]["records"]:
                            if _rec.get("worker_id") in ("ring-a", "ring-b"):
                                _rec["committed_registered"] = False
                        fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-a4", "fence_gen": 2, "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                        fb = {"worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000", "op_id": "sf-b4", "fence_gen": 2, "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                        da = {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}
                        db = {**{k: v for k, v in fb.items() if k != "clearing_by"}, "active": True}
                        fn(fb, db)
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa, fb]
                        d["router"]["safety_store"]["active_stop_fences"] = [da, db]
                    return d

                fr_ex = FakeRunner(_h_ex_r4)
                r_ex = ds_fleet.cmd_verify(
                    cfg3_m3, self.reg, fr_ex, ring_id="ring-a", off_pool=True,
                    also_excluded_rings=["ring-b"], expected_stop_fence_op_id="sf-a4", smoke=True,
                )
                self.assertFalse(r_ex["ok"], ex_lbl)
                self.assertTrue(any(want_ex_pat in f for f in r_ex["failures"]), (ex_lbl, r_ex["failures"]))
                self.assertEqual([ssh for ssh, _ in fr_ex.calls if "198.51.100.10" not in ssh], [], ex_lbl)

            # R4-H3: --allow-stale-quarantine, expected_hosts, host_credit_env, resolved_db_path, diag_runtime,
            # readiness non-JSON body, and non-dict/non-string guard entries MUST NEVER leak in verify OR status!
            def _h_r4_leak(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                if "router" in d:
                    d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                    d["router"]["workers"]["workers"][0]["expected_hosts"] = [canary_host]
                    d["router"]["workers"]["quarantined_startup_workers"] = [
                        {"worker_id": canary_id, "url": canary_ep},
                        canary_id,
                    ]
                    d["router"]["workers"]["unsettled_worker_writes"] = [
                        {"kind": "pending_admit", "worker_id": canary_id, "url": canary_ep, "reason": f"failed {canary_ep}"},
                    ]
                    d["router"]["workers"]["pending_add_ids"] = [canary_id]
                    d["router"]["workers"]["pending_add_endpoints"] = [canary_ep]
                    d["router"]["workers"]["pending_delete_workers"] = [canary_id]
                    d["router"]["host_credit_env"]["values"]["DS41_HOST_CREDIT_SHM"] = canary_shm
                    d["router"]["safety_store"]["resolved_db_path"] = canary_db
                    d["router"]["diag_runtime"]["cmdline_capture_dir"] = canary_diag
                    d["router"]["readiness"]["body"] = canary_rd
                    fa = {"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-q4", "fence_gen": 2, "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "clearing_by": None, "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1"}
                    d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                    d["router"]["safety_store"]["active_stop_fences"] = [{**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}]
                elif "engine_http" in d:
                    d["engine_http"]["load"]["body"]["hosts"][0]["host"] = canary_host
                return d

            for cli_argv in (
                ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "verify", "--ring", "ring-a", "--off-pool", "--expected-stop-fence-op-id", "sf-q4", "--allow-stale-quarantine", "--expected-router-release-id", "v1.0.0"],
                ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "status"],
            ):
                co, ce = io.StringIO(), io.StringIO()
                with redirect_stdout(co), redirect_stderr(ce):
                    ds_fleet.main(cli_argv, runner=FakeRunner(_h_r4_leak))
                comb_out = co.getvalue() + ce.getvalue()
                for tok_r4 in (canary_id, canary_ep, canary_host, canary_shm, canary_db, canary_diag, canary_rd):
                    self.assertNotIn(tok_r4, comb_out, (cli_argv[3], tok_r4))

            # R4-H2: Maintenance-fence authorization & registration identity (auth_source, auth_drain_owner, auth_drain_gen,
            # committed_run_id, committed_reg_epoch) MUST be projected by REAL _REMOTE_PROBE_PY, validated for live/durable
            # parity & records[] epoch correlation on BOTH target AND --also-excluded-ring, aborting BEFORE Phase 1.5/smoke!
            f_dr_h2 = tdir_v4 / "dr_h2_proj.py"
            f_dr_h2.write_text(
                'import json\nprint(json.dumps({"router_run_id": "run-1", "workers": [], "endpoint_stop_fences": [{'
                '"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-h2", "fence_gen": 2, '
                '"removal_committed": True, "coverage_verified": False, "auth_mode": "maintenance_force_lease", '
                '"auth_source": "allow_maintenance_drain", "auth_drain_owner": "ops-live", "auth_drain_gen": 7, '
                '"committed_reg_epoch": 1, "committed_run_id": "run-live", "clearing_by": None}]}))\n',
                encoding="utf-8",
            )
            f_rb_h2 = tdir_v4 / "rb_h2_proj.py"
            f_rb_h2.write_text(
                '#!/usr/bin/env python3\nimport json\nprint(json.dumps({'
                '"db_exists": True, "safety_store_persistent": True, "active_run": True, "store_lock_uncontested": False, '
                '"unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0, '
                f'"safety_store_id": "{self.ssid}", "resolved_db_path": "{sdb_v4}", '
                '"pending_admit_records": [], "records": [], "active_stop_fences": [{'
                '"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-h2", "fence_gen": 2, '
                '"removal_committed": True, "coverage_verified": False, "auth_mode": "maintenance_force_lease", '
                '"auth_source": "allow_maintenance_drain", "auth_drain_owner": "ops-disk", "auth_drain_gen": 9, '
                '"committed_reg_epoch": 5, "committed_run_id": "run-disk", "active": True}]}))\n',
                encoding="utf-8",
            )
            f_rb_h2.chmod(0o755)
            p_h2 = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "status", "units": [], "symlinks": [],
                    "router": {
                        "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                        "dr_admin": str(f_dr_h2), "router_bin": str(f_rb_h2),
                        "cp_keys": str(sdb_v4), "client_keys": str(tdir_v4 / "no-ck"),
                        "state_path": str(sdb_v4), "workers_env_file": str(tdir_v4 / "no-wenv"),
                        "host_credit_env_file": str(tdir_v4 / "no-hc"), "lane_key_env": str(tdir_v4 / "no-lk"),
                    },
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_h2.returncode, 0, p_h2.stderr)
            pr_h2 = json.loads(p_h2.stdout)
            lf_h2 = pr_h2["router"]["workers"]["endpoint_stop_fences"][0]
            df_h2 = pr_h2["router"]["safety_store"]["active_stop_fences"][0]
            self.assertEqual(lf_h2["auth_drain_owner"], "ops-live")
            self.assertEqual(lf_h2["auth_drain_gen"], 7)
            self.assertEqual(lf_h2["committed_run_id"], "run-live")
            self.assertEqual(lf_h2["committed_reg_epoch"], 1)
            self.assertIn("clearing_by", lf_h2)
            self.assertEqual(df_h2["auth_drain_owner"], "ops-disk")
            self.assertEqual(df_h2["auth_drain_gen"], 9)
            self.assertEqual(df_h2["committed_run_id"], "run-disk")
            self.assertEqual(df_h2["committed_reg_epoch"], 5)
            self.assertNotIn("clearing_by", df_h2)

            for m_lbl, m_mut, want_m_pat in (
                ("disk_owner_drift", lambda fa, da: da.__setitem__("auth_drain_owner", "ops-other"), "durable stop fence auth_drain_owner"),
                ("disk_gen_drift", lambda fa, da: da.__setitem__("auth_drain_gen", 99), "durable stop fence auth_drain_gen"),
                ("disk_run_id_drift", lambda fa, da: da.__setitem__("committed_run_id", "run-other"), "durable stop fence committed_run_id"),
                ("missing_owner", lambda fa, da: (fa.__setitem__("auth_drain_owner", None), da.__setitem__("auth_drain_owner", None)), "requires valid non-empty auth_drain_owner"),
                ("zero_auth_drain_gen", lambda fa, da: (fa.__setitem__("auth_drain_gen", 0), da.__setitem__("auth_drain_gen", 0)), "requires valid non-empty auth_drain_owner"),
                ("wrong_auth_source", lambda fa, da: (fa.__setitem__("auth_source", "other"), da.__setitem__("auth_source", "other")), "requires auth_source in"),
                ("reg_epoch_vs_records_mismatch", lambda fa, da: (fa.__setitem__("committed_reg_epoch", 7), da.__setitem__("committed_reg_epoch", 7)), "!= durable safety_store.records committed_reg_epoch"),
            ):
                def _h_h2_mf(ssh: str, req: dict[str, Any], fn: Any = m_mut) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        fa = {
                            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-mf",
                            "fence_gen": 2, "removal_committed": True, "coverage_verified": False,
                            "auth_mode": "maintenance_force_lease", "auth_source": "allow_maintenance_drain",
                            "auth_drain_owner": "ops-maint", "auth_drain_gen": 3,
                            "committed_reg_epoch": 1, "committed_run_id": "run-1", "clearing_by": None,
                        }
                        da = {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}
                        fn(fa, da)
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                        d["router"]["safety_store"]["active_stop_fences"] = [da]
                    return d

                fr_h2 = FakeRunner(_h_h2_mf)
                r_h2 = ds_fleet.cmd_verify(
                    self.cfg, self.reg, fr_h2, ring_id="ring-a", off_pool=True,
                    expected_stop_fence_op_id="sf-mf", allow_maintenance_fence=True, smoke=True,
                )
                self.assertFalse(r_h2["ok"], m_lbl)
                self.assertTrue(any(want_m_pat in f for f in r_h2["failures"]), (m_lbl, r_h2["failures"]))
                self.assertEqual([ssh for ssh, _ in fr_h2.calls if "198.51.100.10" not in ssh], [], m_lbl)
                _assert_no_smoke_calls(fr_h2.calls, m_lbl)

            # R4-H3 + R4-M1: Readiness JSON array, object-form load hosts, unknown JSON error fields,
            # unexpected exe/symlink paths (units/post_units/links + failures), AND unexpected numeric host-credit floor
            # MUST NEVER leak across preflight, status, OR verify!
            c_rd_arr = "CANARY_RD_ARRAY_111"
            c_obj_host = "CANARY_OBJ_HOST_222"
            c_err_fld = "CANARY_JSON_ERR_DETAIL_333"
            c_vis_err = "CANARY_VISION_ERR_444"
            c_evil_exe = "/opt/evil/CANARY_SECRET_BIN_555/ds41-serve"
            c_evil_lnk = "/opt/evil/CANARY_SECRET_LINK_666"
            c_num_hc = "777777"

            def _h_r4_h3m1(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["readiness"]["body"] = [c_rd_arr]
                    d["router"]["host_credit_env"]["values"]["DS41_HOST_CREDIT_FLOOR_MIB"] = c_num_hc
                    d["units"]["deepseek-router.service"]["proc_exe"] = c_evil_exe
                    d["links"]["/opt/ds41-fleet/router/current"] = c_evil_lnk
                elif "engine_http" in d:
                    d["engine_http"]["load"]["body"]["hosts"] = {
                        c_obj_host: {"host": c_obj_host, "fresh": True, "at": time.time(), "mem_avail_gib": 16.0, "mem_credit_gib": 4.0}
                    }
                    d["engine_http"]["load"]["body"]["debug_error"] = c_err_fld
                    d["engine_http"]["vision"]["body"] = {"ready": False, "debug_secret": c_vis_err}
                    d["units"]["ds41-rank-ring-a-rank0.service"]["proc_exe"] = c_evil_exe
                    d["post_units"]["ds41-rank-ring-a-rank0.service"]["proc_exe"] = c_evil_exe
                    d["links"]["/opt/ds41-fleet/rings/ring-a/current"] = c_evil_lnk
                return d

            for cli_argv in (
                ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "verify", "--ring", "ring-a"],
                ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "status"],
            ):
                co2, ce2 = io.StringIO(), io.StringIO()
                with redirect_stdout(co2), redirect_stderr(ce2):
                    ds_fleet.main(cli_argv, runner=FakeRunner(_h_r4_h3m1))
                comb2 = co2.getvalue() + ce2.getvalue()
                for tok_m in (c_rd_arr, c_obj_host, c_err_fld, c_vis_err, c_evil_exe, c_evil_lnk, c_num_hc):
                    self.assertNotIn(tok_m, comb2, (cli_argv[3], tok_m))

            def _h_pf_num_hc(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._preflight_ok_handler(ssh, req)
                d["checks"]["host_credit_env"]["values"]["DS41_HOST_CREDIT_FLOOR_MIB"] = c_num_hc
                return d

            pfo2, pfe2 = io.StringIO(), io.StringIO()
            with redirect_stdout(pfo2), redirect_stderr(pfe2):
                rc_pfn = ds_fleet.main(
                    ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "preflight"],
                    runner=FakeRunner(_h_pf_num_hc),
                )
            self.assertEqual(rc_pfn, 1)
            self.assertNotIn(c_num_hc, pfo2.getvalue() + pfe2.getvalue())

            # R5: Malformed /health/load, /health, /health/vision, and smoke fields redacted in hosts MUST ALSO NEVER leak
            # into verify failures[] strings!
            c_load_wi = "CANARY_LOAD_WI_901"
            c_load_es = "CANARY_ENGINE_STATS_902"
            c_load_sig = "CANARY_MATH_SIG_903"
            c_load_tier = "CANARY_RDP_TIER_904"
            c_load_at = "CANARY_RANK_AT_905"
            c_load_eg = "CANARY_ENGINE_GEN_906"
            c_hlth_wi = "CANARY_HLTH_WI_907"

            def _h_r5_malformed_load(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d:
                    d["engine_http"]["health"]["worker_instance_id"] = c_hlth_wi
                    lb = d["engine_http"]["load"]["body"]
                    lb["worker_instance_id"] = c_load_wi
                    lb["engine_stats"] = c_load_es
                    lb["math_prov_sig"] = c_load_sig
                    lb["rdp_allow"] = [c_load_tier]
                    lb["engine_gen"] = c_load_eg
                    lb["hosts"][0]["at"] = c_load_at
                return d

            r5_o, r5_e = io.StringIO(), io.StringIO()
            with redirect_stdout(r5_o), redirect_stderr(r5_e):
                rc_r5l = ds_fleet.main(
                    ["--config", str(DEPLOY_DIR / "multi-ring.toml.example"), "--json", "verify", "--ring", "ring-a"],
                    runner=FakeRunner(_h_r5_malformed_load),
                )
            self.assertEqual(rc_r5l, 1)
            r5_full = r5_o.getvalue() + r5_e.getvalue()
            for tok_r5 in (c_load_wi, c_load_es, c_load_sig, c_load_tier, c_load_at, c_load_eg, c_hlth_wi):
                self.assertNotIn(tok_r5, r5_full, tok_r5)

            # R5b-H3: Maintenance-fence verification MUST reject identical missing / null / string "true" coverage_verified,
            # missing required parity fields, non-scalar remote projections (real _REMOTE_PROBE_PY), and <invalid_non_scalar>
            # sentinels on BOTH target --off-pool AND --also-excluded-ring!
            f_dr_h3 = tdir_v4 / "dr_h3_nonscalar.py"
            f_dr_h3.write_text(
                'import json\nprint(json.dumps({"router_run_id": "run-1", "workers": [], "endpoint_stop_fences": [{'
                '"worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-h3", "fence_gen": 2, '
                '"removal_committed": True, "coverage_verified": "true", "auth_mode": "maintenance_force_lease", '
                '"auth_source": "allow_maintenance_drain", "auth_drain_owner": {"bad": 1}, "auth_drain_gen": 7, '
                '"committed_reg_epoch": 1, "committed_run_id": ["bad"], "clearing_by": None}]}))\n',
                encoding="utf-8",
            )
            p_h3 = subprocess.run(
                [sys.executable, "-c", ds_fleet._REMOTE_PROBE_PY],
                input=json.dumps({
                    "mode": "status", "units": [], "symlinks": [],
                    "router": {
                        "data_url": "http://127.0.0.1:1", "admin_url": "http://127.0.0.1:1",
                        "dr_admin": str(f_dr_h3), "router_bin": str(f_rb_h2),
                        "cp_keys": str(sdb_v4), "client_keys": str(tdir_v4 / "no-ck"),
                        "state_path": str(sdb_v4), "workers_env_file": str(tdir_v4 / "no-wenv"),
                        "host_credit_env_file": str(tdir_v4 / "no-hc"), "lane_key_env": str(tdir_v4 / "no-lk"),
                    },
                }),
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(p_h3.returncode, 0, p_h3.stderr)
            lf_h3 = json.loads(p_h3.stdout)["router"]["workers"]["endpoint_stop_fences"][0]
            self.assertIsInstance(lf_h3["coverage_verified"], dict)
            self.assertIsInstance(lf_h3["auth_drain_owner"], dict)
            self.assertIsInstance(lf_h3["committed_run_id"], dict)

            for h3_lbl, h3_mut, h3_pat in (
                ("cov_missing_both", lambda f, d: (f.pop("coverage_verified", None), d.pop("coverage_verified", None)), "missing or non-boolean coverage_verified"),
                ("cov_null_both", lambda f, d: (f.__setitem__("coverage_verified", None), d.__setitem__("coverage_verified", None)), "missing or non-boolean coverage_verified"),
                ("cov_str_true_both", lambda f, d: (f.__setitem__("coverage_verified", "true"), d.__setitem__("coverage_verified", "true")), "missing or non-boolean coverage_verified"),
                ("owner_sentinel_both", lambda f, d: (f.__setitem__("auth_drain_owner", "<invalid_non_scalar>"), d.__setitem__("auth_drain_owner", "<invalid_non_scalar>")), "requires valid non-empty auth_drain_owner"),
                ("run_id_sentinel_both", lambda f, d: (f.__setitem__("committed_run_id", "<invalid_non_scalar>"), d.__setitem__("committed_run_id", "<invalid_non_scalar>")), "missing valid non-empty committed_run_id"),
                ("epoch_zero_both", lambda f, d: (f.__setitem__("committed_reg_epoch", 0), d.__setitem__("committed_reg_epoch", 0)), "missing valid positive committed_reg_epoch"),
                ("missing_auth_source_both", lambda f, d: (f.pop("auth_source", None), d.pop("auth_source", None)), "missing required StopFenceRecord field"),
            ):
                def _h_h3_target(ssh: str, req: dict[str, Any], fn: Any = h3_mut) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a")
                    if "router" in d:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                        fa = {
                            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-h3t",
                            "fence_gen": 2, "removal_committed": True, "coverage_verified": False,
                            "auth_mode": "maintenance_force_lease", "auth_source": "allow_maintenance_drain",
                            "auth_drain_owner": "ops-maint", "auth_drain_gen": 3,
                            "committed_reg_epoch": 1, "committed_run_id": "run-1", "clearing_by": None,
                        }
                        da = {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}
                        fn(fa, da)
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                        d["router"]["safety_store"]["active_stop_fences"] = [da]
                    return d

                r_h3t = ds_fleet.cmd_verify(
                    self.cfg, self.reg, FakeRunner(_h_h3_target), ring_id="ring-a", off_pool=True,
                    expected_stop_fence_op_id="sf-h3t", allow_maintenance_fence=True,
                )
                self.assertFalse(r_h3t["ok"], ("target", h3_lbl))
                self.assertTrue(any(h3_pat in f for f in r_h3t["failures"]), ("target", h3_lbl, r_h3t["failures"]))

                # Also exercise identical malformed live+durable values on --also-excluded-ring (ring-b)!
                def _h_h3_also(ssh: str, req: dict[str, Any], fn: Any = h3_mut) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req)
                    if "router" in d:
                        _, w_empty = ds_fleet.build_router_workers(self.cfg, bootstrap_empty=True)
                        d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(w_empty, separators=(",", ":"))
                        want_be_unit = ds_fleet.render_router_systemd_unit(self.cfg, bootstrap_empty=True, safety_store_id=self.ssid)
                        d["router"]["startup_membership"]["fragment_sha256"] = hashlib.sha256(want_be_unit.encode("utf-8")).hexdigest()
                        d["router"]["startup_membership"]["has_bootstrap_empty_arg"] = True
                        d["router"]["workers"]["workers"] = []
                        for _rec in d["router"]["safety_store"]["records"]:
                            if _rec.get("worker_id") in ("ring-a", "ring-b"):
                                _rec["committed_registered"] = False
                        d["router"]["readiness"] = {"status": 503, "body": {"status": "not_ready", "eligible": 0, "total": 0, "draining": False, "host_credit_live": True}}
                        fa_ok = {
                            "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-h3a",
                            "fence_gen": 2, "removal_committed": True, "coverage_verified": False,
                            "auth_mode": "maintenance_force_lease", "auth_source": "allow_maintenance_drain",
                            "auth_drain_owner": "ops-maint", "auth_drain_gen": 3,
                            "committed_reg_epoch": 1, "committed_run_id": "run-1", "clearing_by": None,
                        }
                        da_ok = {**{k: v for k, v in fa_ok.items() if k != "clearing_by"}, "active": True}
                        fb = {
                            "worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000", "op_id": "sf-h3b",
                            "fence_gen": 2, "removal_committed": True, "coverage_verified": False,
                            "auth_mode": "maintenance_force_lease", "auth_source": "allow_maintenance_drain",
                            "auth_drain_owner": "ops-maint", "auth_drain_gen": 3,
                            "committed_reg_epoch": 1, "committed_run_id": "run-1", "clearing_by": None,
                        }
                        db = {**{k: v for k, v in fb.items() if k != "clearing_by"}, "active": True}
                        fn(fb, db)
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa_ok, fb]
                        d["router"]["safety_store"]["active_stop_fences"] = [da_ok, db]
                    return d

                r_h3a = ds_fleet.cmd_verify(
                    self.cfg, self.reg, FakeRunner(_h_h3_also), ring_id="ring-a", off_pool=True,
                    expected_stop_fence_op_id="sf-h3a", allow_maintenance_fence=True,
                    also_excluded_rings=["ring-b"],
                )
                self.assertFalse(r_h3a["ok"], ("also_excluded", h3_lbl))
                self.assertTrue(any(h3_pat in f for f in r_h3a["failures"]), ("also_excluded", h3_lbl, r_h3a["failures"]))

            # R5b-M2: Unpinned verification MUST reject mixed releases across ranks within one TP4 ring (both ordinary
            # and --off-pool) while preserving support for different releases across separate rings!
            def _h_m2_mixed_ranks(ssh: str, req: dict[str, Any], *, off_pool_m: bool = False) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, exclude_ring_in_env="ring-a" if off_pool_m else None)
                if off_pool_m and "router" in d:
                    d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                    fa = {
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-m2",
                        "fence_gen": 2, "removal_committed": True, "coverage_verified": True,
                        "auth_mode": "coverage_verified", "auth_source": "coverage_verified",
                        "auth_drain_owner": None, "auth_drain_gen": None,
                        "committed_reg_epoch": 1, "committed_run_id": "run-1", "clearing_by": None,
                    }
                    d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                    d["router"]["safety_store"]["active_stop_fences"] = [{**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}]
                if ssh.endswith("198.51.100.14"):  # ring-a rank 3 on v1.0.1 while ranks 0..2 are on v1.0.0!
                    d["links"]["/opt/ds41-fleet/rings/ring-a/current"] = "/opt/ds41-fleet/rings/ring-a/releases/v1.0.1"
                    d["units"]["ds41-rank-ring-a-rank3.service"]["proc_exe"] = "/opt/ds41-fleet/rings/ring-a/releases/v1.0.1/bin/ds41-serve"
                return d

            r_m2_in = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(lambda s, q: _h_m2_mixed_ranks(s, q, off_pool_m=False)), ring_id="ring-a")
            self.assertFalse(r_m2_in["ok"])
            self.assertTrue(any("mixed release IDs across ranks" in f for f in r_m2_in["failures"]), r_m2_in["failures"])
            r_m2_off = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(lambda s, q: _h_m2_mixed_ranks(s, q, off_pool_m=True)),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-m2",
            )
            self.assertFalse(r_m2_off["ok"])
            self.assertTrue(any("mixed release IDs across ranks" in f for f in r_m2_off["failures"]), r_m2_off["failures"])

            # Distinct uniform releases across separate rings (ring-a all v1.0.0, ring-b all v1.0.1) MUST PASS unpinned!
            def _h_m2_diff_rings(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if any(ssh.endswith(f"198.51.100.{ip}") for ip in ("21", "22", "23", "24")):
                    d["links"]["/opt/ds41-fleet/rings/ring-b/current"] = "/opt/ds41-fleet/rings/ring-b/releases/v1.0.1"
                    for un, uobj in (d.get("units") or {}).items():
                        if un.startswith("ds41-rank-ring-b-"):
                            uobj["proc_exe"] = "/opt/ds41-fleet/rings/ring-b/releases/v1.0.1/bin/ds41-serve"
                    for un, uobj in (d.get("post_units") or {}).items():
                        if un.startswith("ds41-rank-ring-b-"):
                            uobj["proc_exe"] = "/opt/ds41-fleet/rings/ring-b/releases/v1.0.1/bin/ds41-serve"
                return d

            r_m2_ok = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_h_m2_diff_rings))
            self.assertTrue(r_m2_ok["ok"], r_m2_ok["failures"])

            # R5b-M3: Malformed /readiness.draining, router host-credit key lists, and worker instance IDs MUST NEVER
            # leak into COMPLETE serialized verify output (failures + hosts, including early-return paths)!
            c_rd_dr = "CANARY_READINESS_DRAINING_951"
            c_hc_uk = "CANARY_HC_UNEXP_KEY_952"
            c_hc_ik = "CANARY_HC_INVAL_KEY_953"
            c_hc_dk = "CANARY_HC_DUP_KEY_954"
            c_sw_inst = "CANARY_STARTUP_INST_955"
            c_wk_inst = "CANARY_WORKER_INST_956"

            def _h_m3_canaries(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req)
                if "router" in d:
                    d["router"]["readiness"]["body"]["draining"] = {"secret": c_rd_dr}
                    d["router"]["host_credit_env"]["unexpected_keys"] = [c_hc_uk]
                    d["router"]["host_credit_env"]["invalid_value_keys"] = [c_hc_ik]
                    d["router"]["host_credit_env"]["duplicate_keys"] = [c_hc_dk]
                    d["router"]["host_credit_env"]["values"][c_hc_uk] = "bad"
                    d["router"]["workers"]["workers"][0]["last_worker_instance_id"] = {"bad": c_sw_inst}
                    d["router"]["workers"]["workers"][1]["last_worker_instance_id"] = c_wk_inst
                return d

            r_m3 = ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_h_m3_canaries))
            self.assertFalse(r_m3["ok"])
            r_m3_ser = json.dumps(r_m3)
            for tok_m3 in (c_rd_dr, c_hc_uk, c_hc_ik, c_hc_dk, c_sw_inst, c_wk_inst):
                self.assertNotIn(tok_m3, r_m3_ser, tok_m3)

            # R6b-H1 + R6b-H2 + R6b-M1:
            # 1) Step B2 must parameterize authorized_admit_op_ids via B2_AUTH_ADMIT_OPS_JSON and document same-lease 409 retry.
            self.assertIn("B2_AUTH_ADMIT_OPS_JSON", rec_txt)
            self.assertIn('\\"authorized_admit_op_ids\\": ${B2_AUTH_ADMIT_OPS_JSON:?}', rec_txt)
            self.assertIn("same-lease retry", rec_txt)
            # 2) End-to-end unclean epoch-0 first-admission recovery: Step B3 accepts ONLY unchanged planned Path-C
            #    reservations (and rejects unplanned/unrelated/non-reservation/drifted writes), followed by Path C!
            # 3) Expanded vs compressed IPv6 endpoint canonicalization across BOTH Step B3 AND Path C!
            ip6_exp = "http://[2001:0db8:0000:0000:0000:0000:0000:0001]:8000"
            ip6_cmp = "http://[2001:db8::1]:8000"
            ip6_b3_st = {
                "db_exists": True, "safety_store_persistent": True, "active_run": True, "store_lock_uncontested": False,
                "safety_store_id": self.ssid, "resolved_db_path": "/var/lib/deepseek-router/router-state.db",
                "unclean_crash_epoch": 2, "unclean_coverage_reconciled_epoch": 0, "unattributable_legacy_safety": False,
                "records": [
                    {"worker_id": "ring-b", "url": "http://198.51.100.21:8000", "committed_registered": True, "committed_reg_epoch": 1, "pending_admit_op": None},
                    {
                        "worker_id": "ring-a", "url": ip6_exp,
                        "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0,
                        "pending_admit_op": "ad-ep0-ip6", "pending_admit_run_id": "run-old",
                        "uncertain_safety": False, "uncertain_tier_safety": False,
                        "last_eligible_before_drain": False, "cumulative_need_auth": False,
                        "cumulative_protected_tiers": [], "cumulative_had_confirmed_v2": False,
                        "last_confirmed_rdp_selector_contract": 0,
                    },
                ],
                "pending_admit_records": [{"worker_id": "ring-a", "url": ip6_exp, "pending_admit_op": "ad-ep0-ip6", "pending_admit_run_id": "run-old", "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0}],
                "active_stop_fences": [],
            }
            ip6_unsettled = [{
                "kind": "pending_admit", "worker_id": "ring-a", "url": ip6_cmp,
                "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-ep0-ip6",
            }]
            ip6_b3_wk = _b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=ip6_unsettled)
            ip6_planned_cmp = json.dumps([{"worker_id": "ring-a", "url": ip6_cmp, "mode": "epoch0_worker_ext", "op_ids": ["ad-ep0-ip6"]}])
            ip6_planned_exp = json.dumps([{"worker_id": "ring-a", "url": ip6_exp, "mode": "epoch0_worker_ext", "op_ids": ["ad-ep0-ip6"]}])
            for py_fl in ([], ["-O"]):
                # Step B3 path-c-batch PASSES with planned unclean epoch-0 reservation (under BOTH compressed and expanded IPv6 spelling!)
                ip6_atts: dict[str, str] = {}
                for pl_j in (ip6_planned_cmp, ip6_planned_exp):
                    pr_b3_ep0 = _run_b3_batch(py_fl, b3_pc_ref, b3_pc_dr, ip6_b3_wk, ip6_b3_wk, ip6_b3_st, b3_ld_ok, pl_j, run_id="run-pc")
                    self.assertEqual(pr_b3_ep0.returncode, 0, (py_fl, pr_b3_ep0.stderr))
                    ip6_atts[pl_j] = pr_b3_ep0.stdout
                # Step B3 path-c-batch FAILS when planned list is empty, unrelated op is present, non-reservation write exists, or on pre/post drift!
                for wk_p, wk_q, pl_arg, want_e in (
                    (ip6_b3_wk, ip6_b3_wk, "[]", "non-empty JSON list"),
                    (_b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=ip6_unsettled + [{"kind": "pending_admit", "worker_id": "ring-a", "url": ip6_cmp, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-extra"}]), _b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=ip6_unsettled + [{"kind": "pending_admit", "worker_id": "ring-a", "url": ip6_cmp, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-extra"}]), ip6_planned_cmp, "op_ids mismatch"),
                    (_b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=[{"kind": "safety_store_error", "worker_id": "ring-a", "url": ip6_cmp, "reason": "err"}]), _b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=[{"kind": "safety_store_error", "worker_id": "ring-a", "url": ip6_cmp, "reason": "err"}]), ip6_planned_cmp, "non-reservation"),
                    (ip6_b3_wk, _b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=[]), ip6_planned_cmp, "missing from live URL-bearing"),
                ):
                    pr_b3_rej = _run_b3_batch(py_fl, b3_pc_ref, b3_pc_dr, wk_p, wk_q, ip6_b3_st, b3_ld_ok, pl_arg, run_id="run-pc")
                    self.assertNotEqual(pr_b3_rej.returncode, 0, (py_fl, want_e))
                    self.assertIn(want_e, pr_b3_rej.stderr, py_fl)
                # Follow-up undrained Path C succeeds with BOTH compressed and expanded IPv6 target spellings + bound B3 attestation!
                ip6_pc_wk = _wrap_env({
                    "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
                    "inventory_epoch": 3, "unclean_crash_epoch": 2, "unclean_coverage_reconciled_epoch": 0,
                    "workers": [{"id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 2, "last_worker_instance_id": "b" * 32, "eligible": True, "routable_cold": True, "maint": False, "load_stale": False, "uncertain_safety": False, "uncertain_tier_safety": False, "v2_transport_verified": True, "v2_handshake_transport_veto": False, "rdp_selector_contract": 2, "has_seen_authoritative_rdp_allow": True}],
                    "unsettled_worker_writes": ip6_unsettled,
                })
                for pl_j in (ip6_planned_cmp, ip6_planned_exp):
                    pr_pc_ip6 = _run_path_c(py_fl, pc_dr_ok, ip6_pc_wk, ip6_b3_st, pl_j, "yes", b3_att=ip6_atts[pl_j])
                    self.assertEqual(pr_pc_ip6.returncode, 0, (py_fl, pr_pc_ip6.stderr))
                    pay_ip6 = json.loads(pr_pc_ip6.stdout)
                    self.assertEqual(pay_ip6["authorized_excluded"][0]["target"]["url"], ip6_cmp)
                    self.assertEqual(pay_ip6["authorized_excluded"][0]["authorized_admit_op_ids"], ["ad-ep0-ip6"])

            # R6b-M2: Full in-pool verification (off_pool=False) MUST reject ANY retired/unconfigured unresolved
            # reservation, durable pending_admit_record, stop fence, quarantine entry, or orphan committed record
            # in Phase 1 (ZERO rank probes, ZERO smoke, AND unconfigured retired ID/URL redacted)!
            ret_id = "retired-ring-99"
            ret_ep = "http://198.51.100.99:8000"
            for g_lbl, g_mut, g_pat in (
                ("retired_unsettled_resv", lambda d: d["router"]["workers"]["unsettled_worker_writes"].append({"kind": "pending_admit", "worker_id": ret_id, "url": ret_ep, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-ret-1"}), "requires empty unsettled_worker_writes"),
                ("retired_durable_par", lambda d: d["router"]["safety_store"]["pending_admit_records"].append({"worker_id": ret_id, "url": ret_ep, "pending_admit_op": "ad-ret-2"}), "requires empty durable pending_admit_records"),
                ("retired_live_fence", lambda d: d["router"]["workers"]["endpoint_stop_fences"].append({"worker_id": ret_id, "endpoint": ret_ep, "op_id": "sf-ret", "fence_gen": 2, "removal_committed": True, "coverage_verified": True, "auth_mode": "coverage_verified", "auth_source": "coverage_verified", "auth_drain_owner": None, "auth_drain_gen": None, "committed_reg_epoch": 1, "committed_run_id": "run-1", "clearing_by": None}), "requires empty endpoint_stop_fences"),
                ("retired_quarantine", lambda d: d["router"]["workers"]["quarantined_startup_workers"].append({"worker_id": ret_id, "url": ret_ep}), "requires empty quarantined_startup_workers"),
                ("retired_orphan_committed", lambda d: d["router"]["safety_store"]["records"].append({"worker_id": ret_id, "url": ret_ep, "committed_registered": True, "committed_reg_epoch": 1, "pending_admit_op": None}), "unaccounted durable safety_store.records"),
            ):
                def _h_r6_global(ssh: str, req: dict[str, Any], fn: Any = g_mut) -> dict[str, Any]:
                    d = self._verify_ok_handler(ssh, req)
                    if "router" in d:
                        fn(d)
                    return d

                fr_r6g = FakeRunner(_h_r6_global)
                r_r6g = ds_fleet.cmd_verify(self.cfg, self.reg, fr_r6g, smoke=True)
                self.assertFalse(r_r6g["ok"], g_lbl)
                self.assertTrue(any(g_pat in f for f in r_r6g["failures"]), (g_lbl, r_r6g["failures"]))
                self.assertEqual([ssh for ssh, _ in fr_r6g.calls if "198.51.100.10" not in ssh], [], g_lbl)
                _assert_no_smoke_calls(fr_r6g.calls, g_lbl)
                ser_r6g = json.dumps(r_r6g)
                self.assertNotIn(ret_id, ser_r6g, g_lbl)
                self.assertNotIn(ret_ep, ser_r6g, g_lbl)

            # R6b-M3: Router-supported maintenance auth_source='delete_terminal_removed_200' MUST PASS on BOTH target
            # --off-pool AND --also-excluded-ring (while mismatched live vs durable auth_source still fails)!
            def _h_r6_term200(ssh: str, req: dict[str, Any], *, both_rings: bool = False, drift_disk: bool = False) -> dict[str, Any]:
                d = self._verify_ok_handler(ssh, req, exclude_ring_in_env=("ring-a" if not both_rings else None))
                if "router" in d:
                    if both_rings:
                        _, w_empty = ds_fleet.build_router_workers(self.cfg, bootstrap_empty=True)
                        d["router"]["workers_env"]["WORKERS_JSON"] = json.dumps(w_empty, separators=(",", ":"))
                        want_be_u = ds_fleet.render_router_systemd_unit(self.cfg, bootstrap_empty=True, safety_store_id=self.ssid)
                        d["router"]["startup_membership"]["fragment_sha256"] = hashlib.sha256(want_be_u.encode("utf-8")).hexdigest()
                        d["router"]["startup_membership"]["has_bootstrap_empty_arg"] = True
                        d["router"]["workers"]["workers"] = []
                        d["router"]["readiness"] = {"status": 503, "body": {"status": "not_ready", "eligible": 0, "total": 0, "draining": False, "host_credit_live": True}}
                        for _rec in d["router"]["safety_store"]["records"]:
                            _rec["committed_registered"] = False
                    else:
                        d["router"]["workers"]["workers"] = [w for w in d["router"]["workers"]["workers"] if w["id"] != "ring-a"]
                    fa = {
                        "worker_id": "ring-a", "endpoint": "http://198.51.100.11:8000", "op_id": "sf-t200-a",
                        "fence_gen": 2, "removal_committed": True, "coverage_verified": False,
                        "auth_mode": "maintenance_force_lease", "auth_source": "delete_terminal_removed_200",
                        "auth_drain_owner": "ops-maint", "auth_drain_gen": 4,
                        "committed_reg_epoch": 1, "committed_run_id": "run-1", "clearing_by": None,
                    }
                    da = {**{k: v for k, v in fa.items() if k != "clearing_by"}, "active": True}
                    if drift_disk:
                        da["auth_source"] = "allow_maintenance_drain"
                    if both_rings:
                        fb = {
                            "worker_id": "ring-b", "endpoint": "http://198.51.100.21:8000", "op_id": "sf-t200-b",
                            "fence_gen": 3, "removal_committed": True, "coverage_verified": False,
                            "auth_mode": "maintenance_force_lease", "auth_source": "delete_terminal_removed_200",
                            "auth_drain_owner": "ops-maint", "auth_drain_gen": 4,
                            "committed_reg_epoch": 1, "committed_run_id": "run-1", "clearing_by": None,
                        }
                        db = {**{k: v for k, v in fb.items() if k != "clearing_by"}, "active": True}
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa, fb]
                        d["router"]["safety_store"]["active_stop_fences"] = [da, db]
                    else:
                        d["router"]["workers"]["endpoint_stop_fences"] = [fa]
                        d["router"]["safety_store"]["active_stop_fences"] = [da]
                return d

            r_t200_1 = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(lambda s, q: _h_r6_term200(s, q)),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-t200-a", allow_maintenance_fence=True,
            )
            self.assertTrue(r_t200_1["ok"], r_t200_1["failures"])
            r_t200_2 = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(lambda s, q: _h_r6_term200(s, q, both_rings=True)),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-t200-a",
                also_excluded_rings=["ring-b"], allow_maintenance_fence=True,
            )
            self.assertTrue(r_t200_2["ok"], r_t200_2["failures"])
            r_t200_drift = ds_fleet.cmd_verify(
                self.cfg, self.reg, FakeRunner(lambda s, q: _h_r6_term200(s, q, drift_disk=True)),
                ring_id="ring-a", off_pool=True, expected_stop_fence_op_id="sf-t200-a", allow_maintenance_fence=True,
            )
            self.assertFalse(r_t200_drift["ok"])
            self.assertTrue(any("durable stop fence auth_source" in f for f in r_t200_drift["failures"]), r_t200_drift["failures"])

            # R6b-M4: Failed probe envelopes (with nested/unknown diagnostic fields) AND transport exceptions (incl.
            # SshRunner captured SSH stderr) MUST be redacted across ALL THREE commands (preflight, status, verify
            # normal & early-return paths)!
            c_env_err = "CANARY_FAILED_ENV_ERR_981"
            c_env_extra = "CANARY_FAILED_ENV_EXTRA_982"
            c_exc_stderr = "CANARY_SSH_STDERR_983"

            def _h_r6_fail_env(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                if ssh.endswith("198.51.100.11"):
                    return {"ok": False, "error": {"nested": c_env_err}, "debug_extra": c_env_extra}
                if req.get("mode") == "preflight":
                    return self._preflight_ok_handler(ssh, req)
                return self._verify_ok_handler(ssh, req)

            def _h_r6_fail_exc(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                if ssh.endswith("198.51.100.10") or ssh.endswith("198.51.100.11"):
                    raise ds_fleet.FleetError(f"SSH transport blew up: {c_exc_stderr}")
                if req.get("mode") == "preflight":
                    return self._preflight_ok_handler(ssh, req)
                return self._verify_ok_handler(ssh, req)

            for r_obj in (
                ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(_h_r6_fail_env)),
                ds_fleet.cmd_status(self.cfg, FakeRunner(_h_r6_fail_env), registry=self.reg),
                ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_h_r6_fail_env), ring_id="ring-a"),
                ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(_h_r6_fail_exc)),
                ds_fleet.cmd_status(self.cfg, FakeRunner(_h_r6_fail_exc), registry=self.reg),
                ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_h_r6_fail_exc), ring_id="ring-a"),
            ):
                self.assertFalse(r_obj["ok"])
                r_ser = json.dumps(r_obj)
                for tok_m4 in (c_env_err, c_env_extra, c_exc_stderr):
                    self.assertNotIn(tok_m4, r_ser, tok_m4)

            # Verify SshRunner.probe itself hashes proc.stderr instead of embedding raw stderr into FleetError!
            fake_proc_err = subprocess.CompletedProcess(["ssh"], 255, stdout="", stderr=f"Permission denied: {c_exc_stderr}\n")
            with mock.patch("subprocess.run", return_value=fake_proc_err):
                with self.assertRaises(ds_fleet.FleetError) as cm_ssh_r6:
                    ds_fleet.SshRunner().probe("ops@198.51.100.11", {"mode": "status"})
            self.assertNotIn(c_exc_stderr, str(cm_ssh_r6.exception))
            self.assertIn("stderr_sha16=", str(cm_ssh_r6.exception))

            # R7-H1 + R7-H2 + R7-M1 + R7-M2:
            # 1) R7-H2: Rule 0.3 atomic_install_root_0644 MUST fsync staged file BEFORE mv and dst_dir AFTER mv!
            m_air = re.search(r"atomic_install_root_0644\(\)\s*\{(.*?)\n  \}", rec_txt, re.S)
            self.assertIsNotNone(m_air)
            assert m_air is not None
            air_body = m_air.group(1)
            self.assertIn('fsync_path_strict "$tmpf" file', air_body)
            self.assertIn('fsync_path_strict "$dst_dir" dir', air_body)
            self.assertLess(air_body.index('fsync_path_strict "$tmpf" file'), air_body.index('sudo mv -f -- "$tmpf" "$dst"'))
            self.assertLess(air_body.index('sudo mv -f -- "$tmpf" "$dst"'), air_body.index('fsync_path_strict "$dst_dir" dir'))
            m_fsp = re.search(r"fsync_path_strict\(\)\s*\{[^}]*python3 -c '([^']+)'", rec_txt)
            self.assertIsNotNone(m_fsp)
            assert m_fsp is not None
            fsp_py = m_fsp.group(1)
            fsp_test_f = tdir_v4 / "fsync-file.txt"
            fsp_test_f.write_text("ok", encoding="utf-8")
            self.assertEqual(subprocess.run([sys.executable, "-c", fsp_py, str(fsp_test_f), "file"], check=False).returncode, 0)
            self.assertEqual(subprocess.run([sys.executable, "-c", fsp_py, str(tdir_v4), "dir"], check=False).returncode, 0)

            # 2) R7-H1 + R7-M1: Multi-target epoch-0 Step B3 MUST evaluate ALL planned epoch0_worker_ext targets against
            #    the same refreshed survivors (catching uncovered tier 1.0 on the SECOND target!), AND MUST require EXACT
            #    equality between planned reservations, live unsettled_worker_writes, and durable pending_admit_records!
            ep_c = "http://198.51.100.31:8000"
            two_ep0_st = {
                "db_exists": True, "safety_store_persistent": True, "active_run": True, "store_lock_uncontested": False,
                "safety_store_id": self.ssid, "resolved_db_path": "/var/lib/deepseek-router/router-state.db",
                "unclean_crash_epoch": 2, "unclean_coverage_reconciled_epoch": 0, "unattributable_legacy_safety": False,
                "records": [
                    {"worker_id": "ring-b", "url": "http://198.51.100.21:8000", "committed_registered": True, "committed_reg_epoch": 1, "pending_admit_op": None},
                    {
                        "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
                        "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0,
                        "pending_admit_op": "ad-ep0-a", "pending_admit_run_id": "run-old",
                        "uncertain_safety": False, "uncertain_tier_safety": False,
                        "last_eligible_before_drain": False, "cumulative_need_auth": False,
                        "cumulative_protected_tiers": [], "cumulative_had_confirmed_v2": False,
                        "last_confirmed_rdp_selector_contract": 0,
                    },
                    {
                        "worker_id": "ring-c", "url": ep_c,
                        "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0,
                        "pending_admit_op": "ad-ep0-c", "pending_admit_run_id": "run-old",
                        "uncertain_safety": False, "uncertain_tier_safety": False,
                        "last_eligible_before_drain": True, "cumulative_need_auth": True,
                        "cumulative_protected_tiers": [1.0], "cumulative_had_confirmed_v2": True,
                        "last_confirmed_rdp_selector_contract": 2,
                    },
                ],
                "pending_admit_records": [
                    {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "pending_admit_op": "ad-ep0-a", "pending_admit_run_id": "run-old", "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0},
                    {"worker_id": "ring-c", "url": ep_c, "pending_admit_op": "ad-ep0-c", "pending_admit_run_id": "run-old", "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 0},
                ],
                "active_stop_fences": [],
            }
            two_ep0_unsettled = [
                {"kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000", "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-ep0-a"},
                {"kind": "pending_admit", "worker_id": "ring-c", "url": ep_c, "reg_gen": None, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-ep0-c"},
            ]
            two_ep0_plan = json.dumps([
                {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "mode": "epoch0_worker_ext", "op_ids": ["ad-ep0-a"]},
                {"worker_id": "ring-c", "url": ep_c, "mode": "epoch0_worker_ext", "op_ids": ["ad-ep0-c"]},
            ])
            two_ep0_wk = _b3_wk(include_fence=False, unsettled_worker_writes=two_ep0_unsettled)
            for py_fl in ([], ["-O"]):
                # Passes when survivor covers ring-c's tier 1.0!
                pr_2t_ok = _run_b3_batch(py_fl, b3_ref_ok, b3_dr_ok, two_ep0_wk, two_ep0_wk, two_ep0_st, b3_ld_ok, two_ep0_plan)
                self.assertEqual(pr_2t_ok.returncode, 0, (py_fl, pr_2t_ok.stderr))
                # Fails when survivor lacks tier 1.0 required by SECOND planned target ring-c (even though ring-a has no tier obligation)!
                pr_2t_uncov = _run_b3_batch(py_fl, b3_ref_ok, b3_dr_ok, two_ep0_wk, two_ep0_wk, two_ep0_st, b3_ld_withdrawn, two_ep0_plan)
                self.assertNotEqual(pr_2t_uncov.returncode, 0, py_fl)
                self.assertIn("ring-c:uncovered_protected_tier=1.0", pr_2t_uncov.stderr, py_fl)
                # Fails when planned reservations disappeared before wk_pre (live unsettled empty while disk has pending ops)!
                pr_2t_missing_live = _run_b3_batch(py_fl, b3_ref_ok, b3_dr_ok, _b3_wk(include_fence=False, unsettled_worker_writes=[]), _b3_wk(include_fence=False, unsettled_worker_writes=[]), two_ep0_st, b3_ld_ok, two_ep0_plan)
                self.assertNotEqual(pr_2t_missing_live.returncode, 0, py_fl)
                self.assertIn("missing from live URL-bearing", pr_2t_missing_live.stderr, py_fl)
                # Fails on live-vs-durable pending op disagreement (disk pending_admit_records differs from records)!
                two_ep0_st_drift = json.loads(json.dumps(two_ep0_st))
                two_ep0_st_drift["pending_admit_records"][1]["pending_admit_op"] = "ad-disk-drift"
                pr_2t_dur_drift = _run_b3_batch(py_fl, b3_ref_ok, b3_dr_ok, two_ep0_wk, two_ep0_wk, two_ep0_st_drift, b3_ld_ok, two_ep0_plan)
                self.assertNotEqual(pr_2t_dur_drift.returncode, 0, py_fl)
                self.assertIn("contradictory durable inventory", pr_2t_dur_drift.stderr, py_fl)

            # 3) R7-M2: Unsuccessful probe envelopes containing nested markers inside RECOGNIZED containers
            #    (checks.diagnostic, router.extra, units.extra, engine_http.extra, etc.) MUST short-circuit to minimal
            #    sanitized failure object across preflight, status, AND verify (zero canary leak)!
            c_chk_diag = "CANARY_NESTED_CHECKS_DIAG_991"
            c_rtr_extra = "CANARY_NESTED_ROUTER_EXTRA_992"
            c_eng_extra = "CANARY_NESTED_ENGINE_EXTRA_993"

            def _h_r7_nested_fail(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                if ssh.endswith("198.51.100.11") or ssh.endswith("198.51.100.10"):
                    return {
                        "ok": False,
                        "error": "probe_failed",
                        "checks": {"diagnostic": {"secret": c_chk_diag}},
                        "router": {"extra": {"secret": c_rtr_extra}},
                        "engine_http": {"extra": c_eng_extra},
                    }
                if req.get("mode") == "preflight":
                    return self._preflight_ok_handler(ssh, req)
                return self._verify_ok_handler(ssh, req)

            for r_nf in (
                ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(_h_r7_nested_fail)),
                ds_fleet.cmd_status(self.cfg, FakeRunner(_h_r7_nested_fail), registry=self.reg),
                ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_h_r7_nested_fail), ring_id="ring-a"),
            ):
                self.assertFalse(r_nf["ok"])
                nf_ser = json.dumps(r_nf)
                for tok_nf in (c_chk_diag, c_rtr_extra, c_eng_extra):
                    self.assertNotIn(tok_nf, nf_ser, tok_nf)

            # 4) Unified recovery guard regressions (mixed-batch override, post-B2 target self-coverage, contradictory
            #    live/durable inventories, URL-less RESERVED admissions, ok=True nested redaction, and loopback hosts)!
            # 4a. Mixed batch (reservation_only + clean-epoch epoch0_worker_ext with protected tier 1.0 & v2) against
            #     non-v2 survivor MUST fail build-path-c without B3 attestation AND fail check-b3 --mode path-c-batch!
            mixed_ep_r = "http://198.51.100.32:8000"
            mixed_st = {
                "db_exists": True, "safety_store_persistent": True, "active_run": True, "store_lock_uncontested": False,
                "safety_store_id": self.ssid, "resolved_db_path": "/var/lib/deepseek-router/router-state.db",
                "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0, "unattributable_legacy_safety": False,
                "records": [
                    {"worker_id": "ring-b", "url": "http://198.51.100.21:8000", "committed_registered": True, "committed_reg_epoch": 1, "pending_admit_op": None},
                    {
                        "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
                        "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 1,
                        "pending_admit_op": "ad-mix-ep0", "pending_admit_run_id": "run-old",
                        "uncertain_safety": False, "uncertain_tier_safety": False,
                        "last_eligible_before_drain": True, "cumulative_need_auth": True,
                        "cumulative_protected_tiers": [1.0], "cumulative_had_confirmed_v2": True,
                        "last_confirmed_rdp_selector_contract": 2,
                    },
                ],
                "pending_admit_records": [{
                    "worker_id": "ring-a", "url": "http://198.51.100.11:8000",
                    "pending_admit_op": "ad-mix-ep0", "pending_admit_run_id": "run-old",
                    "committed_registered": False, "committed_reg_epoch": 0, "coverage_rev": 1,
                }],
                "active_stop_fences": [],
            }
            mixed_unsettled = [
                {"kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000", "reason": "unresolved_named_prepub_reservation", "op_id": "ad-mix-ep0"},
                {"kind": "pending_admit", "worker_id": "ring-r", "url": mixed_ep_r, "reason": "unresolved_named_prepub_reservation", "op_id": "ad-mix-resv"},
            ]
            mixed_targets = json.dumps([
                {"worker_id": "ring-a", "url": "http://198.51.100.11:8000", "mode": "epoch0_worker_ext", "op_ids": ["ad-mix-ep0"]},
                {"worker_id": "ring-r", "url": mixed_ep_r, "mode": "reservation_only", "op_ids": ["ad-mix-resv"]},
            ])
            mixed_wk_nonv2_pc = _wrap_env({
                "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
                "inventory_epoch": 3, "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
                "workers": [{
                    "id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 2, "last_worker_instance_id": "b" * 32,
                    "eligible": True, "routable_cold": True, "maint": False, "load_stale": False,
                    "uncertain_safety": False, "uncertain_tier_safety": False,
                    "v2_transport_verified": False, "v2_handshake_transport_veto": False,
                    "rdp_selector_contract": 1, "has_seen_authoritative_rdp_allow": True,
                }],
                "unsettled_worker_writes": mixed_unsettled,
            })
            mixed_wk_v2_pc = _wrap_env({
                "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
                "inventory_epoch": 3, "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
                "workers": [{
                    "id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 2, "last_worker_instance_id": "b" * 32,
                    "eligible": True, "routable_cold": True, "maint": False, "load_stale": False,
                    "uncertain_safety": False, "uncertain_tier_safety": False,
                    "v2_transport_verified": True, "v2_handshake_transport_veto": False,
                    "rdp_selector_contract": 2, "has_seen_authoritative_rdp_allow": True,
                }],
                "unsettled_worker_writes": mixed_unsettled,
            })
            mixed_wk_b3_nonv2 = _b3_wk({"v2_transport_verified": False, "rdp_selector_contract": 1}, include_fence=False, router_run_id="run-pc", unsettled_worker_writes=mixed_unsettled)
            mixed_wk_b3_v2 = _b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=mixed_unsettled)
            for py_fl in ([], ["-O"]):
                # Without B3 attestation, mixed batch MUST fail build-path-c even on a clean crash epoch!
                pr_mix_noatt = _run_path_c(py_fl, pc_dr_ok, mixed_wk_nonv2_pc, mixed_st, mixed_targets, "yes")
                self.assertNotEqual(pr_mix_noatt.returncode, 0, py_fl)
                self.assertIn("check-b3 --mode path-c-batch", pr_mix_noatt.stderr, py_fl)
                # Against a non-v2 survivor, check-b3 --mode path-c-batch MUST fail!
                pr_mix_b3_fail = _run_b3_batch(py_fl, b3_pc_ref, b3_pc_dr, mixed_wk_b3_nonv2, mixed_wk_b3_nonv2, mixed_st, _b3_ld(rsc=1), mixed_targets, run_id="run-pc")
                self.assertNotEqual(pr_mix_b3_fail.returncode, 0, py_fl)
                self.assertIn("last_v2_rdp_worker", pr_mix_b3_fail.stderr, py_fl)
                # Against a fresh v2 survivor covering tier 1.0, B3 passes -> bound attestation unlocks build-path-c!
                pr_mix_b3_ok = _run_b3_batch(py_fl, b3_pc_ref, b3_pc_dr, mixed_wk_b3_v2, mixed_wk_b3_v2, mixed_st, b3_ld_ok, mixed_targets, run_id="run-pc")
                self.assertEqual(pr_mix_b3_ok.returncode, 0, (py_fl, pr_mix_b3_ok.stderr))
                pr_mix_pc_ok = _run_path_c(py_fl, pc_dr_ok, mixed_wk_v2_pc, mixed_st, mixed_targets, "yes", b3_att=pr_mix_b3_ok.stdout)
                self.assertEqual(pr_mix_pc_ok.returncode, 0, (py_fl, pr_mix_pc_ok.stderr))
                # If survivor degrades (e.g. non-v2) or inventory_epoch drifts after B3, build-path-c rejects stale attestation!
                pr_mix_deg = _run_path_c(py_fl, pc_dr_ok, mixed_wk_nonv2_pc, mixed_st, mixed_targets, "yes", b3_att=pr_mix_b3_ok.stdout)
                self.assertNotEqual(pr_mix_deg.returncode, 0, py_fl)
                self.assertIn("v2 RDP capability", pr_mix_deg.stderr, py_fl)
                att_tampered = json.loads(pr_mix_b3_ok.stdout)
                att_tampered["inventory_epoch"] = 99
                pr_mix_inv = _run_path_c(py_fl, pc_dr_ok, mixed_wk_v2_pc, mixed_st, mixed_targets, "yes", b3_att=json.dumps(att_tampered))
                self.assertNotEqual(pr_mix_inv.returncode, 0, py_fl)
                self.assertIn("inventory_epoch", pr_mix_inv.stderr, py_fl)

                # 4b. Post-B2 B3 MUST NOT count target as its own survivor & MUST require finalized live+durable fences + retired record!
                self_target_w = {
                    "id": "ring-a", "url": "http://198.51.100.11:8000", "reg_gen": 1,
                    "expected_hosts": ["b1", "b2", "b3", "b4"],
                    "eligible": True, "routable_cold": True, "maint": False, "zero_capacity_latched": False,
                    "load_stale": False, "uncertain_safety": False, "uncertain_tier_safety": False,
                    "v2_transport_verified": True, "v2_handshake_transport_veto": False,
                    "rdp_selector_contract": 2, "has_seen_authoritative_rdp_allow": True,
                    "last_worker_instance_id": "b" * 32,
                }
                wk_self_only = _wrap_env({
                    "router_run_id": "run-b3", "safety_store_id": self.ssid, "safety_store_dirty": False,
                    "draining": True, "inventory_epoch": 3, "unsettled_worker_writes": [],
                    "endpoint_stop_fences": [], "workers": [self_target_w],
                })
                ref_self = _wrap_env({"ok": True, "router_run_id": "run-b3", "inventory_epoch": 3, "refreshed_workers": ["ring-a"]})
                st_self_nofence = {
                    **b3_st_tier,
                    "active_stop_fences": [],
                    "records": [{**b3_st_tier["records"][0], "committed_registered": True}],
                }
                ld_self = {"ring-a": b3_ld_ok["ring-b"]}
                pr_self = _run_b3_post_b2(py_fl, ref_self, b3_dr_ok, wk_self_only, wk_self_only, st_self_nofence, ld_self)
                self.assertNotEqual(pr_self.returncode, 0, py_fl)
                self.assertIn("still present in live /workers", pr_self.stderr, py_fl)
                # Empty live/durable fences or unretired durable record MUST fail post-b2-fence!
                pr_nofence_l = _run_b3_post_b2(py_fl, b3_ref_ok, b3_dr_ok, _b3_wk(include_fence=False), _b3_wk(include_fence=False), b3_st_tier, b3_ld_ok)
                self.assertNotEqual(pr_nofence_l.returncode, 0, py_fl)
                self.assertIn("exact 1 finalized stop fence", pr_nofence_l.stderr, py_fl)
                pr_nofence_d = _run_b3_post_b2(py_fl, b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, {**b3_st_tier, "active_stop_fences": []}, b3_ld_ok)
                self.assertNotEqual(pr_nofence_d.returncode, 0, py_fl)
                self.assertIn("exact 1 finalized stop fence", pr_nofence_d.stderr, py_fl)
                st_still_comm = json.loads(json.dumps(b3_st_tier))
                st_still_comm["records"][0]["committed_registered"] = True
                pr_still_comm = _run_b3_post_b2(py_fl, b3_ref_ok, b3_dr_ok, b3_wk_ok, b3_wk_ok, st_still_comm, b3_ld_ok)
                self.assertNotEqual(pr_still_comm.returncode, 0, py_fl)
                self.assertIn("committed_registered=True != false", pr_still_comm.stderr, py_fl)

                # 4c. Contradictory live vs durable inventories MUST fail BOTH check-b3 and build-path-c (NO unioning!)
                wk_ep0_missing_live = _wrap_env({
                    "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
                    "inventory_epoch": 3, "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
                    "workers": [{"id": "ring-b", "url": "http://198.51.100.21:8000", "eligible": True, "routable_cold": True, "uncertain_safety": False, "uncertain_tier_safety": False}],
                    "unsettled_worker_writes": [],
                })
                pr_c_nolive = _run_path_c(py_fl, pc_dr_ok, wk_ep0_missing_live, pc_st_ep0, auth_ep0, "no")
                self.assertNotEqual(pr_c_nolive.returncode, 0, py_fl)
                self.assertIn("missing from live URL-bearing", pr_c_nolive.stderr, py_fl)
                # Missing pending_admit_records[] row when records[].pending_admit_op is set -> MUST fail!
                st_ep0_nopar = {**pc_st_ep0, "pending_admit_records": []}
                pr_c_nopar = _run_path_c(py_fl, pc_dr_ok, pc_wk_ep0, st_ep0_nopar, auth_ep0, "no")
                self.assertNotEqual(pr_c_nopar.returncode, 0, py_fl)
                self.assertIn("contradictory durable inventory", pr_c_nopar.stderr, py_fl)
                # Mismatched coverage_rev between records[] and pending_admit_records[] -> MUST fail!
                st_ep0_revdrift = json.loads(json.dumps(pc_st_ep0))
                st_ep0_revdrift["pending_admit_records"][0]["coverage_rev"] = 9
                pr_c_rev = _run_path_c(py_fl, pc_dr_ok, pc_wk_ep0, st_ep0_revdrift, auth_ep0, "no")
                self.assertNotEqual(pr_c_rev.returncode, 0, py_fl)
                self.assertIn("contradictory durable inventory", pr_c_rev.stderr, py_fl)

                # 4d. URL-less standalone RESERVED admission (url="" / None) succeeds when uniquely mapped by (worker_id, op_id)
                #     in BOTH check-b3 --mode path-c-batch AND build-path-c, and fails when ambiguous or malformed!
                ul_unsettled = [
                    {"kind": "pending_admit", "worker_id": "ring-a", "url": "http://198.51.100.11:8000", "reason": "unresolved_named_prepub_reservation", "op_id": "ad-mix-ep0"},
                    {"kind": "pending_admit", "worker_id": "ring-r", "url": "", "reason": "unresolved_named_prepub_reservation", "op_id": "ad-mix-resv"},
                ]
                ul_wk_b3 = _b3_wk(include_fence=False, router_run_id="run-pc", unsettled_worker_writes=ul_unsettled)
                ul_wk_pc = _wrap_env({
                    "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
                    "inventory_epoch": 3, "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
                    "workers": [{
                        "id": "ring-b", "url": "http://198.51.100.21:8000", "reg_gen": 2, "last_worker_instance_id": "b" * 32,
                        "eligible": True, "routable_cold": True, "maint": False, "load_stale": False,
                        "uncertain_safety": False, "uncertain_tier_safety": False,
                        "v2_transport_verified": True, "v2_handshake_transport_veto": False,
                        "rdp_selector_contract": 2, "has_seen_authoritative_rdp_allow": True,
                    }],
                    "unsettled_worker_writes": ul_unsettled,
                })
                pr_ul_b3 = _run_b3_batch(py_fl, b3_pc_ref, b3_pc_dr, ul_wk_b3, ul_wk_b3, mixed_st, b3_ld_ok, mixed_targets, run_id="run-pc")
                self.assertEqual(pr_ul_b3.returncode, 0, (py_fl, pr_ul_b3.stderr))
                pr_ul_pc = _run_path_c(py_fl, pc_dr_ok, ul_wk_pc, mixed_st, mixed_targets, "yes", b3_att=pr_ul_b3.stdout)
                self.assertEqual(pr_ul_pc.returncode, 0, (py_fl, pr_ul_pc.stderr))
                # Ambiguous URL-less reservation (two planned targets share worker_id 'ring-r') MUST fail!
                ambig_targets = json.dumps([
                    {"worker_id": "ring-r", "url": "http://198.51.100.32:8000", "mode": "reservation_only", "op_ids": ["ad-mix-resv"]},
                    {"worker_id": "ring-r", "url": "http://198.51.100.33:8000", "mode": "reservation_only", "op_ids": ["ad-mix-resv-2"]},
                ])
                ul_wk_ambig = _wrap_env({
                    "draining": False, "router_run_id": "run-pc", "safety_store_id": self.ssid, "safety_store_dirty": False,
                    "inventory_epoch": 3, "unclean_crash_epoch": 0, "unclean_coverage_reconciled_epoch": 0,
                    "workers": [{"id": "ring-b", "url": "http://198.51.100.21:8000", "eligible": True, "routable_cold": True}],
                    "unsettled_worker_writes": [
                        {"kind": "pending_admit", "worker_id": "ring-r", "url": "", "reason": "unresolved_named_prepub_reservation", "op_id": "ad-mix-resv"},
                        {"kind": "pending_admit", "worker_id": "ring-r", "url": "http://198.51.100.33:8000", "reason": "unresolved_named_prepub_reservation", "op_id": "ad-mix-resv-2"},
                    ],
                })
                pr_ul_amb = _run_path_c(py_fl, pc_dr_ok, ul_wk_ambig, pc_st_ok, ambig_targets, "yes")
                self.assertNotEqual(pr_ul_amb.returncode, 0, py_fl)
                self.assertIn("unambiguous unique planned target", pr_ul_amb.stderr, py_fl)

            # 4e. Successful (ok=True) probe envelopes MUST recursively allowlist-project nested containers across
            #     preflight, status, AND verify (ZERO canary survival under checks.keys[], engine_http, router.workers, etc.)!
            ok_canaries = {
                "keys_extra": "CANARY_OK_KEYS_101",
                "disk_extra": "CANARY_OK_DISK_102",
                "rankenv_extra": "CANARY_OK_RANKENV_103",
                "eh_unknown_ep": "CANARY_OK_EH_EP_104",
                "eh_nested": "CANARY_OK_EH_NEST_105",
                "ea_extra": "CANARY_OK_EA_106",
                "rw_top_extra": "CANARY_OK_RW_TOP_107",
                "rw_item_extra": "CANARY_OK_RW_ITEM_108",
                "ss_top_extra": "CANARY_OK_SS_TOP_109",
                "ss_rec_extra": "CANARY_OK_SS_REC_110",
                "sm_extra": "CANARY_OK_SM_111",
                "dr_extra": "CANARY_OK_DR_112",
            }

            def _h_ok_canaries(ssh: str, req: dict[str, Any]) -> dict[str, Any]:
                if req.get("mode") == "preflight":
                    d = self._preflight_ok_handler(ssh, req)
                    if d["checks"]["keys"]:
                        d["checks"]["keys"][0]["arbitrary_secret"] = ok_canaries["keys_extra"]
                    for dk in d["checks"]["disks"]:
                        d["checks"]["disks"][dk]["arbitrary_disk_secret"] = ok_canaries["disk_extra"]
                    for rk in d["checks"]["rank_env_files"]:
                        d["checks"]["rank_env_files"][rk]["arbitrary_env_secret"] = ok_canaries["rankenv_extra"]
                    return d
                d = self._verify_ok_handler(ssh, req)
                if "engine_http" in d:
                    d["engine_http"]["arbitrary_ep"] = {"secret": ok_canaries["eh_unknown_ep"]}
                    d["engine_http"]["health"]["arbitrary_probe_fld"] = ok_canaries["eh_nested"]
                    if isinstance(d.get("engine_auth"), dict):
                        d["engine_auth"]["arbitrary_auth_fld"] = ok_canaries["ea_extra"]
                if "router" in d:
                    d["router"]["workers"]["arbitrary_workers_top"] = ok_canaries["rw_top_extra"]
                    d["router"]["workers"]["workers"][0]["arbitrary_worker_item"] = ok_canaries["rw_item_extra"]
                    d["router"]["safety_store"]["arbitrary_ss_top"] = ok_canaries["ss_top_extra"]
                    d["router"]["safety_store"]["records"][0]["arbitrary_rec_item"] = ok_canaries["ss_rec_extra"]
                    d["router"]["startup_membership"]["arbitrary_sm_fld"] = ok_canaries["sm_extra"]
                    d["router"]["diag_runtime"]["arbitrary_dr_fld"] = ok_canaries["dr_extra"]
                return d

            for r_okc in (
                ds_fleet.cmd_preflight(self.cfg, self.reg, FakeRunner(_h_ok_canaries)),
                ds_fleet.cmd_status(self.cfg, FakeRunner(_h_ok_canaries), registry=self.reg),
                ds_fleet.cmd_verify(self.cfg, self.reg, FakeRunner(_h_ok_canaries), ring_id="ring-a"),
            ):
                okc_ser = json.dumps(r_okc)
                for c_lbl, c_val in ok_canaries.items():
                    self.assertNotIn(c_val, okc_ser, (c_lbl, c_val))

            # 4f. Router-enabled manifests MUST reject unreachable separate-host loopback & normalized wildcard worker binds,
            #     while accepting colocated router + rank-0 loopback binds (including IPv4-mapped IPv6 normalization)!
            base_multi_txt = (DEPLOY_DIR / "multi-ring.toml.example").read_text(encoding="utf-8")
            for bad_bind, expect_pat in (
                ("127.0.0.1", "unreachable from router host"),
                ("127.0.0.2", "unreachable from router host"),
                ("::1", "unreachable from router host"),
                ("::ffff:127.0.0.1", "unreachable from router host"),
                ("0.0.0.0", "cannot be wildcard"),
                ("::", "cannot be wildcard"),
                ("0:0:0:0:0:0:0:0", "cannot be wildcard"),
                ("::ffff:0.0.0.0", "cannot be wildcard"),
            ):
                bad_cfg_p = tdir_v4 / f"bad_bind_{abs(hash(bad_bind))}.toml"
                bad_cfg_p.write_text(
                    base_multi_txt.replace('bind_host = "198.51.100.11"', f'bind_host = "{bad_bind}"', 1),
                    encoding="utf-8",
                )
                with self.assertRaisesRegex(ds_fleet.FleetError, expect_pat, msg=bad_bind):
                    ds_fleet.load_and_validate_config(bad_cfg_p, self.reg)
            # Colocated router + rank-0 host (same canonical IP via IPv4-mapped IPv6 [::ffff:c633:640b] == 198.51.100.11 too) accepts loopback bind_host!
            for r_ssh, lb_bind in (("ds41@198.51.100.11", "127.0.0.1"), ("ds41@[::ffff:c633:640b]", "::1")):
                coloc_cfg_p = tdir_v4 / f"coloc_{abs(hash((r_ssh, lb_bind)))}.toml"
                coloc_txt = (
                    base_multi_txt
                    .replace('ssh = "ds41@198.51.100.10"', f'ssh = "{r_ssh}"', 1)
                    .replace('bind_host = "198.51.100.11"', f'bind_host = "{lb_bind}"', 1)
                )
                coloc_cfg_p.write_text(coloc_txt, encoding="utf-8")
                coloc_loaded = ds_fleet.load_and_validate_config(coloc_cfg_p, self.reg)
                self.assertEqual(coloc_loaded["rings"][0]["bind_host"], lb_bind)


def _build_legacy_unloadable_elf64_so(exports: list[str], *, e_machine: int = 183) -> bytes:
    """Retained negative fixture (no PT_DYNAMIC, exports assigned to SHT_STRTAB) — MUST be rejected."""
    strtab = bytearray(b"\x00")
    sym_offsets: list[int] = []
    for name in exports:
        sym_offsets.append(len(strtab))
        strtab.extend(name.encode("utf-8") + b"\x00")
    str_off = 0x80
    str_bytes = bytes(strtab)
    dynsym_off = (str_off + len(str_bytes) + 7) & ~7
    dynsym = bytearray(24)
    for name_off in sym_offsets:
        dynsym.extend(struct.pack("<IBBHQQ", name_off, 0x12, 0, 1, 0x100, 16))
    dynsym_bytes = bytes(dynsym)
    shoff = (dynsym_off + len(dynsym_bytes) + 7) & ~7
    total_size = shoff + 3 * 64
    ehdr = (
        b"\x7fELF" + bytes([2, 1, 1, 0]) + (b"\x00" * 8)
        + struct.pack("<HHIQQQIHHHHHH", 3, e_machine, 1, 0, 64, shoff, 0, 64, 56, 1, 64, 3, 0)
    )
    phdr = struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, total_size, total_size, 0x1000)
    sh_null = b"\x00" * 64
    sh_str = struct.pack("<IIQQQQIIQQ", 0, 3, 2, 0, str_off, len(str_bytes), 0, 0, 1, 0)
    sh_sym = struct.pack("<IIQQQQIIQQ", 0, 11, 2, 0, dynsym_off, len(dynsym_bytes), 1, 1, 8, 24)
    buf = bytearray(total_size)
    buf[0:64] = ehdr
    buf[64:120] = phdr
    buf[str_off : str_off + len(str_bytes)] = str_bytes
    buf[dynsym_off : dynsym_off + len(dynsym_bytes)] = dynsym_bytes
    buf[shoff : shoff + 64] = sh_null
    buf[shoff + 64 : shoff + 128] = sh_str
    buf[shoff + 128 : shoff + 192] = sh_sym
    return bytes(buf)


def _build_valid_elf64_so(
    exports: list[str],
    *,
    e_machine: int = 183,
    include_pt_dynamic: bool = True,
    exec_load_flags: int = 5,
    sym_type: int = 2,
    sym_vis: int = 0,
    corrupt_dt_symtab: bool = False,
    corrupt_pt_dynamic_vaddr: bool = False,
    dt_syment: int = 24,
    partial_overlap_target: str | None = None,
    first_sym_size: int = 16,
    first_sym_tail_overflow_text: bool = False,
    first_sym_into_memsz_tail: bool = False,
    first_sym_offset_mismatch: bool = False,
    duplicate_first_sym_invalid: bool = False,
    duplicate_first_sym_valid: bool = False,
    corrupt_first_sym_nonascii_byte: bool = False,
    first_sym_versym: int | None = None,
) -> bytes:
    """Build an ELF64 LE ET_DYN with executable PT_LOAD, PT_DYNAMIC, .text (SHF_ALLOC|SHF_EXECINSTR), .dynstr, and .dynsym."""
    extra_ph = (1 if partial_overlap_target else 0) + (1 if first_sym_into_memsz_tail else 0)
    phnum = (2 if include_pt_dynamic else 1) + extra_ph
    text_off = 0x100
    text_size = max(16 * (max(len(exports), 1) + 2), 64)
    text_bytes = b"\xc0\x03\x5f\xd6" * (text_size // 4)  # aarch64 RET instructions

    strtab = bytearray(b"\x00")
    sym_offsets: list[int] = []
    for idx, name in enumerate(exports):
        sym_offsets.append(len(strtab))
        raw_n = name.encode("utf-8") + (b"\xff" if (idx == 0 and corrupt_first_sym_nonascii_byte) else b"")
        strtab.extend(raw_n + b"\x00")
    str_off = (text_off + text_size + 7) & ~7
    str_bytes = bytes(strtab)

    dynsym_off = (str_off + len(str_bytes) + 7) & ~7
    dynsym = bytearray(24)  # STN_UNDEF
    st_info = (1 << 4) | (sym_type & 0xF)  # STB_GLOBAL | sym_type
    for idx, name_off in enumerate(sym_offsets):
        # Section 1 = .text (vaddr == file offset == text_off unless offset-mismatch test shifts sh_addr)
        sv = text_off + idx * 16
        ssz = first_sym_size if idx == 0 else 16
        if idx == 0 and first_sym_tail_overflow_text:
            sv = text_off + text_size - 8
            ssz = 16
        dynsym.extend(struct.pack("<IBBHQQ", name_off, st_info, sym_vis, 1, sv, ssz))
    if duplicate_first_sym_invalid and sym_offsets:
        # Append a second (invalid zero-sized) entry with the EXACT same name as exports[0]
        dynsym.extend(struct.pack("<IBBHQQ", sym_offsets[0], st_info, sym_vis, 1, text_off, 0))
    if duplicate_first_sym_valid and sym_offsets:
        # Append a second valid entry with the EXACT same name as exports[0]
        dynsym.extend(struct.pack("<IBBHQQ", sym_offsets[0], st_info, sym_vis, 1, text_off + len(sym_offsets) * 16, 16))
    dynsym_bytes = bytes(dynsym)
    num_syms = len(dynsym_bytes) // 24

    versym_off = (dynsym_off + len(dynsym_bytes) + 7) & ~7
    versym_bytes = b""
    if first_sym_versym is not None:
        v_entries = [0] + [1] * (num_syms - 1)
        if num_syms > 1:
            v_entries[1] = first_sym_versym
        versym_bytes = b"".join(struct.pack("<H", ve) for ve in v_entries)

    dyn_off = (versym_off + len(versym_bytes) + 7) & ~7
    dt_symtab_vaddr = (dynsym_off + 8) if corrupt_dt_symtab else dynsym_off
    dyn_entries = (
        struct.pack("<qQ", 5, str_off)             # DT_STRTAB
        + struct.pack("<qQ", 6, dt_symtab_vaddr)   # DT_SYMTAB
        + struct.pack("<qQ", 10, len(str_bytes))   # DT_STRSZ
        + struct.pack("<qQ", 11, dt_syment)        # DT_SYMENT
        + (struct.pack("<qQ", 0x6FFFFFF0, versym_off) if first_sym_versym is not None else b"")
        + struct.pack("<qQ", 0, 0)                 # DT_NULL
    )
    shoff = (dyn_off + len(dyn_entries) + 7) & ~7
    total_size = shoff + 4 * 64

    ehdr = (
        b"\x7fELF" + bytes([2, 1, 1, 0]) + (b"\x00" * 8)
        + struct.pack("<HHIQQQIHHHHHH", 3, e_machine, 1, 0, 64, shoff, 0, 64, 56, phnum, 64, 4, 0)
    )
    ph_load = struct.pack("<IIQQQQQQ", 1, exec_load_flags, 0, 0, 0, total_size, total_size, 0x1000)
    dyn_vaddr = (dyn_off + 0x10) if corrupt_pt_dynamic_vaddr else dyn_off
    ph_dyn = struct.pack("<IIQQQQQQ", 2, 6, dyn_off, dyn_vaddr, dyn_vaddr, len(dyn_entries), len(dyn_entries), 8)

    sh_null = b"\x00" * 64
    text_sh_off = (text_off + 4) if first_sym_offset_mismatch else text_off
    sh_text = struct.pack("<IIQQQQIIQQ", 0, 1, 0x6, text_off, text_sh_off, text_size, 0, 0, 16, 0)
    sh_str = struct.pack("<IIQQQQIIQQ", 0, 3, 0x2, str_off, str_off, len(str_bytes), 0, 0, 1, 0)
    sh_sym = struct.pack("<IIQQQQIIQQ", 0, 11, 0x2, dynsym_off, dynsym_off, len(dynsym_bytes), 2, 1, 8, 24)

    buf = bytearray(total_size)
    buf[0:64] = ehdr
    buf[64:120] = ph_load
    ph_cursor = 120
    if include_pt_dynamic:
        buf[ph_cursor : ph_cursor + 56] = ph_dyn
        ph_cursor += 56
    if partial_overlap_target:
        ov_vaddr = {
            "dynamic": dyn_off + 8,
            "symtab": dynsym_off + 8,
            "strtab": str_off + 4,
            "func_nonexec": text_off + 8,
            "func_conflict": text_off + 8,
        }[partial_overlap_target]
        ov_flags = 5 if partial_overlap_target == "func_conflict" else 4
        ov_file_off = 0x40 if partial_overlap_target == "func_conflict" else 0
        # Second PT_LOAD partially intersecting the target span (non-exec, offset-conflicting, or zero-filled tail)
        ph_ov = struct.pack("<IIQQQQQQ", 1, ov_flags, ov_file_off, ov_vaddr, ov_vaddr, 4, 16, 0x1000)
        buf[ph_cursor : ph_cursor + 56] = ph_ov
        ph_cursor += 56
    if first_sym_into_memsz_tail:
        # Intersecting executable PT_LOAD whose file-backed portion stops mid-function (first 8B file-backed, last 8B zero-filled memsz tail!)
        ph_tail = struct.pack("<IIQQQQQQ", 1, 5, text_off, text_off, text_off, 8, 16, 0x1000)
        buf[ph_cursor : ph_cursor + 56] = ph_tail
        ph_cursor += 56
    buf[text_off : text_off + text_size] = text_bytes
    buf[str_off : str_off + len(str_bytes)] = str_bytes
    buf[dynsym_off : dynsym_off + len(dynsym_bytes)] = dynsym_bytes
    if versym_bytes:
        buf[versym_off : versym_off + len(versym_bytes)] = versym_bytes
    buf[dyn_off : dyn_off + len(dyn_entries)] = dyn_entries
    buf[shoff : shoff + 64] = sh_null
    buf[shoff + 64 : shoff + 128] = sh_text
    buf[shoff + 128 : shoff + 192] = sh_str
    buf[shoff + 192 : shoff + 256] = sh_sym
    return bytes(buf)


# Independent CLI contract fixture derived directly from router/scripts/dr-admin.py (NOT generated from verify_release_bundle!)
_INDEPENDENT_DR_ADMIN_GLOBAL_HELP = "usage: dr-admin.py [--admin-url ADMIN_URL] [--cp-key-file CP_KEY_FILE] [--structured]"
_INDEPENDENT_DR_ADMIN_SUB_HELP: dict[str, str] = {
    "workers": "usage: dr-admin.py workers [--structured] [--check-rollback-safe] [--rollback-workers-json JSON]",
    "metrics": "usage: dr-admin.py metrics [--structured]",
    "drain-status": "usage: dr-admin.py drain-status [--structured]",
    "drain": "usage: dr-admin.py drain [--structured] [--owner OWNER] [--expected-generation N] [--expected-run-id ID]",
    "drain-abort": "usage: dr-admin.py drain-abort [--structured] --owner OWNER --expected-generation N --expected-run-id ID",
    "undrain": "usage: dr-admin.py undrain [--structured] [--owner OWNER] [--expected-generation N] [--expected-run-id ID] [--force] [--migration-release] [--reconcile-release]",
    "refresh-drained-probes": "usage: dr-admin.py refresh-drained-probes [--structured] --owner OWNER --expected-generation N --expected-run-id ID",
    "admit-abort": "usage: dr-admin.py admit-abort [--structured] --admit-op-id OP --worker-id W --expected-admit-gen N --expected-run-id ID",
    "admit-receipt": "usage: dr-admin.py admit-receipt [--structured] --admit-op-id OP",
    "delete-abort": "usage: dr-admin.py delete-abort [--structured] --worker-id W --delete-op-id OP --expected-delete-gen N --expected-run-id ID --expected-reg-gen N",
    "acquire-stop-fence": "usage: dr-admin.py acquire-stop-fence [--structured] --worker-id W --endpoint URL --op-id OP --expected-fence-gen N [--transfer-from-endpoint URL] [--expected-source-fence-gen N] [--expected-run-id ID] [--owner OWNER] [--expected-generation N]",
    "clear-stop-fence": "usage: dr-admin.py clear-stop-fence [--structured] --op-id OP --endpoint URL --expected-fence-gen N --expected-run-id ID [--owner OWNER] [--expected-generation N]",
    "check-coverage": "usage: dr-admin.py check-coverage [--structured] (--body-json JSON | --body-file PATH)",
    "commit-reconcile-freeze": "usage: dr-admin.py commit-reconcile-freeze [--structured] (--body-json JSON | --body-file PATH)",
    "ack-reconciled-membership": "usage: dr-admin.py ack-reconciled-membership [--structured] (--body-json JSON | --body-file PATH)",
    "finalize-stop-fence": "usage: dr-admin.py finalize-stop-fence [--structured] (--body-json JSON | --body-file PATH)",
    "recover-quarantined-worker": "usage: dr-admin.py recover-quarantined-worker [--structured] (--body-json JSON | --body-file PATH)",
    "add": "usage: dr-admin.py add [--structured] [--hosts H] [--verified-rdp-tiers T] [--expected-run-id ID] [--admit-op-id OP] [--expected-admit-gen N] [--clear-stop-fence-op-id OP] id url",
    "remove": "usage: dr-admin.py remove [--structured] [--force] [--owner O] [--expected-generation N] [--expected-run-id ID] [--expected-reg-gen N] [--expected-url U] [--delete-op-id OP] [--expected-delete-gen N] [--hold-stop-fence] [--stop-fence-op-id OP] id",
    "rollback-precheck": "usage: dr-admin.py rollback-precheck --target-url U --allowed-targets U --client-key-file F [--tier0-wild-key-file F] [--anthropic-nsfw-model M] [--allow-model M] [--deny-model M] [--allowed-tier T] [--denied-tier T]",
}


def _write_dr_admin_mock(
    path: pathlib.Path,
    *,
    omit_global: str | None = None,
    omit_sub_flag: tuple[str, str] | None = None,
    replace_sub_flag: tuple[str, str, str] | None = None,
) -> None:
    ghelp = _INDEPENDENT_DR_ADMIN_GLOBAL_HELP.replace(omit_global, "") if omit_global else _INDEPENDENT_DR_ADMIN_GLOBAL_HELP
    sub_map = dict(_INDEPENDENT_DR_ADMIN_SUB_HELP)
    if omit_sub_flag:
        s, fl = omit_sub_flag
        sub_map[s] = sub_map[s].replace(fl, "")
    if replace_sub_flag:
        s, old_f, new_f = replace_sub_flag
        sub_map[s] = sub_map[s].replace(old_f, new_f)
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        f"GHELP = {ghelp!r}\n"
        f"SUBS = {sub_map!r}\n"
        "if sys.argv[1:] == ['--help']:\n"
        "    print(GHELP)\n"
        "elif len(sys.argv) == 3 and sys.argv[1] in SUBS and sys.argv[2] == '--help':\n"
        "    print(SUBS[sys.argv[1]])\n"
        "else:\n"
        "    sys.exit(2)\n",
        encoding="utf-8",
    )
    os.chmod(path, 0o755)


def _write_serve_mock(
    path: pathlib.Path,
    *,
    omit_help_flag: str | None = None,
    reject_flag: str | None = None,
    noop_worker: bool = False,
    noop_allow_remote_bind: bool = False,
    accept_unknown: bool = False,
    legacy_help_only: bool = False,
) -> None:
    if legacy_help_only:
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "arg = sys.argv[1] if len(sys.argv) == 2 else ''\n"
            "if arg == '--help': print('usage: ds41-serve')\n"
            "elif arg == '--print-host-credit-protocol': print('2')\n"
            "else: sys.exit(f'unknown argument: {sys.argv[1:]}')\n",
            encoding="utf-8",
        )
        os.chmod(path, 0o755)
        return
    help_flags = [f for f in vrb.REQUIRED_SERVE_HELP_FLAGS if f != omit_help_flag]
    help_txt = "ds41-serve usage: " + " ".join(help_flags)
    val_flags = {
        "--rank", "--world-size", "--lib", "--pack", "--bind", "--peers", "--verbs",
        "--tokenizer", "--max-slots", "--max-body-mib", "--model-name", "--model-alias",
        "--api-key-file", "--admin-sock", "--load-hosts", "--maint-file", "--rdp", "--rdp-parts",
        "--vision-pack",
    }
    bool_flags = {"--allow-remote-bind", "--worker", "--vision", "--no-vision", "--help", "-h", "--print-host-credit-protocol"}
    if reject_flag:
        val_flags.discard(reject_flag)
        bool_flags.discard(reject_flag)
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import os, sys\n"
        f"HELP = {help_txt!r}\n"
        f"VAL_FLAGS = {sorted(val_flags)!r}\n"
        f"BOOL_FLAGS = {sorted(bool_flags)!r}\n"
        f"NOOP_WORKER = {noop_worker!r}\n"
        f"NOOP_ALLOW_REMOTE = {noop_allow_remote_bind!r}\n"
        f"ACCEPT_UNKNOWN = {accept_unknown!r}\n"
        "args = sys.argv[1:]\n"
        "if any(a in ('-h', '--help') for a in args):\n"
        "    print(HELP)\n"
        "    sys.exit(0)\n"
        "if '--print-host-credit-protocol' in args:\n"
        "    print('2')\n"
        "    sys.exit(0)\n"
        "i = 0\n"
        "rank = 0\n"
        "bind_addr = '127.0.0.1:8000'\n"
        "allow_remote = False\n"
        "worker_flag = False\n"
        "admin_sock = None\n"
        "api_key_file = None\n"
        "while i < len(args):\n"
        "    a = args[i]\n"
        "    if a in VAL_FLAGS:\n"
        "        if i + 1 >= len(args):\n"
        "            sys.stderr.write(f'missing value for {a}\\n')\n"
        "            sys.exit(78)\n"
        "        if a == '--bind': bind_addr = args[i + 1]\n"
        "        elif a == '--rank': rank = int(args[i + 1])\n"
        "        elif a == '--admin-sock': admin_sock = args[i + 1]\n"
        "        elif a == '--api-key-file': api_key_file = args[i + 1]\n"
        "        i += 2\n"
        "    elif a in BOOL_FLAGS:\n"
        "        if a == '--allow-remote-bind' and not NOOP_ALLOW_REMOTE: allow_remote = True\n"
        "        elif a == '--worker' and not NOOP_WORKER: worker_flag = True\n"
        "        i += 1\n"
        "    elif ACCEPT_UNKNOWN:\n"
        "        i += 1\n"
        "    else:\n"
        "        sys.stderr.write(f'unknown argument: {a}\\n')\n"
        "        sys.exit(78)\n"
        "is_worker = worker_flag or (rank != 0)\n"
        "if os.environ.get('DS41_START_HELD') == '1':\n"
        "    if is_worker:\n"
        "        sys.stderr.write('--start-held / DS41_START_HELD=1 is only valid on serving rank 0\\n')\n"
        "        sys.exit(78)\n"
        "    if not admin_sock:\n"
        "        sys.stderr.write('--start-held requires --admin-sock\\n')\n"
        "        sys.exit(78)\n"
        "is_lb = bind_addr.startswith(('127.', '[::1]:', 'localhost:'))\n"
        "if not is_worker and not allow_remote and not is_lb:\n"
        "    sys.stderr.write(f'refusing non-loopback bind {bind_addr}; pass --allow-remote-bind to override\\n')\n"
        "    sys.exit(78)\n"
        "if not is_worker and not api_key_file and not is_lb:\n"
        "    sys.stderr.write(f'refusing to serve on non-loopback address {bind_addr} without --api-key-file\\n')\n"
        "    sys.exit(78)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    os.chmod(path, 0o755)


def _write_router_mock(
    path: pathlib.Path,
    *,
    omit_help_flag: str | None = None,
    reject_flag: str | None = None,
    accept_unknown: bool = False,
    legacy_help_only: bool = False,
    minimal_inspect_only: bool = False,
    corrupt_post_init_ssid: bool = False,
    recreate_on_replay: bool = False,
    accept_foreign_init_op: bool = False,
) -> None:
    if legacy_help_only:
        path.write_text(
            "#!/usr/bin/env python3\n"
            "import json, sys\n"
            "args = sys.argv[1:]\n"
            "if args == ['--help']: print('usage: deepseek-router')\n"
            "elif args == ['--print-host-credit-protocol']: print('2')\n"
            "elif args == ['--print-runtime-deps']: print('ok')\n"
            "elif len(args) == 2 and args[0] == '--inspect-safety-store': print(json.dumps({'db_exists': False}))\n"
            "else: sys.exit(f'unknown argument: {args}')\n",
            encoding="utf-8",
        )
        os.chmod(path, 0o755)
        return
    help_flags = [f for f in vrb.REQUIRED_ROUTER_HELP_FLAGS if f != omit_help_flag]
    help_txt = "usage: deepseek-router " + " ".join(help_flags)
    val_flags = {
        "--data-host", "--data-port", "--admin-host", "--admin-port", "--lane-key-env",
        "--client-keys", "--cp-keys", "--allowed-worker-urls", "--workers-json",
        "--state-path", "--require-existing-safety-store-id", "--inspect-safety-store",
        "--init-safety-store", "--mode", "--init-op-id", "--cost-routing-mode",
        "--max-body-mib", "--load-stale-secs", "--mem-low-hard-gib", "--mem-high-ok-gib",
        "--host-credit-shm", "--diag-capture-dir", "--diag-capture-ttl-hours",
        "--diag-capture-max-mib", "--shutdown-drain-timeout-secs", "--prefix-shadow-cap",
    }
    bool_flags = {
        "--help", "-h", "--bootstrap-empty", "--print-host-credit-protocol",
        "--print-runtime-deps", "--diag-events-only", "--diag-sweep-once",
        "--allow-ephemeral-state", "--host-credit-enabled",
    }
    if reject_flag:
        val_flags.discard(reject_flag)
        bool_flags.discard(reject_flag)
    path.write_text(
        "#!/usr/bin/env python3\n"
        "import hashlib, json, pathlib, sys\n"
        f"HELP = {help_txt!r}\n"
        f"VAL_FLAGS = {sorted(val_flags)!r}\n"
        f"BOOL_FLAGS = {sorted(bool_flags)!r}\n"
        f"ACCEPT_UNKNOWN = {accept_unknown!r}\n"
        f"MINIMAL_INSPECT_ONLY = {minimal_inspect_only!r}\n"
        f"CORRUPT_POST_INIT_SSID = {corrupt_post_init_ssid!r}\n"
        f"RECREATE_ON_REPLAY = {recreate_on_replay!r}\n"
        f"ACCEPT_FOREIGN_INIT_OP = {accept_foreign_init_op!r}\n"
        "args = sys.argv[1:]\n"
        "i = 0\n"
        "want_help = False\n"
        "want_hcp = False\n"
        "want_deps = False\n"
        "inspect_db = None\n"
        "init_db = None\n"
        "init_mode = None\n"
        "init_op_id = None\n"
        "while i < len(args):\n"
        "    raw = args[i]\n"
        "    name, inline = raw.split('=', 1) if raw.startswith('--') and '=' in raw else (raw, None)\n"
        "    if name in VAL_FLAGS:\n"
        "        if inline is None:\n"
        "            if i + 1 >= len(args):\n"
        "                sys.stderr.write(f'missing value for {name}\\n')\n"
        "                sys.exit(2)\n"
        "            val = args[i + 1]\n"
        "            i += 2\n"
        "        else:\n"
        "            val = inline\n"
        "            i += 1\n"
        "        if name == '--inspect-safety-store': inspect_db = val\n"
        "        elif name == '--init-safety-store': init_db = val\n"
        "        elif name == '--mode': init_mode = val\n"
        "        elif name == '--init-op-id': init_op_id = val\n"
        "    elif name in BOOL_FLAGS:\n"
        "        if name in ('--help', '-h'): want_help = True\n"
        "        elif name == '--print-host-credit-protocol': want_hcp = True\n"
        "        elif name == '--print-runtime-deps': want_deps = True\n"
        "        i += 1\n"
        "    elif ACCEPT_UNKNOWN:\n"
        "        i += 1\n"
        "    else:\n"
        "        sys.stderr.write(f'unknown argument: {raw}\\n')\n"
        "        sys.exit(2)\n"
        "if want_help:\n"
        "    print(HELP)\n"
        "    sys.exit(0)\n"
        "if want_hcp:\n"
        "    print('2')\n"
        "    sys.exit(0)\n"
        "if want_deps:\n"
        "    print('ok')\n"
        "    sys.exit(0)\n"
        "if init_db is not None:\n"
        "    if init_mode != 'create-fresh' or not init_op_id:\n"
        "        sys.exit(2)\n"
        "    p = pathlib.Path(init_db)\n"
        "    rp = str(p.parent.resolve() / p.name)\n"
        "    if p.is_file():\n"
        "        existing = json.loads(p.read_text(encoding='utf-8'))\n"
        "        if existing.get('store_init_op_id') == init_op_id:\n"
        "            if RECREATE_ON_REPLAY:\n"
        "                new_ssid = hashlib.sha256((rp + ':recreated:' + init_op_id).encode('utf-8')).hexdigest()[:32]\n"
        "                p.write_text(json.dumps({'safety_store_id': new_ssid, 'store_init_op_id': init_op_id}), encoding='utf-8')\n"
        "                print(json.dumps({'resolved_db_path': rp, 'resolved_db_realpath': rp, 'safety_store_id': new_ssid, 'store_init_op_id': init_op_id, 'created': True}))\n"
        "                sys.exit(0)\n"
        "            print(json.dumps({'resolved_db_path': rp, 'resolved_db_realpath': rp, 'safety_store_id': existing['safety_store_id'], 'store_init_op_id': init_op_id, 'created': False}))\n"
        "            sys.exit(0)\n"
        "        if ACCEPT_FOREIGN_INIT_OP:\n"
        "            new_ssid = hashlib.sha256((rp + ':' + init_op_id).encode('utf-8')).hexdigest()[:32]\n"
        "            p.write_text(json.dumps({'safety_store_id': new_ssid, 'store_init_op_id': init_op_id}), encoding='utf-8')\n"
        "            print(json.dumps({'resolved_db_path': rp, 'resolved_db_realpath': rp, 'safety_store_id': new_ssid, 'store_init_op_id': init_op_id, 'created': True}))\n"
        "            sys.exit(0)\n"
        "        sys.stderr.write('existing_or_legacy_router_state_refused\\n')\n"
        "        sys.exit(78)\n"
        "    ssid = hashlib.sha256((rp + ':' + init_op_id).encode('utf-8')).hexdigest()[:32]\n"
        "    p.write_text(json.dumps({'safety_store_id': ssid, 'store_init_op_id': init_op_id}), encoding='utf-8')\n"
        "    pathlib.Path(rp + '.lock').write_text('', encoding='utf-8')\n"
        "    print(json.dumps({'resolved_db_path': rp, 'resolved_db_realpath': rp, 'safety_store_id': ssid, 'store_init_op_id': init_op_id, 'created': True}))\n"
        "    sys.exit(0)\n"
        "if inspect_db is not None:\n"
        "    if MINIMAL_INSPECT_ONLY:\n"
        "        print(json.dumps({'db_exists': False}))\n"
        "        sys.exit(0)\n"
        "    p = pathlib.Path(inspect_db)\n"
        "    rp = str(p.parent.resolve() / p.name)\n"
        "    exists = p.is_file()\n"
        "    meta = json.loads(p.read_text(encoding='utf-8')) if exists else {}\n"
        "    ssid_out = ('f' * 32) if (exists and CORRUPT_POST_INIT_SSID) else (meta.get('safety_store_id') if exists else None)\n"
        "    print(json.dumps({\n"
        "        'resolved_db_path': rp,\n"
        "        'resolved_db_realpath': (rp if exists else None),\n"
        "        'db_exists': exists,\n"
        "        'resolved_legacy_json_path': rp + '.legacy.json',\n"
        "        'legacy_json_candidates': [],\n"
        "        'prior_migrated_archives': [],\n"
        "        'dirty_or_reset_sidecars': [],\n"
        "        'foreign_db_files': [],\n"
        "        'has_any_legacy_json_or_sidecar': False,\n"
        "        'store_lock_uncontested': pathlib.Path(rp + '.lock').is_file(),\n"
        "        'safety_store_persistent': exists,\n"
        "        'safety_store_id': ssid_out,\n"
        "        'store_init_op_id': (meta.get('store_init_op_id') if exists else None),\n"
        "        'active_run': False,\n"
        "        'unattributable_legacy_safety': False,\n"
        "        'causal_unattributable_corrupt': False,\n"
        "        'corrupt_causal_fence_urls': [],\n"
        "        'active_causal_fence_urls': [],\n"
        "        'unclean_crash_epoch': 0,\n"
        "        'unclean_coverage_reconciled_epoch': 0,\n"
        "        'effective_unclean_crash': False,\n"
        "        'active_stop_fences': [],\n"
        "        'pending_admit_records': [],\n"
        "        'admission_state_violations': [],\n"
        "        'records': [],\n"
        "    }))\n"
        "    sys.exit(0)\n"
        "sys.exit(0)\n",
        encoding="utf-8",
    )
    os.chmod(path, 0o755)


class TestVerifyReleaseBundle(unittest.TestCase):
    def test_verify_release_bundle_strict_flag_parity_elf64_and_native_loader(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            adir = pathlib.Path(td) / "artifacts"
            adir.mkdir()
            serve = adir / "ds41-serve"
            _write_serve_mock(serve)

            router = adir / "deepseek-router"
            _write_router_mock(router)

            dr = adir / "dr-admin.py"
            _write_dr_admin_mock(dr)

            # Build genuinely loadable native shared library via cc when available (Linux -> also used directly as libds41_fast.so!)
            cc = shutil.which("cc")
            native_so: pathlib.Path | None = None
            native_so_missing_one: pathlib.Path | None = None
            if cc:
                c_src = pathlib.Path(td) / "mock_engine_exports.c"
                c_src.write_text(
                    "\n".join(f"int {sym}(void) {{ return 0; }}" for sym in sorted(vrb.REQUIRED_ENGINE_EXPORTS)) + "\n",
                    encoding="utf-8",
                )
                ext = ".so" if sys.platform.startswith("linux") else ".dylib"
                native_so = pathlib.Path(td) / f"libmock_ok{ext}"
                subprocess.run([cc, "-shared", "-fPIC", str(c_src), "-o", str(native_so)], check=True, capture_output=True)

                c_miss = pathlib.Path(td) / "mock_engine_missing.c"
                c_miss.write_text(
                    "\n".join(
                        f"int {sym}(void) {{ return 0; }}"
                        for sym in sorted(vrb.REQUIRED_ENGINE_EXPORTS - {"ds41_engine_submit_vl"})
                    ) + "\n",
                    encoding="utf-8",
                )
                native_so_missing_one = pathlib.Path(td) / f"libmock_miss{ext}"
                subprocess.run([cc, "-shared", "-fPIC", str(c_miss), "-o", str(native_so_missing_one)], check=True, capture_output=True)

                ok_dl, err_dl = vrb.probe_native_shared_library(native_so, vrb.REQUIRED_ENGINE_EXPORTS)
                self.assertTrue(ok_dl, f"real native library probe failed: {err_dl}")
                bad_dl, err_miss = vrb.probe_native_shared_library(native_so_missing_one, vrb.REQUIRED_ENGINE_EXPORTS)
                self.assertFalse(bad_dl)
                self.assertIn("ds41_engine_submit_vl", err_miss or "")

                # R7-H5 + v2-R2-H4: Library exporting ONLY core 10 OR old 16 (core+prod_fleet, missing RDP/external-vision)
                # MUST FAIL native probe!
                c_core_only = pathlib.Path(td) / "mock_core_only.c"
                c_core_only.write_text(
                    "\n".join(f"int {sym}(void) {{ return 0; }}" for sym in sorted(vrb.CORE_ENGINE_EXPORTS)) + "\n",
                    encoding="utf-8",
                )
                native_core_only = pathlib.Path(td) / f"libmock_core_only{ext}"
                subprocess.run([cc, "-shared", "-fPIC", str(c_core_only), "-o", str(native_core_only)], check=True, capture_output=True)
                ok_core, err_core = vrb.probe_native_shared_library(native_core_only, vrb.REQUIRED_ENGINE_EXPORTS)
                self.assertFalse(ok_core)
                self.assertIn("ds41_engine_cluster_mem_v2", err_core or "")

                old16 = vrb.CORE_ENGINE_EXPORTS | vrb.PROD_FLEET_ENGINE_EXPORTS
                c_old16 = pathlib.Path(td) / "mock_old16.c"
                c_old16.write_text(
                    "\n".join(f"int {sym}(void) {{ return 0; }}" for sym in sorted(old16)) + "\n",
                    encoding="utf-8",
                )
                native_old16 = pathlib.Path(td) / f"libmock_old16{ext}"
                subprocess.run([cc, "-shared", "-fPIC", str(c_old16), "-o", str(native_old16)], check=True, capture_output=True)
                ok_old16, err_old16 = vrb.probe_native_shared_library(native_old16, vrb.REQUIRED_ENGINE_EXPORTS)
                self.assertFalse(ok_old16)
                self.assertIn("ds41_engine_rdp_info", err_old16 or "")
                self.assertIn("ds41_engine_spool_acquire_batch", err_old16 or "")

                for feat_sym in ("ds41_engine_rdp_info", "ds41_engine_submit_ex", "ds41_engine_submit_images_ex", "ds41_engine_cancel_async", "ds41_engine_spool_stats"):
                    c_mf = pathlib.Path(td) / f"mock_miss_{feat_sym}.c"
                    c_mf.write_text(
                        "\n".join(f"int {sym}(void) {{ return 0; }}" for sym in sorted(vrb.REQUIRED_ENGINE_EXPORTS - {feat_sym})) + "\n",
                        encoding="utf-8",
                    )
                    n_mf = pathlib.Path(td) / f"libmock_miss_{feat_sym}{ext}"
                    subprocess.run([cc, "-shared", "-fPIC", str(c_mf), "-o", str(n_mf)], check=True, capture_output=True)
                    ok_mf, err_mf = vrb.probe_native_shared_library(n_mf, vrb.REQUIRED_ENGINE_EXPORTS)
                    self.assertFalse(ok_mf, feat_sym)
                    self.assertIn(feat_sym, err_mf or "")

                # v2-R6-M4: Shared library whose constructor exits 0 early before symbol resolution MUST FAIL!
                c_early = pathlib.Path(td) / "mock_early_exit.c"
                c_early.write_text(
                    "#include <unistd.h>\n__attribute__((constructor)) static void _early(void) { _exit(0); }\n",
                    encoding="utf-8",
                )
                n_early = pathlib.Path(td) / f"libmock_early{ext}"
                subprocess.run([cc, "-shared", "-fPIC", str(c_early), "-o", str(n_early)], check=True, capture_output=True)
                ok_early, err_early = vrb.probe_native_shared_library(n_early, vrb.REQUIRED_ENGINE_EXPORTS)
                self.assertFalse(ok_early)
                self.assertIn("without emitting completion JSON", err_early or "")

                # Malformed / incomplete completion JSON with rc=0 MUST also FAIL!
                n_req = len(vrb.REQUIRED_ENGINE_EXPORTS)
                for fake_out, expect_sub in (
                    ("not-json\n", "malformed completion JSON"),
                    (json.dumps({"loaded": False, "symbols_resolved": n_req}) + "\n", "loaded=true"),
                    ('{"loaded": true, "symbols_resolved": 10}\n', "!= expected"),
                    (json.dumps({"loaded": True, "symbols_resolved": n_req, "symbols_sha256": "deadbeef"}) + "\n", "digest mismatch"),
                ):
                    with mock.patch(
                        "verify_release_bundle.subprocess.run",
                        return_value=subprocess.CompletedProcess(["python3"], 0, stdout=fake_out, stderr=""),
                    ):
                        ok_fake, err_fake = vrb.probe_native_shared_library(native_so, vrb.REQUIRED_ENGINE_EXPORTS)
                        self.assertFalse(ok_fake, fake_out)
                        self.assertIn(expect_sub, err_fake or "")

            on_matching_linux = sys.platform.startswith("linux") and native_so is not None
            if on_matching_linux:
                assert native_so is not None
                shutil.copy2(native_so, adir / "libds41_fast.so")
                rep = vrb.verify_bundle(adir, require_all_four=True)
                self.assertTrue(rep["ok"])
                self.assertTrue(rep["structural_ok"])
                self.assertTrue(rep["bundle_compatible"])
                self.assertTrue(rep["native_symbols_verified"])
                self.assertTrue(rep["native_dlopen_verified"])
            else:
                (adir / "libds41_fast.so").write_bytes(_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS)))
                # Cross-platform structural-only check MUST NOT claim bundle_compatible=True!
                rep_strict = vrb.verify_bundle(adir, require_all_four=True)
                self.assertTrue(rep_strict["structural_ok"])
                self.assertFalse(rep_strict["native_dlopen_verified"])
                self.assertFalse(rep_strict["native_symbols_verified"])
                self.assertFalse(rep_strict["bundle_compatible"])
                self.assertFalse(rep_strict["ok"])
                rep = vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
                self.assertTrue(rep["ok"])
                self.assertTrue(rep["structural_ok"])
                self.assertFalse(rep["bundle_compatible"])
            self.assertNotIn("deployable", rep)
            self.assertFalse(rep["runtime_abi_verified"])
            self.assertTrue(rep["runtime_startup_gate_required"])
            self.assertTrue(rep["libds41_fast_elf_valid"])
            self.assertEqual(rep["examples_rendered_and_verified"], 2)

            # v2-R7-M6: Symlink release artifact MUST be rejected!
            real_lib = adir / "libds41_fast.so"
            saved_lib_bytes = real_lib.read_bytes()
            sym_target = adir / "real_lib_target.so"
            sym_target.write_bytes(saved_lib_bytes)
            real_lib.unlink()
            os.symlink(sym_target, real_lib)
            with self.assertRaisesRegex(ValueError, "refusing symlink release artifact"):
                vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            real_lib.unlink()
            sym_target.unlink()
            real_lib.write_bytes(saved_lib_bytes)

            # v2-R7-M6: Concurrent replacement of an artifact between initial snapshot/hashing and final TOCTOU
            # re-attestation MUST fail closed!
            orig_check_elf = vrb.check_elf64_shared_object
            swapped = {"done": False}
            def _swap_during_probe(*a: Any, **kw: Any) -> Any:
                res = orig_check_elf(*a, **kw)
                if not swapped["done"]:
                    swapped["done"] = True
                    (adir / "libds41_fast.so").write_bytes(saved_lib_bytes + b"\x00")
                return res

            with mock.patch("verify_release_bundle.check_elf64_shared_object", side_effect=_swap_during_probe):
                with self.assertRaisesRegex(ValueError, "modified or replaced during verification"):
                    vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            real_lib.write_bytes(saved_lib_bytes)

            # Retained negative fixture (no PT_DYNAMIC, symbols assigned to SHT_STRTAB) MUST BE REJECTED!
            (adir / "libds41_fast.so").write_bytes(_build_legacy_unloadable_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS)))
            with self.assertRaisesRegex(ValueError, "PT_DYNAMIC"):
                vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            real_lib.write_bytes(saved_lib_bytes)

            # Verify verify_release_bundle rejects minimal --inspect-safety-store schema, post-init ssid mismatch,
            # recreating the store on idempotent replay, AND accepting a foreign --init-op-id on an existing store!
            _write_router_mock(router, minimal_inspect_only=True)
            with self.assertRaisesRegex(ValueError, "--inspect-safety-store field"):
                vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            _write_router_mock(router, corrupt_post_init_ssid=True)
            with self.assertRaisesRegex(ValueError, "safety_store_id="):
                vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            _write_router_mock(router, recreate_on_replay=True)
            with self.assertRaisesRegex(ValueError, "created=True != False"):
                vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            _write_router_mock(router, accept_foreign_init_op=True)
            with self.assertRaisesRegex(ValueError, "foreign --init-op-id expected rc=78"):
                vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            _write_router_mock(router)

            # Reject missing PT_DYNAMIC, non-exec PT_LOAD, STT_OBJECT, STT_GNU_IFUNC(10), STV_HIDDEN(2), STV_PROTECTED(3),
            # mismatched DT_SYMTAB vs SHT_DYNSYM, and missing FFI symbol
            for bad_bytes, pat in (
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), include_pt_dynamic=False), "PT_DYNAMIC"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), corrupt_pt_dynamic_vaddr=True), "PT_DYNAMIC p_vaddr"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), partial_overlap_target="dynamic"), "PT_DYNAMIC p_vaddr"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), partial_overlap_target="symtab"), "DT_SYMTAB"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), partial_overlap_target="strtab"), "DT_STRTAB"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), first_sym_size=0), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), first_sym_tail_overflow_text=True), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), first_sym_into_memsz_tail=True), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), first_sym_offset_mismatch=True), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), partial_overlap_target="func_nonexec"), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), partial_overlap_target="func_conflict"), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), duplicate_first_sym_invalid=True), "ambiguous/duplicate"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), duplicate_first_sym_valid=True), "ambiguous/duplicate"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), corrupt_first_sym_nonascii_byte=True), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), first_sym_versym=0x8002), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), first_sym_versym=0), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), dt_syment=32), "DT_SYMENT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), exec_load_flags=4), "executable"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), sym_type=1), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), sym_type=10), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), sym_vis=2), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), sym_vis=3), "STT_FUNC/STV_DEFAULT"),
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), corrupt_dt_symtab=True), "DT_SYMTAB"),
                (_build_valid_elf64_so(sorted(vrb.CORE_ENGINE_EXPORTS)), "ds41_engine_cluster_mem_v2"),
                (_build_valid_elf64_so(sorted(vrb.CORE_ENGINE_EXPORTS | vrb.PROD_FLEET_ENGINE_EXPORTS)), "ds41_engine_rdp_info"),
                *[(
                    _build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS - {psym})),
                    psym,
                ) for psym in sorted(vrb.PROD_FLEET_ENGINE_EXPORTS | vrb.RDP_ENGINE_EXPORTS | vrb.EXTERNAL_VISION_ENGINE_EXPORTS)],
                (_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS - {"ds41_engine_submit_vl"})), "ds41_engine_submit_vl"),
            ):
                (adir / "libds41_fast.so").write_bytes(bad_bytes)
                with self.assertRaisesRegex(ValueError, pat):
                    vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)

            # Positive DT_VERSYM check (VER_NDX_GLOBAL == 1) MUST PASS structural validation!
            ok_v, err_v, _ = vrb.check_elf64_shared_object(
                (adir / "libds41_fast.so")
                if not (adir / "libds41_fast.so").write_bytes(
                    _build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS), first_sym_versym=1)
                )
                else (adir / "libds41_fast.so")
            )
            self.assertTrue(ok_v, f"valid VER_NDX_GLOBAL DT_VERSYM failed: {err_v}")

            # Restore valid lib and test independent dr-admin.py fixture + exact option token matching
            if on_matching_linux and native_so is not None:
                shutil.copy2(native_so, adir / "libds41_fast.so")
            else:
                (adir / "libds41_fast.so").write_bytes(_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS)))

            _write_dr_admin_mock(dr)
            rep_ind = vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            self.assertTrue(rep_ind["ok"])

            _write_dr_admin_mock(dr, omit_global="--cp-key-file")
            with self.assertRaisesRegex(ValueError, "--cp-key-file"):
                vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)

            # Exact token boundary check: "--hold-stop-fence-extra" MUST NOT satisfy "--hold-stop-fence"!
            _write_dr_admin_mock(dr, replace_sub_flag=("remove", "--hold-stop-fence", "--hold-stop-fence-extra"))
            with self.assertRaisesRegex(ValueError, "--hold-stop-fence"):
                vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)

            for sub, flag in (
                ("remove", "--hold-stop-fence"),
                ("add", "--clear-stop-fence-op-id"),
                ("undrain", "--reconcile-release"),
                ("rollback-precheck", "--tier0-wild-key-file"),
                ("rollback-precheck", "--anthropic-nsfw-model"),
                ("clear-stop-fence", "--owner"),
                ("acquire-stop-fence", "--transfer-from-endpoint"),
                ("recover-quarantined-worker", "--body-json"),
                ("delete-abort", "--expected-delete-gen"),
                ("workers", "--rollback-workers-json"),
            ):
                _write_dr_admin_mock(dr, omit_sub_flag=(sub, flag))
                with self.assertRaisesRegex(ValueError, flag):
                    vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)

            # v2-R1-H4 + v2-R2-M1: Legacy minimal --help-only binaries, missing advertised flags, rejected rendered
            # launch flags (including --worker, --no-vision, --mode, --init-op-id, --diag-sweep-once), no-op --worker,
            # and mocks that accept unknown sentinel flags MUST ALL BE REJECTED!
            _write_dr_admin_mock(dr)
            for label_b, setup_fn, pat in (
                ("serve_legacy_help_only", lambda: _write_serve_mock(serve, legacy_help_only=True), "ds41-serve --help missing required launch flag"),
                ("serve_missing_help_flag", lambda: _write_serve_mock(serve, omit_help_flag="--rdp-parts"), "--rdp-parts"),
                ("serve_rejects_rendered_flag", lambda: _write_serve_mock(serve, reject_flag="--max-body-mib"), "side-effect-free rendered rank-0 launch-arg"),
                ("serve_rejects_allow_remote_bind", lambda: _write_serve_mock(serve, reject_flag="--allow-remote-bind"), "side-effect-free --allow-remote-bind"),
                ("serve_noop_allow_remote_bind", lambda: _write_serve_mock(serve, noop_allow_remote_bind=True), "side-effect-free --allow-remote-bind"),
                ("serve_rejects_no_vision", lambda: _write_serve_mock(serve, reject_flag="--no-vision"), "side-effect-free rendered --no-vision"),
                ("serve_rejects_worker_flag", lambda: _write_serve_mock(serve, reject_flag="--worker"), "worker_rank1"),
                ("serve_noop_worker_flag", lambda: _write_serve_mock(serve, noop_worker=True), "worker_flag_semantics"),
                ("serve_accepts_unknown_sentinel", lambda: _write_serve_mock(serve, accept_unknown=True), "negative CLI validation probe"),
                ("router_legacy_help_only", lambda: _write_router_mock(router, legacy_help_only=True), "deepseek-router --help missing required launch flag"),
                ("router_missing_help_flag", lambda: _write_router_mock(router, omit_help_flag="--require-existing-safety-store-id"), "--require-existing-safety-store-id"),
                ("router_missing_mode_help", lambda: _write_router_mock(router, omit_help_flag="--mode"), "--mode"),
                ("router_missing_init_op_id_help", lambda: _write_router_mock(router, omit_help_flag="--init-op-id"), "--init-op-id"),
                ("router_rejects_rendered_flag", lambda: _write_router_mock(router, reject_flag="--diag-capture-max-mib"), "rejected rendered 'bootstrap_diag'"),
                ("router_rejects_mode", lambda: _write_router_mock(router, reject_flag="--mode"), "rejected rendered 'init_safety_store'"),
                ("router_rejects_init_op_id", lambda: _write_router_mock(router, reject_flag="--init-op-id"), "rejected rendered 'init_safety_store'"),
                ("router_rejects_diag_sweep_once", lambda: _write_router_mock(router, reject_flag="--diag-sweep-once"), "rejected rendered 'diag_sweep_once'"),
                ("router_accepts_unknown_sentinel", lambda: _write_router_mock(router, accept_unknown=True), "negative CLI validation probe"),
            ):
                _write_serve_mock(serve)
                _write_router_mock(router)
                setup_fn()
                with self.assertRaisesRegex(ValueError, pat, msg=f"{label_b} must fail"):
                    vrb.verify_bundle(adir, require_all_four=True, allow_cross_platform_structural=True)
            _write_serve_mock(serve)
            _write_router_mock(router)

            # v2-R5-M3: --skip-help MUST produce reduced assurance (help_surface_verified=False, bundle_compatible=False)
            # and MUST NEVER permit --write-manifest publication even when a required --help flag is missing!
            _write_router_mock(router, omit_help_flag="--workers-json")
            rep_sh = vrb.verify_bundle(
                adir, require_all_four=True, check_help=False, allow_cross_platform_structural=True,
            )
            self.assertTrue(rep_sh["ok"])
            self.assertFalse(rep_sh["help_surface_verified"])
            self.assertFalse(rep_sh["cpu_compatible"])
            self.assertFalse(rep_sh["bundle_compatible"])
            self.assertTrue(rep_sh["reduced_assurance"])
            man_out = pathlib.Path(td) / "refused-manifest.json"
            with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                rc_sh = vrb.main([
                    "--artifacts-dir", str(adir),
                    "--require-all-four",
                    "--skip-help",
                    "--allow-cross-platform-structural",
                    "--write-manifest", str(man_out),
                ])
            self.assertEqual(rc_sh, 1)
            self.assertFalse(man_out.exists())
            _write_router_mock(router)

            # R6-H4: Relative --artifacts-dir "." MUST execute resolved ./ds41-serve and NEVER shadow via PATH!
            _write_dr_admin_mock(dr)
            decoy_bin = pathlib.Path(td) / "decoy-path"
            decoy_bin.mkdir()
            shutil.copy2(serve, decoy_bin / "ds41-serve")
            # Break the local ./ds41-serve while decoy on PATH remains valid -> MUST FAIL!
            serve.write_text("#!/usr/bin/env python3\nimport sys\nsys.exit(99)\n", encoding="utf-8")
            os.chmod(serve, 0o755)
            old_cwd = os.getcwd()
            old_path = os.environ.get("PATH", "")
            try:
                os.chdir(adir)
                os.environ["PATH"] = f"{decoy_bin}:{old_path}"
                with self.assertRaisesRegex(ValueError, "ds41-serve --help failed"):
                    vrb.verify_bundle(pathlib.Path("."), require_all_four=True, allow_cross_platform_structural=True)
            finally:
                os.environ["PATH"] = old_path
                os.chdir(old_cwd)

    def test_redesign_v3_ci_cpu_only_manifest_round_trip_and_four_artifact_rejection(self) -> None:
        # Mirror exact .github/workflows/ci.yml CPU-only manifest sequence AND ensure cpu_only_partial manifests
        # can NEVER satisfy --require-all-four!
        with tempfile.TemporaryDirectory() as td:
            tdir = pathlib.Path(td)
            cpu_dir = tdir / "cpu-bundle"
            cpu_dir.mkdir()
            _write_serve_mock(cpu_dir / "ds41-serve")
            _write_router_mock(cpu_dir / "deepseek-router")
            _write_dr_admin_mock(cpu_dir / "dr-admin.py")
            cpu_manifest = cpu_dir / "cpu_bundle_manifest.json"

            # 1. Exact CI command 1: --cpu-only --write-manifest -> exit 0, manifest_kind == "cpu_only_partial"
            out1, err1 = io.StringIO(), io.StringIO()
            with redirect_stdout(out1), redirect_stderr(err1):
                rc1 = vrb.main([
                    "--artifacts-dir", str(cpu_dir),
                    "--cpu-only",
                    "--write-manifest", str(cpu_manifest),
                ])
            self.assertEqual(rc1, 0, err1.getvalue())
            self.assertTrue(cpu_manifest.is_file())
            mdoc = json.loads(cpu_manifest.read_text(encoding="utf-8"))
            self.assertEqual(mdoc["manifest_kind"], "cpu_only_partial")
            self.assertTrue(mdoc["cpu_compatible"])
            self.assertTrue(mdoc["help_surface_verified"])
            self.assertFalse(mdoc["bundle_compatible"])

            # 2. Exact CI command 2: --cpu-only --manifest <cpu_manifest> -> exit 0
            out2, err2 = io.StringIO(), io.StringIO()
            with redirect_stdout(out2), redirect_stderr(err2):
                rc2 = vrb.main([
                    "--artifacts-dir", str(cpu_dir),
                    "--cpu-only",
                    "--manifest", str(cpu_manifest),
                ])
            self.assertEqual(rc2, 0, err2.getvalue())

            # 3. --cpu-only --skip-help --write-manifest MUST FAIL & write nothing!
            bad_skip_m = tdir / "skip-help-cpu.json"
            out_s, err_s = io.StringIO(), io.StringIO()
            with redirect_stdout(out_s), redirect_stderr(err_s):
                rc_s = vrb.main([
                    "--artifacts-dir", str(cpu_dir),
                    "--cpu-only",
                    "--skip-help",
                    "--write-manifest", str(bad_skip_m),
                ])
            self.assertEqual(rc_s, 1)
            self.assertFalse(bad_skip_m.exists())

            # 4. --require-all-four --manifest <cpu_manifest> MUST REJECT cpu_only_partial even if libds41_fast.so exists!
            (cpu_dir / "libds41_fast.so").write_bytes(_build_valid_elf64_so(sorted(vrb.REQUIRED_ENGINE_EXPORTS)))
            out3, err3 = io.StringIO(), io.StringIO()
            with redirect_stdout(out3), redirect_stderr(err3):
                rc3 = vrb.main([
                    "--artifacts-dir", str(cpu_dir),
                    "--require-all-four",
                    "--allow-cross-platform-structural",
                    "--manifest", str(cpu_manifest),
                ])
            self.assertEqual(rc3, 1)
            self.assertIn("refusing non-full manifest", err3.getvalue())

            # 5. v3-R1-M4: --write-manifest aliasing an input artifact OR targeting a symlink MUST FAIL without
            #    modifying or truncating the verified artifact!
            orig_serve_bytes = (cpu_dir / "ds41-serve").read_bytes()
            out4, err4 = io.StringIO(), io.StringIO()
            with redirect_stdout(out4), redirect_stderr(err4):
                rc4 = vrb.main([
                    "--artifacts-dir", str(cpu_dir),
                    "--cpu-only",
                    "--write-manifest", str(cpu_dir / "ds41-serve"),
                ])
            self.assertEqual(rc4, 1)
            self.assertIn("aliasing release artifact", err4.getvalue())
            self.assertEqual((cpu_dir / "ds41-serve").read_bytes(), orig_serve_bytes)

            sym_m = tdir / "manifest-symlink.json"
            sym_m.symlink_to(cpu_dir / "ds41-serve")
            out5, err5 = io.StringIO(), io.StringIO()
            with redirect_stdout(out5), redirect_stderr(err5):
                rc5 = vrb.main([
                    "--artifacts-dir", str(cpu_dir),
                    "--cpu-only",
                    "--write-manifest", str(sym_m),
                ])
            self.assertEqual(rc5, 1)
            self.assertIn("refusing symlink", err5.getvalue())
            self.assertEqual((cpu_dir / "ds41-serve").read_bytes(), orig_serve_bytes)

            # 6. v3-R2-M2: --cpu-only --write-manifest MUST ALSO protect libds41_fast.so from being overwritten!
            orig_lib_bytes = (cpu_dir / "libds41_fast.so").read_bytes()
            out6, err6 = io.StringIO(), io.StringIO()
            with redirect_stdout(out6), redirect_stderr(err6):
                rc6 = vrb.main([
                    "--artifacts-dir", str(cpu_dir),
                    "--cpu-only",
                    "--write-manifest", str(cpu_dir / "libds41_fast.so"),
                ])
            self.assertEqual(rc6, 1)
            self.assertIn("aliasing release artifact 'libds41_fast.so'", err6.getvalue())
            self.assertEqual((cpu_dir / "libds41_fast.so").read_bytes(), orig_lib_bytes)

            # 7. v3-R2-M3: Symlinked grandparent directory AND parent directory replacement during publication MUST FAIL!
            outside_dir = tdir / "outside-victim"
            outside_dir.mkdir()
            (outside_dir / "sub").mkdir()
            (outside_dir / "sub" / "victim.json").write_text("UNTOUCHED", encoding="utf-8")
            sym_gp = tdir / "sym-grandparent"
            sym_gp.symlink_to(outside_dir)
            out7, err7 = io.StringIO(), io.StringIO()
            with redirect_stdout(out7), redirect_stderr(err7):
                rc7 = vrb.main([
                    "--artifacts-dir", str(cpu_dir),
                    "--cpu-only",
                    "--write-manifest", str(sym_gp / "sub" / "victim.json"),
                ])
            self.assertEqual(rc7, 1)
            self.assertIn("refusing symlink ancestor", err7.getvalue())
            self.assertEqual((outside_dir / "sub" / "victim.json").read_text(encoding="utf-8"), "UNTOUCHED")

            # Parent directory replaced mid-publication before dir_fd-anchored os.replace -> MUST FAIL cleanly!
            pub_parent = tdir / "pub-parent"
            pub_parent.mkdir()
            swap_parent = tdir / "pub-parent-swapped"
            swap_parent.mkdir()
            real_lstat = os.lstat
            swapped_p = {"done": False}

            def _swap_parent_mid_pub(path: Any, *a: Any, **kw: Any) -> Any:
                if not swapped_p["done"] and kw.get("dir_fd") is not None and str(path) == "pub-parent" and any(
                    p.name.startswith(".ds41-manifest-") for p in pub_parent.iterdir()
                ):
                    swapped_p["done"] = True
                    os.rename(pub_parent, tdir / "pub-parent-moved")
                    os.rename(swap_parent, pub_parent)
                return real_lstat(path, *a, **kw)

            with mock.patch("verify_release_bundle.os.lstat", side_effect=_swap_parent_mid_pub):
                out8, err8 = io.StringIO(), io.StringIO()
                with redirect_stdout(out8), redirect_stderr(err8):
                    rc8 = vrb.main([
                        "--artifacts-dir", str(cpu_dir),
                        "--cpu-only",
                        "--write-manifest", str(pub_parent / "manifest.json"),
                    ])
            self.assertEqual(rc8, 1)
            self.assertIn("parent directory chain was replaced during publication", err8.getvalue())
            self.assertFalse((pub_parent / "manifest.json").exists())

            # 8. v3-R3-H3: Ancestor replaced with a symlink right before its component-wise O_NOFOLLOW open -> MUST FAIL!
            anc_root = tdir / "anc-race"
            anc_mid = anc_root / "mid"
            anc_leaf = anc_mid / "leaf"
            anc_leaf.mkdir(parents=True)
            real_open = os.open
            did_anc_swap = {"done": False}

            def _swap_mid_to_symlink(path: Any, flags: int, *a: Any, **kw: Any) -> int:
                if not did_anc_swap["done"] and str(path) == "mid" and kw.get("dir_fd") is not None:
                    did_anc_swap["done"] = True
                    os.rename(anc_mid, tdir / "anc-mid-moved")
                    anc_mid.symlink_to(outside_dir)
                return real_open(path, flags, *a, **kw)

            with mock.patch("verify_release_bundle.os.open", side_effect=_swap_mid_to_symlink):
                out9, err9 = io.StringIO(), io.StringIO()
                with redirect_stdout(out9), redirect_stderr(err9):
                    rc9 = vrb.main([
                        "--artifacts-dir", str(cpu_dir),
                        "--cpu-only",
                        "--write-manifest", str(anc_leaf / "manifest.json"),
                    ])
            self.assertEqual(rc9, 1)
            self.assertIn("refusing symlink", err9.getvalue())
            self.assertFalse((outside_dir / "leaf" / "manifest.json").exists())

            # 9. v3-R4-H5: Replacing temporary source manifest.tmp inside private staging dir right before os.replace
            #    MUST fail closed without publishing tampered bytes!
            src_race_dir = tdir / "src-race"
            src_race_dir.mkdir()
            did_src_rep = {"done": False}
            real_lstat2 = os.lstat

            def _replace_manifest_tmp(path: Any, *a: Any, **kw: Any) -> Any:
                if not did_src_rep["done"] and str(path) == "manifest.tmp" and kw.get("dir_fd") is not None:
                    did_src_rep["done"] = True
                    st_dirs = [x for x in src_race_dir.iterdir() if x.name.startswith(".ds41-manifest-stage-")]
                    if st_dirs:
                        os.unlink(st_dirs[0] / "manifest.tmp")
                        (st_dirs[0] / "manifest.tmp").write_text('{"tampered": true}\n', encoding="utf-8")
                return real_lstat2(path, *a, **kw)

            with mock.patch("verify_release_bundle.os.lstat", side_effect=_replace_manifest_tmp):
                out10, err10 = io.StringIO(), io.StringIO()
                with redirect_stdout(out10), redirect_stderr(err10):
                    rc10 = vrb.main([
                        "--artifacts-dir", str(cpu_dir),
                        "--cpu-only",
                        "--write-manifest", str(src_race_dir / "manifest.json"),
                    ])
            self.assertEqual(rc10, 1)
            self.assertIn("temporary source was replaced", err10.getvalue())
            self.assertFalse((src_race_dir / "manifest.json").exists())

            # 10. v3-R4-H5: Replacing private staging directory itself right before os.replace MUST fail closed
            #     AND MUST NOT rmdir the unrelated replacement directory!
            stg_race_dir = tdir / "stg-race"
            stg_race_dir.mkdir()
            victim_empty_dir = tdir / "victim-empty-dir"
            victim_empty_dir.mkdir()
            victim_ino = os.lstat(victim_empty_dir).st_ino
            did_stg_rep = {"done": False}
            replaced_stg_name: list[str] = []

            def _replace_stage_dir(path: Any, *a: Any, **kw: Any) -> Any:
                if (
                    not did_stg_rep["done"]
                    and isinstance(path, str)
                    and path.startswith(".ds41-manifest-stage-")
                    and kw.get("dir_fd") is not None
                ):
                    did_stg_rep["done"] = True
                    replaced_stg_name.append(path)
                    os.rename(stg_race_dir / path, tdir / "orig-stage-aside")
                    os.rename(victim_empty_dir, stg_race_dir / path)
                return real_lstat2(path, *a, **kw)

            with mock.patch("verify_release_bundle.os.lstat", side_effect=_replace_stage_dir):
                out11, err11 = io.StringIO(), io.StringIO()
                with redirect_stdout(out11), redirect_stderr(err11):
                    rc11 = vrb.main([
                        "--artifacts-dir", str(cpu_dir),
                        "--cpu-only",
                        "--write-manifest", str(stg_race_dir / "manifest.json"),
                    ])
            self.assertEqual(rc11, 1)
            self.assertIn("private staging directory was replaced", err11.getvalue())
            self.assertFalse((stg_race_dir / "manifest.json").exists())
            self.assertEqual(len(replaced_stg_name), 1)
            # Victim replacement empty directory survived untouched (NOT rmdir'd by cleanup)!
            self.assertTrue((stg_race_dir / replaced_stg_name[0]).is_dir())
            self.assertEqual(os.lstat(stg_race_dir / replaced_stg_name[0]).st_ino, victim_ino)

            # 11. v4.2 Write-Once Manifest Publisher:
            #     (a) Same-inode in-place modification of manifest.tmp right before publication MUST abort cleanly!
            valid_prev_bytes = b'{"manifest_kind": "valid_previous_manifest"}\n'
            inplace_dir = tdir / "inplace-race"
            inplace_dir.mkdir()
            inplace_m = inplace_dir / "manifest.json"
            did_inplace = {"done": False}
            real_lseek = os.lseek

            def _corrupt_tmp_inplace(fd: int, pos: int, how: int) -> int:
                if not did_inplace["done"] and pos == 0:
                    st_dirs = [x for x in inplace_dir.iterdir() if x.name.startswith(".ds41-manifest-stage-")]
                    if st_dirs and (st_dirs[0] / "manifest.tmp").is_file():
                        did_inplace["done"] = True
                        with open(st_dirs[0] / "manifest.tmp", "r+b") as tf:
                            tf.seek(0)
                            tf.write(b'{"corrupted_same_inode": true}')
                            tf.truncate()
                return real_lseek(fd, pos, how)

            with mock.patch("verify_release_bundle.os.lseek", side_effect=_corrupt_tmp_inplace):
                out12, err12 = io.StringIO(), io.StringIO()
                with redirect_stdout(out12), redirect_stderr(err12):
                    rc12 = vrb.main([
                        "--artifacts-dir", str(cpu_dir),
                        "--cpu-only",
                        "--write-manifest", str(inplace_m),
                    ])
            self.assertEqual(rc12, 1)
            self.assertIn("temporary source bytes modified before publication", err12.getvalue())
            self.assertFalse(inplace_m.exists())

            # 12. Write-once gate: ANY pre-existing destination (regular file, symlink, directory) MUST be refused
            #     IMMEDIATELY without mutating or touching the existing target!
            wo_dir = tdir / "write-once-refuse"
            wo_dir.mkdir()
            wo_reg = wo_dir / "manifest.json"
            wo_reg.write_bytes(valid_prev_bytes)
            wo_reg_ino = os.lstat(wo_reg).st_ino
            with self.assertRaisesRegex(ValueError, "refusing to overwrite existing --write-manifest destination"):
                vrb._write_manifest_atomic_safe(wo_reg, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
            self.assertEqual(wo_reg.read_bytes(), valid_prev_bytes)
            self.assertEqual(os.lstat(wo_reg).st_ino, wo_reg_ino)

            wo_lnk = wo_dir / "manifest.lnk"
            wo_lnk.symlink_to(wo_reg)
            with self.assertRaisesRegex(ValueError, "refusing symlink --write-manifest destination"):
                vrb._write_manifest_atomic_safe(wo_lnk, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
            self.assertTrue(wo_lnk.is_symlink())

            wo_sub = wo_dir / "manifest.dir"
            wo_sub.mkdir()
            with self.assertRaisesRegex(ValueError, "refusing directory --write-manifest destination"):
                vrb._write_manifest_atomic_safe(wo_sub, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
            self.assertTrue(wo_sub.is_dir())

            # 13. Concurrent first-publication threads (8 racing publishers): EXACTLY 1 winner, 7 rejected cleanly,
            #     winning file inode and bytes remain untouched!
            import threading

            d_conc = tdir / "flock-write-once-conc"
            d_conc.mkdir()
            vp_conc = d_conc / "manifest.json"
            wins: list[str] = []
            losses: list[str] = []
            c_lock = threading.Lock()

            def _pub_worker(tag: str) -> None:
                try:
                    vrb._write_manifest_atomic_safe(
                        vp_conc,
                        cpu_dir,
                        vrb.ALL_FOUR_ARTIFACTS,
                        {"manifest_kind": "cpu_only_partial", "winner": tag},
                    )
                    with c_lock:
                        wins.append(tag)
                except ValueError as exc:
                    with c_lock:
                        losses.append(str(exc))

            ts = [threading.Thread(target=_pub_worker, args=(f"t{k}",)) for k in range(8)]
            for t in ts:
                t.start()
            for t in ts:
                t.join(timeout=30)
            self.assertEqual(len(wins), 1, (wins, losses))
            self.assertEqual(len(losses), 7, (wins, losses))
            self.assertTrue(all("refusing to overwrite existing" in e or "created concurrently" in e for e in losses), losses)
            fin_conc = json.loads(vp_conc.read_text(encoding="utf-8"))
            self.assertEqual(fin_conc.get("winner"), wins[0])

            # 14. Strictly non-overwriting first-pub concurrent creation immediately before RENAME_EXCL and os.link,
            #     plus fail-closed when NEITHER primitive is supported!
            real_pub_abs = vrb._publish_absent_dest_atomic
            for abs_lbl, disable_nr in (("noreplace", False), ("oslink", True)):
                d_fp = tdir / f"first-pub-race-{abs_lbl}"
                d_fp.mkdir()
                vp_fp = d_fp / "manifest.json"
                conc_bytes = b'{"concurrent_first_pub_creator": true}\n'
                did_fp = {"done": False}

                def _create_before_first_pub(
                    tfd: int, sfd: int, sn: str, dfd: int, dn: str, *, dest_desc: str,
                    tf: pathlib.Path = vp_fp, c: dict[str, bool] = did_fp,
                ) -> bool:
                    if not c["done"] and sn == "manifest.tmp" and dn == "manifest.json":
                        c["done"] = True
                        tf.write_bytes(conc_bytes)
                    return real_pub_abs(tfd, sfd, sn, dfd, dn, dest_desc=dest_desc)

                with mock.patch("verify_release_bundle._publish_absent_dest_atomic", side_effect=_create_before_first_pub), mock.patch(
                    "verify_release_bundle._link_fd_to_absent_dest_linux", return_value=False
                ):
                    if disable_nr:
                        with mock.patch("verify_release_bundle._atomic_noreplace_rename_at", return_value=False):
                            with self.assertRaises(ValueError) as cm_fp:
                                vrb._write_manifest_atomic_safe(vp_fp, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
                    else:
                        with self.assertRaises(ValueError) as cm_fp:
                            vrb._write_manifest_atomic_safe(vp_fp, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
                self.assertIn("created concurrently", str(cm_fp.exception), abs_lbl)
                self.assertEqual(vp_fp.read_bytes(), conc_bytes, abs_lbl)

            d_unsup = tdir / "first-pub-unsup"
            d_unsup.mkdir()
            vp_unsup = d_unsup / "manifest.json"
            with mock.patch("verify_release_bundle._link_fd_to_absent_dest_linux", return_value=False), mock.patch(
                "verify_release_bundle._atomic_noreplace_rename_at", return_value=False
            ), mock.patch("verify_release_bundle.os.link", side_effect=OSError(errno.EPERM, "hardlinks unsupported")):
                with self.assertRaisesRegex(ValueError, "refusing unsafe overwriting publish"):
                    vrb._write_manifest_atomic_safe(vp_unsup, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
            self.assertFalse(vp_unsup.exists())

            # 15. Source substitution inside publish hook -> detected by post-publish check, reports uncertain outcome,
            #     and DOES NOT unlink destination (zero pathname-based rollback)!
            d_src_sub = tdir / "src-sub-at-pub"
            d_src_sub.mkdir()
            vp_src_sub = d_src_sub / "manifest.json"

            def _sub_source_at_pub(tfd: int, sfd: int, sn: str, dfd: int, dn: str, *, dest_desc: str, dd: pathlib.Path = d_src_sub) -> bool:
                st_ds = [x for x in dd.iterdir() if x.name.startswith(".ds41-manifest-stage-")]
                if st_ds:
                    (st_ds[0] / sn).unlink()
                    (st_ds[0] / sn).write_bytes(b'{"substituted_at_publish": true}\n')
                return real_pub_abs(tfd, sfd, sn, dfd, dn, dest_desc=dest_desc)

            with mock.patch("verify_release_bundle._link_fd_to_absent_dest_linux", return_value=False), mock.patch(
                "verify_release_bundle._publish_absent_dest_atomic", side_effect=_sub_source_at_pub
            ):
                with self.assertRaisesRegex(ValueError, "publication outcome uncertain"):
                    vrb._write_manifest_atomic_safe(vp_src_sub, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
            # Destination was left untouched (NEVER unlinked via pathname rollback!)
            self.assertEqual(vp_src_sub.read_bytes(), b'{"substituted_at_publish": true}\n')

            # 16. Post-publish verification failures (content corruption, open EIO, concurrent FIFO replacement using
            #     non-blocking O_NONBLOCK, concurrent regular replacement) -> ALL report uncertain outcome WITHOUT unlinking!
            real_vrb_open = os.open
            for fail_lbl in ("corrupt_bytes", "open_eio", "concurrent_fifo", "concurrent_regular"):
                d_pf = tdir / f"post-fail-{fail_lbl}"
                d_pf.mkdir()
                vp_pf = d_pf / "manifest.json"
                other_bytes = b'{"other_publisher_manifest": true}\n'

                def _pub_then_mutate(
                    tfd: int, sfd: int, sn: str, dfd: int, dn: str, *, dest_desc: str,
                    kind: str = fail_lbl, tf: pathlib.Path = vp_pf, dd: pathlib.Path = d_pf,
                ) -> bool:
                    res = real_pub_abs(tfd, sfd, sn, dfd, dn, dest_desc=dest_desc)
                    if kind == "corrupt_bytes":
                        with open(tf, "r+b") as pf:
                            pf.seek(0)
                            pf.write(b'{"corrupted_post_pub": true}')
                            pf.truncate()
                    elif kind == "concurrent_fifo":
                        tf.unlink()
                        os.mkfifo(tf)
                    elif kind == "concurrent_regular":
                        tmp_o = dd / ".other-pub"
                        tmp_o.write_bytes(other_bytes)
                        os.replace(tmp_o, tf)
                    return res

                def _open_eio_wrap(path: Any, flags: int, *a: Any, **kw: Any) -> int:
                    if str(path) == "manifest.json" and kw.get("dir_fd") is not None:
                        raise OSError(errno.EIO, "simulated post-publish open EIO")
                    return real_vrb_open(path, flags, *a, **kw)

                with mock.patch("verify_release_bundle._publish_absent_dest_atomic", side_effect=_pub_then_mutate):
                    if fail_lbl == "open_eio":
                        with mock.patch("verify_release_bundle.os.open", side_effect=_open_eio_wrap):
                            with self.assertRaisesRegex(ValueError, "publication outcome uncertain"):
                                vrb._write_manifest_atomic_safe(vp_pf, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
                    else:
                        with self.assertRaisesRegex(ValueError, "publication outcome uncertain"):
                            vrb._write_manifest_atomic_safe(vp_pf, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
                # ZERO pathname unlink on failure: concurrent regular file & FIFO survive untouched!
                if fail_lbl == "concurrent_regular":
                    self.assertEqual(vp_pf.read_bytes(), other_bytes)
                elif fail_lbl == "concurrent_fifo":
                    self.assertTrue(stat.S_ISFIFO(os.lstat(vp_pf).st_mode))
                else:
                    self.assertTrue(vp_pf.exists(), fail_lbl)

            # 17. Parent directory replaced AFTER publication (a: before post-publish check, b: followed by open EIO,
            #     c: DURING cleanup / final fsync right before final check!) -> ALL fail closed reporting uncertain outcome!
            real_vchain = vrb._verify_dir_chain_unchanged
            for det_lbl, target_call, also_eio in (
                ("post_pub_detach", 2, False),
                ("post_pub_detach_plus_open_eio", 2, True),
                ("post_cleanup_detach", 3, False),
            ):
                par_p = tdir / f"detach-{det_lbl}"
                par_p.mkdir()
                par_moved = tdir / f"detach-{det_lbl}-moved"
                par_repl = tdir / f"detach-{det_lbl}-replacement"
                par_repl.mkdir()
                vp_p = par_p / "manifest.json"
                vc = {"n": 0}

                def _detach_chain(
                    pdir: pathlib.Path, ch: Any,
                    pp: pathlib.Path = par_p, pm: pathlib.Path = par_moved, pr: pathlib.Path = par_repl,
                    cnt: dict[str, int] = vc, tc: int = target_call,
                ) -> None:
                    cnt["n"] += 1
                    if cnt["n"] == tc:
                        os.rename(pp, pm)
                        os.rename(pr, pp)
                    return real_vchain(pdir, ch)

                def _detach_then_open_eio(path: Any, flags: int, *a: Any, pp: pathlib.Path = par_p, pm: pathlib.Path = par_moved, pr: pathlib.Path = par_repl, **kw: Any) -> int:
                    if str(path) == "manifest.json" and kw.get("dir_fd") is not None:
                        if not pm.exists():
                            os.rename(pp, pm)
                            os.rename(pr, pp)
                        raise OSError(errno.EIO, "simulated open EIO after parent detach")
                    return real_vrb_open(path, flags, *a, **kw)

                with mock.patch("verify_release_bundle._verify_dir_chain_unchanged", side_effect=_detach_chain):
                    if also_eio:
                        with mock.patch("verify_release_bundle.os.open", side_effect=_detach_then_open_eio):
                            with self.assertRaisesRegex(ValueError, "publication outcome uncertain"):
                                vrb._write_manifest_atomic_safe(vp_p, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
                    else:
                        with self.assertRaisesRegex(ValueError, "publication outcome uncertain"):
                            vrb._write_manifest_atomic_safe(vp_p, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
                self.assertFalse((par_p / "manifest.json").exists(), det_lbl)

            # 18. Trusted vs untrusted parent staging cleanup boundary (v4-design-indep-M2):
            #     In an untrusted non-sticky 0777 parent dir, rmdir of stage_dir is SKIPPED safely (preserving
            #     any potentially substituted dir); in a trusted 0700 parent dir, stage_dir is cleaned up!
            untrusted_par = tdir / "untrusted-0777"
            untrusted_par.mkdir()
            os.chmod(untrusted_par, 0o777)
            try:
                vp_untr = untrusted_par / "manifest.json"
                vrb._write_manifest_atomic_safe(vp_untr, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
                self.assertTrue(vp_untr.is_file())
                # Empty staging dir preserved safely (not rmdir'd in non-sticky 0777 parent!)
                st_left = [x for x in untrusted_par.iterdir() if x.name.startswith(".ds41-manifest-stage-")]
                self.assertEqual(len(st_left), 1, st_left)
            finally:
                os.chmod(untrusted_par, 0o700)

            trusted_par = tdir / "trusted-0700"
            trusted_par.mkdir(mode=0o700)
            os.chmod(trusted_par, 0o700)
            vp_tr = trusted_par / "manifest.json"
            vrb._write_manifest_atomic_safe(vp_tr, cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
            self.assertTrue(vp_tr.is_file())
            self.assertEqual([x for x in trusted_par.iterdir() if x.name.startswith(".ds41-manifest-stage-")], [])

            # 19. v4-R1-H8 + M1: Staging dir substitution between os.mkdir and os.open (wrong mode/uid) MUST fail
            #     closed WITHOUT creating any file or touching the substituted dir; AND foreign-owned sticky parent
            #     (st_uid != 0 and != euid) MUST NOT be treated as trusted for cleanup rmdir!
            sub_par = tdir / "stage-sub-open"
            sub_par.mkdir(mode=0o700)
            foreign_dir = tdir / "foreign-0755-stage"
            foreign_dir.mkdir(mode=0o755)
            os.chmod(foreign_dir, 0o755)
            foreign_dir_ino = os.lstat(foreign_dir).st_ino
            real_vrb_mkdir = os.mkdir
            swapped_stg_open: list[str] = []

            def _swap_stage_after_mkdir(path: Any, mode: int = 0o777, *, dir_fd: int | None = None) -> None:
                real_vrb_mkdir(path, mode, dir_fd=dir_fd)
                if isinstance(path, str) and path.startswith(".ds41-manifest-stage-") and dir_fd is not None and not swapped_stg_open:
                    swapped_stg_open.append(path)
                    os.rename(sub_par / path, tdir / "orig-stage-open-aside")
                    os.rename(foreign_dir, sub_par / path)

            with mock.patch("verify_release_bundle.os.mkdir", side_effect=_swap_stage_after_mkdir):
                with self.assertRaisesRegex(ValueError, "private staging directory ownership/mode mismatch"):
                    vrb._write_manifest_atomic_safe(sub_par / "manifest.json", cpu_dir, vrb.ALL_FOUR_ARTIFACTS, {"ok": True})
            self.assertEqual(len(swapped_stg_open), 1)
            # Substituted 0755 directory survived untouched with zero files created inside it!
            self.assertTrue((sub_par / swapped_stg_open[0]).is_dir())
            self.assertEqual(os.lstat(sub_par / swapped_stg_open[0]).st_ino, foreign_dir_ino)
            self.assertEqual(list((sub_par / swapped_stg_open[0]).iterdir()), [])
            self.assertFalse((sub_par / "manifest.json").exists())

            # M1: Foreign-owned sticky dir returns False from _is_trusted_cleanup_parent (while root/euid sticky returns True!)
            euid_now = os.geteuid()
            st_foreign_sticky = os.stat_result((stat.S_IFDIR | 0o1777, 1, 1, 2, euid_now + 1, 0, 0, 0, 0, 0))
            st_root_sticky = os.stat_result((stat.S_IFDIR | 0o1777, 1, 1, 2, 0, 0, 0, 0, 0, 0))
            st_euid_sticky = os.stat_result((stat.S_IFDIR | 0o1777, 1, 1, 2, euid_now, 0, 0, 0, 0, 0))
            st_euid_priv = os.stat_result((stat.S_IFDIR | 0o700, 1, 1, 2, euid_now, 0, 0, 0, 0, 0))
            st_foreign_priv = os.stat_result((stat.S_IFDIR | 0o700, 1, 1, 2, euid_now + 1, 0, 0, 0, 0, 0))
            self.assertFalse(vrb._is_trusted_cleanup_parent(st_foreign_sticky))
            self.assertFalse(vrb._is_trusted_cleanup_parent(st_foreign_priv))
            self.assertTrue(vrb._is_trusted_cleanup_parent(st_root_sticky))
            self.assertTrue(vrb._is_trusted_cleanup_parent(st_euid_sticky))
            self.assertTrue(vrb._is_trusted_cleanup_parent(st_euid_priv))


if __name__ == "__main__":
    unittest.main()
