#!/usr/bin/env python3
"""Unit tests for router/scripts/dr-admin.py CLI defaults and rollback-precheck contract."""

from __future__ import annotations

import importlib.util
import pathlib
import subprocess
import sys
import unittest

SCRIPT_PATH = pathlib.Path(__file__).resolve().parent / "dr-admin.py"
CANONICAL_MODEL = "deepseek-v4.1-flash-1214"
CANONICAL_NSFW_MODEL = f"{CANONICAL_MODEL}:nsfw"


def _load_dr_admin():
    spec = importlib.util.spec_from_file_location("dr_admin_mod", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestDrAdminRollbackPrecheckDefaults(unittest.TestCase):
    def test_rollback_precheck_parser_defaults_match_stock_frontend(self) -> None:
        mod = _load_dr_admin()
        parser = mod._build_parser()
        args = parser.parse_args(
            [
                "rollback-precheck",
                "--target-url",
                "http://127.0.0.1:30000",
                "--allowed-targets",
                "http://127.0.0.1:30000",
                "--client-key-file",
                "/tmp/key",
            ]
        )
        self.assertEqual(args.allow_model, CANONICAL_MODEL)
        self.assertEqual(args.deny_model, CANONICAL_NSFW_MODEL)
        self.assertEqual(args.anthropic_nsfw_model, CANONICAL_NSFW_MODEL)
        self.assertEqual(args.allowed_tier, 0.0)
        self.assertIsNone(args.denied_tier)

    def test_rollback_precheck_help_exits_zero(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(SCRIPT_PATH), "rollback-precheck", "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--allow-model", proc.stdout)
        self.assertIn("--deny-model", proc.stdout)
        self.assertIn("--anthropic-nsfw-model", proc.stdout)


if __name__ == "__main__":
    unittest.main()
