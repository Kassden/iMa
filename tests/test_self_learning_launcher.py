"""Tests for the tracked self_learning_v2 production launcher."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from scripts.run_self_learning_campaign import (
    DEFAULT_PROTOCOL,
    build_config,
    ensure_immutable_protocol,
    parse_args,
    verify_source_hashes,
)


class SelfLearningLauncherTest(unittest.TestCase):
    def test_parse_and_build_external_and_openrouter_configs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = ensure_immutable_protocol(root / "protocol.json", DEFAULT_PROTOCOL)
            args = parse_args([
                "--campaign-dir", str(root / "camp"),
                "--dataset", str(root / "features.parquet"),
                "--planner-mode", "external",
                "--model", "antigravity/orchestrator",
                "--reasoning-effort", "medium",
            ])
            cfg = build_config(args, protocol)
            cfg.validate()
            self.assertEqual(cfg.research_policy, "self_learning_v2")
            self.assertEqual(cfg.planner_mode, "external")
            self.assertIsNone(cfg.max_total_cost_usd)

    def test_immutable_protocol_rejects_mutation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "protocol.json"
            ensure_immutable_protocol(path, DEFAULT_PROTOCOL)
            mutated = dict(DEFAULT_PROTOCOL, max_folds=5)
            with self.assertRaises(RuntimeError):
                ensure_immutable_protocol(path, mutated)

    def test_verify_source_hashes_detects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = root / "sample.py"
            target.write_text("x = 1\n")
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            (root / "SOURCE-HASHES.json").write_text(json.dumps({"sample.py": digest}))
            self.assertIsNotNone(verify_source_hashes(root))
            target.write_text("x = 2\n")
            with self.assertRaises(RuntimeError):
                verify_source_hashes(root)


if __name__ == "__main__":
    unittest.main()
