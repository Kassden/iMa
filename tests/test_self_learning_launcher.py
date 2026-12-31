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
            self.assertIsNone(cfg.service_tier)
            self.assertIsNone(cfg.provider_endpoint)

    def test_parse_and_build_flex_service_tier_and_provider_endpoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = ensure_immutable_protocol(root / "protocol.json", DEFAULT_PROTOCOL)
            args = parse_args([
                "--campaign-dir", str(root / "camp"),
                "--dataset", str(root / "features.parquet"),
                "--planner-mode", "openrouter",
                "--model", "deepseek/deepseek-v4-pro",
                "--service-tier", "flex",
                "--provider-endpoint", "deepinfra/fp8/flex",
                "--reasoning-effort", "medium",
                "--planner-timeout-seconds", "900",
                "--max-total-cost-usd", "10.0",
            ])
            cfg = build_config(args, protocol)
            cfg.validate()
            self.assertEqual(cfg.model, "deepseek/deepseek-v4-pro")
            self.assertEqual(cfg.service_tier, "flex")
            self.assertEqual(cfg.provider_endpoint, "deepinfra/fp8/flex")
            self.assertEqual(cfg.planner_reasoning_effort, "medium")
            self.assertEqual(cfg.planner_timeout_seconds, 900)

    def test_invalid_service_tier_and_blank_provider_endpoint_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            protocol = ensure_immutable_protocol(root / "protocol.json", DEFAULT_PROTOCOL)
            with self.assertRaises(SystemExit) as caught:
                parse_args([
                    "--campaign-dir", str(root / "camp"),
                    "--dataset", str(root / "features.parquet"),
                    "--service-tier", "standard",
                ])
            self.assertEqual(caught.exception.code, 2)

            args = parse_args([
                "--campaign-dir", str(root / "camp"),
                "--dataset", str(root / "features.parquet"),
                "--planner-mode", "openrouter",
                "--model", "deepseek/deepseek-v4-pro",
                "--service-tier", "flex",
                "--provider-endpoint", "   ",
            ])
            cfg = build_config(args, protocol)
            with self.assertRaisesRegex(ValueError, "provider_endpoint"):
                cfg.validate()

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
