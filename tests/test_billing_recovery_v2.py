"""Tests for 402 body capture, immutable billing supplements, and operator billing resolution."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import httpx

from ima.openrouter_billing import reconcile, write_operator_resolution
from ima.openrouter_transport import _sanitize_error_body
from ima.research_expansion import _planner_spend


class BillingRecoveryV2Test(unittest.TestCase):
    def test_sanitize_error_body_redacts_secrets_and_parses_402(self) -> None:
        raw = json.dumps({
            "error": {
                "code": 402,
                "message": "Insufficient credits for Bearer sk-or-v1-secret12345",
            }
        }).encode("utf-8")
        cleaned = _sanitize_error_body(raw)
        self.assertEqual(cleaned["error_code"], 402)
        self.assertNotIn("sk-or-v1-secret12345", cleaned["body_excerpt"])
        self.assertNotIn("sk-or-v1-secret12345", cleaned["error_message"])
        self.assertIn("[REDACTED]", cleaned["body_excerpt"])

    def test_reconcile_supplements_costless_response_without_overwriting_original(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp).resolve()
            (campaign / "planner-calls").mkdir()
            (campaign / "planner-transport").mkdir()
            original_call = {
                "response": {"id": "gen-abc123", "model": "deepseek/test", "usage": {"prompt_tokens": 100}},
                "evidence_id": "E1",
            }
            call_path = campaign / "planner-calls" / "D000001-01.json"
            call_path.write_text(json.dumps(original_call))
            transport = {
                "evidence_id": "E1",
                "events": [
                    {"phase": "request_started"},
                    {"phase": "response_headers", "status_code": 200, "generation_id": "gen-abc123"},
                    {"phase": "response_complete"},
                ],
            }
            (campaign / "planner-transport" / "D000001-01.json").write_text(json.dumps(transport))

            # Before supplement: spend is unknown.
            before = _planner_spend(campaign)
            self.assertTrue(before["spend_unknown"])

            def handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, json={
                    "data": {
                        "id": "gen-abc123",
                        "model": "deepseek/test",
                        "total_cost": 0.042,
                        "finish_reason": "stop",
                        "native_tokens_prompt": 100,
                        "native_tokens_completion": 50,
                    }
                })

            client = httpx.Client(transport=httpx.MockTransport(handler))
            report = reconcile(campaign, "test-key", revision="rev1", client=client)
            self.assertEqual(report["supplemented"], ["D000001-01.json"])
            # Original call file is completely untouched.
            self.assertEqual(json.loads(call_path.read_text()), original_call)
            # Supplement exists and resolves spend cleanly without double-counting.
            after = _planner_spend(campaign)
            self.assertFalse(after["spend_unknown"])
            self.assertAlmostEqual(after["known_spend_usd"], 0.042)

    def test_d34_404_emits_incident_and_operator_resolution_unblocks_honestly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp).resolve()
            (campaign / "planner-calls").mkdir()
            (campaign / "planner-transport").mkdir()
            transport = {
                "evidence_id": "E34",
                "events": [
                    {"phase": "request_started"},
                    {"phase": "response_headers", "status_code": 402, "generation_id": "gen-d34-missing"},
                    {"phase": "request_failed", "exception_type": "HTTPStatusError"},
                ],
            }
            (campaign / "planner-transport" / "D000034-01.json").write_text(json.dumps(transport))

            def handler(request: httpx.Request) -> httpx.Response:
                return httpx.Response(404, json={"error": "not found"})

            client = httpx.Client(transport=httpx.MockTransport(handler))
            report = reconcile(campaign, "test-key", revision="rev1", client=client)
            self.assertEqual(report["unresolved"], ["D000034-01.json"])
            incident = json.loads((campaign / "billing-incidents.json").read_text())
            self.assertEqual(incident["unresolved_attempts"], ["D000034-01.json"])

            # Still unknown before explicit operator resolution.
            self.assertTrue(_planner_spend(campaign)["spend_unknown"])

            # Explicit operator resolution unblocks without inventing a fake dollar charge.
            write_operator_resolution(
                campaign, "D000034",
                resolution_type="operator_accepted_unknown_cost",
                operator_note="402 rejected generation 404 on provider; operator accepts bounded risk",
            )
            after = _planner_spend(campaign)
            self.assertFalse(after["spend_unknown"])
            self.assertEqual(after["known_spend_usd"], 0.0)


if __name__ == "__main__":
    unittest.main()
