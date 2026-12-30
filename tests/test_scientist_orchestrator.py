"""Tests for the multi-turn tool-backed scientist orchestrator and read-only tools."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from ima import openrouter_orchestrator as orch
from ima.openrouter_orchestrator import OpenRouterConfig, run_scientist_decision
from ima.research_planner_tools import ScientistToolContext
from ima.research_store import ResearchLedger


def _valid_decision(decision_id: str, evidence_id: str) -> dict:
    return {
        "decision_id": decision_id,
        "evidence_id": evidence_id,
        "trial_budget": 1,
        "unallocated_trials": 0,
        "review_reason": "Add weight-ratio feature targeting >183d layoff residual gap.",
        "programs": [
            {
                "proposal_id": "P1_layoff_weight",
                "hypothesis": "Weight ratio improves long-layoff predictions on intact boosted champion.",
                "changed_axes": ["feature_creation"],
                "expected_observation": "Lower dev-fold log loss on >183d layoff races vs intact boosted control.",
                "falsification_rule": "Reject if paired delta vs intact champion is >= 0.",
                "evidence_ids": [evidence_id],
                "max_trials": 1,
                "fixed_parameters": True,
                "recipe": {
                    "schema_version": 3,
                    "feature_schema": "baseline-v1",
                    "model": {"kind": "boosted", "parameters": {"max_iter": 20}},
                    "blend": {"kind": "none"},
                },
            }
        ],
    }


class ScientistOrchestratorTest(unittest.TestCase):
    def test_multi_turn_tool_calls_preflight_and_cost_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp)
            ledger = ResearchLedger(campaign / "ledger.sqlite")
            rec = ledger.reserve_attempt(
                "sig0",
                {
                    "program_id": "P0",
                    "recipe": {
                        "schema_version": 3,
                        "feature_schema": "baseline-v1",
                        "model": {"kind": "boosted", "parameters": {"max_iter": 20}},
                        "blend": {"kind": "none"},
                    },
                },
            )
            preds = pd.DataFrame([
                {"race_id": f"R{i}", "date": f"2025-01-{i+1:02d}", "race_no": 1, "horse_no": 1,
                 "target_win": 1, "model_probability": 0.2, "market_probability": 0.55}
                for i in range(4)
            ] + [
                {"race_id": f"R{i}", "date": f"2025-01-{i+1:02d}", "race_no": 1, "horse_no": 2,
                 "target_win": 0, "model_probability": 0.8, "market_probability": 0.45}
                for i in range(4)
            ])
            trial_dir = campaign / "trials" / rec.attempt_id
            trial_dir.mkdir(parents=True)
            preds.to_csv(trial_dir / "predictions.csv", index=False)
            ledger.complete_attempt(rec.attempt_id, {
                "status": "completed",
                "objective_name": "mean_race_log_loss",
                "objective_value": 2.15,
                "lineage": {"protocol_hash": "p" * 64, "evaluation_population_hash": "e" * 64},
            })
            feats = pd.DataFrame([
                {"race_id": f"R{i}", "date": f"2025-01-{i+1:02d}", "horse_no": h,
                 "days_since_last_race": 200.0, "actual_weight": 125.0, "declared_weight": 1100.0}
                for i in range(4) for h in (1, 2)
            ])

            evidence = {"decision_id": "D000001", "evidence_id": "EV-1", "planning_reason": "queue_low"}
            limits = {"trial_ceiling": 10, "max_new_programs": 4}
            ctx = ScientistToolContext(
                campaign, evidence_bundle=evidence, limits=limits, features_frame=feats
            )

            final_decision = _valid_decision("D000001", "EV-1")
            # Turn 0: model calls slice_champion_errors & inspect_feature_coverage
            # Turn 1: model calls validate_proposal_draft (first with bad evidence_id, gets error, then self-corrects)
            # Turn 2: model emits final valid JSON
            responses = [
                {
                    "id": "gen-turn-0",
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 0.01},
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "slice_champion_errors", "arguments": '{"dimension":"layoff_bucket"}'}},
                                {"id": "c2", "type": "function", "function": {"name": "inspect_feature_coverage", "arguments": '{"columns":["actual_weight","declared_weight"]}'}},
                            ],
                        }
                    }],
                },
                {
                    "id": "gen-turn-1",
                    "usage": {"prompt_tokens": 1400, "completion_tokens": 150, "cost": 0.015},
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c3", "type": "function", "function": {
                                    "name": "validate_proposal_draft",
                                    "arguments": json.dumps({"decision": final_decision}),
                                }},
                            ],
                        }
                    }],
                },
                {
                    "id": "gen-turn-2",
                    "usage": {"prompt_tokens": 1800, "completion_tokens": 200, "cost": 0.02},
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(final_decision),
                        }
                    }],
                },
            ]
            seen_payloads = []

            def fake_post(url, payload, cfg):
                seen_payloads.append(payload)
                return responses[len(seen_payloads) - 1]

            cfg = OpenRouterConfig(api_key="test-key", model="deepseek/deepseek-v4.1-flash")
            with patch.object(orch, "_post_json", side_effect=fake_post):
                out = run_scientist_decision(evidence, limits, cfg, tool_context=ctx, max_tool_turns=5)

            self.assertEqual(out["decision"]["decision_id"], "D000001")
            self.assertEqual(len(out["tool_trace"]), 3)
            self.assertEqual([t["tool"] for t in out["tool_trace"]], [
                "slice_champion_errors", "inspect_feature_coverage", "validate_proposal_draft"
            ])
            self.assertTrue(all(t["ok"] for t in out["tool_trace"]))
            self.assertAlmostEqual(out["usage"]["total_cost_usd"], 0.045)
            # Confirm no 80/20 Benter rule in the system prompt.
            sys_prompt = seen_payloads[0]["messages"][0]["content"]
            self.assertIn("NO 80/20 Benter lane quota", sys_prompt)

    def test_repairs_invalid_json_after_exhausting_tool_turns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp)
            evidence = {"decision_id": "D000001", "evidence_id": "EV-1", "planning_reason": "startup_review"}
            limits = {"trial_ceiling": 10, "max_new_programs": 4}
            ctx = ScientistToolContext(campaign, evidence_bundle=evidence, limits=limits)

            bad_decision = _valid_decision("D000001", "EV-1")
            bad_decision["trial_budget"] = 4
            bad_decision["programs"][0]["max_trials"] = 4  # invalid with fixed_parameters=True
            good_decision = _valid_decision("D000001", "EV-1")

            responses = [
                {
                    "id": "gen-tool-0",
                    "usage": {"prompt_tokens": 500, "completion_tokens": 50, "cost": 0.005},
                    "choices": [{
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "c1", "type": "function", "function": {"name": "get_belief_ledger", "arguments": "{}"}},
                            ],
                        }
                    }],
                },
                {
                    "id": "gen-final-bad",
                    "usage": {"prompt_tokens": 700, "completion_tokens": 120, "cost": 0.007},
                    "choices": [{"message": {"role": "assistant", "content": json.dumps(bad_decision)}}],
                },
                {
                    "id": "gen-repair-good",
                    "usage": {"prompt_tokens": 900, "completion_tokens": 120, "cost": 0.008},
                    "choices": [{"message": {"role": "assistant", "content": json.dumps(good_decision)}}],
                },
            ]
            idx = 0

            def fake_post(url, payload, cfg):
                nonlocal idx
                resp = responses[idx]
                idx += 1
                return resp

            cfg = OpenRouterConfig(api_key="test-key", model="deepseek/deepseek-v4.1-flash")
            with patch.object(orch, "_post_json", side_effect=fake_post):
                out = run_scientist_decision(
                    evidence, limits, cfg, tool_context=ctx, max_tool_turns=1, max_repair_turns=2
                )

            self.assertEqual(out["decision"]["decision_id"], "D000001")
            self.assertEqual(out["repair_count"], 1)
            self.assertAlmostEqual(out["usage"]["total_cost_usd"], 0.02)

    def test_validate_proposal_draft_rejects_catboost_classifier_v3(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ScientistToolContext(
                Path(tmp),
                evidence_bundle={"decision_id": "D000001", "evidence_id": "EV-1"},
                limits={"trial_ceiling": 10, "max_new_programs": 4},
            )
            draft = _valid_decision("D000001", "EV-1")
            draft["programs"][0]["recipe"]["model"] = {"kind": "catboost_classifier", "parameters": {"iterations": 20}}
            res = ctx.validate_proposal_draft(decision=draft)
            self.assertFalse(res["valid"])
            self.assertTrue(any("catboost_classifier" in e["message"] for e in res["errors"]))

    def test_rejects_feature_discovery_dfs_and_historical_duplicate_signatures(self) -> None:
        from ima.experiment_discipline import proposal_signature
        from ima.research_expansion import PlannerDecision

        with tempfile.TemporaryDirectory() as tmp:
            camp = Path(tmp)
            ctx = ScientistToolContext(
                camp,
                evidence_bundle={"decision_id": "D000002", "evidence_id": "EV-2"},
                limits={"trial_ceiling": 10, "max_new_programs": 4},
            )
            # 1. Reject slow Featuretools DFS feature_discovery on schema_version=3
            dfs_draft = _valid_decision("D000002", "EV-2")
            dfs_draft["programs"][0]["recipe"]["feature_discovery"] = {
                "entities": ["horse"],
                "measurements": ["speed_mps"],
                "aggregates": ["mean"],
                "windows_days": [90],
                "max_depth": 1,
                "max_selected": 8,
                "selection": "mutual_information",
            }
            res_dfs = ctx.validate_proposal_draft(decision=dfs_draft)
            self.assertFalse(res_dfs["valid"])
            self.assertTrue(any("feature_discovery" in e["message"] for e in res_dfs["errors"]))

            # 2. Reject already-completed (terminal_or_retired) identical signature
            clean_draft = _valid_decision("D000002", "EV-2")
            parsed_prog = PlannerDecision.model_validate(clean_draft).programs[0]
            sig = proposal_signature(parsed_prog)
            (camp / "experiment-discipline.json").write_text(json.dumps({
                "schema_version": 1,
                "programs": [{
                    "program_id": "old-prog-1234",
                    "proposal_id": "P0_done",
                    "evidence_ids": ["EV-1"],
                    "signature": sig,
                    "status": "terminal_or_retired",
                    "pending_trials": 0,
                    "counts": {"completed": 1},
                    "fixed_parameters": True,
                }],
                "outcomes": [],
                "counts": {"programs": 1, "attempts": 1, "pending_programs": 0},
            }))
            res_dup = ctx.validate_proposal_draft(decision=clean_draft)
            self.assertFalse(res_dup["valid"])
            self.assertTrue(any("old-prog-1234" in e["message"] for e in res_dup["errors"]))


if __name__ == "__main__":
    unittest.main()
