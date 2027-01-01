"""Tests for the multi-turn tool-backed scientist orchestrator and read-only tools."""
from __future__ import annotations

import json
import re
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

    def test_dataset_ref_fixed_parent_control_requires_dataset_build_and_feature_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            camp = root / "campaign"
            camp.mkdir()
            reg = root / "registry"
            ds_id = "dataset-" + "a" * 64
            feat_id = "dfs_" + "1" * 24
            ds_dir = reg / "datasets" / ds_id
            ds_dir.mkdir(parents=True)
            (ds_dir / "manifest.json").write_text(json.dumps({
                "dataset_id": ds_id,
                "predictor_catalog": {
                    feat_id: {
                        "eligible": True, "unit": "1", "dtype": "float64",
                        "temporal_scope": "pre_race", "target_tainted": False,
                    }
                },
            }))
            ledger = ResearchLedger(camp / "ledger.sqlite")
            parent_recipe = {
                "schema_version": 3,
                "feature_schema": "baseline-v1",
                "model": {"kind": "boosted", "parameters": {"max_iter": 20}},
                "blend": {"kind": "none"},
            }
            rec = ledger.reserve_attempt("parent-sig", {"program_id": "P0", "recipe": parent_recipe})
            ledger.complete_attempt(rec.attempt_id, {
                "status": "completed",
                "objective_name": "mean_race_log_loss",
                "objective_value": 2.1,
                "lineage": {"protocol_hash": "p" * 64, "evaluation_population_hash": "e" * 64},
            })

            ctx = ScientistToolContext(
                camp,
                registry_root=reg,
                evidence_bundle={"decision_id": "D000003", "evidence_id": "EV-3"},
                limits={"trial_ceiling": 10, "max_new_programs": 4},
            )
            # Read-only check: list_feature_datasets should not create feature-lifecycle dirs
            fd = ctx.list_feature_datasets()
            self.assertFalse((reg / "feature-lifecycle").exists())
            self.assertIn("dataset_build", fd["usage_notes"]["reuse_existing_build"])
            self.assertIn("feature_creation", fd["usage_notes"]["reuse_existing_build"])

            # Missing dataset_build on a fixed parent control must be rejected
            draft_missing_axis = _valid_decision("D000003", "EV-3")
            prog = draft_missing_axis["programs"][0]
            prog["parent_trial_ids"] = [rec.attempt_id]
            prog["changed_axes"] = ["feature_creation"]
            prog["recipe"]["dataset_ref"] = ds_id
            prog["recipe"]["extra_numeric_features"] = [feat_id]
            res_bad = ctx.validate_proposal_draft(decision=draft_missing_axis)
            self.assertFalse(res_bad["valid"])
            self.assertTrue(any("dataset_ref" in e["message"] for e in res_bad["errors"]))

            # Including both dataset_build and feature_creation must pass
            draft_ok = json.loads(json.dumps(draft_missing_axis))
            draft_ok["programs"][0]["changed_axes"] = ["dataset_build", "feature_creation"]
            res_ok = ctx.validate_proposal_draft(decision=draft_ok)
            self.assertTrue(res_ok["valid"], res_ok)

    def test_feature_definitions_allow_catalog_eligible_inputs_and_check_units(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            camp = root / "campaign"
            camp.mkdir()
            ds = root / "features.parquet"
            ds.write_bytes(b"")
            (root / "manifest.json").write_text(json.dumps({
                "predictor_catalog": {
                    "past_race_speed_last_mps": {
                        "eligible": True, "unit": "mps", "dtype": "float64",
                        "temporal_scope": "pre_race", "target_tainted": False,
                        "nonmissing": 1000, "distinct": 500,
                    },
                    "past_race_speed_mean_5_mps": {
                        "eligible": True, "unit": "mps", "dtype": "float64",
                        "temporal_scope": "pre_race", "target_tainted": False,
                        "nonmissing": 1000, "distinct": 500,
                    },
                    "declared_weight": {
                        "eligible": True, "unit": "kg", "dtype": "float64",
                        "temporal_scope": "pre_race", "target_tainted": False,
                        "nonmissing": 1000, "distinct": 200,
                    },
                }
            }))
            ctx = ScientistToolContext(
                camp,
                dataset_path=ds,
                evidence_bundle={"decision_id": "D000004", "evidence_id": "EV-4"},
                limits={"trial_ceiling": 10, "max_new_programs": 4},
            )
            # Valid formula using catalog-eligible columns not in baseline-v1 schema
            draft = _valid_decision("D000004", "EV-4")
            draft["programs"][0]["recipe"]["feature_definitions"] = [{
                "name": "speed_delta_recent",
                "expression_ast": {
                    "op": "subtract",
                    "args": [
                        {"op": "ref", "ref": "past_race_speed_last_mps"},
                        {"op": "ref", "ref": "past_race_speed_mean_5_mps"},
                    ],
                },
                "input_refs": ["past_race_speed_last_mps", "past_race_speed_mean_5_mps"],
                "unit": "mps",
            }]
            res_ok = ctx.validate_proposal_draft(decision=draft)
            self.assertTrue(res_ok["valid"], res_ok)

            # Unit mismatch (mps expression declared as kg) must be rejected
            bad_unit = json.loads(json.dumps(draft))
            bad_unit["programs"][0]["recipe"]["feature_definitions"][0]["unit"] = "kg"
            res_bad = ctx.validate_proposal_draft(decision=bad_unit)
            self.assertFalse(res_bad["valid"])
            self.assertTrue(any("Formula/unit validation failed" in e["message"] for e in res_bad["errors"]))

    def test_list_feature_datasets_filters_unready_builds_and_stays_compact(self) -> None:
        from ima.feature_sets import NOTEBOOK_RICH_SCHEMA

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            reg = root / "registry"
            (reg / "feature-lifecycle").mkdir(parents=True)
            ds = root / "features.parquet"
            ds.write_bytes(b"")
            cat = {}
            for col in NOTEBOOK_RICH_SCHEMA.numeric:
                cat[col] = {
                    "eligible": True, "unit": "1", "dtype": "float64",
                    "temporal_scope": "pre_race", "target_tainted": False,
                    "nonmissing": 10000, "distinct": 500,
                }
            for i in range(240 - len(cat)):
                cat[f"extra_numeric_predictor_{i:03d}"] = {
                    "eligible": True, "unit": "1", "dtype": "float64",
                    "temporal_scope": "pre_race", "target_tainted": False,
                    "nonmissing": 10000, "distinct": 500,
                }
            (root / "manifest.json").write_text(json.dumps({"predictor_catalog": cat}))

            fake_builds = [
                {"build_id": "feature-build-" + "0" * 64, "status": "rejected", "dataset_id": None},
                {"build_id": "feature-build-" + "1" * 64, "status": "pending", "dataset_id": None},
            ] + [
                {
                    "build_id": f"feature-build-{i:064x}",
                    "status": "ready",
                    "dataset_id": f"dataset-{i:064x}",
                    "parent_dataset_id": "dataset-" + "f" * 64,
                    "feature_ids": [f"dfs_{i:024x}"],
                    "model_outcome_count": 0,
                    "definitions": [{
                        "name": f"feat_{i}",
                        "feature_id": f"dfs_{i:024x}",
                        "unit": "1",
                        "input_refs": ["actual_weight", "declared_weight"],
                        "expression_ast": {"op": "divide", "args": [{"op": "ref", "ref": "declared_weight"}, {"op": "ref", "ref": "actual_weight"}]},
                    }],
                }
                for i in range(2, 16)
            ]
            ctx = ScientistToolContext(root, dataset_path=ds, registry_root=reg)
            with patch("ima.feature_lifecycle.catalog", return_value={"builds": fake_builds}):
                out = ctx.list_feature_datasets()
            self.assertEqual(len(out["verified_feature_builds"]), 10)
            self.assertTrue(all(b["dataset_id"] for b in out["verified_feature_builds"]))
            self.assertTrue(all(
                "expression_ast" not in d
                for b in out["verified_feature_builds"]
                for d in b["definitions"]
            ))
            encoded = json.dumps(out, separators=(",", ":"), default=str)
            self.assertLess(len(encoded), 16_000)

    def test_static_prefix_is_byte_identical_across_decisions_and_directives(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp)
            limits = {"trial_ceiling": 10, "max_new_programs": 4}
            captured: list[dict] = []

            def run_once(decision_id: str, evidence_id: str) -> dict:
                evidence = {"decision_id": decision_id, "evidence_id": evidence_id, "planning_reason": "queue_low"}
                ctx = ScientistToolContext(campaign, evidence_bundle=evidence, limits=limits)
                dec = _valid_decision(decision_id, evidence_id)

                def fake_post(url, payload, cfg):
                    captured.append(json.loads(json.dumps(payload)))
                    return {
                        "id": f"gen-{decision_id}",
                        "usage": {"prompt_tokens": 800, "completion_tokens": 120, "cost": 0.005},
                        "choices": [{"message": {"role": "assistant", "content": json.dumps(dec)}}],
                    }

                cfg = OpenRouterConfig(api_key="test-key", model="deepseek/deepseek-v4-pro", service_tier="flex")
                with patch.object(orch, "_post_json", side_effect=fake_post):
                    return run_scientist_decision(evidence, limits, cfg, tool_context=ctx, max_tool_turns=4)

            run_once("D000101", "EV-101")

            # Mutate campaign belief ledger AND add a super-coded operator-directive.txt before decision 2.
            ledger = ResearchLedger(campaign / "ledger.sqlite")
            rec = ledger.reserve_attempt(
                "sig-new",
                {
                    "program_id": "P_new",
                    "recipe": {
                        "schema_version": 3,
                        "feature_schema": "baseline-v1",
                        "model": {"kind": "boosted", "parameters": {"max_iter": 25}},
                        "blend": {"kind": "none"},
                    },
                },
            )
            ledger.complete_attempt(rec.attempt_id, {
                "status": "completed",
                "objective_name": "mean_race_log_loss",
                "objective_value": 2.11,
                "lineage": {"protocol_hash": "p" * 64, "evaluation_population_hash": "e" * 64},
            })
            dsl_directive = "LEGEND: S=slice B=ban M=mech\nS:>183d_layoff | B:dfs,catboost | M:speed_delta_ast"
            (campaign / "operator-directive.txt").write_text(dsl_directive + "\n", encoding="utf-8")

            run_once("D000102", "EV-102")

            self.assertEqual(len(captured), 2)
            p1, p2 = captured
            self.assertEqual(len(p1["messages"]), 3)
            self.assertEqual(len(p2["messages"]), 3)
            # System prompt, static schema user message, and tool schemas must be 100% byte-identical.
            self.assertEqual(p1["messages"][0], p2["messages"][0])
            self.assertEqual(p1["messages"][1], p2["messages"][1])
            self.assertEqual(p1["tools"], p2["tools"])
            self.assertNotEqual(p1["messages"][2], p2["messages"][2])

            static_payload = json.loads(p1["messages"][1]["content"])
            self.assertEqual(
                set(static_payload.keys()),
                {"task", "allowed_model_parameters", "adapter_recipe_examples", "decision_schema"},
            )
            self.assertEqual(
                p1["messages"][1]["content"],
                json.dumps(static_payload, sort_keys=True, separators=(",", ":")),
            )

            dyn1 = json.loads(p1["messages"][2]["content"])
            dyn2 = json.loads(p2["messages"][2]["content"])
            self.assertNotIn("operator_directive", dyn1)
            self.assertEqual(dyn2["operator_directive"], dsl_directive)
            self.assertEqual(dyn1["required_identity"]["decision_id"], "D000101")
            self.assertEqual(dyn2["required_identity"]["decision_id"], "D000102")

            sys_prompt = p1["messages"][0]["content"]
            self.assertIn("do NOT re-call get_belief_ledger", sys_prompt)
            self.assertIn("do NOT re-call list_feature_datasets", sys_prompt)
            self.assertIn("past_race_speed_mean_5_mps", sys_prompt)
            self.assertIn("recipe.extra_numeric_features", sys_prompt)
            self.assertNotIn("pipeline.numeric_features", sys_prompt)
            self.assertIn("operator_directive", sys_prompt)

    def test_load_operator_directive_edge_cases(self) -> None:
        from ima.openrouter_orchestrator import _load_operator_directive

        self.assertIsNone(_load_operator_directive(None))
        with tempfile.TemporaryDirectory() as tmp:
            camp = Path(tmp)
            # Absent file
            self.assertIsNone(_load_operator_directive(camp))

            # Directory with same name (non-regular file)
            target = camp / "operator-directive.txt"
            target.mkdir()
            self.assertIsNone(_load_operator_directive(camp))
            target.rmdir()

            # Empty and whitespace-only
            target.write_text("", encoding="utf-8")
            self.assertIsNone(_load_operator_directive(camp))
            target.write_text("   \n\t  \n", encoding="utf-8")
            self.assertIsNone(_load_operator_directive(camp))

            # Valid symbolic DSL trimmed cleanly
            dsl = "LEGEND: T=target !=ban\nT:sprint_1200m !=feature_discovery"
            target.write_text(f"  {dsl}  \n", encoding="utf-8")
            self.assertEqual(_load_operator_directive(camp), dsl)

            # Truncation at 4096 chars
            long_text = "A" * 5000
            target.write_text(long_text, encoding="utf-8")
            loaded = _load_operator_directive(camp)
            self.assertIsNotNone(loaded)
            self.assertEqual(len(loaded), 4096)
            self.assertEqual(loaded, "A" * 4096)

            # Invalid UTF-8 bytes handled with replacement rather than raising
            target.write_bytes(b"LEGEND:\xff\xfeOK")
            loaded_bin = _load_operator_directive(camp)
            self.assertIsNotNone(loaded_bin)
            self.assertTrue(loaded_bin.startswith("LEGEND:"))
            self.assertTrue(loaded_bin.endswith("OK"))

    def test_load_operator_directive_rejects_symlink_and_not_injected(self) -> None:
        from ima.openrouter_orchestrator import _load_operator_directive

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            secret = root / "outside-secret.txt"
            secret.write_text("SECRET: do not follow symlink", encoding="utf-8")
            campaign = root / "campaign"
            campaign.mkdir()
            link = campaign / "operator-directive.txt"
            link.symlink_to(secret)

            self.assertIsNone(_load_operator_directive(campaign))

            evidence = {"decision_id": "D000302", "evidence_id": "EV-302", "planning_reason": "queue_low"}
            limits = {"trial_ceiling": 10, "max_new_programs": 4}
            ctx = ScientistToolContext(campaign, evidence_bundle=evidence, limits=limits)
            dec = _valid_decision("D000302", "EV-302")
            captured: list[dict] = []

            def fake_post(url, payload, cfg):
                captured.append(json.loads(json.dumps(payload)))
                return {
                    "id": "gen-symlink",
                    "usage": {"prompt_tokens": 500, "completion_tokens": 80, "cost": 0.002},
                    "choices": [{"message": {"role": "assistant", "content": json.dumps(dec)}}],
                }

            cfg = OpenRouterConfig(api_key="test-key", model="deepseek/deepseek-v4-pro")
            with patch.object(orch, "_post_json", side_effect=fake_post):
                run_scientist_decision(evidence, limits, cfg, tool_context=ctx, max_tool_turns=2)

            dyn_payload = json.loads(captured[0]["messages"][2]["content"])
            self.assertNotIn("operator_directive", dyn_payload)

    def test_load_operator_directive_bounded_read_on_large_file(self) -> None:
        from ima.openrouter_orchestrator import _load_operator_directive

        with tempfile.TemporaryDirectory() as tmp:
            camp = Path(tmp)
            target = camp / "operator-directive.txt"
            target.write_bytes(b"B" * (256 * 1024))

            read_sizes: list[int | None] = []
            orig_open = Path.open

            class _CountingReader:
                def __init__(self, fh):
                    self._fh = fh

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return self._fh.__exit__(exc_type, exc, tb)

                def read(self, size: int = -1):
                    read_sizes.append(size)
                    return self._fh.read(size)

            def wrapped_open(path_self: Path, mode: str = "r", *args, **kwargs):
                fh = orig_open(path_self, mode, *args, **kwargs)
                if path_self == target and "b" in mode:
                    return _CountingReader(fh)
                return fh

            with patch.object(Path, "open", wrapped_open):
                loaded = _load_operator_directive(camp)

            self.assertEqual(loaded, "B" * 4096)
            self.assertEqual(len(loaded), 4096)
            self.assertEqual(read_sizes, [(4096 + 1024) * 4])

    def test_system_prompt_references_only_defined_scientist_tools(self) -> None:
        from ima.research_planner_tools import SCIENTIST_TOOL_SCHEMAS

        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp)
            evidence = {"decision_id": "D000301", "evidence_id": "EV-301", "planning_reason": "queue_low"}
            limits = {"trial_ceiling": 10, "max_new_programs": 4}
            ctx = ScientistToolContext(campaign, evidence_bundle=evidence, limits=limits)
            dec = _valid_decision("D000301", "EV-301")
            captured: list[dict] = []

            def fake_post(url, payload, cfg):
                captured.append(json.loads(json.dumps(payload)))
                return {
                    "id": "gen-sysprompt",
                    "usage": {"prompt_tokens": 500, "completion_tokens": 80, "cost": 0.002},
                    "choices": [{"message": {"role": "assistant", "content": json.dumps(dec)}}],
                }

            cfg = OpenRouterConfig(api_key="test-key", model="deepseek/deepseek-v4-pro")
            with patch.object(orch, "_post_json", side_effect=fake_post):
                run_scientist_decision(evidence, limits, cfg, tool_context=ctx, max_tool_turns=2)

            sys_prompt = captured[0]["messages"][0]["content"]
            defined_tools = {t["function"]["name"] for t in SCIENTIST_TOOL_SCHEMAS}
            self.assertNotIn("search_local_papers", sys_prompt)

            called_tools = set(re.findall(r"\b(?:re-)?call\s+([a-z][a-z0-9_]+)\b", sys_prompt))
            paren_tools = set(re.findall(r"\b([a-z]+_[a-z0-9_]+)\(", sys_prompt))
            verb_tools = {
                tok
                for tok in re.findall(
                    r"\b((?:get|list|slice|inspect|validate|search|fetch|query|run|check|read|load|find|describe)_[a-z0-9_]+)\b",
                    sys_prompt,
                )
                if tok != "search_space"
            }
            referenced_tools = called_tools | paren_tools | verb_tools
            self.assertEqual(referenced_tools, defined_tools)

    def test_flex_tier_omits_response_format_and_standard_tier_preserves_it(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp)
            evidence = {"decision_id": "D000201", "evidence_id": "EV-201", "planning_reason": "queue_low"}
            limits = {"trial_ceiling": 10, "max_new_programs": 4}
            ctx = ScientistToolContext(campaign, evidence_bundle=evidence, limits=limits)

            bad_decision = _valid_decision("D000201", "EV-201")
            bad_decision["trial_budget"] = 4
            bad_decision["programs"][0]["max_trials"] = 4  # invalid with fixed_parameters=True
            good_decision = _valid_decision("D000201", "EV-201")

            for service_tier, final_content in (
                ("flex", f"```json\n{json.dumps(good_decision)}\n```"),
                (None, json.dumps(good_decision)),
            ):
                with self.subTest(service_tier=service_tier):
                    seen_payloads: list[dict] = []
                    responses = [
                        {
                            "id": "gen-tool-0",
                            "usage": {"prompt_tokens": 500, "completion_tokens": 40, "cost": 0.002},
                            "choices": [{
                                "message": {
                                    "role": "assistant",
                                    "content": "",
                                    "tool_calls": [
                                        {"id": "c1", "type": "function", "function": {"name": "slice_champion_errors", "arguments": "{}"}},
                                    ],
                                }
                            }],
                        },
                        {
                            "id": "gen-non-tool-bad",
                            "usage": {"prompt_tokens": 700, "completion_tokens": 90, "cost": 0.003},
                            "choices": [{"message": {"role": "assistant", "content": json.dumps(bad_decision)}}],
                        },
                        {
                            "id": "gen-repair-good",
                            "usage": {"prompt_tokens": 900, "completion_tokens": 95, "cost": 0.004},
                            "choices": [{"message": {"role": "assistant", "content": final_content}}],
                        },
                    ]

                    def fake_post(url, payload, cfg):
                        seen_payloads.append(json.loads(json.dumps(payload)))
                        return responses[len(seen_payloads) - 1]

                    cfg = OpenRouterConfig(
                        api_key="test-key",
                        model="deepseek/deepseek-v4-pro",
                        service_tier=service_tier,
                    )
                    with patch.object(orch, "_post_json", side_effect=fake_post):
                        out = run_scientist_decision(
                            evidence, limits, cfg, tool_context=ctx, max_tool_turns=1, max_repair_turns=2
                        )

                    self.assertEqual(out["decision"]["decision_id"], "D000201")
                    self.assertEqual(out["repair_count"], 1)
                    self.assertEqual(len(seen_payloads), 3)
                    # Turn 0 allows tools and never sets response_format.
                    self.assertIn("tools", seen_payloads[0])
                    self.assertNotIn("response_format", seen_payloads[0])
                    # Turn 1 (post-tool final) & Turn 2 (repair) have no tools.
                    for turn_idx in (1, 2):
                        self.assertNotIn("tools", seen_payloads[turn_idx])
                        if service_tier == "flex":
                            self.assertEqual(seen_payloads[turn_idx].get("service_tier"), "flex")
                            self.assertNotIn("response_format", seen_payloads[turn_idx])
                        else:
                            self.assertNotIn("service_tier", seen_payloads[turn_idx])
                            self.assertEqual(
                                seen_payloads[turn_idx].get("response_format"),
                                {"type": "json_object"},
                            )
                    if service_tier == "flex":
                        self.assertEqual(seen_payloads[0].get("service_tier"), "flex")
                    # Verify tool result and repair messages are deterministically sort_keys serialized.
                    tool_msg = seen_payloads[1]["messages"][-1]["content"]
                    self.assertEqual(
                        tool_msg,
                        json.dumps(json.loads(tool_msg), sort_keys=True, separators=(",", ":")),
                    )
                    repair_msg = seen_payloads[2]["messages"][-1]["content"]
                    self.assertEqual(
                        repair_msg,
                        json.dumps(json.loads(repair_msg), sort_keys=True, separators=(",", ":")),
                    )

    def test_validate_proposal_draft_rejects_d000157_catalog_only_transform_columns(self) -> None:
        """Reproduce D000153/D000157: transforms referencing raw catalog predictors not in effective numeric schema."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            camp = root / "campaign"
            camp.mkdir()
            reg = root / "registry"
            ds_id = "dataset-" + "b" * 64
            ready_dfs_col = "dfs_" + "4" * 24
            ds_dir = reg / "datasets" / ds_id
            ds_dir.mkdir(parents=True)
            (ds_dir / "manifest.json").write_text(json.dumps({
                "dataset_id": ds_id,
                "predictor_catalog": {
                    ready_dfs_col: {
                        "eligible": True,
                        "unit": "1",
                        "dtype": "float64",
                        "temporal_scope": "pre_race",
                        "source_family": "validated_formula",
                        "target_tainted": False,
                    },
                    "past_race_speed_mean_5_mps": {
                        "eligible": True,
                        "unit": "m/s",
                        "dtype": "float64",
                        "temporal_scope": "pre_race",
                        "source_family": "past_race",
                        "target_tainted": False,
                    },
                    "past_race_speed_std_5_mps": {
                        "eligible": True,
                        "unit": "m/s",
                        "dtype": "float64",
                        "temporal_scope": "pre_race",
                        "source_family": "past_race",
                        "target_tainted": False,
                    },
                    "tainted_post_race_col": {
                        "eligible": True,
                        "unit": "1",
                        "dtype": "float64",
                        "temporal_scope": "current_outcome",
                        "source_family": "post_race",
                        "target_tainted": True,
                    },
                },
            }))

            evidence = {
                "decision_id": "D000157",
                "evidence_id": "EV-157",
                "feature_profile": {
                    "unavailable_transform_columns": ["horse_age"],
                    "unavailable_transform_columns_by_window": {
                        "all_history": ["horse_age"],
                        "trailing_3_years": ["horse_age"],
                    },
                },
            }
            ctx = ScientistToolContext(
                camp,
                registry_root=reg,
                evidence_bundle=evidence,
                limits={"trial_ceiling": 10, "max_new_programs": 4},
            )

            def make_draft(transforms: list[dict], *, extra_numeric: list[str] | None = None,
                           drop_families: list[str] | None = None,
                           feature_defs: list[dict] | None = None) -> dict:
                draft = _valid_decision("D000157", "EV-157")
                prog = draft["programs"][0]
                prog["changed_axes"] = ["transform"]
                prog["recipe"] = {
                    "schema_version": 3,
                    "feature_schema": "notebook-rich-v2",
                    "drop_feature_families": drop_families or [],
                    "dataset_ref": ds_id,
                    "extra_numeric_features": extra_numeric if extra_numeric is not None else [ready_dfs_col],
                    "feature_definitions": feature_defs,
                    "transforms": transforms,
                    "model": {"kind": "boosted", "parameters": {"max_iter": 20}},
                    "blend": {"kind": "none"},
                }
                return draft

            # 1. Exact D000157 failure: race_relative_center on raw catalog predictor past_race_speed_mean_5_mps
            speed_cv_def = {
                "name": "speed_coefficient_of_variation",
                "unit": "1",
                "dtype": "float64",
                "entity_key": "horse_id",
                "cutoff_rule": "strict_before",
                "time_scope": "pre_race",
                "source_families": ["registered_rich_history"],
                "input_refs": ["past_race_speed_std_5_mps", "past_race_speed_mean_5_mps"],
                "expression_ast": {
                    "op": "divide",
                    "args": [
                        {"op": "ref", "ref": "past_race_speed_std_5_mps"},
                        {"op": "ref", "ref": "past_race_speed_mean_5_mps"},
                    ],
                },
                "hypothesis": "Normalized speed dispersion is a scale-free reliability signal.",
            }
            d157 = make_draft(
                [{"kind": "race_relative_center", "parameters": {"columns": ["past_race_speed_mean_5_mps"]}}],
                feature_defs=[speed_cv_def],
            )
            res_d157 = ctx.validate_proposal_draft(decision=d157)
            self.assertFalse(res_d157["valid"])
            self.assertTrue(
                any(
                    "past_race_speed_mean_5_mps is in the dataset's predictor_catalog" in e["message"]
                    and f"for dataset_ref '{ds_id}'" in e["message"]
                    and "add 'past_race_speed_mean_5_mps' to recipe.extra_numeric_features" in e["message"]
                    for e in res_d157["errors"]
                ),
                res_d157,
            )

            # 1b. Declaring eligible catalog numeric predictor past_race_speed_mean_5_mps in extra_numeric_features PASSES
            d157_fixed = make_draft(
                [{"kind": "race_relative_center", "parameters": {"columns": ["past_race_speed_mean_5_mps"]}}],
                extra_numeric=[ready_dfs_col, "past_race_speed_mean_5_mps"],
            )
            res_d157_fixed = ctx.validate_proposal_draft(decision=d157_fixed)
            self.assertTrue(res_d157_fixed["valid"], res_d157_fixed)

            # 2. numeric_interaction referencing a raw catalog predictor is also rejected
            d_inter = make_draft(
                [{"kind": "numeric_interaction", "parameters": {"columns": ["prior_win_rate", "past_race_speed_mean_5_mps"]}}],
            )
            res_inter = ctx.validate_proposal_draft(decision=d_inter)
            self.assertFalse(res_inter["valid"])
            self.assertTrue(any("past_race_speed_mean_5_mps" in e["message"] for e in res_inter["errors"]), res_inter)

            # 3. Same-recipe feature_definitions output referenced in transforms is rejected (not in effective numeric schema)
            d_same_def = make_draft(
                [{"kind": "race_relative_center", "parameters": {"columns": ["speed_coefficient_of_variation"]}}],
                feature_defs=[speed_cv_def],
            )
            res_same_def = ctx.validate_proposal_draft(decision=d_same_def)
            self.assertFalse(res_same_def["valid"])
            self.assertTrue(
                any("speed_coefficient_of_variation" in e["message"] and "feature_definitions" in e["message"]
                    for e in res_same_def["errors"]),
                res_same_def,
            )

            # 4. Ready dfs_* column in dataset_ref NOT declared in extra_numeric_features is rejected with guidance
            d_undeclared_dfs = make_draft(
                [{"kind": "race_relative_center", "parameters": {"columns": [ready_dfs_col]}}],
                extra_numeric=[],
            )
            res_undeclared = ctx.validate_proposal_draft(decision=d_undeclared_dfs)
            self.assertFalse(res_undeclared["valid"])
            self.assertTrue(
                any(ready_dfs_col in e["message"] and "extra_numeric_features" in e["message"]
                    for e in res_undeclared["errors"]),
                res_undeclared,
            )

            # 5. Dropped feature family column referenced in transforms is rejected
            d_dropped = make_draft(
                [{"kind": "race_relative_center", "parameters": {"columns": ["prior_win_rate"]}}],
                drop_families=["past_performance"],
            )
            res_dropped = ctx.validate_proposal_draft(decision=d_dropped)
            self.assertFalse(res_dropped["valid"])
            self.assertTrue(
                any("prior_win_rate" in e["message"] and "drop_feature_families" in e["message"]
                    for e in res_dropped["errors"]),
                res_dropped,
            )

            # 6. Fold-unavailable column from evidence feature_profile is rejected
            d_unavail = make_draft(
                [{"kind": "race_relative_center", "parameters": {"columns": ["horse_age"]}}],
            )
            res_unavail = ctx.validate_proposal_draft(decision=d_unavail)
            self.assertFalse(res_unavail["valid"])
            self.assertTrue(
                any("horse_age" in e["message"] and "no numeric observations" in e["message"]
                    for e in res_unavail["errors"]),
                res_unavail,
            )

            # 7. Categorical schema column referenced in transforms is rejected
            d_cat = make_draft(
                [{"kind": "race_relative_center", "parameters": {"columns": ["venue"]}}],
            )
            res_cat = ctx.validate_proposal_draft(decision=d_cat)
            self.assertFalse(res_cat["valid"])
            self.assertTrue(
                any("venue" in e["message"] and "categorical" in e["message"] for e in res_cat["errors"]),
                res_cat,
            )

            # 8. Ineligible/target-tainted column in extra_numeric_features is rejected (and not admitted to effective_numeric)
            d_tainted = make_draft(
                [{"kind": "race_relative_center", "parameters": {"columns": ["tainted_post_race_col"]}}],
                extra_numeric=["tainted_post_race_col"],
            )
            res_tainted = ctx.validate_proposal_draft(decision=d_tainted)
            self.assertFalse(res_tainted["valid"])
            self.assertTrue(
                any("tainted_post_race_col" in e["message"] and "ineligible" in e["message"]
                    for e in res_tainted["errors"]),
                res_tainted,
            )

            # 9. Valid base numeric column AND valid ready dataset_ref dfs_* column in transforms PASS!
            d_valid = make_draft(
                [
                    {"kind": "race_relative_center", "parameters": {"columns": ["prior_win_rate", ready_dfs_col]}},
                    {"kind": "numeric_interaction", "parameters": {"columns": ["prior_win_rate", ready_dfs_col]}},
                ],
                extra_numeric=[ready_dfs_col],
            )
            res_valid = ctx.validate_proposal_draft(decision=d_valid)
            self.assertTrue(res_valid["valid"], res_valid)

    def test_system_prompt_documents_transform_effective_numeric_schema_rule(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp)
            evidence = {"decision_id": "D000303", "evidence_id": "EV-303", "planning_reason": "queue_low"}
            limits = {"trial_ceiling": 10, "max_new_programs": 4}
            ctx = ScientistToolContext(campaign, evidence_bundle=evidence, limits=limits)
            dec = _valid_decision("D000303", "EV-303")
            captured: list[dict] = []

            def fake_post(url, payload, cfg):
                captured.append(json.loads(json.dumps(payload)))
                return {
                    "id": "gen-transform-rule",
                    "usage": {"prompt_tokens": 500, "completion_tokens": 80, "cost": 0.002},
                    "choices": [{"message": {"role": "assistant", "content": json.dumps(dec)}}],
                }

            cfg = OpenRouterConfig(api_key="test-key", model="deepseek/deepseek-v4-pro")
            with patch.object(orch, "_post_json", side_effect=fake_post):
                run_scientist_decision(evidence, limits, cfg, tool_context=ctx, max_tool_turns=2)

            sys_prompt = captured[0]["messages"][0]["content"]
            self.assertIn("recipe.transforms", sys_prompt)
            self.assertIn("race_relative_center", sys_prompt)
            self.assertIn("effective numeric schema", sys_prompt)
            self.assertIn("recipe.extra_numeric_features", sys_prompt)
            self.assertIn("predictor_catalog", sys_prompt)
            self.assertIn("past_race_speed_mean_5_mps", sys_prompt)
            # Must not reference nonexistent PipelineRecipe field `numeric_features`
            self.assertIsNone(re.search(r"(?<!extra_)\bnumeric_features\b", sys_prompt))

    def test_validate_proposal_draft_extra_numeric_schema_parity(self) -> None:
        """Regression tests for full parity with _v6_feature_frame() and DatasetFeatureProfile.admission_error()."""
        import pandas as pd

        def make_base_draft(
            *,
            extra_numeric: list[str] | None = None,
            transforms: list[dict] | None = None,
            pipeline_graph: dict | None = None,
        ) -> dict:
            draft = _valid_decision("D000401", "EV-401")
            prog = draft["programs"][0]
            prog["changed_axes"] = ["feature_creation", "transform"]
            prog["recipe"] = {
                "schema_version": 3,
                "feature_schema": "notebook-rich-v2",
                "dataset_ref": None,
                "extra_numeric_features": extra_numeric,
                "transforms": transforms or [],
                "pipeline_graph": pipeline_graph,
                "model": {"kind": "boosted", "parameters": {"max_iter": 20}},
                "blend": {"kind": "none"},
            }
            return draft

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            camp = root / "campaign"
            camp.mkdir()
            evidence = {"decision_id": "D000401", "evidence_id": "EV-401"}
            limits = {"trial_ceiling": 10, "max_new_programs": 4}

            # 1. dataset_ref=None and pred_cat=None (no manifest): bogus extra_numeric_features must be rejected
            ctx_no_manifest = ScientistToolContext(camp, evidence_bundle=evidence, limits=limits)
            res_bogus = ctx_no_manifest.validate_proposal_draft(
                decision=make_base_draft(
                    extra_numeric=["totally_bogus_nonexistent_col"],
                    transforms=[{"kind": "race_relative_center", "parameters": {"columns": ["totally_bogus_nonexistent_col"]}}],
                )
            )
            self.assertFalse(res_bogus["valid"], res_bogus)
            self.assertTrue(
                any("totally_bogus_nonexistent_col" in e["message"] and e["path"][-1] == "extra_numeric_features"
                    for e in res_bogus["errors"]),
                res_bogus,
            )

            # 2. dataset_ref=None with categorical column venue in extra_numeric_features + race_relative_center -> rejected
            res_cat_no_mf = ctx_no_manifest.validate_proposal_draft(
                decision=make_base_draft(
                    extra_numeric=["venue"],
                    transforms=[{"kind": "race_relative_center", "parameters": {"columns": ["venue"]}}],
                )
            )
            self.assertFalse(res_cat_no_mf["valid"], res_cat_no_mf)
            self.assertTrue(
                any("venue" in e["message"] and "categorical" in e["message"] and e["path"][-1] == "extra_numeric_features"
                    for e in res_cat_no_mf["errors"]),
                res_cat_no_mf,
            )

            # 3. Verified registry base manifest excluding legacy horse_rating -> horse_rating must be rejected
            ds_dir = root / "base_ds"
            ds_dir.mkdir()
            ds_path = ds_dir / "features.parquet"
            base_df = pd.DataFrame({
                "race_id": ["R1", "R1"],
                "prior_win_rate": [0.2, 0.3],
                "past_race_speed_mean_5_mps": [16.4, 16.7],
                "venue": ["ST", "ST"],
                "zero_obs_col": [float("nan"), float("nan")],
                "str_catalog_col": ["A", "B"],
            })
            base_df.to_parquet(ds_path, index=False)
            (ds_dir / "manifest.json").write_text(json.dumps({
                "dataset_sha256": "a" * 64,
                "files": {"features.parquet": "a" * 64},
                "feature_catalog": {
                    "prior_win_rate": {"family": "registered_rich_history"},
                    "past_race_speed_mean_5_mps": {"family": "speed_history"},
                },
                "eligible_categorical_predictors": ["venue"],
                "predictor_catalog": {
                    "prior_win_rate": {
                        "eligible": True, "unit": "1", "dtype": "float64",
                        "temporal_scope": "pre_race", "target_tainted": False, "nonmissing": 2,
                    },
                    "past_race_speed_mean_5_mps": {
                        "eligible": True, "unit": "m/s", "dtype": "float64",
                        "temporal_scope": "pre_race", "target_tainted": False, "nonmissing": 2,
                    },
                    "zero_obs_col": {
                        "eligible": True, "unit": "1", "dtype": "float64",
                        "temporal_scope": "pre_race", "target_tainted": False, "nonmissing": 0,
                    },
                    "str_catalog_col": {
                        "eligible": True, "unit": "1", "dtype": "string",
                        "temporal_scope": "pre_race", "target_tainted": False, "nonmissing": 2,
                    },
                    "absent_from_frame_col": {
                        "eligible": True, "unit": "1", "dtype": "float64",
                        "temporal_scope": "pre_race", "target_tainted": False, "nonmissing": 2,
                    },
                },
            }))

            ctx_reg_base = ScientistToolContext(
                camp, dataset_path=ds_path, evidence_bundle=evidence, limits=limits,
            )

            # 3a. Legacy horse_rating excluded by DatasetRegistry manifest must be rejected (no base_allowed fallback)
            res_rating = ctx_reg_base.validate_proposal_draft(
                decision=make_base_draft(extra_numeric=["horse_rating"])
            )
            self.assertFalse(res_rating["valid"], res_rating)
            self.assertTrue(
                any("horse_rating" in e["message"] and "for the selected dataset" in e["message"]
                    for e in res_rating["errors"]),
                res_rating,
            )

            # 3b. Categorical / string dtype / nonmissing==0 / absent-in-frame catalog columns rejected in extra_numeric_features
            for bad_col in ("venue", "str_catalog_col", "zero_obs_col", "absent_from_frame_col"):
                with self.subTest(bad_col=bad_col):
                    res_bad = ctx_reg_base.validate_proposal_draft(
                        decision=make_base_draft(extra_numeric=[bad_col])
                    )
                    self.assertFalse(res_bad["valid"], res_bad)
                    self.assertTrue(
                        any(bad_col in e["message"] and e["path"][-1] == "extra_numeric_features"
                            for e in res_bad["errors"]),
                        res_bad,
                    )

            # 4a. Eligible catalog numeric predictor omitted from extra_numeric_features -> rejected with actionable hint
            res_missing_extra = ctx_reg_base.validate_proposal_draft(
                decision=make_base_draft(
                    extra_numeric=[],
                    transforms=[{"kind": "race_relative_center", "parameters": {"columns": ["past_race_speed_mean_5_mps"]}}],
                )
            )
            self.assertFalse(res_missing_extra["valid"], res_missing_extra)
            self.assertTrue(
                any(
                    "past_race_speed_mean_5_mps is in the dataset's predictor_catalog" in e["message"]
                    and "for the selected dataset" in e["message"]
                    and "for this dataset_ref" not in e["message"]
                    and "add 'past_race_speed_mean_5_mps' to recipe.extra_numeric_features" in e["message"]
                    for e in res_missing_extra["errors"]
                ),
                res_missing_extra,
            )

            # 4b. Eligible catalog numeric predictor declared in extra_numeric_features -> accepted!
            res_declared_extra = ctx_reg_base.validate_proposal_draft(
                decision=make_base_draft(
                    extra_numeric=["past_race_speed_mean_5_mps"],
                    transforms=[{"kind": "race_relative_center", "parameters": {"columns": ["past_race_speed_mean_5_mps"]}}],
                )
            )
            self.assertTrue(res_declared_extra["valid"], res_declared_extra)

            # 4c. pipeline_graph feature_view wording with dataset_ref=None uses 'for the selected dataset'
            res_graph = ctx_reg_base.validate_proposal_draft(
                decision=make_base_draft(
                    extra_numeric=[],
                    pipeline_graph={
                        "graph_id": "test-view-graph",
                        "output_node_id": "m1",
                        "primary_node_id": "m1",
                        "nodes": [
                            {
                                "node_id": "v1",
                                "kind": "feature_view",
                                "parameters": {"features": ["past_race_speed_mean_5_mps"]},
                                "output": {"kind": "feature_frame", "target": "features", "unit": "features"},
                            },
                            {
                                "node_id": "m1",
                                "kind": "estimator",
                                "inputs": ["v1"],
                                "parameters": {"model_kind": "boosted"},
                            },
                        ],
                    },
                )
            )
            self.assertFalse(res_graph["valid"], res_graph)
            self.assertTrue(
                any(
                    "past_race_speed_mean_5_mps" in e["message"]
                    and "for the selected dataset" in e["message"]
                    and "for this dataset_ref" not in e["message"]
                    and "extra_numeric_features" in e["message"]
                    for e in res_graph["errors"]
                ),
                res_graph,
            )


if __name__ == "__main__":
    unittest.main()
