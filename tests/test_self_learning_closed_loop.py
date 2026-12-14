"""End-to-end closed-loop self-learning test (diagnosis -> feature -> paired merit -> belief update -> next cycle)."""
from __future__ import annotations

import json

from ima.belief_ledger import refresh_belief_ledger
from ima.feature_definitions import FeatureDefinition
from ima.feature_lifecycle import build_feature_candidate
from ima.research_controller import protocol_spec_parameters
from ima.research_executor import RecipeExecutionRequest, execute_recipe
from ima.research_health import write_semantic_health
from ima.research_lifecycle import link_feature_outcome
from ima.research_planner_tools import ScientistToolContext
from ima.research_specs import PipelineRecipe
from ima.research_store import ResearchLedger
from tests.test_dataset_registry import DatasetRegistryTests


def test_closed_self_learning_loop_two_cycles_with_feature_merit_and_rejection(tmp_path):
    reg_dir = tmp_path / "reg"
    reg_dir.mkdir()
    registry, parent = DatasetRegistryTests()._build_row_hash_fixture(reg_dir)
    parent_dir = registry.dataset_path(parent["dataset_id"])
    dataset_path = parent_dir / "features.parquet"
    protocol = protocol_spec_parameters(json.loads((parent_dir / "protocol.json").read_text()))

    campaign_dir = tmp_path / "campaign"
    (campaign_dir / "trials").mkdir(parents=True)
    (campaign_dir / "feature-builds").mkdir(parents=True)
    ledger = ResearchLedger(campaign_dir / "ledger.sqlite")

    # Cycle 0: Baseline champion fit on parent dataset.
    base_recipe = PipelineRecipe.model_validate({
        "schema_version": 3,
        "feature_schema": "baseline-v1",
        "model": {"kind": "benter_conditional_logit", "parameters": {"l2": 1.0, "max_iter": 1000}},
        "blend": {"kind": "none"},
    })
    rec0 = ledger.reserve_attempt("sig-c0", {"program_id": "P0_base", "recipe": base_recipe.model_dump(mode="json")})
    req0 = RecipeExecutionRequest(rec0.attempt_id, "P0_base", 0, base_recipe, dataset_path, campaign_dir / "trials" / rec0.attempt_id, protocol)
    res0 = execute_recipe(req0)
    assert res0.status == "completed", res0.error
    ledger.complete_attempt(rec0.attempt_id, res0.serializable())
    belief0 = refresh_belief_ledger(campaign_dir, dataset_path=dataset_path, registry_root=registry.root)
    assert belief0["champion"]["attempt_id"] == rec0.attempt_id

    # Scientist Cycle 1: Inspect belief ledger, error slices, parent recipe, and feature coverage via read-only tools.
    tools1 = ScientistToolContext(
        campaign_dir, dataset_path=dataset_path, registry_root=registry.root,
        evidence_bundle={"decision_id": "D000001", "evidence_id": "EV-1"},
        limits={"trial_ceiling": 4, "max_new_programs": 2},
    )
    diag1 = tools1.execute("slice_champion_errors", {"dimension": "all", "top_k": 5})
    assert diag1["total_races"] > 0
    parent_info = tools1.execute("get_trial_recipe", {"attempt_id": rec0.attempt_id})
    assert parent_info["recipe"]["model"]["kind"] == "benter_conditional_logit"
    cov = tools1.execute("inspect_feature_coverage", {"columns": ["actual_weight", "declared_weight"]})
    assert cov["columns"]["actual_weight"]["present"] is True

    # Scientist proposes a single-axis inline feature mutation on the intact champion and preflight-validates it.
    feat_def = FeatureDefinition(
        name="carried_body_fraction",
        unit="1",
        input_refs=("actual_weight", "declared_weight"),
        expression_ast={
            "op": "divide",
            "args": [{"op": "ref", "ref": "actual_weight"}, {"op": "ref", "ref": "declared_weight"}],
        },
    )
    inline_recipe = PipelineRecipe.model_validate({
        "schema_version": 3,
        "feature_schema": "baseline-v1",
        "feature_definitions": [feat_def.model_dump(mode="json")],
        "model": {"kind": "benter_conditional_logit", "parameters": {"l2": 1.0, "max_iter": 1000}},
        "blend": {"kind": "none"},
    })
    draft = {
        "decision_id": "D000001",
        "evidence_id": "EV-1",
        "trial_budget": 1,
        "unallocated_trials": 0,
        "review_reason": "Single-axis test of carried_body_fraction on intact champion.",
        "programs": [{
            "proposal_id": "P1_weight_ratio",
            "hypothesis": "Carried-to-body weight ratio improves win probability calibration.",
            "changed_axes": ["feature_creation"],
            "expected_observation": "Lower dev log loss vs intact baseline.",
            "falsification_rule": "Reject if paired delta >= 0.",
            "evidence_ids": ["EV-1"],
            "max_trials": 1,
            "fixed_parameters": True,
            "recipe": inline_recipe.model_dump(mode="json"),
        }],
    }
    check = tools1.execute("validate_proposal_draft", {"decision": draft})
    assert check["valid"] is True, check

    # Execute Cycle 1 trial with linked feature build + paired baseline outcome.
    candidate = build_feature_candidate(dataset_path, parent_dir / "manifest.json", registry.root, definitions=[feat_def])
    (campaign_dir / "feature-builds" / f"{inline_recipe.recipe_hash()}.json").write_text(
        json.dumps({"build_id": candidate["feature_build_id"], "dataset_id": candidate["dataset_id"]})
    )
    rec1 = ledger.reserve_attempt("sig-c1", {"program_id": "P1_weight_ratio", "recipe": inline_recipe.model_dump(mode="json")})
    req1 = RecipeExecutionRequest(rec1.attempt_id, "P1_weight_ratio", 0, inline_recipe, dataset_path, campaign_dir / "trials" / rec1.attempt_id, protocol)
    res1 = execute_recipe(req1)
    assert res1.status == "completed", res1.error
    linked = link_feature_outcome(req1, res1)
    assert linked is not None and linked["paired"] is True
    ledger.complete_attempt(rec1.attempt_id, res1.serializable())

    # Cycle 2: Belief Ledger & Semantic Health visibly reflect the newly tested paired feature merit!
    belief1 = refresh_belief_ledger(campaign_dir, dataset_path=dataset_path, registry_root=registry.root)
    assert belief1["counts"]["completed"] == 2
    assert belief1["counts"]["feature_linked_completed"] == 1
    assert belief1["counts"]["paired_merit_completed"] == 1
    assert len(belief1["paired_feature_merit"]) == 1
    assert belief1["paired_feature_merit"][0]["paired"] is True
    assert belief1["paired_feature_merit"][0]["baseline_attempt_id"] == rec0.attempt_id

    health = write_semantic_health(campaign_dir, status={"active_trials": 0, "pending_programs": 0})
    assert health["completed_fits"] == 2
    assert health["paired_merit_linkage_rate"] == 1.0
    assert health["healthy"] is True
