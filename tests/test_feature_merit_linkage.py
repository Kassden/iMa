"""Tests for inline feature_definitions build linkage and paired baseline merit writeback."""
from __future__ import annotations

import json

from ima.feature_definitions import FeatureDefinition
from ima.feature_lifecycle import build_feature_candidate
from ima.research_controller import protocol_spec_parameters
from ima.research_executor import RecipeExecutionRequest, execute_recipe
from ima.research_store import ResearchLedger
from ima.research_lifecycle import link_feature_outcome
from ima.research_specs import PipelineRecipe
from tests.test_dataset_registry import DatasetRegistryTests


def test_inline_feature_definition_links_build_id_and_paired_baseline(tmp_path):
    reg_dir = tmp_path / "reg"
    reg_dir.mkdir()
    registry, parent = DatasetRegistryTests()._build_row_hash_fixture(reg_dir)
    parent_dir = registry.dataset_path(parent["dataset_id"])
    protocol = protocol_spec_parameters(json.loads((parent_dir / "protocol.json").read_text()))

    campaign_dir = tmp_path / "campaign"
    (campaign_dir / "trials").mkdir(parents=True)
    (campaign_dir / "feature-builds").mkdir(parents=True)
    ledger = ResearchLedger(campaign_dir / "ledger.sqlite")

    # 1. Execute and record a clean baseline trial on the parent dataset.
    base_recipe = PipelineRecipe.model_validate({
        "schema_version": 3,
        "feature_schema": "baseline-v1",
        "model": {"kind": "benter_conditional_logit", "parameters": {"l2": 1.0, "max_iter": 1000}},
        "blend": {"kind": "none"},
    })
    base_req = RecipeExecutionRequest(
        "attempt-base", "P0", 0, base_recipe,
        parent_dir / "features.parquet", campaign_dir / "trials" / "attempt-base", protocol,
    )
    base_res = execute_recipe(base_req)
    assert base_res.status == "completed", base_res.error
    rec = ledger.reserve_attempt("sig-base", {"program_id": "P0", "recipe": base_recipe.model_dump(mode="json")})
    ledger.complete_attempt(rec.attempt_id, base_res.serializable())

    # 2. Publish an inline feature candidate build (just as lifecycle_prepare does).
    definition = FeatureDefinition(
        name="carried_body_fraction",
        unit="1",
        input_refs=("actual_weight", "declared_weight"),
        expression_ast={
            "op": "divide",
            "args": [{"op": "ref", "ref": "actual_weight"}, {"op": "ref", "ref": "declared_weight"}],
        },
    )
    candidate = build_feature_candidate(
        parent_dir / "features.parquet", parent_dir / "manifest.json",
        registry.root, definitions=[definition],
    )
    inline_recipe = PipelineRecipe.model_validate({
        "schema_version": 3,
        "feature_schema": "baseline-v1",
        "feature_definitions": [definition.model_dump(mode="json")],
        "model": {"kind": "benter_conditional_logit", "parameters": {"l2": 1.0, "max_iter": 1000}},
        "blend": {"kind": "none"},
    })
    (campaign_dir / "feature-builds" / f"{inline_recipe.recipe_hash()}.json").write_text(
        json.dumps({"build_id": candidate["feature_build_id"], "dataset_id": candidate["dataset_id"]})
    )

    # 3. Execute inline trial pointing at the PARENT dataset path (the exact F04 scenario).
    inline_req = RecipeExecutionRequest(
        "attempt-inline", "P1", 0, inline_recipe,
        parent_dir / "features.parquet", campaign_dir / "trials" / "attempt-inline", protocol,
    )
    inline_res = execute_recipe(inline_req)
    assert inline_res.status == "completed", inline_res.error

    linked = link_feature_outcome(inline_req, inline_res)
    assert linked is not None
    assert inline_res.lineage["feature_build_id"] == candidate["feature_build_id"]
    assert linked["paired"] is True
    assert linked["baseline"]["attempt_id"] == rec.attempt_id
    assert inline_res.lineage["feature_outcome_paired"] is True
    assert inline_res.lineage["feature_baseline_attempt_id"] == rec.attempt_id
    assert isinstance(linked["improvement"], float)
