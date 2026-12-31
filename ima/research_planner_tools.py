"""Read-only diagnostic and preflight tools for the self-learning scientist orchestrator."""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pandas as pd

from .belief_ledger import build_belief_ledger
from .research_diagnostics import (
    SUPPORTED_SLICE_DIMENSIONS,
    inspect_feature_coverage,
    load_trial_predictions,
    slice_champion_errors,
)

SCIENTIST_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "get_belief_ledger",
            "description": (
                "Return the compact live Belief Ledger: current champion, champion-vs-market gap, "
                "top paired feature merit outcomes, recent trials, falsified hypotheses, and untested timeouts."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "slice_champion_errors",
            "description": (
                "Analyze where the current champion loses the most log-loss relative to the market "
                "on development folds only, grouped by a racing dimension."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "dimension": {
                        "type": "string",
                        "enum": ["all", *SUPPORTED_SLICE_DIMENSIONS],
                        "default": "all",
                    },
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 8},
                    "attempt_id": {
                        "type": "string",
                        "description": "Optional specific completed attempt_id; defaults to current champion.",
                    },
                },
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_trial_recipe",
            "description": (
                "Fetch the exact hydrated recipe, metrics, and lineage for any completed attempt_id "
                "in the current campaign so you can construct valid single-axis parent mutations."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "attempt_id": {"type": "string", "minLength": 1},
                },
                "required": ["attempt_id"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "inspect_feature_coverage",
            "description": (
                "Inspect non-null coverage, distinct counts, numeric summary stats, and active date range "
                "for candidate predictor columns on the development dataset."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "columns": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": 30,
                    },
                },
                "required": ["columns"],
                "additionalProperties": False,
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_feature_datasets",
            "description": (
                "List verified reusable feature-build datasets in the dataset registry (for recipe.dataset_ref "
                "+ recipe.extra_numeric_features), formula-eligible predictor columns with their physical units, "
                "and unit-checked NumericExpression AST FeatureDefinition examples."
            ),
            "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "validate_proposal_draft",
            "description": (
                "Run authoritative local preflight validation on a candidate PlannerDecision JSON draft "
                "before emitting your final response. Returns valid=true or exact actionable errors."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "decision": {"type": "object"},
                },
                "required": ["decision"],
                "additionalProperties": False,
            },
        },
    },
]


class ScientistToolContext:
    """Strictly read-only local tool execution context for the scientist orchestrator."""

    def __init__(
        self,
        campaign_dir: Path,
        *,
        dataset_path: Path | None = None,
        registry_root: Path | None = None,
        evidence_bundle: dict[str, Any] | None = None,
        limits: dict[str, int] | None = None,
        features_frame: pd.DataFrame | None = None,
    ) -> None:
        self.campaign_dir = Path(campaign_dir)
        self.dataset_path = Path(dataset_path) if dataset_path is not None else None
        self.registry_root = Path(registry_root) if registry_root is not None else None
        self.evidence_bundle = evidence_bundle or {}
        self.limits = limits or {}
        self._features_cache: pd.DataFrame | None = features_frame

    def _load_features(self) -> pd.DataFrame | None:
        if self._features_cache is not None:
            return self._features_cache
        if self.dataset_path is not None and self.dataset_path.is_file():
            self._features_cache = pd.read_parquet(self.dataset_path)
            return self._features_cache
        return None

    def _terminal_by_id(self) -> dict[str, dict[str, Any]]:
        ledger_path = self.campaign_dir / "ledger.sqlite"
        if not ledger_path.is_file():
            return {}
        from .research_store import ResearchLedger
        return {row["attempt_id"]: row for row in ResearchLedger(ledger_path).terminal_results()}

    def get_belief_ledger(self) -> dict[str, Any]:
        return build_belief_ledger(
            self.campaign_dir,
            dataset_path=self.dataset_path,
            registry_root=self.registry_root,
            features_frame=self._features_cache,
        )

    def slice_champion_errors(
        self,
        *,
        dimension: str = "all",
        top_k: int = 8,
        attempt_id: str | None = None,
    ) -> dict[str, Any]:
        target_id = attempt_id
        if not target_id:
            belief = self.get_belief_ledger()
            champ = belief.get("champion") or {}
            target_id = champ.get("attempt_id")
        if not target_id:
            return {"error": "No completed champion trial available yet"}
        preds = load_trial_predictions(self.campaign_dir / "trials" / target_id)
        if preds is None or preds.empty:
            return {"error": f"No saved dev-fold predictions found for attempt {target_id}"}
        return slice_champion_errors(
            preds,
            self._load_features(),
            dimension=dimension,
            top_k=int(top_k),
            min_races=3,
        )

    def get_trial_recipe(self, *, attempt_id: str) -> dict[str, Any]:
        rows = self._terminal_by_id()
        row = rows.get(attempt_id)
        if row is None:
            return {"error": f"Unknown attempt_id: {attempt_id}"}
        payload = row.get("payload") or {}
        result = row.get("result") or {}
        return {
            "attempt_id": attempt_id,
            "program_id": payload.get("program_id"),
            "status": row.get("status"),
            "objective_name": result.get("objective_name"),
            "objective_value": result.get("objective_value"),
            "recipe": payload.get("recipe"),
            "lineage": result.get("lineage"),
        }

    def _load_predictor_catalog(self, dataset_ref: str | None = None) -> dict[str, Any] | None:
        if dataset_ref and self.registry_root is not None:
            cand = self.registry_root / "datasets" / dataset_ref / "manifest.json"
            if cand.is_file():
                return (json.loads(cand.read_text()).get("predictor_catalog") or {})
        if self.dataset_path is not None:
            resolved = self.dataset_path.resolve()
            for mf in (resolved.with_suffix(".manifest.json"), resolved.parent / "manifest.json"):
                if mf.is_file():
                    return (json.loads(mf.read_text()).get("predictor_catalog") or {})
        return None

    def inspect_feature_coverage(self, *, columns: list[str]) -> dict[str, Any]:
        feats = self._load_features()
        if feats is None:
            return {"error": "No development dataset available"}
        cov = inspect_feature_coverage(feats, columns)
        catalog = self._load_predictor_catalog()
        if catalog and isinstance(cov.get("columns"), dict):
            from .feature_lifecycle import _numeric_metadata
            eligible_meta = _numeric_metadata(catalog)
            for col, info in cov["columns"].items():
                if isinstance(info, dict):
                    meta = eligible_meta.get(col)
                    raw_cat = catalog.get(col) if isinstance(catalog.get(col), dict) else {}
                    info["unit"] = meta.unit if meta is not None else raw_cat.get("unit")
                    info["formula_eligible"] = meta is not None
        return cov

    def list_feature_datasets(self) -> dict[str, Any]:
        builds: list[dict[str, Any]] = []
        if self.registry_root is not None and (self.registry_root / "feature-lifecycle").is_dir():
            from .feature_lifecycle import catalog as lifecycle_catalog
            snap = lifecycle_catalog(self.registry_root, limit=20)
            for row in snap.get("builds") or []:
                if row.get("status") != "ready" or not row.get("dataset_id"):
                    continue
                compact_defs = [
                    {
                        "name": d.get("name"),
                        "feature_id": d.get("feature_id"),
                        "unit": d.get("unit"),
                        "input_refs": d.get("input_refs"),
                    }
                    for d in (row.get("definitions") or [])
                    if isinstance(d, dict)
                ]
                builds.append({
                    "build_id": row.get("build_id"),
                    "dataset_id": row.get("dataset_id"),
                    "parent_dataset_id": row.get("parent_dataset_id"),
                    "feature_ids": row.get("feature_ids"),
                    "model_outcome_count": row.get("model_outcome_count", 0),
                    "definitions": compact_defs,
                })
                if len(builds) >= 10:
                    break
        pred_cat = self._load_predictor_catalog()
        eligible_units: dict[str, str] = {}
        examples: list[dict[str, Any]] = []
        if pred_cat:
            from .feature_lifecycle import _numeric_metadata, deterministic_candidate_definitions
            meta = _numeric_metadata(pred_cat)
            eligible_units = {k: v.unit for k, v in meta.items()}
            examples = [d.model_dump(mode="json") for d in deterministic_candidate_definitions(pred_cat, limit=3)]
        return {
            "verified_feature_builds": builds,
            "formula_eligible_column_units": eligible_units,
            "definition_examples": examples,
            "usage_notes": {
                "create_new_features": (
                    "Set recipe.schema_version=3, add FeatureDefinition objects to recipe.feature_definitions "
                    "(op in ref, constant, add, subtract, multiply, divide, negate, abs, log, sqrt, minimum, "
                    "maximum, power; matching unit dimensions), and include 'feature_creation' in changed_axes."
                ),
                "reuse_existing_build": (
                    "Set recipe.dataset_ref to a verified dataset_id above, pass its feature_ids in "
                    "recipe.extra_numeric_features, and include BOTH 'dataset_build' and 'feature_creation' "
                    "in changed_axes (proposal_audit requires 'dataset_build' when dataset_ref changes and "
                    "'feature_creation' for extra_numeric_features)."
                ),
            },
        }

    def validate_proposal_draft(self, *, decision: dict[str, Any]) -> dict[str, Any]:
        from pydantic import ValidationError
        from .research_expansion import PlannerDecision

        draft = dict(decision) if isinstance(decision, dict) else {}
        errors: list[dict[str, Any]] = []
        try:
            parsed = PlannerDecision.model_validate(draft)
        except ValidationError as exc:
            for err in exc.errors(include_input=False, include_url=False)[:12]:
                errors.append({"path": list(err["loc"]), "type": err["type"], "message": err["msg"][:500]})
            return {"valid": False, "errors": errors}

        expected_decision_id = self.evidence_bundle.get("decision_id")
        expected_evidence_id = self.evidence_bundle.get("evidence_id")
        if expected_decision_id and parsed.decision_id != expected_decision_id:
            errors.append({"path": ["decision_id"], "message": f"Expected {expected_decision_id}"})
        if expected_evidence_id and parsed.evidence_id != expected_evidence_id:
            errors.append({"path": ["evidence_id"], "message": f"Expected {expected_evidence_id}"})
        if expected_evidence_id:
            for idx, prog in enumerate(parsed.programs):
                if prog.evidence_ids != (expected_evidence_id,):
                    errors.append({
                        "path": ["programs", idx, "evidence_ids"],
                        "message": f"Must equal [{expected_evidence_id!r}]",
                    })
        trial_ceiling = self.limits.get("trial_ceiling")
        if trial_ceiling is not None and parsed.trial_budget > trial_ceiling:
            errors.append({"path": ["trial_budget"], "message": f"Exceeds trial_ceiling={trial_ceiling}"})
        max_new = self.limits.get("max_new_programs")
        if max_new is not None and len(parsed.programs) > max_new:
            errors.append({"path": ["programs"], "message": f"Exceeds max_new_programs={max_new}"})
        from .feature_sets import FEATURE_SCHEMAS, drop_feature_families
        feature_profile = self.evidence_bundle.get("feature_profile") or {}
        unavail_by_window = feature_profile.get("unavailable_transform_columns_by_window")
        for idx, prog in enumerate(parsed.programs):
            recipe = prog.recipe
            if recipe.schema_version == 3 and recipe.model.kind == "catboost_classifier":
                errors.append({
                    "path": ["programs", idx, "recipe", "model", "kind"],
                    "message": (
                        "catboost_classifier is unsupported in schema_version=3 executor; "
                        "use boosted, benter_conditional_logit, gaussian_probit, logit, or a regressor pipeline_graph"
                    ),
                })
            if recipe.schema_version == 3 and recipe.feature_discovery is not None:
                errors.append({
                    "path": ["programs", idx, "recipe", "feature_discovery"],
                    "message": (
                        "feature_discovery (Featuretools DFS) exceeds full-archive fold deadlines; set "
                        "feature_discovery=null and use fast vectorized recipe.feature_definitions (typed "
                        "NumericExpression AST with 'feature_creation' in changed_axes) or reuse a verified "
                        "dataset via recipe.dataset_ref + recipe.extra_numeric_features from list_feature_datasets "
                        "(with both 'dataset_build' and 'feature_creation' in changed_axes)"
                    ),
                })
            ds_cat: dict[str, Any] | None = None
            dataset_ref_missing = False
            if recipe.dataset_ref and self.registry_root is not None:
                ds_manifest = self.registry_root / "datasets" / recipe.dataset_ref / "manifest.json"
                if not ds_manifest.is_file():
                    dataset_ref_missing = True
                    errors.append({
                        "path": ["programs", idx, "recipe", "dataset_ref"],
                        "message": f"Unknown dataset_ref={recipe.dataset_ref!r}; call list_feature_datasets for verified dataset_ids",
                    })
                else:
                    ds_cat = json.loads(ds_manifest.read_text()).get("predictor_catalog") or {}
            pred_cat = ds_cat if ds_cat is not None else (
                None if dataset_ref_missing else self._load_predictor_catalog(recipe.dataset_ref)
            )
            invalid_extra: set[str] = set()
            if recipe.extra_numeric_features and not dataset_ref_missing:
                if ds_cat is not None:
                    missing_extra = [c for c in recipe.extra_numeric_features if c not in ds_cat]
                    if missing_extra:
                        invalid_extra.update(missing_extra)
                        errors.append({
                            "path": ["programs", idx, "recipe", "extra_numeric_features"],
                            "message": f"Columns {missing_extra} not found in dataset_ref={recipe.dataset_ref!r}",
                        })
                    ineligible_extra = [
                        c for c in recipe.extra_numeric_features
                        if c in ds_cat and isinstance(ds_cat[c], dict) and (
                            not ds_cat[c].get("eligible", True)
                            or ds_cat[c].get("target_tainted")
                            or ds_cat[c].get("temporal_scope") in {"current_outcome", "future"}
                        )
                    ]
                    if ineligible_extra:
                        invalid_extra.update(ineligible_extra)
                        errors.append({
                            "path": ["programs", idx, "recipe", "extra_numeric_features"],
                            "message": f"Columns {ineligible_extra} are ineligible or target-tainted in dataset_ref={recipe.dataset_ref!r}",
                        })
                elif pred_cat is not None:
                    base_allowed = set().union(*(s.features for s in FEATURE_SCHEMAS.values()))
                    missing_extra = [
                        c for c in recipe.extra_numeric_features
                        if c not in pred_cat and c not in base_allowed
                    ]
                    if missing_extra:
                        invalid_extra.update(missing_extra)
                        errors.append({
                            "path": ["programs", idx, "recipe", "extra_numeric_features"],
                            "message": f"Columns {missing_extra} not found in the dataset predictor catalog",
                        })
                    ineligible_extra = [
                        c for c in recipe.extra_numeric_features
                        if c in pred_cat and isinstance(pred_cat[c], dict) and (
                            not pred_cat[c].get("eligible", True)
                            or pred_cat[c].get("target_tainted")
                            or pred_cat[c].get("temporal_scope") in {"current_outcome", "future"}
                        )
                    ]
                    if ineligible_extra:
                        invalid_extra.update(ineligible_extra)
                        errors.append({
                            "path": ["programs", idx, "recipe", "extra_numeric_features"],
                            "message": f"Columns {ineligible_extra} are ineligible or target-tainted in the dataset predictor catalog",
                        })
            defined_names: set[str] = set()
            defined_feature_ids: set[str] = set()
            if recipe.feature_definitions:
                schema_obj = FEATURE_SCHEMAS.get(recipe.feature_schema)
                available = set(schema_obj.numeric) if schema_obj is not None else set()
                available.update(recipe.extra_numeric_features or ())
                eligible_meta = None
                if pred_cat is not None:
                    from .feature_lifecycle import _numeric_metadata
                    eligible_meta = dict(_numeric_metadata(pred_cat))
                    available.update(eligible_meta.keys())
                from .feature_definitions import FeatureDefinition, validate_definition
                from .feature_expressions import InputMetadata
                for d_idx, feat_def in enumerate(recipe.feature_definitions):
                    defn_obj: FeatureDefinition | None = None
                    try:
                        defn_obj = feat_def if isinstance(feat_def, FeatureDefinition) else FeatureDefinition.model_validate(feat_def)
                        defined_names.add(defn_obj.name)
                        defined_feature_ids.add(defn_obj.feature_id)
                    except Exception:
                        pass
                    refs = feat_def.get("input_refs", ()) if isinstance(feat_def, dict) else feat_def.input_refs
                    missing = [r for r in refs if r not in available]
                    if missing:
                        errors.append({
                            "path": ["programs", idx, "recipe", "feature_definitions", d_idx, "input_refs"],
                            "message": f"Inputs {missing} are not in feature_schema={recipe.feature_schema!r}, extra_numeric_features, or formula_eligible_column_units",
                        })
                    elif eligible_meta is not None:
                        try:
                            if defn_obj is None:
                                defn_obj = feat_def if isinstance(feat_def, FeatureDefinition) else FeatureDefinition.model_validate(feat_def)
                            ineligible = [r for r in defn_obj.input_refs if r not in eligible_meta]
                            if ineligible:
                                errors.append({
                                    "path": ["programs", idx, "recipe", "feature_definitions", d_idx, "input_refs"],
                                    "message": f"Inputs {ineligible} are categorical or ineligible for numeric AST formulas; call list_feature_datasets for formula_eligible_column_units",
                                })
                            else:
                                validate_definition(defn_obj, eligible_meta)
                                meta_entry = InputMetadata(unit=defn_obj.unit, dtype=defn_obj.dtype)
                                eligible_meta[defn_obj.name] = meta_entry
                                eligible_meta[defn_obj.feature_id] = meta_entry
                                available.add(defn_obj.feature_id)
                        except Exception as exc:
                            errors.append({
                                "path": ["programs", idx, "recipe", "feature_definitions", d_idx],
                                "message": f"Formula/unit validation failed: {exc}",
                            })
                    name = feat_def.get("name") if isinstance(feat_def, dict) else feat_def.name
                    if name:
                        available.add(name)
                        defined_names.add(name)
            base_schema = FEATURE_SCHEMAS[recipe.feature_schema]
            effective_schema = drop_feature_families(base_schema, recipe.drop_feature_families)
            valid_extras = set(recipe.extra_numeric_features or ()) - invalid_extra
            effective_numeric = set(effective_schema.numeric) | valid_extras
            dropped_numeric = set(base_schema.numeric) - set(effective_schema.numeric)
            if isinstance(unavail_by_window, dict) and recipe.train_window in unavail_by_window:
                unavailable_cols = set(unavail_by_window[recipe.train_window] or ())
            else:
                unavailable_cols = set(feature_profile.get("unavailable_transform_columns") or ())
            for t_idx, transform in enumerate(recipe.transforms):
                for column in transform.parameters.get("columns", ()):
                    if recipe.feature_discovery and re.fullmatch(r"dfs_[a-f0-9]{24}", column):
                        continue
                    if column not in effective_numeric:
                        cat_entry = pred_cat.get(column) if isinstance(pred_cat, dict) else None
                        is_ready_dfs = (
                            cat_entry is not None
                            and (
                                (isinstance(cat_entry, dict) and cat_entry.get("source_family") == "validated_formula")
                                or bool(re.fullmatch(r"dfs_[a-f0-9]{24}", column))
                            )
                        )
                        if column in defined_names or column in defined_feature_ids:
                            msg = (
                                f"{column} is defined in recipe.feature_definitions, not in the effective numeric "
                                f"feature schema for recipe.transforms; build it first via a feature_definitions "
                                f"proposal (dataset_build/feature_creation) and wait for its ready dataset_id "
                                f"(then declare it in recipe.extra_numeric_features), or use columns already in "
                                f"the effective numeric schema."
                            )
                        elif column in effective_schema.categorical:
                            msg = (
                                f"{column} is a categorical column in feature_schema={recipe.feature_schema!r}, "
                                f"not in the effective numeric feature schema for recipe.transforms."
                            )
                        elif is_ready_dfs:
                            source_desc = f"dataset_ref={recipe.dataset_ref!r}" if recipe.dataset_ref else "the current dataset"
                            msg = (
                                f"{column} is not in the effective numeric feature schema for this recipe; "
                                f"it exists in {source_desc}, so declare it in "
                                f"recipe.extra_numeric_features first, or use columns already in the effective "
                                f"numeric schema."
                            )
                        elif cat_entry is not None:
                            msg = (
                                f"{column} is a raw catalog predictor, not in the effective numeric feature schema "
                                f"for this dataset_ref; either build it first via a feature_definitions proposal "
                                f"(dataset_build/feature_creation) and wait for its ready dataset_id, or use "
                                f"columns from the effective numeric schema."
                            )
                        elif column in dropped_numeric:
                            msg = (
                                f"{column} is not in the effective numeric feature schema because its feature "
                                f"family was dropped via drop_feature_families={list(recipe.drop_feature_families)!r}."
                            )
                        else:
                            msg = (
                                f"{column} is not in the effective numeric feature schema for "
                                f"feature_schema={recipe.feature_schema!r} (base numeric schema minus "
                                f"drop_feature_families plus valid recipe.extra_numeric_features); either build "
                                f"it first via a feature_definitions proposal (dataset_build/feature_creation) "
                                f"and wait for its ready dataset_id, or use columns from the effective numeric schema."
                            )
                        errors.append({
                            "path": ["programs", idx, "recipe", "transforms", t_idx, "parameters", "columns"],
                            "message": msg,
                        })
                    elif column in unavailable_cols:
                        errors.append({
                            "path": ["programs", idx, "recipe", "transforms", t_idx, "parameters", "columns"],
                            "message": (
                                f"{column} has no numeric observations in a training fold "
                                f"(train_window={recipe.train_window!r}) and cannot be used in recipe.transforms."
                            ),
                        })
            if isinstance(recipe.pipeline_graph, dict):
                effective_all = set(effective_schema.features) | valid_extras | defined_feature_ids
                for n_idx, node in enumerate(recipe.pipeline_graph.get("nodes") or ()):
                    if not isinstance(node, dict) or node.get("kind") != "feature_view":
                        continue
                    params = node.get("parameters") or {}
                    view_cols = params.get("features")
                    if not isinstance(view_cols, (list, tuple)):
                        continue
                    for column in view_cols:
                        if column not in effective_all:
                            cat_entry = pred_cat.get(column) if isinstance(pred_cat, dict) else None
                            if cat_entry is not None:
                                msg = (
                                    f"{column} is a raw catalog predictor, not in the effective feature schema "
                                    f"for this dataset_ref; either build it first via a feature_definitions proposal "
                                    f"(dataset_build/feature_creation) and wait for its ready dataset_id, or use "
                                    f"columns from the effective schema."
                                )
                            else:
                                msg = (
                                    f"{column} is not in the effective feature schema for feature_view node "
                                    f"{node.get('node_id')!r}."
                                )
                            errors.append({
                                "path": ["programs", idx, "recipe", "pipeline_graph", "nodes", n_idx, "parameters", "features"],
                                "message": msg,
                            })
        discipline_path = self.campaign_dir / "experiment-discipline.json"
        if not errors:
            from copy import deepcopy
            from .experiment_discipline import attempt_rows, linked_outcome, proposal_signature, validate_decision
            try:
                snapshot = json.loads(discipline_path.read_text()) if discipline_path.is_file() else {"programs": []}
                historical_by_sig: dict[str, list[dict[str, Any]]] = {}
                for row in snapshot.get("programs") or []:
                    sig = row.get("signature")
                    if isinstance(sig, str) and sig:
                        historical_by_sig.setdefault(sig, []).append(row)
                for p_idx, prog in enumerate(parsed.programs):
                    sig = proposal_signature(prog)
                    for earlier in historical_by_sig.get(sig, []):
                        if (
                            earlier.get("proposal_id") == prog.proposal_id
                            and earlier.get("evidence_ids") == list(prog.evidence_ids)
                        ):
                            continue
                        errors.append({
                            "path": ["programs", p_idx],
                            "message": (
                                f"Recipe/search signature already exists in campaign history as program "
                                f"{earlier.get('program_id')} (status={earlier.get('status')}, "
                                f"counts={earlier.get('counts')}); re-proposing it deduplicates to 0 new trials. "
                                f"Extend an existing non-fixed program_id via extensions or mutate "
                                f"recipe.feature_definitions, recipe.dataset_ref + extra_numeric_features, "
                                f"transforms, calibration/blend parameters, or search_space."
                            ),
                        })
                        break
                if not errors:
                    enriched = deepcopy(self.evidence_bundle)
                    index = {
                        r["attempt_id"]: r
                        for r in enriched.get("completed_trial_index", [])
                        if isinstance(r, dict) and "attempt_id" in r
                    }
                    for row in attempt_rows(self.campaign_dir / "ledger.sqlite"):
                        if row["status"] == "completed":
                            outcome = linked_outcome(row)
                            recipe = row["payload"].get("recipe")
                            if recipe is not None:
                                outcome["recipe"] = recipe
                            else:
                                outcome["recipe_availability"] = "missing_in_legacy_ledger"
                            index[row["attempt_id"]] = outcome
                    enriched["completed_trial_index"] = list(index.values())
                    validate_decision(parsed, enriched, snapshot)
            except ValueError as exc:
                errors.append({"path": ["programs"], "message": str(exc)})
        if errors:
            return {"valid": False, "errors": errors}
        return {"valid": True, "program_count": len(parsed.programs), "trial_budget": parsed.trial_budget}

    def execute(self, name: str, arguments: dict[str, Any] | str | None) -> dict[str, Any]:
        if isinstance(arguments, str):
            try:
                args = json.loads(arguments) if arguments.strip() else {}
            except ValueError as exc:
                return {"error": f"Invalid JSON arguments: {exc}"}
        elif isinstance(arguments, dict):
            args = arguments
        else:
            args = {}
        try:
            if name == "get_belief_ledger":
                return self.get_belief_ledger()
            if name == "slice_champion_errors":
                return self.slice_champion_errors(
                    dimension=args.get("dimension", "all"),
                    top_k=args.get("top_k", 8),
                    attempt_id=args.get("attempt_id"),
                )
            if name == "get_trial_recipe":
                return self.get_trial_recipe(attempt_id=str(args["attempt_id"]))
            if name == "inspect_feature_coverage":
                return self.inspect_feature_coverage(columns=list(args.get("columns") or []))
            if name == "list_feature_datasets":
                return self.list_feature_datasets()
            if name == "validate_proposal_draft":
                return self.validate_proposal_draft(decision=args.get("decision") or {})
            return {"error": f"Unknown tool: {name}"}
        except Exception as exc:
            return {"error": f"{type(exc).__name__}: {exc}"}


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a read-only iMa scientist tool.")
    parser.add_argument("--campaign", required=True, help="Campaign directory path")
    parser.add_argument("--dataset", default=None, help="Optional development features.parquet path")
    parser.add_argument("--registry", default=None, help="Optional dataset registry root path")
    parser.add_argument("--tool", required=True, choices=[t["function"]["name"] for t in SCIENTIST_TOOL_SCHEMAS])
    parser.add_argument("--args", default="{}", help="JSON arguments for the tool")
    ns = parser.parse_args(argv)
    ctx = ScientistToolContext(
        Path(ns.campaign),
        dataset_path=Path(ns.dataset) if ns.dataset else None,
        registry_root=Path(ns.registry) if ns.registry else None,
    )
    out = ctx.execute(ns.tool, ns.args)
    print(json.dumps(out, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
