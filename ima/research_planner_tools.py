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

_NUMERIC_CATALOG_DTYPES = frozenset({
    "float16", "float32", "float64",
    "int8", "int16", "int32", "int64",
    "uint8", "uint16", "uint32", "uint64",
    "float", "int", "number",
})
_REGISTRY_CUTOFF_RULES = frozenset({
    "occurrence_and_availability_before_cutoff",
    "occurrence_and_availability_strictly_before_cutoff",
    "pre_race_or_previous_race_registered_formula",
    "available_at_strictly_before_race_cutoff",
})


def _catalog_entry_rejection_reason(
    entry: Any,
    *,
    is_verified_registry_manifest: bool,
) -> str | None:
    if not isinstance(entry, dict):
        return "invalid_metadata"
    if is_verified_registry_manifest and "temporal_scope" not in entry:
        if entry.get("cutoff_rule") not in _REGISTRY_CUTOFF_RULES:
            return "ineligible"
    if (
        not entry.get("eligible", True)
        or entry.get("target_tainted")
        or entry.get("temporal_scope") in {"current_outcome", "future"}
    ):
        return "ineligible"
    dtype = entry.get("dtype")
    if dtype is not None:
        if not isinstance(dtype, str) or dtype.strip().lower() not in _NUMERIC_CATALOG_DTYPES:
            return "categorical"
    if entry.get("nonmissing") == 0:
        return "no_observations"
    return None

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

    def _load_manifest(self, dataset_ref: str | None = None) -> dict[str, Any] | None:
        if dataset_ref:
            if self.registry_root is None:
                return None
            cand = self.registry_root / "datasets" / dataset_ref / "manifest.json"
            if cand.is_file():
                data = json.loads(cand.read_text())
                return data if isinstance(data, dict) else None
            return None
        if self.dataset_path is not None:
            resolved = self.dataset_path.resolve()
            for mf in (resolved.with_suffix(".manifest.json"), resolved.parent / "manifest.json"):
                if mf.is_file():
                    data = json.loads(mf.read_text())
                    return data if isinstance(data, dict) else None
        return None

    @staticmethod
    def _extract_catalog(manifest: dict[str, Any] | None) -> dict[str, Any] | None:
        if not isinstance(manifest, dict):
            return None
        for key in ("predictor_catalog", "eligible_predictors", "feature_catalog"):
            if key in manifest:
                raw = manifest[key]
                if isinstance(raw, list):
                    return {
                        row["name"]: row
                        for row in raw
                        if isinstance(row, dict) and isinstance(row.get("name"), str)
                    }
                if isinstance(raw, dict):
                    return raw
                return None
        return None

    @staticmethod
    def _is_registry_manifest(manifest: dict[str, Any] | None) -> bool:
        if not isinstance(manifest, dict) or "feature_catalog" not in manifest:
            return False
        if any(manifest.get(key) for key in ("dataset_hash", "dataset_sha256")):
            return True
        files = manifest.get("files")
        return isinstance(files, dict) and any(bool(v) for v in files.values())

    def _load_predictor_catalog(self, dataset_ref: str | None = None) -> dict[str, Any] | None:
        manifest = self._load_manifest(dataset_ref)
        if manifest is None:
            return None
        return self._extract_catalog(manifest) or {}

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
        from .research_targets import target_contract, validate_no_forbidden_label_features
        all_schema_numeric = set().union(*(s.numeric for s in FEATURE_SCHEMAS.values()))
        all_schema_categorical = set().union(*(s.categorical for s in FEATURE_SCHEMAS.values()))
        feature_profile = self.evidence_bundle.get("feature_profile") or {}
        unavail_by_window = feature_profile.get("unavailable_transform_columns_by_window")
        base_frame_loaded = False
        base_frame_cache: pd.DataFrame | None = None

        def _get_base_frame() -> pd.DataFrame | None:
            nonlocal base_frame_loaded, base_frame_cache
            if not base_frame_loaded:
                base_frame_loaded = True
                try:
                    base_frame_cache = self._load_features()
                except Exception:
                    base_frame_cache = None
            return base_frame_cache

        for idx, prog in enumerate(parsed.programs):
            recipe = prog.recipe
            if recipe.schema_version == 3 and recipe.model.kind == "catboost_classifier":
                errors.append({
                    "path": ["programs", idx, "recipe", "model", "kind"],
                    "message": (
                        "catboost_classifier is unsupported in schema_version=3 executor; "
                        "use lightgbm_race_softmax, boosted, benter_conditional_logit, gaussian_probit, logit, or a regressor pipeline_graph"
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
            ds_manifest_data: dict[str, Any] | None = None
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
                    loaded = json.loads(ds_manifest.read_text())
                    if isinstance(loaded, dict):
                        ds_manifest_data = loaded
                        ds_cat = self._extract_catalog(loaded) or {}
            active_manifest = ds_manifest_data if ds_cat is not None else (
                None if dataset_ref_missing else self._load_manifest(None)
            )
            pred_cat = ds_cat if ds_cat is not None else (
                None if dataset_ref_missing else self._extract_catalog(active_manifest)
            )
            is_verified_registry_manifest = (
                not dataset_ref_missing and self._is_registry_manifest(active_manifest)
            )
            is_registry_catalog = ds_cat is not None or is_verified_registry_manifest
            eligible_categorical = set(
                (active_manifest.get("eligible_categorical_predictors") or ())
                if isinstance(active_manifest, dict)
                else ()
            )
            dataset_scope = (
                f"for dataset_ref '{recipe.dataset_ref}'"
                if recipe.dataset_ref
                else "for the selected dataset"
            )
            contract = target_contract(recipe.target.kind, dict(recipe.target.parameters))
            invalid_extra: set[str] = set()
            extra_rejection_reasons: dict[str, str] = {}
            if recipe.extra_numeric_features and not dataset_ref_missing:
                base_frame = _get_base_frame() if recipe.dataset_ref is None else None
                missing_extra: list[str] = []
                categorical_extra: list[str] = []
                ineligible_extra: list[str] = []
                no_obs_extra: list[str] = []
                absent_in_frame_extra: list[str] = []
                for col in recipe.extra_numeric_features:
                    try:
                        validate_no_forbidden_label_features(contract, [col])
                    except ValueError:
                        ineligible_extra.append(col)
                        extra_rejection_reasons[col] = "ineligible"
                        continue
                    if col in all_schema_categorical or col in eligible_categorical:
                        categorical_extra.append(col)
                        extra_rejection_reasons[col] = "categorical"
                        continue
                    if is_registry_catalog:
                        if pred_cat is None or col not in pred_cat:
                            missing_extra.append(col)
                            extra_rejection_reasons[col] = "missing"
                            continue
                        reason = _catalog_entry_rejection_reason(
                            pred_cat[col],
                            is_verified_registry_manifest=is_verified_registry_manifest,
                        )
                        if reason == "categorical":
                            categorical_extra.append(col)
                            extra_rejection_reasons[col] = "categorical"
                            continue
                        if reason == "no_observations":
                            no_obs_extra.append(col)
                            extra_rejection_reasons[col] = "no_observations"
                            continue
                        if reason is not None:
                            ineligible_extra.append(col)
                            extra_rejection_reasons[col] = "ineligible"
                            continue
                    elif pred_cat is not None:
                        if col in pred_cat:
                            reason = _catalog_entry_rejection_reason(
                                pred_cat[col],
                                is_verified_registry_manifest=False,
                            )
                            if reason == "categorical":
                                categorical_extra.append(col)
                                extra_rejection_reasons[col] = "categorical"
                                continue
                            if reason == "no_observations":
                                no_obs_extra.append(col)
                                extra_rejection_reasons[col] = "no_observations"
                                continue
                            if reason is not None:
                                ineligible_extra.append(col)
                                extra_rejection_reasons[col] = "ineligible"
                                continue
                        elif col not in all_schema_numeric:
                            missing_extra.append(col)
                            extra_rejection_reasons[col] = "missing"
                            continue
                    else:
                        if col not in all_schema_numeric:
                            missing_extra.append(col)
                            extra_rejection_reasons[col] = "missing"
                            continue
                    if base_frame is not None:
                        if col not in base_frame.columns:
                            absent_in_frame_extra.append(col)
                            extra_rejection_reasons[col] = "absent_in_frame"
                            continue
                        series = base_frame[col]
                        if (
                            not pd.api.types.is_numeric_dtype(series)
                            or pd.api.types.is_bool_dtype(series)
                        ):
                            categorical_extra.append(col)
                            extra_rejection_reasons[col] = "categorical"
                            continue
                        if not pd.to_numeric(series, errors="coerce").notna().any():
                            no_obs_extra.append(col)
                            extra_rejection_reasons[col] = "no_observations"
                            continue
                if missing_extra:
                    invalid_extra.update(missing_extra)
                    catalog_label = (
                        f"verified predictor_catalog ({dataset_scope})"
                        if is_registry_catalog
                        else (
                            f"predictor_catalog or base numeric schemas ({dataset_scope})"
                            if pred_cat is not None
                            else "any numeric feature schema (no dataset predictor_catalog loaded)"
                        )
                    )
                    errors.append({
                        "path": ["programs", idx, "recipe", "extra_numeric_features"],
                        "message": f"Columns {missing_extra} not found in {catalog_label}",
                    })
                if categorical_extra:
                    invalid_extra.update(categorical_extra)
                    errors.append({
                        "path": ["programs", idx, "recipe", "extra_numeric_features"],
                        "message": (
                            f"Columns {categorical_extra} are categorical or non-numeric ({dataset_scope}) "
                            f"and cannot be used in extra_numeric_features"
                        ),
                    })
                if ineligible_extra:
                    invalid_extra.update(ineligible_extra)
                    errors.append({
                        "path": ["programs", idx, "recipe", "extra_numeric_features"],
                        "message": f"Columns {ineligible_extra} are ineligible or target-tainted ({dataset_scope})",
                    })
                if no_obs_extra:
                    invalid_extra.update(no_obs_extra)
                    errors.append({
                        "path": ["programs", idx, "recipe", "extra_numeric_features"],
                        "message": (
                            f"Columns {no_obs_extra} have no non-missing numeric observations ({dataset_scope}) "
                            f"and cannot be used in extra_numeric_features"
                        ),
                    })
                if absent_in_frame_extra:
                    invalid_extra.update(absent_in_frame_extra)
                    errors.append({
                        "path": ["programs", idx, "recipe", "extra_numeric_features"],
                        "message": f"Columns {absent_in_frame_extra} are absent from the dataset ({dataset_scope})",
                    })
            valid_extras = set(recipe.extra_numeric_features or ()) - invalid_extra
            defined_names: set[str] = set()
            defined_feature_ids: set[str] = set()
            if recipe.feature_definitions:
                schema_obj = FEATURE_SCHEMAS.get(recipe.feature_schema)
                available = set(schema_obj.numeric) if schema_obj is not None else set()
                available.update(valid_extras)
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
            effective_numeric = set(effective_schema.numeric) | valid_extras
            dropped_numeric = set(base_schema.numeric) - set(effective_schema.numeric)
            if isinstance(unavail_by_window, dict) and recipe.train_window in unavail_by_window:
                unavailable_cols = set(unavail_by_window[recipe.train_window] or ())
            else:
                unavailable_cols = set(feature_profile.get("unavailable_transform_columns") or ())

            def _describe_catalog_column_status(col: str) -> str | None:
                """Return 'eligible_numeric', or a specific rejection reason, or None if not in pred_cat."""
                if col in extra_rejection_reasons:
                    return extra_rejection_reasons[col]
                if not isinstance(pred_cat, dict) or col not in pred_cat:
                    return None
                try:
                    validate_no_forbidden_label_features(contract, [col])
                except ValueError:
                    return "ineligible"
                if col in all_schema_categorical or col in eligible_categorical:
                    return "categorical"
                reason = _catalog_entry_rejection_reason(
                    pred_cat[col],
                    is_verified_registry_manifest=is_verified_registry_manifest,
                )
                if reason is not None:
                    return reason
                if recipe.dataset_ref is None:
                    frame = _get_base_frame()
                    if frame is not None:
                        if col not in frame.columns:
                            return "absent_in_frame"
                        series = frame[col]
                        if not pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series):
                            return "categorical"
                        if not pd.to_numeric(series, errors="coerce").notna().any():
                            return "no_observations"
                return "eligible_numeric"

            for t_idx, transform in enumerate(recipe.transforms):
                for column in transform.parameters.get("columns", ()):
                    if recipe.feature_discovery and re.fullmatch(r"dfs_[a-f0-9]{24}", column):
                        continue
                    if column not in effective_numeric:
                        cat_status = _describe_catalog_column_status(column)
                        if column in defined_names or column in defined_feature_ids:
                            msg = (
                                f"{column} is defined in recipe.feature_definitions, not in the effective numeric "
                                f"feature schema for recipe.transforms; build it first via a feature_definitions "
                                f"proposal (dataset_build/feature_creation) and wait for its ready dataset_id "
                                f"(then declare it in recipe.extra_numeric_features), or use columns already in "
                                f"the effective numeric schema."
                            )
                        elif column in effective_schema.categorical or column in all_schema_categorical or cat_status == "categorical":
                            msg = (
                                f"{column} is a categorical or non-numeric column ({dataset_scope}), "
                                f"not in the effective numeric feature schema for recipe.transforms."
                            )
                        elif cat_status == "eligible_numeric":
                            msg = (
                                f"{column} is in the dataset's predictor_catalog ({dataset_scope}) "
                                f"but not in the effective numeric schema; add '{column}' to "
                                f"recipe.extra_numeric_features to use it in recipe.transforms "
                                f"(or use a column already in the base numeric schema)."
                            )
                        elif cat_status in {"ineligible", "invalid_metadata"}:
                            msg = (
                                f"{column} is ineligible, target-tainted, or non-pre-race in the "
                                f"predictor_catalog ({dataset_scope}) and cannot be used in recipe.transforms."
                            )
                        elif cat_status == "no_observations":
                            msg = (
                                f"{column} has no non-missing numeric observations ({dataset_scope}) "
                                f"and cannot be used in recipe.transforms."
                            )
                        elif cat_status == "absent_in_frame":
                            msg = (
                                f"{column} is absent from the dataset ({dataset_scope}) "
                                f"and cannot be used in recipe.transforms."
                            )
                        elif column in dropped_numeric:
                            msg = (
                                f"{column} is not in the effective numeric feature schema because its feature "
                                f"family was dropped via drop_feature_families={list(recipe.drop_feature_families)!r}."
                            )
                        else:
                            msg = (
                                f"{column} is not in the effective numeric feature schema for "
                                f"feature_schema={recipe.feature_schema!r} ({dataset_scope}; base numeric schema "
                                f"minus drop_feature_families plus valid recipe.extra_numeric_features); either "
                                f"build it first via a feature_definitions proposal (dataset_build/feature_creation) "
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
                            cat_status = _describe_catalog_column_status(column)
                            if cat_status == "eligible_numeric":
                                msg = (
                                    f"{column} is in the dataset's predictor_catalog ({dataset_scope}) "
                                    f"but not in the effective feature schema for feature_view node "
                                    f"{node.get('node_id')!r}; add '{column}' to recipe.extra_numeric_features "
                                    f"(or use columns already in the base schema)."
                                )
                            elif cat_status in {"ineligible", "invalid_metadata"}:
                                msg = (
                                    f"{column} is ineligible, target-tainted, or non-pre-race in the "
                                    f"predictor_catalog ({dataset_scope}) and cannot be used in feature_view node "
                                    f"{node.get('node_id')!r}."
                                )
                            elif cat_status == "categorical":
                                msg = (
                                    f"{column} is categorical or non-numeric ({dataset_scope}) and not in the "
                                    f"effective feature schema for feature_view node {node.get('node_id')!r}."
                                )
                            elif cat_status == "no_observations":
                                msg = (
                                    f"{column} has no non-missing numeric observations ({dataset_scope}) "
                                    f"for feature_view node {node.get('node_id')!r}."
                                )
                            else:
                                msg = (
                                    f"{column} is not in the effective feature schema ({dataset_scope}) "
                                    f"for feature_view node {node.get('node_id')!r}."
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
