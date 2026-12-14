"""Compact, auto-updating scientific Belief Ledger for closed-loop self-learning."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from .research_diagnostics import load_trial_predictions, slice_champion_errors


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _load_paired_feature_merit(registry_root: Path | None, limit: int = 20) -> list[dict[str, Any]]:
    if registry_root is None:
        return []
    outcomes_dir = Path(registry_root) / "feature-lifecycle" / "outcomes"
    if not outcomes_dir.is_dir():
        return []
    rows = []
    for path in sorted(outcomes_dir.glob("*.json")):
        rec = _read_json_safe(path)
        if not isinstance(rec, dict):
            continue
        improvement = rec.get("improvement")
        paired = bool(rec.get("paired"))
        status = "unpaired_observation"
        if paired and isinstance(improvement, (int, float)):
            if improvement > 1e-4:
                status = "promising"
            elif improvement < -1e-4:
                status = "rejected"
            else:
                status = "neutral"
        rows.append({
            "build_id": rec.get("build_id"),
            "attempt_id": (rec.get("outcome") or {}).get("attempt_id"),
            "baseline_attempt_id": (rec.get("baseline") or {}).get("attempt_id"),
            "definition_ids": (rec.get("outcome") or {}).get("definition_ids", []),
            "paired": paired,
            "improvement": round(float(improvement), 6) if isinstance(improvement, (int, float)) else None,
            "score": (rec.get("outcome") or {}).get("score"),
            "status": status,
        })
    rows.sort(key=lambda r: (not r["paired"], -(r["improvement"] if r["improvement"] is not None else -1e9)))
    return rows[:limit]


def build_belief_ledger(
    campaign_dir: Path,
    *,
    dataset_path: Path | None = None,
    registry_root: Path | None = None,
    features_frame: pd.DataFrame | None = None,
    max_recent: int = 12,
    max_error_slices: int = 6,
    max_bytes: int = 24_576,
) -> dict[str, Any]:
    """Synthesize a compact, structured belief state from durable campaign evidence."""
    campaign_dir = Path(campaign_dir)
    ledger_path = campaign_dir / "ledger.sqlite"
    terminal: list[dict[str, Any]] = []
    if ledger_path.is_file():
        from .research_store import ResearchLedger
        terminal = ResearchLedger(ledger_path).terminal_results()

    completed = [r for r in terminal if r.get("status") == "completed" and (r.get("result") or {}).get("objective_value") is not None]
    completed.sort(key=lambda r: float((r.get("result") or {}).get("objective_value", float("inf"))))

    champion = None
    champion_score = None
    champion_attempt_id = None
    if completed:
        best = completed[0]
        res = best.get("result") or {}
        lineage = res.get("lineage") or {}
        recipe = (best.get("payload") or {}).get("recipe") or {}
        champion_score = float(res["objective_value"])
        champion_attempt_id = best["attempt_id"]
        champion = {
            "attempt_id": champion_attempt_id,
            "model_kind": (recipe.get("model") or {}).get("kind"),
            "target_kind": (recipe.get("target") or {}).get("kind"),
            "objective_name": res.get("objective_name"),
            "objective_value": round(champion_score, 6),
            "feature_schema": recipe.get("feature_schema"),
            "extra_numeric_features": list(recipe.get("extra_numeric_features") or ()),
            "has_graph": recipe.get("pipeline_graph") is not None,
            "protocol_hash": lineage.get("protocol_hash"),
            "evaluation_population_hash": lineage.get("evaluation_population_hash"),
        }

    # Recent outcomes (newest last in ledger order -> reverse for recency).
    recent_outcomes = []
    for row in reversed(terminal[-max_recent:]):
        res = row.get("result") or {}
        lineage = res.get("lineage") or {}
        recipe = (row.get("payload") or {}).get("recipe") or {}
        score = res.get("objective_value")
        delta = round(float(score) - champion_score, 6) if (score is not None and champion_score is not None) else None
        recent_outcomes.append({
            "attempt_id": row.get("attempt_id"),
            "program_id": (row.get("payload") or {}).get("program_id"),
            "model_kind": (recipe.get("model") or {}).get("kind"),
            "status": row.get("status"),
            "objective_value": round(float(score), 6) if score is not None else None,
            "delta_vs_champion": delta,
            "feature_build_id": lineage.get("feature_build_id"),
            "paired": bool(lineage.get("feature_outcome_paired", False)),
            "paired_improvement": lineage.get("feature_paired_improvement"),
            "parent_trial_ids": list(recipe.get("parent_trial_ids") or ()),
        })

    # Separate untested preparation timeouts from genuine scientific errors.
    fold_errors_raw = _read_json_safe(campaign_dir / "fold-dependency-errors.json") or {}
    untested_timeouts = []
    prep_scientific_errors = []
    for dep_id, entry in (fold_errors_raw.get("errors") or {}).items():
        if not isinstance(entry, dict):
            continue
        item = {
            "dependency": dep_id,
            "program_id": entry.get("program_id"),
            "failure_class": entry.get("failure_class", "unknown"),
            "error": str(entry.get("error", ""))[:200],
        }
        if entry.get("failure_class") == "untested_timeout":
            untested_timeouts.append(item)
        elif entry.get("scientific_failures", 0) > 0:
            prep_scientific_errors.append(item)

    # Hypothesis memory summary (falsified vs active).
    hypotheses_raw = _read_json_safe(campaign_dir / "hypotheses.json")
    falsified = []
    if isinstance(hypotheses_raw, list):
        for h in hypotheses_raw:
            if isinstance(h, dict) and h.get("status") in {"rejected", "falsified", "retired"}:
                falsified.append({
                    "hypothesis_id": h.get("hypothesis_id") or h.get("id"),
                    "summary": str(h.get("statement") or h.get("summary") or "")[:180],
                    "status": h.get("status"),
                })
        falsified = falsified[-10:]

    # Paired feature merit from FeatureLifecycle registry.
    paired_merit = _load_paired_feature_merit(registry_root)
    merit_by_attempt = {
        m["attempt_id"]: m for m in paired_merit if m.get("attempt_id")
    }
    for item in recent_outcomes:
        m = merit_by_attempt.get(item.get("attempt_id"))
        if m is not None:
            item["feature_build_id"] = item.get("feature_build_id") or m.get("build_id")
            item["paired"] = bool(item.get("paired") or m.get("paired"))
            if item.get("paired_improvement") is None:
                item["paired_improvement"] = m.get("improvement")

    completed_ids = {r["attempt_id"] for r in completed}
    linked_count = sum(
        1 for r in completed
        if ((r.get("result") or {}).get("lineage") or {}).get("feature_build_id")
        or r["attempt_id"] in merit_by_attempt
    )
    paired_count = sum(
        1 for r in completed
        if ((r.get("result") or {}).get("lineage") or {}).get("feature_outcome_paired")
        or (r["attempt_id"] in merit_by_attempt and merit_by_attempt[r["attempt_id"]].get("paired"))
    )
    # Keep campaign-local paired outcomes at the top of paired_feature_merit.
    paired_merit.sort(key=lambda m: (
        m.get("attempt_id") not in completed_ids,
        not m.get("paired"),
        -(m["improvement"] if isinstance(m.get("improvement"), (int, float)) else -1e9),
    ))

    # Champion residual error slices on dev folds.
    top_error_slices: list[dict[str, Any]] = []
    champion_gap_summary: dict[str, Any] = {}
    if champion_attempt_id:
        trial_dir = campaign_dir / "trials" / champion_attempt_id
        preds = load_trial_predictions(trial_dir)
        if preds is not None and not preds.empty:
            feat = features_frame
            if feat is None and dataset_path is not None and Path(dataset_path).is_file():
                try:
                    feat = pd.read_parquet(dataset_path)
                except Exception:
                    feat = None
            diag = slice_champion_errors(preds, feat, dimension="all", top_k=max_error_slices, min_races=3)
            top_error_slices = diag.get("slices", [])
            champion_gap_summary = diag.get("overall", {})

    ledger_obj: dict[str, Any] = {
        "schema_version": 2,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "counts": {
            "total_terminal": len(terminal),
            "completed": len(completed),
            "feature_linked_completed": linked_count,
            "paired_merit_completed": paired_count,
            "untested_timeouts": len(untested_timeouts),
        },
        "champion": champion,
        "champion_vs_market": champion_gap_summary,
        "top_error_slices": top_error_slices,
        "paired_feature_merit": paired_merit,
        "recent_outcomes": recent_outcomes,
        "falsified_hypotheses": falsified,
        "untested_timeouts": untested_timeouts[:10],
        "prep_scientific_errors": prep_scientific_errors[:10],
        "completed_attempt_ids": [r["attempt_id"] for r in completed[:50]],
    }

    # Enforce strict byte budget by trimming verbose lists if needed.
    encoded = json.dumps(ledger_obj, separators=(",", ":"), default=str).encode("utf-8")
    if len(encoded) > max_bytes:
        ledger_obj["recent_outcomes"] = ledger_obj["recent_outcomes"][:6]
        ledger_obj["paired_feature_merit"] = ledger_obj["paired_feature_merit"][:10]
        ledger_obj["completed_attempt_ids"] = ledger_obj["completed_attempt_ids"][:20]
    return ledger_obj


def refresh_belief_ledger(campaign_dir: Path, **kwargs) -> dict[str, Any]:
    """Compute and atomically persist campaign_dir/belief-ledger.json."""
    from .research_controller import _write_json_atomic
    ledger_obj = build_belief_ledger(campaign_dir, **kwargs)
    _write_json_atomic(Path(campaign_dir) / "belief-ledger.json", ledger_obj)
    return ledger_obj
