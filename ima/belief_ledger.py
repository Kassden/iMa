"""Compact, auto-updating scientific Belief Ledger for closed-loop self-learning."""
from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .research_diagnostics import load_trial_predictions, slice_champion_errors


def _read_json_safe(path: Path) -> Any:
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def _load_program_proposals(campaign_dir: Path) -> dict[str, dict[str, Any]]:
    path = campaign_dir / "search" / "programs.jsonl"
    if not path.is_file():
        return {}
    proposals: dict[str, dict[str, Any]] = {}
    try:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if isinstance(row, dict) and isinstance(row.get("program_id"), str) and isinstance(row.get("proposal"), dict):
                proposals[row["program_id"]] = row["proposal"]
    except (OSError, ValueError):
        return proposals
    return proposals


def _attempt_parents_and_axes(
    row: dict[str, Any],
    program_proposals: dict[str, dict[str, Any]],
) -> tuple[list[str], list[str]]:
    payload = row.get("payload") or {}
    recipe = payload.get("recipe") or {}
    program_id = payload.get("program_id")
    proposal = program_proposals.get(program_id, {}) if isinstance(program_id, str) else {}
    parents = (
        payload.get("parent_trial_ids")
        or proposal.get("parent_trial_ids")
        or recipe.get("parent_trial_ids")
        or ()
    )
    axes = (
        payload.get("changed_axes")
        or proposal.get("changed_axes")
        or ()
    )
    return (
        [str(p) for p in parents if isinstance(p, str)],
        [str(a) for a in axes if isinstance(a, str)],
    )


def _extract_fold_scores(row: dict[str, Any]) -> list[float]:
    result = row.get("result") or {}
    metrics = result.get("metrics") or {}
    folds = metrics.get("folds")
    if not isinstance(folds, list) or not folds:
        return []
    source = metrics.get("objective_source") or "model"
    scores: list[float] = []
    for fold in folds:
        if not isinstance(fold, dict):
            return []
        block = fold.get(source) if isinstance(fold.get(source), dict) else fold.get("model")
        value = block.get("race_log_loss") if isinstance(block, dict) else fold.get("objective")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            return []
        scores.append(float(value))
    return scores


def _per_race_log_loss(preds: pd.DataFrame, prob_col: str) -> pd.DataFrame | None:
    if preds is None or preds.empty or "race_id" not in preds.columns or prob_col not in preds.columns:
        return None
    target_col = "target_probability" if "target_probability" in preds.columns else "target_win"
    if target_col not in preds.columns:
        return None
    probs = pd.to_numeric(preds[prob_col], errors="coerce").to_numpy(dtype=float)
    targets = pd.to_numeric(preds[target_col], errors="coerce").to_numpy(dtype=float)
    if not np.isfinite(probs).all() or not np.isfinite(targets).all():
        return None
    losses = -targets * np.log(np.clip(probs, 1e-12, 1.0))
    work = pd.DataFrame({
        "fold_id": preds["fold_id"].astype(str) if "fold_id" in preds.columns else "all",
        "race_id": preds["race_id"].astype(str),
        "date": preds["date"].astype(str) if "date" in preds.columns else preds["race_id"].astype(str),
        "loss": losses,
    })
    return work.groupby(["fold_id", "race_id", "date"], as_index=False)["loss"].sum()


def _paired_meeting_stats(
    child_id: str,
    parent_id: str,
    campaign_dir: Path,
    source: str,
    preds_cache: dict[str, pd.DataFrame | None],
) -> dict[str, Any]:
    for aid in (child_id, parent_id):
        if aid not in preds_cache:
            preds_cache[aid] = load_trial_predictions(campaign_dir / "trials" / aid)
    child_df = preds_cache.get(child_id)
    parent_df = preds_cache.get(parent_id)
    if child_df is None or parent_df is None or child_df.empty or parent_df.empty:
        return {}
    prob_col = "selected_probability" if (
        source == "selected"
        and "selected_probability" in child_df.columns
        and "selected_probability" in parent_df.columns
    ) else "model_probability"
    child_races = _per_race_log_loss(child_df, prob_col)
    parent_races = _per_race_log_loss(parent_df, prob_col)
    if child_races is None or parent_races is None:
        return {}
    merged = child_races.merge(
        parent_races[["fold_id", "race_id", "loss"]],
        on=["fold_id", "race_id"],
        suffixes=("_child", "_parent"),
        how="inner",
    )
    if merged.empty:
        return {}
    merged["diff"] = merged["loss_child"] - merged["loss_parent"]
    meetings = merged.groupby("date", as_index=False).agg(
        race_count=("diff", "size"),
        diff_sum=("diff", "sum"),
    )
    m = len(meetings)
    total_races = int(meetings["race_count"].sum())
    if m < 2 or total_races <= 0:
        return {}
    mean_diff = float(meetings["diff_sum"].sum() / total_races)
    residuals = meetings["diff_sum"].to_numpy(dtype=float) - meetings["race_count"].to_numpy(dtype=float) * mean_diff
    variance = (m / (m - 1.0)) * float(np.sum(residuals ** 2)) / (total_races ** 2)
    se = math.sqrt(max(0.0, variance))
    result: dict[str, Any] = {
        "paired_meetings": int(m),
        "paired_meeting_se": round(se, 6),
    }
    if se > 1e-12:
        result["paired_z_score"] = round(mean_diff / se, 3)
    return result


def _paired_comparison(
    child_row: dict[str, Any],
    parent_row: dict[str, Any],
    campaign_dir: Path,
    preds_cache: dict[str, pd.DataFrame | None],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    child_folds = _extract_fold_scores(child_row)
    parent_folds = _extract_fold_scores(parent_row)
    if child_folds and len(child_folds) == len(parent_folds):
        deltas = [round(c - p, 6) for c, p in zip(child_folds, parent_folds)]
        out["folds_improved"] = sum(1 for d in deltas if d < -1e-9)
        out["n_folds"] = len(deltas)
        out["fold_deltas"] = deltas
    source = ((child_row.get("result") or {}).get("metrics") or {}).get("objective_source") or "model"
    stats = _paired_meeting_stats(
        str(child_row.get("attempt_id", "")),
        str(parent_row.get("attempt_id", "")),
        campaign_dir,
        source,
        preds_cache,
    )
    out.update(stats)
    return out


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
    completed_by_id = {r["attempt_id"]: r for r in completed}
    program_proposals = _load_program_proposals(campaign_dir)
    preds_cache: dict[str, pd.DataFrame | None] = {}

    champion = None
    champion_score = None
    champion_attempt_id = None
    champion_row = None
    if completed:
        best = completed[0]
        champion_row = best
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

    # Winning single-parent mutations for Screen -> Stack -> Prune combination.
    winning_single_mutations: list[dict[str, Any]] = []
    for row in completed:
        parents, changed_axes = _attempt_parents_and_axes(row, program_proposals)
        if len(parents) != 1 or parents[0] not in completed_by_id:
            continue
        parent_row = completed_by_id[parents[0]]
        child_obj = float((row.get("result") or {})["objective_value"])
        parent_obj = float((parent_row.get("result") or {})["objective_value"])
        if child_obj >= parent_obj:
            continue
        recipe = (row.get("payload") or {}).get("recipe") or {}
        comp = _paired_comparison(row, parent_row, campaign_dir, preds_cache)
        entry: dict[str, Any] = {
            "attempt_id": row["attempt_id"],
            "parent_attempt_id": parents[0],
            "model_kind": (recipe.get("model") or {}).get("kind"),
            "objective_value": round(child_obj, 6),
            "parent_objective_value": round(parent_obj, 6),
            "improvement": round(parent_obj - child_obj, 6),
            "changed_axes": changed_axes,
        }
        entry.update(comp)
        winning_single_mutations.append(entry)
    winning_single_mutations.sort(key=lambda item: (-item["improvement"], item["objective_value"]))
    winning_single_mutations = winning_single_mutations[:8]

    # Recent outcomes (newest last in ledger order -> reverse for recency).
    recent_outcomes = []
    for row in reversed(terminal[-max_recent:]):
        res = row.get("result") or {}
        lineage = res.get("lineage") or {}
        recipe = (row.get("payload") or {}).get("recipe") or {}
        score = res.get("objective_value")
        delta = round(float(score) - champion_score, 6) if (score is not None and champion_score is not None) else None
        parents, changed_axes = _attempt_parents_and_axes(row, program_proposals)
        item: dict[str, Any] = {
            "attempt_id": row.get("attempt_id"),
            "program_id": (row.get("payload") or {}).get("program_id"),
            "model_kind": (recipe.get("model") or {}).get("kind"),
            "status": row.get("status"),
            "objective_value": round(float(score), 6) if score is not None else None,
            "delta_vs_champion": delta,
            "feature_build_id": lineage.get("feature_build_id"),
            "paired": bool(lineage.get("feature_outcome_paired", False)),
            "paired_improvement": lineage.get("feature_paired_improvement"),
            "parent_trial_ids": parents,
            "changed_axes": changed_axes,
        }
        ref_row = None
        if len(parents) == 1 and parents[0] in completed_by_id:
            ref_row = completed_by_id[parents[0]]
        elif champion_row is not None and row.get("attempt_id") != champion_attempt_id and row.get("status") == "completed":
            ref_row = champion_row
        if ref_row is not None:
            item.update(_paired_comparison(row, ref_row, campaign_dir, preds_cache))
        recent_outcomes.append(item)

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
        preds = preds_cache.get(champion_attempt_id)
        if champion_attempt_id not in preds_cache:
            preds = load_trial_predictions(trial_dir)
            preds_cache[champion_attempt_id] = preds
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
        "winning_single_mutations": winning_single_mutations,
        "paired_feature_merit": paired_merit,
        "recent_outcomes": recent_outcomes,
        "falsified_hypotheses": falsified,
        "untested_timeouts": untested_timeouts[:10],
        "prep_scientific_errors": prep_scientific_errors[:10],
        "completed_attempt_ids": [r["attempt_id"] for r in completed[:50]],
    }

    # Enforce strict byte budget by progressively trimming verbose lists if needed.
    def _byte_size(obj: dict[str, Any]) -> int:
        return len(json.dumps(obj, separators=(",", ":"), default=str).encode("utf-8"))

    trim_plan = (
        ("completed_attempt_ids", 20),
        ("paired_feature_merit", 10),
        ("recent_outcomes", 6),
        ("winning_single_mutations", 5),
        ("untested_timeouts", 5),
        ("prep_scientific_errors", 5),
        ("falsified_hypotheses", 5),
        ("top_error_slices", 3),
        ("paired_feature_merit", 4),
        ("recent_outcomes", 3),
        ("winning_single_mutations", 3),
        ("completed_attempt_ids", 10),
        ("paired_feature_merit", 0),
        ("recent_outcomes", 1),
        ("winning_single_mutations", 1),
        ("completed_attempt_ids", 5),
        ("top_error_slices", 0),
        ("falsified_hypotheses", 0),
        ("untested_timeouts", 0),
        ("prep_scientific_errors", 0),
    )
    for key, limit in trim_plan:
        if _byte_size(ledger_obj) <= max_bytes:
            break
        if isinstance(ledger_obj.get(key), list) and len(ledger_obj[key]) > limit:
            ledger_obj[key] = ledger_obj[key][:limit]
    return ledger_obj


def refresh_belief_ledger(campaign_dir: Path, **kwargs) -> dict[str, Any]:
    """Compute and atomically persist campaign_dir/belief-ledger.json."""
    from .research_controller import _write_json_atomic
    ledger_obj = build_belief_ledger(campaign_dir, **kwargs)
    _write_json_atomic(Path(campaign_dir) / "belief-ledger.json", ledger_obj)
    return ledger_obj
