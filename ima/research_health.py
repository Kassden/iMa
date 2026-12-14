"""Semantic-progress health telemetry for autonomous self-learning campaigns."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def build_semantic_health(
    campaign_dir: Path,
    *,
    status: dict[str, Any] | None = None,
    last_completed_epoch: float | None = None,
    stall_alert_seconds: float = 3600.0,
) -> dict[str, Any]:
    """Build a semantic-progress health snapshot (tracks real learning progress, not just PID liveness)."""
    campaign_dir = Path(campaign_dir)
    now = time.time()
    belief_path = campaign_dir / "belief-ledger.json"
    belief = json.loads(belief_path.read_text()) if belief_path.is_file() else {}
    counts = belief.get("counts") or {}
    completed = int(counts.get("completed", 0))
    linked = int(counts.get("feature_linked_completed", 0))
    paired = int(counts.get("paired_merit_completed", 0))
    stalled_seconds = round(max(0.0, now - last_completed_epoch), 1) if last_completed_epoch is not None else None
    incidents_path = campaign_dir / "billing-incidents.json"
    unresolved_incidents = []
    if incidents_path.is_file():
        try:
            unresolved_incidents = list(json.loads(incidents_path.read_text()).get("unresolved_attempts") or [])
        except (OSError, ValueError):
            pass
    status = status or {}
    active_fits = int(status.get("active_trials", 0)) if isinstance(status.get("active_trials"), int) else len(status.get("active_trials") or ())
    alerts = []
    if stalled_seconds is not None and stalled_seconds > stall_alert_seconds and active_fits == 0:
        alerts.append(f"stalled_no_completed_fit_for_{int(stalled_seconds)}s")
    if status.get("planner_spend_unknown"):
        alerts.append("planner_spend_unknown_hold")
    if unresolved_incidents:
        alerts.append(f"unresolved_billing_incidents:{len(unresolved_incidents)}")
    return {
        "schema_version": 1,
        "updated_at_utc": datetime.now(timezone.utc).isoformat(),
        "completed_fits": completed,
        "feature_linked_fits": linked,
        "paired_merit_fits": paired,
        "paired_merit_linkage_rate": round(paired / linked, 4) if linked > 0 else None,
        "champion_attempt_id": (belief.get("champion") or {}).get("attempt_id"),
        "champion_score": (belief.get("champion") or {}).get("objective_value"),
        "active_fits": active_fits,
        "pending_programs": status.get("pending_programs"),
        "stalled_seconds": stalled_seconds,
        "planner_spend_unknown": bool(status.get("planner_spend_unknown", False)),
        "unresolved_billing_incidents": unresolved_incidents,
        "untested_timeouts": int(counts.get("untested_timeouts", 0)),
        "alerts": alerts,
        "healthy": len(alerts) == 0,
    }


def write_semantic_health(campaign_dir: Path, **kwargs) -> dict[str, Any]:
    from .research_controller import _write_json_atomic
    payload = build_semantic_health(campaign_dir, **kwargs)
    _write_json_atomic(Path(campaign_dir) / "health.json", payload)
    return payload
