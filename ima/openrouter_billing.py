"""Recover missing physical billing receipts without replaying inference."""

import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import httpx


ATTEMPT = re.compile(r"D[0-9]{6}-[0-9]{2,}\.json\Z")
GENERATION = re.compile(r"gen-[A-Za-z0-9_-]+\Z")


def _finalization_basis(data):
    if data.get("cancelled") is True:
        return "cancelled"
    reason = data.get("finish_reason")
    if isinstance(reason, str) and reason.strip():
        return "finish_reason"
    # Aborted upstream streams can be billed without a completion finish reason.
    # Require the final provider response to identify this exact upstream request.
    responses = data.get("provider_responses")
    upstream_id = data.get("upstream_id")
    if not isinstance(responses, list) or not responses or not isinstance(upstream_id, str) or not upstream_id:
        return None
    last = responses[-1]
    if not isinstance(last, dict) or last.get("id") != upstream_id:
        return None
    status = last.get("status")
    duration = data.get("generation_time")
    tokens = [data.get("native_tokens_" + name) for name in ("prompt", "completion")]
    try:
        valid_duration = (isinstance(duration, (int, float)) and not isinstance(duration, bool)
                          and math.isfinite(duration) and duration >= 0)
    except OverflowError:
        valid_duration = False
    if (isinstance(status, int) and not isinstance(status, bool) and 400 <= status <= 599
            and valid_duration
            and all(isinstance(value, int) and not isinstance(value, bool) and value >= 0 for value in tokens)):
        return "provider_terminal_error"
    return None


def billing_receipt(payload, generation_id, transport, revision):
    if not isinstance(payload, dict):
        raise ValueError("Malformed provider payload")
    data = payload.get("data", {})
    if not isinstance(data, dict) or data.get("id") != generation_id:
        raise ValueError("Generation identity mismatch")
    cost = data.get("total_cost")
    try:
        valid_cost = not isinstance(cost, bool) and isinstance(cost, (int, float)) and math.isfinite(cost) and cost >= 0
    except OverflowError:
        valid_cost = False
    if not valid_cost:
        raise ValueError("Authoritative charge is unavailable or invalid")
    finalization = _finalization_basis(data)
    if finalization is None:
        raise ValueError("Provider generation is not finalized")
    usage = {"cost": cost}
    for name in ("prompt", "completion"):
        value = data.get("native_tokens_" + name, data.get("tokens_" + name))
        if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
            usage[name + "_tokens"] = value
    if "prompt_tokens" in usage and "completion_tokens" in usage:
        usage["total_tokens"] = usage["prompt_tokens"] + usage["completion_tokens"]
    return {
        "response": {"id": generation_id, "model": data.get("model"), "usage": usage},
        "evidence_id": transport.get("evidence_id"),
        "received_at": datetime.now(timezone.utc).isoformat(),
        "billing_only": True,
        "billing_source": "openrouter_generation_api",
        "billing_finalization_basis": finalization,
        "recovery_revision": revision,
        "provider_generation": payload,
    }


def _publish(path, receipt):
    descriptor, temporary = tempfile.mkstemp(prefix=".billing-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(receipt, stream, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
            return True
        except FileExistsError:
            return False
    finally:
        os.unlink(temporary)


def reconcile(campaign, api_key, *, revision, max_requests=3, timeout=15, client=None):
    """Bounded GET-only recovery; original responses are never replaced."""
    campaign = Path(campaign)
    if campaign.is_symlink() or campaign.resolve() != campaign.absolute() or not campaign.is_dir():
        raise ValueError("Campaign must be a canonical directory")
    if not 1 <= max_requests <= 3 or not 0 < timeout <= 15:
        raise ValueError("Recovery bounds exceeded")
    calls, transports = campaign / "planner-calls", campaign / "planner-transport"
    supplements = campaign / "planner-billing-supplements"
    for directory in (calls, transports, supplements):
        if directory.is_symlink():
            raise ValueError("Receipt directories cannot be symlinks")
    calls.mkdir(exist_ok=True, mode=0o700)
    supplements.mkdir(exist_ok=True, mode=0o700)
    report = {"recovered": [], "supplemented": [], "skipped": [], "unresolved": [], "requests": 0}
    cursor = campaign / ".billing-recovery-cursor.json"
    if cursor.is_symlink():
        raise ValueError("Recovery cursor cannot be a symlink")
    paths = sorted(transports.glob("*.json"))
    # Reject duplicated physical identities even when one receipt already exists.
    owners = {}
    for path in paths:
        try:
            if path.is_symlink():
                continue
            item = json.loads(path.read_text())
            events = item.get("events", []) if isinstance(item, dict) else []
            if not isinstance(events, list):
                continue
            for event in events:
                identity = event.get("generation_id") if isinstance(event, dict) else None
                if isinstance(identity, str) and identity:
                    owners.setdefault(identity, set()).add(path.name)
        except (ValueError, OSError):
            pass
    for path in calls.glob("*.json"):
        try:
            if path.is_symlink():
                continue
            item = json.loads(path.read_text())
            response = item.get("response", {}) if isinstance(item, dict) else {}
            identity = response.get("id") if isinstance(response, dict) else None
            if isinstance(identity, str) and identity:
                owners.setdefault(identity, set()).add(path.name)
        except (ValueError, OSError):
            pass
    last = None
    if cursor.exists():
        state = json.loads(cursor.read_text())
        if not isinstance(state, dict) or not isinstance(state.get("last"), str):
            raise ValueError("Malformed recovery cursor")
        last = state["last"]
        paths = [p for p in paths if p.name > last] + [p for p in paths if p.name <= last]
    owned_client = client is None
    client = client or httpx.Client(timeout=timeout, follow_redirects=False)
    try:
        for path in paths:
            try:
                if path.is_symlink() or not ATTEMPT.fullmatch(path.name) or int(path.stem.split("-")[1]) < 1:
                    raise ValueError("Unsafe physical-attempt path")
                destination = calls / path.name
                supplement_dest = supplements / path.name
                is_supplement = False
                if destination.is_symlink() or supplement_dest.is_symlink():
                    raise ValueError("Receipt destination cannot be a symlink")
                if destination.exists():
                    existing = json.loads(destination.read_text())
                    existing_usage = existing.get("response", {}).get("usage", {}) if isinstance(existing, dict) else {}
                    existing_cost = existing_usage.get("cost") if isinstance(existing_usage, dict) else None
                    if existing_cost is not None or supplement_dest.exists():
                        report["skipped"].append(path.name)
                        continue
                    is_supplement = True
                transport = json.loads(path.read_text())
                if not isinstance(transport, dict):
                    raise ValueError("Malformed transport record")
                events = transport.get("events", [])
                if not isinstance(events, list) or any(not isinstance(event, dict) for event in events):
                    raise ValueError("Malformed transport events")
                identities = {event["generation_id"] for event in events if event.get("generation_id")}
                if not identities:
                    continue
                if len(identities) != 1:
                    raise ValueError("Ambiguous generation identity")
                # In-flight generation charges are not final; let the response observer finish.
                terminal_phase = events[-1].get("phase") if events else None
                if not is_supplement and terminal_phase != "request_failed":
                    continue
                if is_supplement and terminal_phase not in {"response_complete", "request_failed"}:
                    continue
                generation_id = identities.pop()
                if not isinstance(generation_id, str) or not GENERATION.fullmatch(generation_id):
                    raise ValueError("Unsafe generation identity")
                if len(owners.get(generation_id, set())) != 1:
                    raise ValueError("Generation is attached to multiple physical attempts")
                if report["requests"] >= max_requests:
                    break
                report["requests"] += 1
                last = path.name
                response = client.get(
                    "https://openrouter.ai/api/v1/generation",
                    params={"id": generation_id},
                    headers={"Authorization": "Bearer " + api_key},
                    timeout=timeout,
                )
                response.raise_for_status()
                receipt = billing_receipt(response.json(), generation_id, transport, revision)
                if json.loads(path.read_text()) != transport:
                    raise ValueError("Transport changed during reconciliation")
                target = supplement_dest if is_supplement else destination
                if is_supplement:
                    receipt["billing_supplement"] = True
                published = _publish(target, receipt)
                if is_supplement:
                    report["supplemented" if published else "skipped"].append(path.name)
                else:
                    report["recovered" if published else "skipped"].append(path.name)
            except (ValueError, OSError, httpx.HTTPError, TypeError, KeyError):
                # Do not log provider bodies, request headers or exception text containing credentials.
                report["unresolved"].append(path.name)
    finally:
        if owned_client:
            client.close()
        if last is not None:
            descriptor, temporary = tempfile.mkstemp(prefix=".billing-cursor-", dir=campaign)
            try:
                with os.fdopen(descriptor, "w") as stream:
                    json.dump({"last": last}, stream)
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, cursor)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    if report["unresolved"]:
        incident_path = campaign / "billing-incidents.json"
        if not incident_path.is_symlink():
            incident_payload = {
                "schema_version": 1,
                "updated_at": datetime.now(timezone.utc).isoformat(),
                "unresolved_attempts": sorted(report["unresolved"]),
                "action_required": "Verify provider billing status or write an explicit resolution receipt under planner-billing-resolutions/<decision_id>.json",
            }
            descriptor, temporary = tempfile.mkstemp(prefix=".billing-incident-", dir=campaign)
            try:
                with os.fdopen(descriptor, "w") as stream:
                    json.dump(incident_payload, stream, indent=2)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, incident_path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
    return report


def write_operator_resolution(campaign, decision_id, *, resolution_type, operator_note):
    """Record an explicit, auditable operator decision for an unrecoverable billing hold."""
    if resolution_type not in {"operator_accepted_unknown_cost", "confirmed_zero_charge"}:
        raise ValueError("Unsupported billing resolution_type")
    if not re.fullmatch(r"D[0-9]{6}\Z", str(decision_id)):
        raise ValueError("Invalid decision_id")
    campaign = Path(campaign)
    resolutions = campaign / "planner-billing-resolutions"
    resolutions.mkdir(exist_ok=True, mode=0o700)
    target = resolutions / f"{decision_id}.json"
    receipt = {
        "schema_version": 1,
        "decision_id": decision_id,
        "resolution_type": resolution_type,
        "operator_note": str(operator_note).strip(),
        "resolved_at": datetime.now(timezone.utc).isoformat(),
    }
    _publish(target, receipt)
    return receipt
