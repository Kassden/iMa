"""Bounded HTTP delivery with early, credential-free transport receipts."""
from __future__ import annotations

import asyncio
import time
from collections.abc import Iterable, Mapping
from typing import Any


def classify_transport_attempt(events: Iterable[Mapping[str, Any]] | None) -> dict[str, str]:
    """Classify dispatch evidence, independently of success or reported billing.

    Returns classification and a bounded, credential-free reason. Only a
    complete, matched TCP failure (including DNS errors) proves an attempt unsent. TLS,
    exception names alone, and truncated receipts cannot authorize a retry.
    Persisted classification events are ignored so replay uses original evidence.
    """
    unknown = {"classification": "unknown", "reason": "incomplete_or_ambiguous_evidence"}
    if events is None or isinstance(events, (str, bytes, Mapping)):
        return unknown
    try:
        iterator = iter(events)
    except TypeError:
        return unknown

    events = list(iterator)
    phases = []
    incomplete = False
    for event in events:
        if not isinstance(event, Mapping) or not isinstance(event.get("phase"), str):
            incomplete = True
            continue
        phase = event["phase"]
        # Even a failed send may have transmitted bytes; later failures cannot
        # revoke this evidence (including a DNS failure on a subsequent retry).
        protocol, separator, operation = phase.partition(".")
        operation, _, state = operation.rpartition(".")
        if phase in {"response_headers", "response_complete"} or (
            separator and protocol in {"http11", "http2"}
            and operation in {"send_request_headers", "send_request_body",
                              "receive_response_headers", "receive_response_body"}
            and state in {"started", "complete", "failed"}
        ):
            return {"classification": "possibly_dispatched",
                    "reason": "http_send_or_response_observed"}
        if phase != "transport_classification":
            phases.append(phase)

    if incomplete or not phases or phases[0] != "request_started":
        return unknown
    if phases == ["request_started", "request.preflight_failed"] and len(events) == 2:
        required = ("producer", "preflight_version", "decision_id", "evidence_id", "preflight_nonce")
        first, last = events
        if (first.get("producer") == "planner_request_guard" and first.get("preflight_version") == 1
                and all(first.get(key) is not None and first.get(key) == last.get(key) for key in required)
                and all(isinstance(first.get(key), str) and first[key] for key in ("decision_id", "evidence_id", "preflight_nonce"))):
            return {"classification": "not_dispatched", "reason": "guarded_local_preflight_before_http"}
        return unknown
    if phases[-1] != "request_failed" or phases.count("request_started") != 1:
        return unknown
    if phases.count("request_failed") != 1:
        return unknown

    pending = set()
    failed = False
    for phase in phases[1:-1]:
        operation, separator, state = phase.rpartition(".")
        if operation == "connection.close" and state in {"started", "complete", "failed"}:
            continue
        if not separator or operation not in {"connection.resolve_dns", "connection.connect_tcp"}:
            return unknown
        if state == "started" and operation not in pending:
            pending.add(operation)
            failed = False
        elif state == "failed" and operation in pending:
            pending.remove(operation)
            failed = operation == "connection.connect_tcp"
        elif state == "complete" and operation == "connection.resolve_dns" and operation in pending:
            pending.remove(operation)
        else:
            return unknown
    if failed and not pending:
        return {"classification": "not_dispatched", "reason": "complete_pre_send_connect_failure"}
    return unknown


def classify_transport_attempts(
    attempts: Iterable[Iterable[Mapping[str, Any]]] | None,
) -> dict[str, str]:
    """Combine physical-attempt event lists; every attempt must be proven unsent.

    A sent or ambiguous sibling keeps the aggregate unknown. Empty/missing
    attempts remain unknown, including a missing receipt among unsent attempts.
    """
    unknown = {"classification": "unknown", "reason": "not_all_attempts_proven_unsent"}
    if attempts is None or isinstance(attempts, (str, bytes, Mapping)):
        return unknown
    try:
        iterator = iter(attempts)
    except TypeError:
        return unknown
    classifications = [classify_transport_attempt(events)["classification"] for events in iterator]
    if classifications and all(value == "not_dispatched" for value in classifications):
        return {"classification": "not_dispatched", "reason": "all_attempts_proven_unsent"}
    return unknown


def _sanitize_error_body(raw_bytes: bytes, limit: int = 2048) -> dict[str, Any]:
    """Return a bounded, credential-free summary of an HTTP 4xx/5xx body."""
    import json
    import re
    text = raw_bytes[:limit].decode("utf-8", errors="replace")
    text = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._-]+", r"\1[REDACTED]", text)
    text = re.sub(r"sk-or-[A-Za-z0-9_-]+", "[REDACTED]", text)
    parsed_code = None
    parsed_message = None
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            err = obj.get("error")
            if isinstance(err, dict):
                parsed_code = err.get("code")
                parsed_message = err.get("message")
            elif isinstance(err, str):
                parsed_message = err
    except ValueError:
        pass
    return {
        "error_code": parsed_code,
        "error_message": str(parsed_message)[:512] if parsed_message is not None else None,
        "body_excerpt": text[:512],
    }


def post_json_bounded(url: str, payload: dict[str, Any], config) -> dict[str, Any]:
    import httpx

    started = time.monotonic()
    observer = getattr(config, "transport_observer", None)
    events = []

    def emit(phase, **metadata):
        event = {"schema_version": 1, "phase": phase,
                 "elapsed_seconds": time.monotonic() - started, **metadata}
        events.append(event)
        if observer is not None:
            observer(dict(event))

    def finish(phase, **metadata):
        # Include the terminal marker for classification, while keeping legacy
        # observers' response_complete/request_failed event last in the stream.
        classification = classify_transport_attempt([*events, {"phase": phase}])
        emit("transport_classification", **classification)
        emit(phase, **metadata)

    async def trace(event, info):
        if event.endswith((".started", ".complete", ".failed")):
            failure = info.get("exception")
            emit(event, **({"exception_type": type(failure).__name__}
                           if failure is not None else {}))

    def _http_activity_observed() -> bool:
        for ev in events:
            ph = ev.get("phase", "")
            if ph in {"response_headers", "response_complete"} or ph.startswith(("http11.", "http2.")):
                return True
        return False

    def _response_headers_observed() -> bool:
        return any(ev.get("phase") in {"response_headers", "response_complete"} for ev in events)

    async def send():
        connect_timeout = min(float(config.timeout_seconds), 20.0)
        client_timeout = httpx.Timeout(config.timeout_seconds, connect=connect_timeout)
        max_attempts = 2 if float(config.timeout_seconds) >= 30.0 else 1
        async with asyncio.timeout(config.absolute_deadline_seconds):
            for attempt_idx in range(max_attempts):
                try:
                    async with httpx.AsyncClient(timeout=client_timeout) as client:
                        if attempt_idx == 0:
                            emit("request_started")
                        async with client.stream(
                            "POST", url, json=payload,
                            headers={"Authorization": f"Bearer {config.api_key}",
                                     "Content-Type": "application/json"},
                            extensions={"trace": trace},
                        ) as response:
                            # Save the generation identity before awaiting the full body.
                            emit("response_headers", status_code=response.status_code,
                                 generation_id=response.headers.get("x-generation-id"),
                                 request_id=response.headers.get("x-request-id"),
                                 retry_after=response.headers.get("retry-after"))
                            if response.status_code >= 400:
                                error_raw = await response.aread()
                                emit("response_error_body", status_code=response.status_code,
                                     **_sanitize_error_body(error_raw))
                            response.raise_for_status()
                            await response.aread()
                            result = response.json()
                            if not isinstance(result, dict):
                                raise ValueError("OpenRouter response must be a JSON object")
                            if config.response_observer:
                                config.response_observer(result)
                            return result
                except (httpx.ConnectError, httpx.ConnectTimeout) as exc:
                    remaining = float(config.absolute_deadline_seconds) - (time.monotonic() - started)
                    if attempt_idx + 1 < max_attempts and not _http_activity_observed() and remaining > 25.0:
                        continue
                    raise exc
                except (httpx.ReadError, httpx.RemoteProtocolError) as exc:
                    remaining = float(config.absolute_deadline_seconds) - (time.monotonic() - started)
                    if attempt_idx + 1 < max_attempts and not _response_headers_observed() and remaining > 35.0:
                        continue
                    raise exc

    try:
        result = asyncio.run(send())
    except Exception as exc:
        finish("request_failed", exception_type=type(exc).__name__)
        raise
    finish("response_complete")
    return result
