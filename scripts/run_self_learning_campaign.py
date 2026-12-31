"""Version-controlled production launcher for iMa self_learning_v2 campaigns.

Replaces untracked server-side monkey-patch drivers with a clean, source-pinned
entry point supporting both unattended OpenRouter scientist mode and
operator/agent-orchestrated external mode.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
from pathlib import Path
from typing import Any

from ima.optimizer import CampaignConfig
from ima.research_expansion import run_expansion_campaign
from ima.research_lifecycle import install_campaign_policy


DEFAULT_PROTOCOL = {
    "calibration_races": 500,
    "fold_selection": "latest",
    "max_folds": 3,
    "min_train_races": 9000,
    "score_races": 500,
    "whole_meeting_boundaries": True,
}


def verify_source_hashes(root: Path) -> str | None:
    """Verify SOURCE-HASHES.json if present and return its SHA256 digest."""
    manifest = root / "SOURCE-HASHES.json"
    if not manifest.is_file():
        return None
    raw = manifest.read_bytes()
    for name, expected in json.loads(raw).items():
        actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Source hash mismatch for {name}: expected {expected}, got {actual}")
    return hashlib.sha256(raw).hexdigest()


def verify_tailscale_route(host: str = "openrouter.ai", port: int = 443) -> None:
    """Ensure outbound provider traffic uses tailscale0 / table 52 on cortex-server."""
    for item in socket.getaddrinfo(host, port, socket.AF_INET, socket.SOCK_STREAM):
        route = subprocess.check_output(["ip", "-4", "route", "get", item[4][0]], text=True)
        if "dev tailscale0" not in route or "table 52" not in route:
            raise RuntimeError(f"Outbound route to {host} does not traverse tailscale0 table 52: {route.strip()}")


def load_openrouter_key_file(path: Path) -> str:
    keys = []
    for raw in path.read_text().splitlines():
        line = raw.strip().removeprefix("export ").strip()
        name, sep, value = line.partition("=")
        if sep and name == "OPENROUTER_API_KEY":
            keys.append(value.strip().strip("\"'"))
    if len(keys) != 1 or not keys[0]:
        raise RuntimeError(f"Expected exactly one OPENROUTER_API_KEY in {path}")
    return keys[0]


def ensure_immutable_protocol(protocol_path: Path, parameters: dict[str, Any]) -> Path:
    protocol_path.parent.mkdir(parents=True, exist_ok=True)
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        if existing != parameters:
            raise RuntimeError(f"Existing protocol at {protocol_path} differs from requested parameters")
    else:
        protocol_path.write_text(json.dumps(parameters, indent=2, sort_keys=True) + "\n")
    return protocol_path


def build_config(args: argparse.Namespace, protocol_path: Path) -> CampaignConfig:
    return CampaignConfig(
        campaign_dir=Path(args.campaign_dir).resolve(),
        policy="agentic",
        research_policy="self_learning_v2",
        planner_mode=args.planner_mode,
        model=args.model,
        service_tier=args.service_tier,
        provider_endpoint=args.provider_endpoint,
        planner_reasoning_effort=args.reasoning_effort,
        max_total_cost_usd=args.max_total_cost_usd if args.planner_mode == "openrouter" else None,
        max_output_tokens=args.max_output_tokens,
        planner_timeout_seconds=args.planner_timeout_seconds,
        max_trials=args.max_trials,
        proposal_batch_size=args.proposal_batch_size,
        max_concurrent_trials=args.max_concurrent_trials,
        cpu_thread_budget=args.cpu_thread_budget,
        ram_budget_gib=args.ram_budget_gib,
        memory_budget_gb_decimal=args.memory_budget_gb_decimal,
        host_reserve_cpu_threads=args.host_reserve_cpu_threads,
        host_reserve_ram_gib=args.host_reserve_ram_gib,
        max_new_programs_per_decision=args.max_new_programs_per_decision,
        max_pending_programs=args.max_pending_programs,
        max_inflight_programs=args.max_inflight_programs,
        max_active_preparations=args.max_active_preparations,
        queue_low_watermark=args.queue_low_watermark,
        planning_checkpoint_seconds=args.planning_checkpoint_seconds,
        replan_every_terminal_trials=args.replan_every_terminal_trials,
        max_consecutive_failed_trials=args.max_consecutive_failed_trials,
        timeout_minutes=args.timeout_minutes,
        dataset_path=Path(args.dataset).resolve(),
        protocol_path=protocol_path.resolve(),
        dataset_registry_path=Path(args.dataset_registry).resolve() if args.dataset_registry else None,
        official_snapshot_path=Path(args.official_snapshot).resolve() if args.official_snapshot else None,
        mlflow_tracking_uri=args.mlflow_uri,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an iMa self_learning_v2 campaign.")
    parser.add_argument("--campaign-dir", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--protocol-path", default=None)
    parser.add_argument("--dataset-registry", default=None)
    parser.add_argument("--official-snapshot", default=None)
    parser.add_argument("--mlflow-uri", default=None)
    parser.add_argument("--planner-mode", choices=["openrouter", "external", "fixture"], default="openrouter")
    parser.add_argument("--model", default="deepseek/deepseek-v4.1-flash")
    parser.add_argument("--service-tier", choices=("flex",), default=None)
    parser.add_argument("--provider-endpoint", default=None)
    parser.add_argument("--reasoning-effort", default="medium")
    parser.add_argument("--max-total-cost-usd", type=float, default=10.0)
    parser.add_argument("--max-output-tokens", type=int, default=16384)
    parser.add_argument("--planner-timeout-seconds", type=int, default=300)
    parser.add_argument("--max-trials", type=int, default=None)
    parser.add_argument("--proposal-batch-size", type=int, default=64)
    parser.add_argument("--max-concurrent-trials", type=int, default=26)
    parser.add_argument("--cpu-thread-budget", type=int, default=26)
    parser.add_argument("--ram-budget-gib", type=float, default=93.13225746154785)
    parser.add_argument("--memory-budget-gb-decimal", type=float, default=100.0)
    parser.add_argument("--host-reserve-cpu-threads", type=int, default=2)
    parser.add_argument("--host-reserve-ram-gib", type=float, default=8.0)
    parser.add_argument("--max-new-programs-per-decision", type=int, default=12)
    parser.add_argument("--max-pending-programs", type=int, default=64)
    parser.add_argument("--max-inflight-programs", type=int, default=24)
    parser.add_argument("--max-active-preparations", type=int, default=1)
    parser.add_argument("--queue-low-watermark", type=int, default=4)
    parser.add_argument("--planning-checkpoint-seconds", type=int, default=600)
    parser.add_argument("--replan-every-terminal-trials", type=int, default=16)
    parser.add_argument("--max-consecutive-failed-trials", type=int, default=8)
    parser.add_argument("--timeout-minutes", type=int, default=None)
    parser.add_argument("--openrouter-key-file", default=None)
    parser.add_argument("--require-tailscale", action="store_true")
    parser.add_argument("--release-root", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    release_root = Path(args.release_root).resolve() if args.release_root else Path(__file__).resolve().parent.parent
    release_sha256 = verify_source_hashes(release_root)
    if args.require_tailscale and args.planner_mode == "openrouter":
        verify_tailscale_route()
    if args.openrouter_key_file and args.planner_mode == "openrouter":
        os.environ["OPENROUTER_API_KEY"] = load_openrouter_key_file(Path(args.openrouter_key_file))
    protocol_path = Path(args.protocol_path) if args.protocol_path else Path(args.campaign_dir) / "protocol.json"
    ensure_immutable_protocol(protocol_path, DEFAULT_PROTOCOL)
    config = build_config(args, protocol_path)
    config.campaign_dir.mkdir(parents=True, exist_ok=True)
    install_campaign_policy(config.campaign_dir, release_sha256=release_sha256)
    started = time.monotonic()
    result = run_expansion_campaign(config)
    print(json.dumps({
        "mode": result.get("mode"),
        "ledger": result.get("ledger"),
        "elapsed_seconds": round(time.monotonic() - started, 2),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
