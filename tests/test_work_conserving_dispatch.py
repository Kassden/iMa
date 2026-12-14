"""Tests for work-conserving dispatch, disk-aware aging, and preparation timeout classification."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ima.optimizer import CampaignConfig
from ima.research_expansion import (
    _FoldDependencies,
    _enforce_lane_ratio,
    _lane,
    _needs_lane_refill,
)
from dataclasses import replace
from ima.research_resources import GIB, JobWorkload, estimate_job
from ima.research_scheduler import ResourceAdmission
from ima.research_specs import ModelSpec, PipelineRecipe, TargetSpec


def _experimental_program() -> SimpleNamespace:
    recipe = PipelineRecipe(
        model=ModelSpec(kind="boosted", parameters={"max_iter": 20}),
        target=TargetSpec(kind="win_probability"),
    )
    return SimpleNamespace(recipe=recipe)


class WorkConservingDispatchTest(unittest.TestCase):
    def test_self_learning_v2_removes_80_20_deadlock_at_39_reservations(self) -> None:
        # At 39 reservations, legacy _lane(39) demands "benter".
        self.assertEqual(_lane(39), "benter")
        programs = {"P3": _experimental_program(), "P31": _experimental_program()}
        capacity = {"P3": 11, "P31": 1}

        # Legacy expansion_v6 demands a benter lane refill and starves experimental programs.
        legacy_cfg = CampaignConfig(campaign_dir=Path("/tmp/legacy"), policy="agentic", research_policy="expansion_v6")
        self.assertTrue(_enforce_lane_ratio(legacy_cfg))
        self.assertTrue(_needs_lane_refill(capacity, programs, 39, enforce_lane_ratio=True))

        # self_learning_v2 removes the mandatory lane gate: no lane refill stall.
        v2_cfg = CampaignConfig(campaign_dir=Path("/tmp/v2"), policy="agentic", research_policy="self_learning_v2")
        self.assertFalse(_enforce_lane_ratio(v2_cfg))
        self.assertFalse(_needs_lane_refill(capacity, programs, 39, enforce_lane_ratio=False))

    def test_disk_impossible_aged_job_does_not_starve_feasible_backfill(self) -> None:
        pool = ResourceAdmission(max_jobs=4, cpu_threads=8, ram_gib=32.0, aging_seconds=10.0)
        pool.set_headroom(disk_available_bytes=100)
        base_work = JobWorkload(
            stage="fit", family="boosted", rows=1000, generated_features=10,
            selected_features=10, native_threads=1, implementation_revision="v1",
            dependency_versions={"sklearn": "test"},
        )
        huge_disk = replace(estimate_job(base_work, cold_private_bytes=GIB, margin=1), disk_bytes=200)
        small_job = replace(estimate_job(base_work, cold_private_bytes=GIB, margin=1), disk_bytes=10)
        pending = {"huge": huge_disk, "small": small_job}
        # Initial check: small job is chosen.
        first = pool.peek_feasible(pending, now=0.0)
        self.assertIsNotNone(first)
        self.assertEqual(first[0], "small")
        # After aging threshold passes with idle pool: huge job is impossible on disk,
        # so small job must STILL be admitted instead of returning None.
        second = pool.peek_feasible(pending, now=100.0)
        self.assertIsNotNone(second)
        self.assertEqual(second[0], "small")

    def test_preparation_timeout_is_classified_untested_not_scientific_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            state = _FoldDependencies(Path(tmp))
            state.failed("dep-probit", "P6", TimeoutError("Persisted attempt deadline expired"))
            entry = state.errors["dep-probit"]
            self.assertEqual(entry["failure_class"], "untested_timeout")
            self.assertEqual(entry["scientific_failures"], 0)
            self.assertEqual(entry["timeout_failures"], 1)
            self.assertFalse(entry["blocked"])
            self.assertFalse(entry["timeout_blocked"])

            # After 3 timeouts, circuit trips timeout_blocked (to stop blind retries)
            # while keeping scientific_failures == 0 so memory never treats it as falsified.
            state.failed("dep-probit", "P6", TimeoutError("Persisted attempt deadline expired"))
            state.failed("dep-probit", "P6", TimeoutError("Persisted attempt deadline expired"))
            entry = state.errors["dep-probit"]
            self.assertEqual(entry["scientific_failures"], 0)
            self.assertEqual(entry["timeout_failures"], 3)
            self.assertTrue(entry["timeout_blocked"])
            self.assertFalse(entry["blocked"])
            self.assertTrue(state.blocked("dep-probit"))


if __name__ == "__main__":
    unittest.main()
