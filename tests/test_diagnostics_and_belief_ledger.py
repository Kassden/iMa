"""Tests for development-fold residual diagnostics and the compact Belief Ledger."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ima.belief_ledger import build_belief_ledger, refresh_belief_ledger
from ima.research_diagnostics import inspect_feature_coverage, slice_champion_errors
from ima.research_store import ResearchLedger


def _synthetic_predictions_and_features():
    rows_p = []
    rows_f = []
    for i in range(12):
        race_id = f"R{i:03d}"
        date = f"2025-01-{(i // 2) + 1:02d}"
        is_long_layoff = i < 6
        # On long-layoff races, champion is much worse than market (0.15 vs 0.60 on winner).
        # On fresh races, champion matches market (0.55 vs 0.55).
        p_model_win = 0.15 if is_long_layoff else 0.55
        p_mkt_win = 0.60 if is_long_layoff else 0.55
        rows_p.extend([
            {"race_id": race_id, "date": date, "race_no": 1, "horse_no": 1, "target_win": 1,
             "model_probability": p_model_win, "market_probability": p_mkt_win},
            {"race_id": race_id, "date": date, "race_no": 1, "horse_no": 2, "target_win": 0,
             "model_probability": 1.0 - p_model_win, "market_probability": 1.0 - p_mkt_win},
        ])
        rows_f.extend([
            {"race_id": race_id, "date": date, "horse_no": 1, "venue": "ST", "surface": "turf",
             "distance_band": "sprint", "race_class": 3, "field_size": 12, "draw": 2,
             "days_since_last_race": 210.0 if is_long_layoff else 21.0, "class_change": 0.0,
             "sparse_col": np.nan},
            {"race_id": race_id, "date": date, "horse_no": 2, "venue": "ST", "surface": "turf",
             "distance_band": "sprint", "race_class": 3, "field_size": 12, "draw": 8,
             "days_since_last_race": 21.0, "class_change": 0.0,
             "sparse_col": np.nan},
        ])
    return pd.DataFrame(rows_p), pd.DataFrame(rows_f)


class DiagnosticsAndBeliefLedgerTest(unittest.TestCase):
    def test_slice_champion_errors_identifies_worst_layoff_slice(self) -> None:
        preds, feats = _synthetic_predictions_and_features()
        report = slice_champion_errors(preds, feats, dimension="layoff_bucket", top_k=5, min_races=3)
        self.assertEqual(report["total_races"], 12)
        self.assertEqual(report["slices"][0]["slice"], ">183d")
        self.assertGreater(report["slices"][0]["gap_vs_market"], 1.0)
        self.assertAlmostEqual(report["slices"][1]["gap_vs_market"], 0.0, places=5)

    def test_inspect_feature_coverage_reports_missingness_and_dates(self) -> None:
        _, feats = _synthetic_predictions_and_features()
        cov = inspect_feature_coverage(feats, ["days_since_last_race", "sparse_col", "nonexistent"])
        self.assertEqual(cov["columns"]["days_since_last_race"]["coverage_rate"], 1.0)
        self.assertEqual(cov["columns"]["sparse_col"]["coverage_rate"], 0.0)
        self.assertFalse(cov["columns"]["nonexistent"]["present"])

    def test_belief_ledger_is_compact_and_separates_timeouts(self) -> None:
        preds, feats = _synthetic_predictions_and_features()
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp)
            ledger = ResearchLedger(campaign / "ledger.sqlite")
            rec = ledger.reserve_attempt("sig1", {"program_id": "P1", "recipe": {"model": {"kind": "boosted"}, "target": {"kind": "win_probability"}}})
            trial_dir = campaign / "trials" / rec.attempt_id
            trial_dir.mkdir(parents=True)
            preds.to_csv(trial_dir / "predictions.csv", index=False)
            ledger.complete_attempt(rec.attempt_id, {
                "status": "completed",
                "objective_name": "mean_race_log_loss",
                "objective_value": 2.15,
                "lineage": {"protocol_hash": "abc", "evaluation_population_hash": "def"},
            })
            (campaign / "fold-dependency-errors.json").write_text(json.dumps({
                "schema_version": 1,
                "errors": {
                    "dep-probit": {"program_id": "P6", "failure_class": "untested_timeout", "scientific_failures": 0, "error": "TimeoutError: deadline"}
                },
            }))

            belief = refresh_belief_ledger(campaign, features_frame=feats)
            self.assertTrue((campaign / "belief-ledger.json").is_file())
            self.assertEqual(belief["champion"]["attempt_id"], rec.attempt_id)
            self.assertEqual(belief["counts"]["untested_timeouts"], 1)
            self.assertEqual(len(belief["untested_timeouts"]), 1)
            self.assertEqual(len(belief["prep_scientific_errors"]), 0)
            self.assertTrue(any(s["slice"] == ">183d" for s in belief["top_error_slices"]))
            self.assertLess(len(json.dumps(belief).encode("utf-8")), 24_576)


if __name__ == "__main__":
    unittest.main()
