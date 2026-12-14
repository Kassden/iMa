"""Regression tests for calendar-window rolling features and market-history decoupling."""
from __future__ import annotations

import math
import unittest

import numpy as np
import pandas as pd

from ima.rich_features import _time_rolling_shift, prepare_rich_runner_dataset


def _base_race_rows(race_id: str, date: str, race_no: int, odds: tuple[float | None, float | None]) -> list[dict]:
    return [
        {
            "race_id": race_id,
            "date": date,
            "race_no": race_no,
            "horse_no": 1,
            "horse_id": "H1",
            "result": 1,
            "win_odds": odds[0],
            "draw": 1,
            "distance": 1200,
            "venue": "ST",
            "course": "TURF",
            "going": "G",
            "race_class": "Class 3",
            "jockey_id": "J1",
            "trainer_id": "T1",
            "horse_rating": 70,
            "horse_age": 4,
            "declared_weight": 1100,
            "actual_weight": 125,
            "finish_time": "1:09.50",
        },
        {
            "race_id": race_id,
            "date": date,
            "race_no": race_no,
            "horse_no": 2,
            "horse_id": "H2",
            "result": 2,
            "win_odds": odds[1],
            "draw": 2,
            "distance": 1200,
            "venue": "ST",
            "course": "TURF",
            "going": "G",
            "race_class": "Class 3",
            "jockey_id": "J2",
            "trainer_id": "T2",
            "horse_rating": 68,
            "horse_age": 4,
            "declared_weight": 1090,
            "actual_weight": 123,
            "finish_time": "1:09.80",
        },
    ]


class RichFeaturesWindowTest(unittest.TestCase):
    def test_long_layoff_does_not_leak_stale_183d_result(self) -> None:
        frame = pd.DataFrame([
            {"date": pd.Timestamp("2024-01-01"), "race_no": 1, "race_id": "R1", "horse_no": 1, "horse_id": "H1", "result": 6.0},
            # 374 days later: outside 183-day window -> must be NaN, NOT 6.0.
            {"date": pd.Timestamp("2025-01-09"), "race_no": 1, "race_id": "R2", "horse_no": 1, "horse_id": "H1", "result": 2.0},
            # 30 days after R2: inside 183-day window -> only R2 (2.0), NOT R1 (6.0).
            {"date": pd.Timestamp("2025-02-08"), "race_no": 1, "race_id": "R3", "horse_no": 1, "horse_id": "H1", "result": 4.0},
            # 183 days after R2 (exact inclusive boundary) and 153 days after R3 -> mean(2.0, 4.0) = 3.0.
            {"date": pd.Timestamp("2025-07-11"), "race_no": 1, "race_id": "R4", "horse_no": 1, "horse_id": "H1", "result": 1.0},
        ])
        out = _time_rolling_shift(frame, "result", 183, "mean", strict_before_meeting=True)
        self.assertTrue(math.isnan(out.iloc[0]))
        self.assertTrue(math.isnan(out.iloc[1]))
        self.assertAlmostEqual(out.iloc[2], 2.0)
        self.assertAlmostEqual(out.iloc[3], 3.0)

    def test_strict_before_meeting_excludes_same_day_rides(self) -> None:
        frame = pd.DataFrame([
            {"date": pd.Timestamp("2025-01-01"), "race_no": 1, "race_id": "R1", "horse_no": 1, "jockey_key": "J1", "result": 1.0},
            {"date": pd.Timestamp("2025-01-10"), "race_no": 1, "race_id": "R2", "horse_no": 1, "jockey_key": "J1", "result": 9.0},
            {"date": pd.Timestamp("2025-01-10"), "race_no": 2, "race_id": "R3", "horse_no": 1, "jockey_key": "J1", "result": 3.0},
        ])
        strict = _time_rolling_shift(frame, "result", 90, "mean", keys=("jockey_key",), strict_before_meeting=True)
        self.assertTrue(math.isnan(strict.iloc[0]))
        self.assertAlmostEqual(strict.iloc[1], 1.0)
        # Same-meeting Race 2 must NOT see Race 1's 9.0.
        self.assertAlmostEqual(strict.iloc[2], 1.0)

    def test_missing_odds_in_prior_race_does_not_erase_fundamental_history(self) -> None:
        rows = _base_race_rows("R1", "2025-01-01", 1, (np.nan, 3.0)) + _base_race_rows("R2", "2025-02-01", 1, (2.5, 4.0))
        prepared = prepare_rich_runner_dataset(pd.DataFrame(rows), strict_before_meeting=True)
        # R1 had missing odds so with require_complete_market=True only R2 is returned...
        self.assertEqual(set(prepared["race_id"]), {"R2"})
        # ...but both horses MUST retain their R1 start in prior_starts and avg_result_183d.
        h1 = prepared.loc[prepared["horse_id"] == "H1"].iloc[0]
        h2 = prepared.loc[prepared["horse_id"] == "H2"].iloc[0]
        self.assertEqual(h1["prior_starts"], 1.0)
        self.assertEqual(h2["prior_starts"], 1.0)
        self.assertAlmostEqual(h1["avg_result_183d"], 1.0)
        self.assertAlmostEqual(h2["avg_result_183d"], 2.0)

        # With require_complete_market=False, R1 is also retained with market_eligible=0.0.
        all_rows = prepare_rich_runner_dataset(pd.DataFrame(rows), strict_before_meeting=True, require_complete_market=False)
        self.assertEqual(set(all_rows["race_id"]), {"R1", "R2"})
        self.assertTrue((all_rows.loc[all_rows["race_id"] == "R1", "market_eligible"] == 0.0).all())
        self.assertTrue((all_rows.loc[all_rows["race_id"] == "R2", "market_eligible"] == 1.0).all())


if __name__ == "__main__":
    unittest.main()
