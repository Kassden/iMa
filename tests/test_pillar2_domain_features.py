"""Comprehensive unit and adversarial anti-leakage tests for Pillar 2 HKJC domain features."""
from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ima.dataset_registry import DatasetRegistry, VERIFIED_PRERACE_RATING_COLUMNS
from ima.dataset_specs import DatasetRequest
from ima.feature_sets import (
    DOMAIN_V3_NUMERIC_FEATURES,
    FEATURE_SCHEMAS,
    NOTEBOOK_FEATURE_FAMILIES,
    NOTEBOOK_RICH_SCHEMA,
    NOTEBOOK_RICH_V3_SCHEMA,
    NOTEBOOK_V3_FEATURE_FAMILIES,
    feature_families_for_schema,
    validate_feature_contract,
)
from ima.historical_events import (
    FAMILY_WINDOWS,
    build_event_features,
    classify_steward_incident,
)
from ima.rich_features import (
    enrich_domain_features_from_frame,
    parse_hkjc_gear,
    prepare_rich_runner_dataset,
)

HORSES = ("HK_2020_A001", "HK_2020_A002", "HK_2020_A003", "HK_2020_A004")
OFFICIAL_URL = "https://racing.hkjc.com/en-us/local/information/localresults"


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rich_multi_race_frame() -> pd.DataFrame:
    """Deterministic 8-race synthetic HKJC corpus with ratings, gear, running positions, and mixed surfaces."""
    courses = [
        'TURF - "A" Course',
        'TURF - "A" Course',
        'TURF - "C+3" Course',
        'ALL WEATHER TRACK',
        'TURF - "A" Course',
        'TURF - "C+3" Course',
        'TURF - "A" Course',
        'ALL WEATHER TRACK',
    ]
    gear_schedule = {
        HORSES[0]: ["--", "B1", "B/TT1", "B-/TT", "B2/CP1/TT", "B/CP/TT", "XB", "B/XB"],
        HORSES[1]: ["XB", "XB", "V1", "V/TT", "V", "TT", None, "--"],
        HORSES[2]: ["TT", "TT", "CP1/TT", "CP/TT", "B1/TT", "B/TT", "B-/TT", "NONE"],
        HORSES[3]: ["--", "--", "H/SR", "H/SR", "TT1", "TT", "B1", "B"],
    }
    # Distinct running styles: A001 front-runner (sec1=1), A002 stalker (sec1=2),
    # A003 mid (sec1=3), A004 closer (sec1=4, finishes strong).
    run_pos = {
        HORSES[0]: ["1 1 1", "1 1 2", "1 2 3", "1 1 1", "1 1 2", "1 2 2", "1 1 1", "1 1 2"],
        HORSES[1]: ["2 2 2", "2 2 1", "2 1 2", "2 2 3", "2 2 1", "2 1 3", "2 2 2", "2 2 1"],
        HORSES[2]: ["3 3 3", "3 3 4", "3 3 4", "3 3 4", "3 3 4", "3 3 4", "3 3 4", "3 3 4"],
        HORSES[3]: ["4 4 4", "4 3 3", "4 4 1", "4 4 2", "4 4 3", "4 4 1", "4 4 3", "4 4 3"],
    }
    winners = [HORSES[0], HORSES[1], HORSES[3], HORSES[0], HORSES[1], HORSES[3], HORSES[0], HORSES[1]]
    rows = []
    dates = pd.date_range("2024-01-01", periods=8, freq="7D")
    for idx, day in enumerate(dates):
        win_horse = winners[idx]
        # Assign jockeys so J_TOP wins often (rides winner in early races), J_WEAK rarely wins.
        jockey_map = {
            HORSES[0]: "J_TOP" if idx % 2 == 0 else "J_WEAK",
            HORSES[1]: "J_MID",
            HORSES[2]: "J_WEAK" if idx < 4 else "J_TOP",
            HORSES[3]: "J_TOP" if idx in (2, 5) else "J_MID",
        }
        trainer_map = {
            HORSES[0]: "T_ALPHA",
            HORSES[1]: "T_BETA",
            HORSES[2]: "T_GAMMA",
            HORSES[3]: "T_ALPHA",
        }
        other_order = [h for h in HORSES if h != win_horse]
        finish_order = [win_horse, *other_order]
        for h_no, horse in enumerate(HORSES, start=1):
            fin = finish_order.index(horse) + 1
            rows.append({
                "date": day.strftime("%Y-%m-%d"),
                "race_id": f"r{idx + 1}",
                "race_no": 1,
                "horse_id": horse,
                "horse_no": h_no,
                "result": fin,
                "distance": 1200 if idx % 2 == 0 else 1600,
                "venue": "ST",
                "course": courses[idx],
                "going": "GOOD",
                "race_class": "Class 3",
                "win_odds": 2.0 + fin,
                "finish_time": f"1:09.{10 + fin * 15:02d}",
                "lengths_behind": "---" if fin == 1 else f"{fin - 1}",
                "running_position": run_pos[horse][idx],
                "actual_weight": 120 + h_no,
                "declared_weight": 1050 + 10 * h_no,
                "draw": h_no if idx % 2 == 0 else (5 - h_no),
                "horse_rating": 60 + 5 * h_no + idx,
                "gear": gear_schedule[horse][idx],
                "jockey_id": jockey_map[horse],
                "trainer_id": trainer_map[horse],
                "source": "official:hkjc-results",
                "source_url": OFFICIAL_URL,
                "source_body_hash": hashlib.sha256(f"pillar2-race-{idx + 1}".encode()).hexdigest(),
            })
    return pd.DataFrame(rows)


def _sectional_event(
    event_id: str,
    horse_id: str,
    event_date: str,
    splits: list[dict],
    *,
    published_at: str | None = None,
    publication_verified: bool = False,
    first_seen_at: str | None = None,
) -> dict:
    payload = {
        "event_id": event_id,
        "family": "sectionals",
        "horse_id": horse_id,
        "event_date": event_date,
        "source_url": "https://racing.hkjc.com/en-us/local/information/displaysectionaltime",
        "source_body_hash": hashlib.sha256(event_id.encode()).hexdigest(),
        "values": {"splits": splits},
    }
    if published_at is not None:
        payload["published_at"] = published_at
        payload["publication_verified"] = publication_verified
    if first_seen_at is not None:
        payload["first_seen_at"] = first_seen_at
    return payload


def _incident_event(
    event_id: str,
    horse_id: str,
    event_date: str,
    details: str,
    *,
    published_at: str | None = None,
    publication_verified: bool = False,
    first_seen_at: str | None = None,
) -> dict:
    payload = {
        "event_id": event_id,
        "family": "incidents",
        "horse_id": horse_id,
        "event_date": event_date,
        "source_url": OFFICIAL_URL,
        "source_body_hash": hashlib.sha256(event_id.encode()).hexdigest(),
        "values": {"details": details},
    }
    if published_at is not None:
        payload["published_at"] = published_at
        payload["publication_verified"] = publication_verified
    if first_seen_at is not None:
        payload["first_seen_at"] = first_seen_at
    return payload


class Pillar2SchemaAndGearTests(unittest.TestCase):
    def test_notebook_rich_v2_preserved_and_v3_contract_valid(self) -> None:
        validate_feature_contract()
        self.assertIn("notebook-rich-v2", FEATURE_SCHEMAS)
        self.assertIn("notebook-rich-v3", FEATURE_SCHEMAS)
        v2 = FEATURE_SCHEMAS["notebook-rich-v2"]
        v3 = FEATURE_SCHEMAS["notebook-rich-v3"]
        self.assertEqual(v2, NOTEBOOK_RICH_SCHEMA)
        self.assertEqual(v3, NOTEBOOK_RICH_V3_SCHEMA)
        # No Pillar 2 v3-only columns leak into sealed notebook-rich-v2.
        self.assertFalse(set(DOMAIN_V3_NUMERIC_FEATURES) & set(v2.features))
        # v3 is a strict superset of v2 with exact family partition.
        self.assertEqual(v3.numeric[: len(v2.numeric)], v2.numeric)
        self.assertEqual(v3.numeric[len(v2.numeric) :], DOMAIN_V3_NUMERIC_FEATURES)
        self.assertEqual(v3.categorical, v2.categorical)
        self.assertEqual(feature_families_for_schema("notebook-rich-v2"), dict(NOTEBOOK_FEATURE_FAMILIES))
        self.assertEqual(feature_families_for_schema("notebook-rich-v3"), dict(NOTEBOOK_V3_FEATURE_FAMILIES))

    def test_hkjc_gear_parser_handles_codes_suffixes_and_xb_non_blinker(self) -> None:
        self.assertIsNone(parse_hkjc_gear(None))
        self.assertIsNone(parse_hkjc_gear("UNKNOWN"))
        self.assertEqual(parse_hkjc_gear("--"), (frozenset(), frozenset(), frozenset(), frozenset()))
        self.assertEqual(parse_hkjc_gear(""), (frozenset(), frozenset(), frozenset(), frozenset()))

        active, ft, reapp, rem = parse_hkjc_gear("B1/TT")
        self.assertEqual(active, frozenset({"B", "TT"}))
        self.assertEqual(ft, frozenset({"B"}))
        self.assertEqual(reapp, frozenset())
        self.assertEqual(rem, frozenset())

        active, ft, reapp, rem = parse_hkjc_gear("B-/TT")
        self.assertEqual(active, frozenset({"TT"}))
        self.assertEqual(rem, frozenset({"B"}))
        self.assertNotIn("B", active)

        active, ft, reapp, rem = parse_hkjc_gear("XB")
        self.assertEqual(active, frozenset({"XB"}))
        self.assertNotIn("B", active)

        active, ft, reapp, rem = parse_hkjc_gear("B2/CP1/TT")
        self.assertEqual(active, frozenset({"B", "CP", "TT"}))
        self.assertEqual(reapp, frozenset({"B"}))
        self.assertEqual(ft, frozenset({"CP"}))

    def test_gear_fallback_and_point_in_time_career_transitions(self) -> None:
        frame = prepare_rich_runner_dataset(_rich_multi_race_frame(), strict_before_meeting=True)
        h0 = frame.loc[frame.horse_id == HORSES[0]].sort_values("date").reset_index(drop=True)
        self.assertEqual(h0["horse_gear"].tolist(), ["NONE", "B1", "B/TT1", "B-/TT", "B2/CP1/TT", "B/CP/TT", "XB", "B/XB"])
        self.assertEqual(h0["has_blinkers"].tolist(), [0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
        self.assertEqual(h0["first_time_blinkers"].tolist(), [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(h0["blinkers_added"].tolist(), [0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0])
        self.assertEqual(h0["blinkers_removed"].tolist(), [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0])
        self.assertEqual(h0["tongue_tie_added"].tolist(), [0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(h0["cheekpieces_or_visor_added"].tolist(), [0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
        # Start 5 active={B,CP,TT} -> Start 6 active={B,CP,TT} => gear_changed_vs_last == 0.0
        self.assertEqual(h0["gear_changed_vs_last"].tolist(), [0.0, 1.0, 1.0, 1.0, 1.0, 0.0, 1.0, 1.0])

        # XB must NEVER be classified as blinkers; truly null gear stays UNKNOWN with NaN flags.
        h1 = frame.loc[frame.horse_id == HORSES[1]].sort_values("date").reset_index(drop=True)
        self.assertEqual(h1.loc[0, "horse_gear"], "XB")
        self.assertEqual(h1.loc[0, "has_blinkers"], 0.0)
        self.assertEqual(h1.loc[2, "cheekpieces_or_visor_added"], 1.0)
        self.assertEqual(h1.loc[6, "horse_gear"], "UNKNOWN")
        self.assertTrue(pd.isna(h1.loc[6, "has_blinkers"]))
        self.assertTrue(pd.isna(h1.loc[6, "gear_changed_vs_last"]))

        # Explicit horse_gear takes precedence over raw gear where non-UNKNOWN.
        explicit_src = _rich_multi_race_frame()
        explicit_src["horse_gear"] = pd.Series(pd.NA, index=explicit_src.index, dtype="object")
        explicit_src.loc[0, "horse_gear"] = "V1"
        explicit_out = prepare_rich_runner_dataset(explicit_src, strict_before_meeting=True)
        r1_h0 = explicit_out.loc[(explicit_out.race_id == "r1") & (explicit_out.horse_id == HORSES[0])].iloc[0]
        self.assertEqual(r1_h0["horse_gear"], "V1")
        self.assertEqual(r1_h0["cheekpieces_or_visor_added"], 1.0)


class Pillar2PaceAndEmpiricalBayesTests(unittest.TestCase):
    def test_pace_pressure_map_and_closing_kick_use_only_prior_races(self) -> None:
        src = _rich_multi_race_frame()
        features = prepare_rich_runner_dataset(src, strict_before_meeting=True)

        # Race 1 (debut for all horses): all prior pace stats must be NaN.
        r1 = features.loc[features.race_id == "r1"]
        for col in (
            "prior_early_pos_frac_3", "prior_front_runner_rate_5",
            "race_projected_leaders", "race_early_pace_density",
            "early_speed_vs_race_pace", "closing_kick_x_pace_density",
        ):
            self.assertTrue(r1[col].isna().all(), f"Debut race r1 leaked into {col}")

        # Race 4: each horse has 3 prior starts in 4-horse fields:
        # A001 sec1=[1,1,1] -> frac=0.0, front_rate=1.0
        # A002 sec1=[2,2,2] -> frac=1/3, front_rate=1.0
        # A003 sec1=[3,3,3] -> frac=2/3, front_rate=0.0
        # A004 sec1=[4,4,4] -> frac=1.0, front_rate=0.0
        r4 = features.loc[features.race_id == "r4"].set_index("horse_id")
        self.assertAlmostEqual(r4.loc[HORSES[0], "prior_early_pos_frac_3"], 0.0)
        self.assertAlmostEqual(r4.loc[HORSES[1], "prior_early_pos_frac_3"], 1.0 / 3.0)
        self.assertAlmostEqual(r4.loc[HORSES[2], "prior_early_pos_frac_3"], 2.0 / 3.0)
        self.assertAlmostEqual(r4.loc[HORSES[3], "prior_early_pos_frac_3"], 1.0)
        self.assertAlmostEqual(r4.loc[HORSES[0], "prior_front_runner_rate_5"], 1.0)
        self.assertAlmostEqual(r4.loc[HORSES[1], "prior_front_runner_rate_5"], 1.0)
        self.assertAlmostEqual(r4.loc[HORSES[2], "prior_front_runner_rate_5"], 0.0)
        self.assertAlmostEqual(r4.loc[HORSES[3], "prior_front_runner_rate_5"], 0.0)
        self.assertAlmostEqual(r4.loc[HORSES[0], "race_projected_leaders"], 2.0)
        # Early speeds = [1.0, 2/3, 1/3, 0.0] -> mean density = 0.5
        self.assertAlmostEqual(r4.loc[HORSES[0], "race_early_pace_density"], 0.5)
        self.assertAlmostEqual(r4.loc[HORSES[0], "early_speed_vs_race_pace"], 0.5)
        self.assertAlmostEqual(r4.loc[HORSES[3], "early_speed_vs_race_pace"], -0.5)
        # Closing kick interaction matches avg_late_position_gain_3 * race_early_pace_density
        for hid in HORSES:
            self.assertAlmostEqual(
                r4.loc[hid, "closing_kick_x_pace_density"],
                r4.loc[hid, "avg_late_position_gain_3"] * r4.loc[hid, "race_early_pace_density"],
            )

        # Standalone enrich_domain_features_from_frame preserves shuffled index & works from last_position_sec1 fallback.
        stripped = features.drop(columns=["running_position", "position_sec1_raw", "late_gain_raw"]).iloc[::-1].copy()
        enriched = enrich_domain_features_from_frame(stripped, strict_before_meeting=True)
        self.assertEqual(enriched.index.tolist(), stripped.index.tolist())
        r4_enr = enriched.loc[enriched.race_id == "r4"].set_index("horse_id")
        self.assertAlmostEqual(r4_enr.loc[HORSES[0], "race_projected_leaders"], 2.0)
        self.assertAlmostEqual(r4_enr.loc[HORSES[0], "race_early_pace_density"], 0.5)

    def test_eb_rail_draw_jockey_trainer_synergy_and_jockey_upgrade(self) -> None:
        src = _rich_multi_race_frame()
        features = prepare_rich_runner_dataset(src, strict_before_meeting=True)

        # Race 1 has 0 prior history -> global_p0 = 1/12; synergy must be exact 0.0; upgrade is NaN (debut).
        r1 = features.loc[features.race_id == "r1"]
        self.assertTrue(np.allclose(r1["eb_draw_course_dist_win_rate"], 1.0 / 12.0))
        self.assertTrue(np.allclose(r1["eb_jockey_win_rate"], 1.0 / 12.0))
        self.assertTrue(np.allclose(r1["eb_trainer_win_rate"], 1.0 / 12.0))
        self.assertTrue(np.allclose(r1["eb_jockey_trainer_synergy"], 0.0))
        self.assertTrue(r1["jockey_upgrade_vs_last"].isna().all())

        # Race 5: HORSES[1] retained J_MID from Race 4 -> jockey_upgrade_vs_last must be exact 0.0.
        r5 = features.loc[features.race_id == "r5"].set_index("horse_id")
        self.assertAlmostEqual(r5.loc[HORSES[1], "jockey_upgrade_vs_last"], 0.0)
        # HORSES[2] switched from J_WEAK (0 wins) to J_TOP (3 prior wins) -> strictly positive upgrade!
        self.assertGreater(r5.loc[HORSES[2], "jockey_upgrade_vs_last"], 0.0)
        # HORSES[0] switched from J_WEAK to J_TOP -> strictly positive upgrade!
        self.assertGreater(r5.loc[HORSES[0], "jockey_upgrade_vs_last"], 0.0)
        # Verify J_TOP EB rate > J_WEAK EB rate.
        self.assertGreater(r5.loc[HORSES[0], "eb_jockey_win_rate"], r5.loc[HORSES[1], "eb_jockey_win_rate"] * 0.5)

        # Strict-before-meeting check: two races on same day must NOT leak race 1 wins into race 2 EB features.
        same_day = src.loc[src.race_id.isin(["r1", "r2"])].copy()
        same_day.loc[same_day.race_id == "r2", "date"] = same_day.loc[same_day.race_id == "r1", "date"].iloc[0]
        same_day.loc[same_day.race_id == "r2", "race_no"] = 2
        same_day.loc[same_day.race_id == "r2", "horse_id"] = ["HK_2021_B001", "HK_2021_B002", "HK_2021_B003", "HK_2021_B004"]
        strict_out = prepare_rich_runner_dataset(same_day, strict_before_meeting=True)
        r2_strict = strict_out.loc[strict_out.race_id == "r2"]
        self.assertTrue(np.allclose(r2_strict["eb_jockey_win_rate"], 1.0 / 12.0))
        self.assertTrue(np.allclose(r2_strict["eb_draw_course_dist_win_rate"], 1.0 / 12.0))
        self.assertTrue(np.allclose(r2_strict["eb_jockey_trainer_synergy"], 0.0))

    def test_same_horse_same_day_strict_before_meeting_invariance_all_pillar2_columns(self) -> None:
        # Build prior meetings + two races (Race 1 & Race 8) on 2025-02-01 where H1 runs in BOTH.
        prior_dates = ("2025-01-11", "2025-01-18", "2025-01-25")
        horses_all = ("H1", "H2", "H3", "H4", "H5", "H6", "H7")

        def _make_corpus(*, mutate_race1: bool) -> pd.DataFrame:
            rows: list[dict] = []
            # 3 prior meetings so H1..H4 have non-NaN prior pace, late gain, gear, and jockey EB histories.
            for m_idx, d in enumerate(prior_dates):
                win_h = horses_all[m_idx % 2]
                order = [win_h] + [h for h in horses_all[:4] if h != win_h]
                for h_no, hid in enumerate(horses_all[:4], start=1):
                    fin = order.index(hid) + 1
                    rows.append({
                        "date": d,
                        "race_id": f"prior_r{m_idx + 1}",
                        "race_no": 1,
                        "horse_id": hid,
                        "horse_no": h_no,
                        "result": fin,
                        "distance": 1200,
                        "venue": "ST",
                        "course": 'TURF - "A" Course',
                        "going": "GOOD",
                        "race_class": "Class 3",
                        "win_odds": 2.0 + fin,
                        "finish_time": f"1:09.{10 + fin * 10:02d}",
                        "lengths_behind": "---" if fin == 1 else str(fin - 1),
                        "running_position": f"{h_no} {h_no} {fin}",
                        "actual_weight": 120 + h_no,
                        "declared_weight": 1080 + 10 * h_no,
                        "draw": h_no,
                        "horse_rating": 65 + 3 * h_no,
                        "gear": "--" if m_idx == 0 else "TT",
                        "jockey_id": "J_TOP" if hid == win_h else ("J_WEAK" if hid == "H1" else "J_MID"),
                        "trainer_id": "T_ALPHA" if h_no <= 2 else "T_BETA",
                        "source": "official:hkjc-results",
                    })

            # 2025-02-01 Race 1: H1 runs alongside H2, H3, H4. Mutate Race 1 outcomes/jockey/gear/running_position!
            r1_horses = ("H1", "H2", "H3", "H4")
            r1_results = (4, 1, 2, 3) if mutate_race1 else (1, 2, 3, 4)
            r1_runpos = (
                ("4 4 4", "1 1 1", "2 2 2", "3 3 3")
                if mutate_race1
                else ("1 4 1", "2 2 2", "3 3 3", "4 1 4")
            )
            r1_h1_jockey = "J_TOP" if mutate_race1 else "J_WEAK"
            r1_h1_gear = "B1/CP1" if mutate_race1 else "--"
            for h_no, (hid, fin, rp) in enumerate(zip(r1_horses, r1_results, r1_runpos), start=1):
                rows.append({
                    "date": "2025-02-01",
                    "race_id": "same_day_r1",
                    "race_no": 1,
                    "horse_id": hid,
                    "horse_no": h_no,
                    "result": fin,
                    "distance": 1200,
                    "venue": "ST",
                    "course": 'TURF - "A" Course',
                    "going": "GOOD",
                    "race_class": "Class 3",
                    "win_odds": 2.0 + fin,
                    "finish_time": f"1:09.{10 + fin * 10:02d}",
                    "lengths_behind": "---" if fin == 1 else str(fin - 1),
                    "running_position": rp,
                    "actual_weight": 120 + h_no,
                    "declared_weight": 1080 + 10 * h_no,
                    "draw": h_no,
                    "horse_rating": 70 + h_no,
                    "gear": r1_h1_gear if hid == "H1" else "TT",
                    "jockey_id": r1_h1_jockey if hid == "H1" else "J_MID",
                    "trainer_id": "T_ALPHA" if h_no <= 2 else "T_BETA",
                    "source": "official:hkjc-results",
                })

            # 2025-02-01 Race 8: H1 runs AGAIN on the exact same meeting date against H5, H6, H7!
            r8_horses = ("H1", "H5", "H6", "H7")
            for h_no, hid in enumerate(r8_horses, start=1):
                rows.append({
                    "date": "2025-02-01",
                    "race_id": "same_day_r8",
                    "race_no": 8,
                    "horse_id": hid,
                    "horse_no": h_no,
                    "result": h_no,
                    "distance": 1200,
                    "venue": "ST",
                    "course": 'TURF - "A" Course',
                    "going": "GOOD",
                    "race_class": "Class 3",
                    "win_odds": 2.5 + h_no,
                    "finish_time": f"1:09.{15 + h_no * 10:02d}",
                    "lengths_behind": "---" if h_no == 1 else str(h_no - 1),
                    "running_position": f"{h_no} {h_no} {h_no}",
                    "actual_weight": 122 + h_no,
                    "declared_weight": 1090 + 5 * h_no,
                    "draw": h_no,
                    "horse_rating": 72 + h_no,
                    "gear": "B/TT" if hid == "H1" else "--",
                    "jockey_id": "J_MID" if hid == "H1" else "J_TOP",
                    "trainer_id": "T_ALPHA",
                    "source": "official:hkjc-results",
                })
            return pd.DataFrame(rows)

        base_raw = _make_corpus(mutate_race1=False)
        mut_raw = _make_corpus(mutate_race1=True)

        check_cols = [*DOMAIN_V3_NUMERIC_FEATURES, "avg_late_position_gain_3"]

        def _assert_r8_zero_diff(df_a: pd.DataFrame, df_b: pd.DataFrame, label: str) -> None:
            left = df_a.loc[df_a["race_id"] == "same_day_r8"].sort_values("horse_id").reset_index(drop=True)
            right = df_b.loc[df_b["race_id"] == "same_day_r8"].sort_values("horse_id").reset_index(drop=True)
            for col in check_cols:
                a = pd.to_numeric(left[col], errors="coerce").to_numpy(dtype=float)
                b = pd.to_numeric(right[col], errors="coerce").to_numpy(dtype=float)
                np.testing.assert_array_equal(np.isnan(a), np.isnan(b), err_msg=f"{label}: NaN mismatch in {col}")
                finite = ~np.isnan(a)
                if finite.any():
                    self.assertEqual(float(np.max(np.abs(a[finite] - b[finite]))), 0.0, f"{label}: leak in {col}")

        # 1) prepare_rich_runner_dataset(strict_before_meeting=True)
        prep_base = prepare_rich_runner_dataset(base_raw, strict_before_meeting=True)
        prep_mut = prepare_rich_runner_dataset(mut_raw, strict_before_meeting=True)
        _assert_r8_zero_diff(prep_base, prep_mut, "prepare_rich_runner_dataset")

        # 2) enrich_domain_features_from_frame(strict_before_meeting=True) directly on raw frames
        enr_raw_base = enrich_domain_features_from_frame(base_raw, strict_before_meeting=True)
        enr_raw_mut = enrich_domain_features_from_frame(mut_raw, strict_before_meeting=True)
        _assert_r8_zero_diff(enr_raw_base, enr_raw_mut, "enrich_domain_features_from_frame(raw)")

        # 3) enrich_domain_features_from_frame(strict_before_meeting=True) via last_position_sec1 fallback
        #    even starting from non-strict upstream features where Race 8's last_position_sec1 / avg_late_position_gain_3
        #    differ between base and mutated Race 1!
        non_strict_base = prepare_rich_runner_dataset(base_raw, strict_before_meeting=False)
        non_strict_mut = prepare_rich_runner_dataset(mut_raw, strict_before_meeting=False)
        drop_raw = ["running_position", "position_sec1_raw", "late_gain_raw"]
        enr_fb_base = enrich_domain_features_from_frame(
            non_strict_base.drop(columns=drop_raw), strict_before_meeting=True
        )
        enr_fb_mut = enrich_domain_features_from_frame(
            non_strict_mut.drop(columns=drop_raw), strict_before_meeting=True
        )
        _assert_r8_zero_diff(enr_fb_base, enr_fb_mut, "enrich_domain_features_from_frame(last_position_sec1 fallback)")


class Pillar2SectionalsAndStewardNLPTests(unittest.TestCase):
    def test_steward_nlp_classifier_precision_and_negation(self) -> None:
        self.assertIn("sectionals", FAMILY_WINDOWS)
        trouble = classify_steward_incident(
            "Held up for clear running near the 300 Metres and raced wide without cover."
        )
        self.assertTrue(trouble["excused_trouble"])
        self.assertFalse(trouble["slow_begin"])
        self.assertFalse(trouble["vet_distress"])

        slow = classify_steward_incident("Slow to begin and bumped shortly after the start.")
        self.assertTrue(slow["slow_begin"])
        self.assertTrue(slow["excused_trouble"])
        self.assertFalse(slow["vet_distress"])

        vet = classify_steward_incident(
            "A veterinary inspection revealed an irregular heart rhythm and substantial blood in the horse's trachea."
        )
        self.assertTrue(vet["vet_distress"])

        # False-positive guards: "stumbled" must NOT match "bled"; "WINNING HEART" must NOT match heart rhythm;
        # "no substantial blood in the trachea" must NOT trigger vet_distress.
        clean = classify_steward_incident(
            "No report. Passed WINNING HEART cleanly. Rider stumbled after pulling up. "
            "Endoscopic examination revealed no substantial blood in the trachea."
        )
        self.assertFalse(clean["excused_trouble"])
        self.assertFalse(clean["slow_begin"])
        self.assertFalse(clean["vet_distress"])

    def test_sectionals_and_steward_events_respect_strict_and_retrospective_policies(self) -> None:
        runners = pd.DataFrame(
            {
                "horse_id": [HORSES[0], HORSES[0], HORSES[1]],
                "cutoff_at": ["2024-01-10T00:00:00+08:00", "2024-02-01T00:00:00+08:00", "2024-02-01T00:00:00+08:00"],
            }
        )
        events = [
            # Verified strict sectional (1800m: short 14.16s opener + three 400m splits + final 23.53s)
            _sectional_event(
                "sec-verified",
                HORSES[0],
                "2024-01-05",
                [
                    {"section": 1, "seconds": 14.16, "position": 8},
                    {"section": 2, "seconds": 23.86, "position": 9},
                    {"section": 3, "seconds": 24.29, "position": 9},
                    {"section": 4, "seconds": 23.46, "position": 5},
                    {"section": 5, "seconds": 23.53, "position": 1},
                ],
                published_at="2024-01-06T08:00:00+08:00",
                publication_verified=True,
            ),
            # Unverified sectional (1200m: full 400m splits) — blocked in strict, available in retrospective with lag=1
            _sectional_event(
                "sec-unverified",
                HORSES[0],
                "2024-01-20",
                [
                    {"section": 1, "seconds": 23.80, "position": 4},
                    {"section": 2, "seconds": 22.40, "position": 3},
                    {"section": 3, "seconds": 22.00, "position": 1},
                ],
            ),
            # Verified incident on Jan 05 (excused trouble + slow begin)
            _incident_event(
                "inc-verified",
                HORSES[0],
                "2024-01-05",
                "Slow to begin. Near the 250 Metres was severely checked and held up.",
                published_at="2024-01-06T08:00:00+08:00",
                publication_verified=True,
            ),
            # Unverified vet distress incident on Jan 25
            _incident_event(
                "inc-unverified",
                HORSES[0],
                "2024-01-25",
                "Found to have bled from both nostrils after the race.",
            ),
        ]

        strict_df = build_event_features(runners, events, policy="strict")
        # Row 0 (Jan 10): sees ONLY sec-verified and inc-verified
        expected_ratio_1 = float(np.mean([23.86, 24.29, 23.46]) / 23.53)
        self.assertAlmostEqual(strict_df.loc[0, "sectional_final_split_seconds_last"], 23.53)
        self.assertAlmostEqual(strict_df.loc[0, "sectional_closing_ratio_last"], expected_ratio_1)
        self.assertEqual(strict_df.loc[0, "steward_excused_trouble_last_30d"], 1.0)
        self.assertEqual(strict_df.loc[0, "steward_slow_begin_90d"], 1.0)
        self.assertEqual(strict_df.loc[0, "steward_vet_distress_365d"], 0.0)
        # Row 1 (Feb 01) under strict: STILL does not see unverified Jan 20 / Jan 25 events!
        self.assertAlmostEqual(strict_df.loc[1, "sectional_final_split_seconds_last"], 23.53)
        self.assertEqual(strict_df.loc[1, "steward_vet_distress_365d"], 0.0)
        # Row 2 (HORSES[1], no eligible events): NaN
        self.assertTrue(pd.isna(strict_df.loc[2, "sectional_final_split_seconds_last"]))
        self.assertTrue(pd.isna(strict_df.loc[2, "steward_excused_trouble_last_30d"]))

        retro_df = build_event_features(
            runners,
            events,
            policy="assumed_retrospective",
            retrospective_lags={"sectionals": 1, "incidents": 1},
        )
        # Row 0 (Jan 10): STILL cannot see Jan 20 / Jan 25 future events!
        self.assertAlmostEqual(retro_df.loc[0, "sectional_final_split_seconds_last"], 23.53)
        self.assertEqual(retro_df.loc[0, "steward_vet_distress_365d"], 0.0)
        # Row 1 (Feb 01): NOW sees both sec-verified and sec-unverified + inc-unverified!
        expected_ratio_2 = float(np.mean([23.80, 22.40]) / 22.00)
        self.assertAlmostEqual(retro_df.loc[1, "sectional_final_split_seconds_last"], 22.00)
        self.assertAlmostEqual(retro_df.loc[1, "sectional_final_split_seconds_mean_3"], (23.53 + 22.00) / 2.0)
        self.assertAlmostEqual(retro_df.loc[1, "sectional_closing_ratio_last"], expected_ratio_2)
        self.assertAlmostEqual(retro_df.loc[1, "sectional_closing_ratio_mean_3"], (expected_ratio_1 + expected_ratio_2) / 2.0)
        self.assertEqual(retro_df.loc[1, "steward_vet_distress_365d"], 1.0)


class Pillar2RegistryAdversarialLeakageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.registry = DatasetRegistry(self.root / "registry")
        self.seq = 0

    def _build_dataset(
        self,
        request_id: str,
        frame: pd.DataFrame,
        events: list[dict],
        *,
        target_only: list[str] | None = None,
        event_policy_id: str = "strict",
        retrospective_lags: dict[str, float] | None = None,
    ) -> tuple[dict, pd.DataFrame]:
        self.seq += 1
        snap = self.root / f"snap-{self.seq}"
        snap.mkdir()
        frame.to_parquet(snap / "runners.parquet", index=False)
        (snap / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
        source_manifest = {
            "source_policy": "HKJC-only synthetic pillar2 adversarial fixture",
            "rows": len(frame),
            "races": int(frame.race_id.nunique()),
            "target_only_columns": target_only if target_only is not None else [
                "result", "finish_time", "finish_seconds", "target_win", "target_probability"
            ],
            "market_only_columns": ["win_odds", "market_raw", "market_probability"],
            "files": {name: _file_sha(snap / name) for name in ("runners.parquet", "events.jsonl")},
        }
        (snap / "manifest.json").write_text(json.dumps(source_manifest))
        raw = snap / "raw.json"
        raw.write_text(json.dumps({"manifest_id": f"raw-{self.seq}", "event_coverage": []}))
        req = DatasetRequest.model_validate({
            "request_id": request_id,
            "raw_corpus_manifest_id": _file_sha(raw),
            "rationale": "Pillar 2 adversarial leakage and catalog test",
            "evidence_watermark": "pillar2-test",
            "event_policy_id": event_policy_id,
            "retrospective_lags": retrospective_lags or {},
            "protocol": {
                "min_train_races": 2,
                "calibration_races": 1,
                "score_races": 1,
                "max_folds": 2,
                "final_confirmation_races": 2,
            },
        })
        self.registry.submit(req)
        manifest = self.registry.build(request_id, source_snapshot=snap, raw_manifest=raw)
        features = pd.read_parquet(manifest["features_path"])
        return manifest, features

    def test_future_mutation_invariance_zero_leakage_across_all_pillar2_features(self) -> None:
        base_frame = _rich_multi_race_frame()
        mutated_frame = base_frame.copy()

        # Mutate race r4's OWN post-race outcomes & running_position, PLUS race r5's EVERYTHING (future!).
        r4_mask = mutated_frame["race_id"] == "r4"
        mutated_frame.loc[r4_mask, "result"] = [4, 3, 2, 1]
        mutated_frame.loc[r4_mask, "finish_time"] = ["1:12.00", "1:11.50", "1:11.00", "1:10.50"]
        mutated_frame.loc[r4_mask, "running_position"] = ["4 4 4", "3 3 3", "2 2 2", "1 1 1"]
        mutated_frame.loc[r4_mask, "win_odds"] = [99.0, 50.0, 20.0, 1.5]

        r5_mask = mutated_frame["race_id"] == "r5"
        mutated_frame.loc[r5_mask, "result"] = [3, 4, 1, 2]
        mutated_frame.loc[r5_mask, "finish_time"] = ["1:14.00", "1:15.00", "1:08.00", "1:09.00"]
        mutated_frame.loc[r5_mask, "running_position"] = ["3 3 3", "4 4 4", "1 1 1", "2 2 2"]
        mutated_frame.loc[r5_mask, "gear"] = ["V1/TT1", "B1", "CP1", "H/SR"]
        mutated_frame.loc[r5_mask, "horse_rating"] = [120, 115, 110, 105]

        # Events for race r3 (prior to r4) and race r4/r5 (at/after r4 cutoff = 2024-01-22).
        base_events = [
            _sectional_event(
                "sec-r3", HORSES[0], "2024-01-15",
                [{"section": 1, "seconds": 23.5}, {"section": 2, "seconds": 22.8}, {"section": 3, "seconds": 22.5}],
                published_at="2024-01-16T08:00:00+08:00", publication_verified=True,
            ),
            _incident_event(
                "inc-r3", HORSES[0], "2024-01-15", "Held up near the 200 Metres.",
                published_at="2024-01-16T08:00:00+08:00", publication_verified=True,
            ),
            _sectional_event(
                "sec-r5", HORSES[0], "2024-01-29",
                [{"section": 1, "seconds": 24.0}, {"section": 2, "seconds": 23.0}, {"section": 3, "seconds": 22.0}],
                published_at="2024-01-30T08:00:00+08:00", publication_verified=True,
            ),
            _incident_event(
                "inc-r5", HORSES[0], "2024-01-29", "No report.",
                published_at="2024-01-30T08:00:00+08:00", publication_verified=True,
            ),
        ]
        mutated_events = [
            base_events[0],
            base_events[1],
            # Mutate future r5 sectionals & incidents AND add a same-day r4 event!
            _sectional_event(
                "sec-r5-mut", HORSES[0], "2024-01-29",
                [{"section": 1, "seconds": 20.0}, {"section": 2, "seconds": 20.0}, {"section": 3, "seconds": 30.0}],
                published_at="2024-01-30T08:00:00+08:00", publication_verified=True,
            ),
            _incident_event(
                "inc-r5-mut", HORSES[0], "2024-01-29", "Bled from both nostrils and severely checked.",
                published_at="2024-01-30T08:00:00+08:00", publication_verified=True,
            ),
            _incident_event(
                "inc-r4-sameday", HORSES[0], "2024-01-22", "Slow to begin and held up.",
                published_at="2024-01-22T18:00:00+08:00", publication_verified=True,
            ),
        ]

        m_base, f_base = self._build_dataset("p2-base", base_frame, base_events)
        m_mut, f_mut = self._build_dataset("p2-mut", mutated_frame, mutated_events)

        cols = sorted(set(m_base["eligible_numeric_predictors"]) | set(m_mut["eligible_numeric_predictors"]))
        # All Pillar 2 domain features must be present and eligible!
        for col in DOMAIN_V3_NUMERIC_FEATURES:
            self.assertIn(col, cols, f"Pillar 2 feature {col} missing from eligible_numeric_predictors")

        left = f_base.loc[f_base.race_id == "r4"].sort_values("horse_id")[cols].reset_index(drop=True)
        right = f_mut.loc[f_mut.race_id == "r4"].sort_values("horse_id")[cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(left, right)

        # Explicitly verify max_abs_diff == 0.0 across all numeric predictors for r4.
        for col in cols:
            a = left[col].to_numpy(dtype=float)
            b = right[col].to_numpy(dtype=float)
            np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
            finite = ~np.isnan(a)
            if finite.any():
                self.assertEqual(float(np.max(np.abs(a[finite] - b[finite]))), 0.0, f"Leakage in {col}")

        # Categorical predictors on r4 also unchanged.
        cat_cols = sorted(set(m_base["eligible_categorical_predictors"]))
        self.assertIn("horse_gear", cat_cols)
        self.assertIn("surface", cat_cols)
        pd.testing.assert_frame_equal(
            f_base.loc[f_base.race_id == "r4"].sort_values("horse_id")[cat_cols].reset_index(drop=True),
            f_mut.loc[f_mut.race_id == "r4"].sort_values("horse_id")[cat_cols].reset_index(drop=True),
        )

    def test_catalog_rating_unlocks_units_and_taint_dependencies(self) -> None:
        manifest, _ = self._build_dataset("p2-catalog", _rich_multi_race_frame(), [])
        eligible = set(manifest["eligible_numeric_predictors"])
        # Verified pre-race handicap rating columns admitted with physical units.
        for col in VERIFIED_PRERACE_RATING_COLUMNS:
            self.assertIn(col, eligible)
        self.assertEqual(manifest["predictor_catalog"]["horse_rating"]["unit"], "rating")
        self.assertEqual(manifest["predictor_catalog"]["last_rating"]["unit"], "rating")
        self.assertEqual(manifest["predictor_catalog"]["rating_vs_race_mean"]["unit"], "rating")
        self.assertEqual(manifest["predictor_catalog"]["poly_rating_sq"]["unit"], "rating^2")
        self.assertEqual(manifest["predictor_catalog"]["sectional_final_split_seconds_last"]["unit"], "s")

        # Unverified profile/age/stakes/market columns MUST remain excluded.
        for forbidden in (
            "start_of_season_rating", "rating_change_from_season_start",
            "horse_age", "age_rank", "season_stakes", "total_stakes",
            "profile_available", "market_probability", "win_odds",
        ):
            self.assertNotIn(forbidden, eligible)

        # Target-only taint propagation for draw, distance, venue, horse_rating, and gear.
        taint_checks = {
            "draw": {"draw", "draw_bias_win_rate", "eb_draw_course_dist_win_rate", "poly_draw_sq"},
            "distance": {"distance", "distance_change", "eb_draw_course_dist_win_rate", "poly_distance_sq"},
            "venue": {
                "eb_draw_course_dist_win_rate",
                "venue_starts",
                "venue_win_rate",
                "draw_bias_starts",
                "draw_bias_win_rate",
                "draw_bias_top3_rate",
                "past_race_speed_same_venue_mean_mps",
                "workout_speed_same_venue_mean_mps",
                "trial_speed_same_venue_mean_mps",
            },
            "horse_rating": {
                "horse_rating", "rating_change", "rating_rank", "rating_vs_race_mean",
                "poly_rating_sq", "poly_rating_prior_win", "poly_rating_recent_speed",
            },
            "gear": {
                "has_blinkers", "first_time_blinkers", "blinkers_added", "blinkers_removed",
                "tongue_tie_added", "cheekpieces_or_visor_added", "gear_changed_vs_last",
            },
        }
        for tainted_col, expected_blocked in taint_checks.items():
            with self.subTest(tainted_col=tainted_col):
                m_taint, _ = self._build_dataset(
                    f"p2-taint-{tainted_col}",
                    _rich_multi_race_frame(),
                    [],
                    target_only=["result", "finish_time", tainted_col],
                )
                leaked = expected_blocked & set(m_taint["eligible_numeric_predictors"])
                self.assertFalse(leaked, f"Tainted {tainted_col} leaked into {leaked}")
                if tainted_col == "gear":
                    self.assertNotIn("horse_gear", m_taint["eligible_categorical_predictors"])
                if tainted_col == "venue":
                    self.assertNotIn("venue", m_taint["eligible_categorical_predictors"])


if __name__ == "__main__":
    unittest.main()
