"""Leakage-safe Benter-inspired feature construction."""

from __future__ import annotations

from pathlib import Path
import re

import numpy as np
import pandas as pd

from .data import _finish_time_seconds
from .feature_sets import DOMAIN_V3_NUMERIC_FEATURES, NOTEBOOK_RICH_SCHEMA, NOTEBOOK_RICH_V3_SCHEMA, RICH_SCHEMA

_BLINKER_CODES = frozenset({"B", "BO"})
_TONGUE_TIE_CODES = frozenset({"TT"})
_CHEEKPIECES_OR_VISOR_CODES = frozenset({"CP", "CO", "V"})
_GEAR_SPLIT_RE = re.compile(r"[/,\s]+")
_RAIL_QUOTED_RE = re.compile(r'"([A-Z0-9+]+)"')
_RAIL_TOKEN_RE = re.compile(r"\b(A\+3|B\+2|C\+3|A|B|C)\b")


def _normalize_gear_label(value) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    text = str(value).strip()
    upper = text.upper()
    if upper in {"", "--", "---", "-", "NONE", "NAN", "NULL"}:
        return "NONE"
    if upper == "UNKNOWN":
        return "UNKNOWN"
    return text


def _extract_horse_gear(frame: pd.DataFrame) -> pd.Series:
    has_explicit = "horse_gear" in frame
    has_raw = "gear" in frame
    if has_explicit and has_raw:
        explicit = frame["horse_gear"].map(_normalize_gear_label)
        raw = frame["gear"].map(_normalize_gear_label)
        return explicit.where(explicit.ne("UNKNOWN"), raw)
    if has_explicit:
        return frame["horse_gear"].map(_normalize_gear_label)
    if has_raw:
        return frame["gear"].map(_normalize_gear_label)
    return pd.Series("UNKNOWN", index=frame.index, dtype=object)


def parse_hkjc_gear(label) -> tuple[frozenset[str], frozenset[str], frozenset[str], frozenset[str]] | None:
    """Parse HKJC gear declaration into (active, first_time, reapplied, removed) base codes.

    Returns None when gear is UNKNOWN/missing, and four empty frozensets for NONE ('--').
    Handles standard HKJC codes including B/B1/B2/B-/BO, XB (crossed noseband != blinkers),
    CP/CP1/CP2/CP-, V/V1/V2/V-, TT/TT1/TT2/TT-, H, SR, P, E.
    """
    normalized = _normalize_gear_label(label)
    if normalized == "UNKNOWN":
        return None
    if normalized == "NONE":
        empty: frozenset[str] = frozenset()
        return (empty, empty, empty, empty)
    active: set[str] = set()
    first_time: set[str] = set()
    reapplied: set[str] = set()
    removed: set[str] = set()
    for raw_token in _GEAR_SPLIT_RE.split(normalized.upper()):
        token = raw_token.strip()
        if not token or token in {"--", "---", "-", "NONE"}:
            continue
        if token.endswith("-"):
            base = token[:-1]
            if base:
                removed.add(base)
        elif token.endswith("1") and len(token) > 1:
            base = token[:-1]
            active.add(base)
            first_time.add(base)
        elif token.endswith("2") and len(token) > 1:
            base = token[:-1]
            active.add(base)
            reapplied.add(base)
        else:
            active.add(token)
    return (frozenset(active), frozenset(first_time), frozenset(reapplied), frozenset(removed))


def _normalize_course_rail(course, surface) -> str:
    if pd.notna(course):
        text = str(course).upper()
        if "ALL WEATHER" in text or "AWT" in text:
            return "AWT"
        quoted = _RAIL_QUOTED_RE.search(text)
        if quoted:
            return f"TURF_{quoted.group(1)}"
        token = _RAIL_TOKEN_RE.search(text)
        if token:
            return f"TURF_{token.group(1)}"
        if "TURF" in text:
            return "TURF_OTHER"
    if pd.notna(surface):
        text = str(surface).upper()
        if text == "AWT" or text == "1" or text == "1.0":
            return "AWT"
        if text == "TURF" or text == "0" or text == "0.0":
            return "TURF_OTHER"
    return "UNKNOWN"


def _draw_bucket(value) -> str:
    num = pd.to_numeric(value, errors="coerce")
    if pd.isna(num) or num <= 0:
        return "UNKNOWN"
    draw_int = int(num)
    if draw_int <= 3:
        return "INSIDE"
    if draw_int <= 6:
        return "MID_IN"
    if draw_int <= 9:
        return "MID_OUT"
    return "WIDE"


def _compute_gear_change_features(
    frame: pd.DataFrame,
    *,
    strict_before_meeting: bool = False,
) -> pd.DataFrame:
    """Strictly point-in-time gear indicators using only current declared gear and prior starts."""
    cols = (
        "has_blinkers",
        "first_time_blinkers",
        "blinkers_added",
        "blinkers_removed",
        "tongue_tie_added",
        "cheekpieces_or_visor_added",
        "gear_changed_vs_last",
    )
    n = len(frame)
    has_blinkers = np.full(n, np.nan, dtype=float)
    first_time_blinkers = np.full(n, np.nan, dtype=float)
    blinkers_added = np.full(n, np.nan, dtype=float)
    blinkers_removed = np.full(n, np.nan, dtype=float)
    tongue_tie_added = np.full(n, np.nan, dtype=float)
    cheekpieces_or_visor_added = np.full(n, np.nan, dtype=float)
    gear_changed_vs_last = np.full(n, np.nan, dtype=float)

    # Frame is already chronologically sorted by (date, race_no, race_id, horse_no).
    horse_ids = frame["horse_id"].tolist()
    dates = frame["date"].to_numpy(dtype="datetime64[D]").astype("int64")
    gears = frame["horse_gear"].tolist()

    # Per-horse committed state: (prev_active, prior_ever_blinkers, prior_known_gear_starts).
    committed: dict[object, tuple[frozenset[str] | None, bool, int]] = {}
    pending: dict[object, tuple[frozenset[str] | None, bool, int]] = {}
    last_day: int | None = None

    for pos, (hid, day, raw_gear) in enumerate(zip(horse_ids, dates, gears)):
        if strict_before_meeting and last_day is not None and day != last_day and pending:
            committed.update(pending)
            pending.clear()
        last_day = int(day)

        parsed = parse_hkjc_gear(raw_gear)
        if parsed is None:
            continue

        prev_active, prior_ever_blinkers, prior_known_gear_starts = committed.get(hid, (None, False, 0))
        active, first_time, reapplied, removed = parsed
        has_b = bool(active & _BLINKER_CODES)
        has_tt = bool(active & _TONGUE_TIE_CODES)
        has_cpv = bool(active & _CHEEKPIECES_OR_VISOR_CODES)

        has_blinkers[pos] = 1.0 if has_b else 0.0
        if has_b:
            ft_b = bool(first_time & _BLINKER_CODES) or (
                prior_known_gear_starts > 0
                and not prior_ever_blinkers
                and not bool(reapplied & _BLINKER_CODES)
            )
            add_b = (
                bool(first_time & _BLINKER_CODES)
                or bool(reapplied & _BLINKER_CODES)
                or (prev_active is not None and not bool(prev_active & _BLINKER_CODES))
            )
            first_time_blinkers[pos] = 1.0 if ft_b else 0.0
            blinkers_added[pos] = 1.0 if add_b else 0.0
            blinkers_removed[pos] = 0.0
        else:
            rem_b = bool(removed & _BLINKER_CODES) or (
                prev_active is not None and bool(prev_active & _BLINKER_CODES)
            )
            first_time_blinkers[pos] = 0.0
            blinkers_added[pos] = 0.0
            blinkers_removed[pos] = 1.0 if rem_b else 0.0

        if has_tt:
            add_tt = (
                bool(first_time & _TONGUE_TIE_CODES)
                or bool(reapplied & _TONGUE_TIE_CODES)
                or (prev_active is not None and not bool(prev_active & _TONGUE_TIE_CODES))
            )
            tongue_tie_added[pos] = 1.0 if add_tt else 0.0
        else:
            tongue_tie_added[pos] = 0.0

        if has_cpv:
            add_cpv = (
                bool(first_time & _CHEEKPIECES_OR_VISOR_CODES)
                or bool(reapplied & _CHEEKPIECES_OR_VISOR_CODES)
                or (prev_active is not None and not bool(prev_active & _CHEEKPIECES_OR_VISOR_CODES))
            )
            cheekpieces_or_visor_added[pos] = 1.0 if add_cpv else 0.0
        else:
            cheekpieces_or_visor_added[pos] = 0.0

        if prev_active is None:
            gear_changed_vs_last[pos] = 0.0
        else:
            gear_changed_vs_last[pos] = 1.0 if active != prev_active else 0.0

        next_state = (active, prior_ever_blinkers or has_b, prior_known_gear_starts + 1)
        if strict_before_meeting:
            pending[hid] = next_state
        else:
            committed[hid] = next_state

    return pd.DataFrame(
        {
            "has_blinkers": has_blinkers,
            "first_time_blinkers": first_time_blinkers,
            "blinkers_added": blinkers_added,
            "blinkers_removed": blinkers_removed,
            "tongue_tie_added": tongue_tie_added,
            "cheekpieces_or_visor_added": cheekpieces_or_visor_added,
            "gear_changed_vs_last": gear_changed_vs_last,
        },
        index=frame.index,
        columns=cols,
    )


def _global_prior_win_rate(frame: pd.DataFrame, *, strict_before_meeting: bool = False) -> pd.Series:
    """Strictly causal expanding global win rate prior to each race (or meeting)."""
    race = frame[["race_id", "date", "race_no", "target_win"]].groupby(
        "race_id", dropna=False, as_index=False
    ).agg(date=("date", "first"), race_no=("race_no", "first"), starts=("target_win", "size"), wins=("target_win", "sum"))
    race = race.sort_values(["date", "race_no", "race_id"], kind="stable").reset_index(drop=True)
    race["_prior_starts"] = race["starts"].cumsum() - race["starts"]
    race["_prior_wins"] = race["wins"].cumsum() - race["wins"]
    if strict_before_meeting:
        race[["_prior_starts", "_prior_wins"]] = race.groupby("date", dropna=False, sort=False)[
            ["_prior_starts", "_prior_wins"]
        ].transform(lambda values: values.iloc[0])
    race["_global_prior_rate"] = (race["_prior_wins"] + 1.0) / (race["_prior_starts"] + 12.0)
    mapping = race.set_index("race_id")["_global_prior_rate"]
    return frame["race_id"].map(mapping).astype(float)


def _prior_entity_counts(
    frame: pd.DataFrame,
    keys: list[str],
    *,
    strict_before_meeting: bool = False,
) -> tuple[pd.Series, pd.Series]:
    """Strictly point-in-time prior (starts, wins) for arbitrary grouping keys."""
    race = frame[[*keys, "race_id", "date", "race_no", "target_win"]].groupby(
        [*keys, "race_id"], dropna=False, as_index=False
    ).agg(
        date=("date", "first"),
        race_no=("race_no", "first"),
        starts=("target_win", "size"),
        wins=("target_win", "sum"),
    )
    race = race.sort_values([*keys, "date", "race_no", "race_id"], kind="stable")
    grouped = race.groupby(keys, dropna=False, sort=False)
    race["_prior_starts"] = grouped["starts"].cumsum() - race["starts"]
    race["_prior_wins"] = grouped["wins"].cumsum() - race["wins"]
    if strict_before_meeting:
        race[["_prior_starts", "_prior_wins"]] = race.groupby([*keys, "date"], dropna=False, sort=False)[
            ["_prior_starts", "_prior_wins"]
        ].transform(lambda values: values.iloc[0])
    merged = frame[[*keys, "race_id"]].merge(
        race[[*keys, "race_id", "_prior_starts", "_prior_wins"]],
        on=[*keys, "race_id"],
        how="left",
        validate="many_to_one",
    )
    return (
        pd.Series(merged["_prior_starts"].to_numpy(dtype=float), index=frame.index),
        pd.Series(merged["_prior_wins"].to_numpy(dtype=float), index=frame.index),
    )


def _asof_jockey_eb_for_prev_jockey(
    frame: pd.DataFrame,
    global_prior_rate: pd.Series,
    *,
    m: float = 40.0,
    strict_before_meeting: bool = False,
) -> pd.Series:
    """Evaluate the horse's PREVIOUS start jockey's EB win rate as of TODAY's cutoff.

    Guarantees 0.0 upgrade when the same jockey is retained and zero future leakage.
    """
    prev_jockey = frame.groupby("horse_id", sort=False)["jockey_key"].shift(1)
    if strict_before_meeting:
        prev_jockey = prev_jockey.groupby(
            [frame["horse_id"], frame["date"]], dropna=False, sort=False
        ).transform(lambda values: values.iloc[0])
    race = frame[["jockey_key", "race_id", "date", "race_no", "target_win"]].groupby(
        ["jockey_key", "race_id"], dropna=False, as_index=False
    ).agg(
        date=("date", "first"),
        race_no=("race_no", "first"),
        starts=("target_win", "size"),
        wins=("target_win", "sum"),
    )
    race = race.sort_values(["jockey_key", "date", "race_no", "race_id"], kind="stable")
    if strict_before_meeting:
        # Collapse to daily cumulative totals so lookup uses dates strictly < current date.
        daily = race.groupby(["jockey_key", "date"], dropna=False, as_index=False).agg(
            starts=("starts", "sum"), wins=("wins", "sum")
        )
        daily = daily.sort_values(["jockey_key", "date"], kind="stable")
        daily["_cum_starts"] = daily.groupby("jockey_key", sort=False)["starts"].cumsum()
        daily["_cum_wins"] = daily.groupby("jockey_key", sort=False)["wins"].cumsum()
        history: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for jkey, grp in daily.groupby("jockey_key", sort=False):
            history[str(jkey)] = (
                grp["date"].to_numpy(dtype="datetime64[D]").astype("int64"),
                grp["_cum_starts"].to_numpy(dtype=float),
                grp["_cum_wins"].to_numpy(dtype=float),
            )
        curr_dates = frame["date"].to_numpy(dtype="datetime64[D]").astype("int64")
        p0_arr = global_prior_rate.to_numpy(dtype=float)
        result = np.full(len(frame), np.nan, dtype=float)
        for i, (pj, day, p0) in enumerate(zip(prev_jockey.tolist(), curr_dates, p0_arr)):
            if pd.isna(pj) or str(pj) == "UNKNOWN":
                continue
            item = history.get(str(pj))
            if item is None:
                result[i] = p0
                continue
            days, c_starts, c_wins = item
            idx = int(np.searchsorted(days, day, side="left")) - 1
            if idx < 0:
                result[i] = p0
            else:
                result[i] = (c_wins[idx] + m * p0) / (c_starts[idx] + m)
        return pd.Series(result, index=frame.index, dtype=float)

    # Race-level strictly-before ordering using global race order rank.
    race_order_df = (
        frame[["race_id", "date", "race_no"]]
        .drop_duplicates("race_id")
        .sort_values(["date", "race_no", "race_id"], kind="stable")
        .reset_index(drop=True)
    )
    race_rank_map = pd.Series(np.arange(len(race_order_df), dtype=np.int64), index=race_order_df["race_id"])
    race["_race_rank"] = race["race_id"].map(race_rank_map).to_numpy(dtype=np.int64)
    race = race.sort_values(["jockey_key", "_race_rank"], kind="stable")
    race["_cum_starts"] = race.groupby("jockey_key", sort=False)["starts"].cumsum()
    race["_cum_wins"] = race.groupby("jockey_key", sort=False)["wins"].cumsum()
    history_r: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for jkey, grp in race.groupby("jockey_key", sort=False):
        history_r[str(jkey)] = (
            grp["_race_rank"].to_numpy(dtype=np.int64),
            grp["_cum_starts"].to_numpy(dtype=float),
            grp["_cum_wins"].to_numpy(dtype=float),
        )
    curr_ranks = frame["race_id"].map(race_rank_map).to_numpy(dtype=np.int64)
    p0_arr = global_prior_rate.to_numpy(dtype=float)
    result = np.full(len(frame), np.nan, dtype=float)
    for i, (pj, rrank, p0) in enumerate(zip(prev_jockey.tolist(), curr_ranks, p0_arr)):
        if pd.isna(pj) or str(pj) == "UNKNOWN":
            continue
        item = history_r.get(str(pj))
        if item is None:
            result[i] = p0
            continue
        ranks, c_starts, c_wins = item
        idx = int(np.searchsorted(ranks, rrank, side="left")) - 1
        if idx < 0:
            result[i] = p0
        else:
            result[i] = (c_wins[idx] + m * p0) / (c_starts[idx] + m)
    return pd.Series(result, index=frame.index, dtype=float)


def enrich_domain_features_from_frame(
    frame: pd.DataFrame,
    events: pd.DataFrame | list[dict] | None = None,
    *,
    strict_before_meeting: bool = True,
    event_policy: str = "strict",
    retrospective_lags: dict[str, float] | None = None,
    coverage: tuple = (),
) -> pd.DataFrame:
    """Materialize Pillar 2 HKJC domain features strictly point-in-time on a runner/feature frame.

    Works both inside prepare_rich_runner_dataset and standalone on an already-materialized
    features.parquet / runners DataFrame, preserving the caller's row order and index.
    """
    original_index = frame.index
    work = frame.copy()
    work["__orig_pos__"] = np.arange(len(work), dtype=np.int64)
    work["date"] = pd.to_datetime(work["date"]).dt.normalize()
    work["race_no"] = pd.to_numeric(_series(work, "race_no", 0), errors="coerce").fillna(0).astype(int)
    work["horse_no"] = pd.to_numeric(_series(work, "horse_no"), errors="coerce")
    work["horse_no"] = work["horse_no"].fillna(work.groupby("race_id").cumcount().add(100))
    if "target_win" not in work:
        work["target_win"] = pd.to_numeric(_series(work, "result"), errors="coerce").eq(1).astype(int)
    if "field_size" not in work:
        work["field_size"] = work.groupby("race_id")["horse_id"].transform("size").astype(float)
    else:
        work["field_size"] = pd.to_numeric(work["field_size"], errors="coerce")
    if "horse_rating" not in work and "rating" in work:
        work["horse_rating"] = pd.to_numeric(work["rating"], errors="coerce")
    elif "horse_rating" in work and "rating" in work:
        work["horse_rating"] = pd.to_numeric(work["horse_rating"], errors="coerce").combine_first(
            pd.to_numeric(work["rating"], errors="coerce")
        )
    else:
        work["horse_rating"] = pd.to_numeric(_series(work, "horse_rating"), errors="coerce")
    if "distance" in work:
        work["distance"] = pd.to_numeric(work["distance"], errors="coerce")
    if "distance_band" not in work:
        work["distance_band"] = (pd.to_numeric(_series(work, "distance"), errors="coerce") / 200).round().mul(200).fillna(-1).astype(int)
    if "course" not in work:
        work["course"] = "UNKNOWN"
    else:
        work["course"] = work["course"].fillna("UNKNOWN").astype(str)
    if "venue" not in work:
        work["venue"] = "UNKNOWN"
    else:
        work["venue"] = work["venue"].fillna("UNKNOWN").astype(str)
    if "surface" not in work:
        work["surface"] = [_surface(c, np.nan) for c in work["course"]]
    if "jockey_key" not in work:
        work["jockey_key"] = _series(work, "jockey_id").fillna(_series(work, "jockey_name")).fillna("UNKNOWN").astype(str)
    else:
        work["jockey_key"] = work["jockey_key"].fillna("UNKNOWN").astype(str)
    if "trainer_key" not in work:
        work["trainer_key"] = _series(work, "trainer_id").fillna(_series(work, "trainer_name")).fillna("UNKNOWN").astype(str)
    else:
        work["trainer_key"] = work["trainer_key"].fillna("UNKNOWN").astype(str)

    # Fix gear -> horse_gear extraction with clean normalization.
    work["horse_gear"] = _extract_horse_gear(work)

    # Ensure chronological sort before all lag/expanding operations.
    work = work.sort_values(["date", "race_no", "race_id", "horse_no"], kind="stable").reset_index(drop=True)

    # 1. Pre-race rating relative to today's entered field.
    race_rating_mean = work.groupby("race_id")["horse_rating"].transform("mean")
    work["rating_vs_race_mean"] = work["horse_rating"] - race_rating_mean

    # 2. Point-in-time gear indicators & changes.
    gear_df = _compute_gear_change_features(work, strict_before_meeting=strict_before_meeting)
    for col in gear_df.columns:
        work[col] = gear_df[col]

    # 3. Pace-pressure map & closing-kick interaction (strictly prior-race running positions).
    if "position_sec1_raw" not in work and "running_position" in work:
        positions = work["running_position"].map(_running_positions)
        work["position_sec1_raw"] = positions.map(lambda vals: vals[0] if vals else np.nan)
    if "late_gain_raw" not in work and "running_position" in work and "result" in work:
        work["late_gain_raw"] = [
            _late_gain(val, res) for val, res in zip(work["running_position"], pd.to_numeric(work["result"], errors="coerce"))
        ]
    if "avg_late_position_gain_3" not in work and "late_gain_raw" in work:
        work["avg_late_position_gain_3"] = _rolling_shift(work, "late_gain_raw", 3)
    if strict_before_meeting and "avg_late_position_gain_3" in work:
        work["avg_late_position_gain_3"] = work.groupby(
            ["horse_id", "date"], dropna=False, sort=False
        )["avg_late_position_gain_3"].transform(lambda values: values.iloc[0])

    if "position_sec1_raw" in work:
        sec1 = pd.to_numeric(work["position_sec1_raw"], errors="coerce")
        denom_fs = np.maximum(work["field_size"] - 1.0, 1.0)
        work["_early_pos_frac_raw"] = np.where(sec1.notna(), np.clip((sec1 - 1.0) / denom_fs, 0.0, 1.0), np.nan)
        work["_front_runner_raw"] = np.where(sec1.notna(), (sec1 <= 2.0).astype(float), np.nan)
        work["prior_early_pos_frac_3"] = _rolling_shift(work, "_early_pos_frac_raw", 3)
        work["prior_front_runner_rate_5"] = _rolling_shift(work, "_front_runner_raw", 5)
        if strict_before_meeting:
            for col in ("prior_early_pos_frac_3", "prior_front_runner_rate_5"):
                work[col] = work.groupby(["horse_id", "date"], dropna=False, sort=False)[col].transform(lambda values: values.iloc[0])
    elif "last_position_sec1" in work:
        # Standalone fallback on a pre-built features.parquet where last_position_sec1 is already shifted by 1 race.
        last_sec1 = pd.to_numeric(work["last_position_sec1"], errors="coerce")
        prev_fs = work.groupby("horse_id", sort=False)["field_size"].shift(1)
        denom_fs = np.maximum(prev_fs.fillna(work["field_size"]) - 1.0, 1.0)
        work["_prior_epf_1"] = np.where(last_sec1.notna(), np.clip((last_sec1 - 1.0) / denom_fs, 0.0, 1.0), np.nan)
        work["_prior_fr_1"] = np.where(last_sec1.notna(), (last_sec1 <= 2.0).astype(float), np.nan)
        work["prior_early_pos_frac_3"] = work.groupby("horse_id", sort=False)["_prior_epf_1"].transform(
            lambda values: values.rolling(3, min_periods=1).mean()
        )
        work["prior_front_runner_rate_5"] = work.groupby("horse_id", sort=False)["_prior_fr_1"].transform(
            lambda values: values.rolling(5, min_periods=1).mean()
        )
        if strict_before_meeting:
            for col in ("prior_early_pos_frac_3", "prior_front_runner_rate_5"):
                work[col] = work.groupby(["horse_id", "date"], dropna=False, sort=False)[col].transform(lambda values: values.iloc[0])
    else:
        work["prior_early_pos_frac_3"] = np.nan
        work["prior_front_runner_rate_5"] = np.nan

    horse_early_speed = 1.0 - work["prior_early_pos_frac_3"]
    work["race_projected_leaders"] = work.groupby("race_id")["prior_front_runner_rate_5"].transform(
        lambda s: s.sum(min_count=1)
    )
    work["race_early_pace_density"] = horse_early_speed.groupby(work["race_id"]).transform("mean")
    work["early_speed_vs_race_pace"] = horse_early_speed - work["race_early_pace_density"]
    avg_late_3 = pd.to_numeric(_series(work, "avg_late_position_gain_3"), errors="coerce")
    work["closing_kick_x_pace_density"] = avg_late_3 * work["race_early_pace_density"]

    # 4. Rail-aware Empirical-Bayes Draw Bias & EB Jockey/Trainer/Synergy + Jockey Upgrade.
    global_p0 = _global_prior_win_rate(work, strict_before_meeting=strict_before_meeting)
    work["_course_rail"] = [_normalize_course_rail(c, s) for c, s in zip(work["course"], work["surface"])]
    work["_draw_bucket"] = [_draw_bucket(d) for d in _series(work, "draw")]

    draw_starts, draw_wins = _prior_entity_counts(
        work, ["venue", "_course_rail", "distance_band", "_draw_bucket"],
        strict_before_meeting=strict_before_meeting,
    )
    m_draw = 30.0
    valid_draw_ctx = (
        work["_draw_bucket"].ne("UNKNOWN")
        & work["distance_band"].gt(0)
        & work["venue"].ne("UNKNOWN")
    )
    work["eb_draw_course_dist_win_rate"] = np.where(
        valid_draw_ctx, (draw_wins + m_draw * global_p0) / (draw_starts + m_draw), np.nan
    )

    m_entity = 40.0
    j_starts, j_wins = _prior_entity_counts(work, ["jockey_key"], strict_before_meeting=strict_before_meeting)
    work["eb_jockey_win_rate"] = np.where(
        work["jockey_key"].ne("UNKNOWN"), (j_wins + m_entity * global_p0) / (j_starts + m_entity), np.nan
    )

    t_starts, t_wins = _prior_entity_counts(work, ["trainer_key"], strict_before_meeting=strict_before_meeting)
    work["eb_trainer_win_rate"] = np.where(
        work["trainer_key"].ne("UNKNOWN"), (t_wins + m_entity * global_p0) / (t_starts + m_entity), np.nan
    )

    m_jt = 20.0
    jt_starts, jt_wins = _prior_entity_counts(
        work, ["jockey_key", "trainer_key"], strict_before_meeting=strict_before_meeting
    )
    expected_indep = np.clip(
        (work["eb_jockey_win_rate"] * work["eb_trainer_win_rate"]) / np.maximum(global_p0, 1e-6),
        1e-4,
        0.99,
    )
    valid_jt = work["jockey_key"].ne("UNKNOWN") & work["trainer_key"].ne("UNKNOWN")
    eb_jt_rate = (jt_wins + m_jt * expected_indep) / (jt_starts + m_jt)
    work["eb_jockey_trainer_synergy"] = np.where(valid_jt, eb_jt_rate - expected_indep, np.nan)

    prev_jockey_eb = _asof_jockey_eb_for_prev_jockey(
        work, global_p0, m=m_entity, strict_before_meeting=strict_before_meeting
    )
    work["jockey_upgrade_vs_last"] = work["eb_jockey_win_rate"] - prev_jockey_eb

    # 5. Optional provenance-gated historical events (sectionals & steward trouble NLP).
    if events is not None:
        from .historical_events import build_event_features

        ev_df = build_event_features(
            work, events, coverage, policy=event_policy, retrospective_lags=retrospective_lags
        )
        for col in ev_df.columns:
            work[col] = ev_df[col].to_numpy()
    else:
        for col in (
            "sectional_final_split_seconds_last", "sectional_final_split_seconds_mean_3",
            "sectional_closing_ratio_last", "sectional_closing_ratio_mean_3",
            "steward_excused_trouble_last_30d", "steward_excused_trouble_last_90d",
            "steward_slow_begin_90d", "steward_vet_distress_365d",
        ):
            if col not in work:
                work[col] = np.nan

    # Restore original row order & index and drop internal scratch columns.
    scratch = [c for c in ("_early_pos_frac_raw", "_front_runner_raw", "_prior_epf_1", "_prior_fr_1", "_course_rail", "_draw_bucket") if c in work]
    work = work.drop(columns=scratch, errors="ignore")
    work = work.sort_values("__orig_pos__", kind="stable").drop(columns=["__orig_pos__"])
    work.index = original_index
    return work


def _series(frame: pd.DataFrame, name: str, default=np.nan) -> pd.Series:
    if name in frame:
        return frame[name]
    return pd.Series(default, index=frame.index, name=name)


def parse_lengths(value) -> float:
    if pd.isna(value):
        return np.nan
    text = str(value).strip().upper()
    if text == "---":
        return 0.0
    if text in {"", "-", "NAN"}:
        return np.nan
    named = {
        "NOSE": 0.05, "N": 0.05, "SH": 0.1, "S.H": 0.1,
        "HD": 0.2, "HEAD": 0.2, "NK": 0.3, "NECK": 0.3,
    }
    if text in named:
        return named[text]
    total = 0.0
    for token in text.replace("-", " ").split():
        try:
            if "/" in token:
                numerator, denominator = token.split("/", 1)
                total += float(numerator) / float(denominator)
            else:
                total += float(token)
        except ValueError:
            return np.nan
    return total


def _late_gain(value, result) -> float:
    if pd.isna(value) or pd.isna(result):
        return np.nan
    positions = [int(item) for item in str(value).split() if item.isdigit()]
    return float(positions[-2] - float(result)) if len(positions) >= 2 else np.nan


def _surface(course, surface) -> str:
    if pd.notna(course):
        text = str(course).upper()
        if "ALL WEATHER" in text or "AWT" in text:
            return "AWT"
        if "TURF" in text:
            return "TURF"
    if pd.notna(surface):
        try:
            return "TURF" if float(surface) == 0 else "AWT"
        except (TypeError, ValueError):
            return str(surface)
    return "UNKNOWN"


def _race_safe_history(frame: pd.DataFrame, keys: list[str], prefix: str, *, strict_before_meeting: bool = False) -> pd.DataFrame:
    race = frame[[*keys, "race_id", "date", "race_no", "target_win", "target_top3"]].groupby(
        [*keys, "race_id"], dropna=False, as_index=False
    ).agg(
        date=("date", "first"), race_no=("race_no", "first"),
        starts=("target_win", "size"), wins=("target_win", "sum"),
        top3=("target_top3", "sum"),
    )
    race = race.sort_values([*keys, "date", "race_no", "race_id"], kind="stable")
    grouped = race.groupby(keys, dropna=False, sort=False)
    starts_name = f"{prefix}_starts"
    race[starts_name] = grouped["starts"].cumsum() - race["starts"]
    prior_wins = grouped["wins"].cumsum() - race["wins"]
    prior_top3 = grouped["top3"].cumsum() - race["top3"]
    denominator = race[starts_name].replace(0, np.nan)
    race[f"{prefix}_win_rate"] = prior_wins / denominator
    race[f"{prefix}_top3_rate"] = prior_top3 / denominator
    if strict_before_meeting:
        columns = [starts_name, f"{prefix}_win_rate", f"{prefix}_top3_rate"]
        race[columns] = race.groupby([*keys, "date"], dropna=False, sort=False)[columns].transform(lambda values: values.iloc[0])
    return race[[*keys, "race_id", starts_name, f"{prefix}_win_rate", f"{prefix}_top3_rate"]]


def _merge_history(frame: pd.DataFrame, keys: list[str], prefix: str, *, strict_before_meeting: bool = False) -> pd.DataFrame:
    history = _race_safe_history(frame, keys, prefix, strict_before_meeting=strict_before_meeting)
    return frame.merge(history, on=[*keys, "race_id"], how="left", validate="many_to_one")


def _rolling_shift(frame: pd.DataFrame, column: str, window: int) -> pd.Series:
    return frame.groupby("horse_id", sort=False)[column].transform(
        lambda values: values.shift().rolling(window, min_periods=1).mean()
    )


def _time_rolling_shift(
    frame: pd.DataFrame,
    column: str,
    days: int,
    operation: str = "mean",
    keys: tuple[str, ...] = ("horse_id",),
    *,
    strict_before_meeting: bool = False,
) -> pd.Series:
    """Aggregate prior observations within [date - days, date) on true observation timestamps.

    Unlike ``Series.shift().rolling(f"{days}D")``, which moves a prior value onto
    the next start's timestamp and leaks stale pre-layoff results into the window,
    this helper windows directly over the original observation dates.
    """
    ops = {
        "mean": np.mean,
        "median": np.median,
        "min": np.min,
        "max": np.max,
    }
    if operation not in ops:
        raise ValueError(f"Unsupported rolling operation: {operation}")
    reducer = ops[operation]
    output = pd.Series(np.nan, index=frame.index, dtype=float)
    for _, group in frame.groupby(list(keys), sort=False, dropna=False):
        ordered = group.sort_values(["date", "race_no", "race_id", "horse_no"], kind="stable")
        values = pd.to_numeric(ordered[column], errors="coerce").to_numpy(dtype=float)
        dates = ordered["date"].to_numpy(dtype="datetime64[D]").astype("int64")
        result = np.full(len(ordered), np.nan, dtype=float)
        for pos in range(len(ordered)):
            current_day = dates[pos]
            left = int(np.searchsorted(dates, current_day - days, side="left"))
            right = int(np.searchsorted(dates, current_day, side="left")) if strict_before_meeting else pos
            if left < right:
                window_vals = values[left:right]
                finite = window_vals[~np.isnan(window_vals)]
                if finite.size:
                    result[pos] = float(reducer(finite))
        output.loc[ordered.index] = result
    return output


def _within_race_rank(frame: pd.DataFrame, column: str, ascending: bool) -> pd.Series:
    return frame.groupby("race_id")[column].rank(pct=True, ascending=ascending)


def _running_positions(value) -> list[float]:
    if pd.isna(value):
        return []
    return [float(item) for item in str(value).split() if item.isdigit()]


def _event_windows(
    frame: pd.DataFrame,
    events: pd.DataFrame,
    event_date: str,
    windows: tuple[int, ...],
    prefix: str,
) -> pd.DataFrame:
    output = pd.DataFrame(index=frame.index)
    output[f"{prefix}_available"] = 0.0
    output[f"days_since_{prefix}"] = np.nan
    for window in windows:
        output[f"{prefix}_{window}d"] = 0.0
    if events.empty:
        return output
    events = events[["horse_id", event_date]].dropna().copy()
    events[event_date] = pd.to_datetime(events[event_date]).dt.normalize()
    coverage_min, coverage_max = events[event_date].min(), events[event_date].max()
    output[f"{prefix}_available"] = (
        frame["date"].between(coverage_min, coverage_max)
    ).astype(float)
    dates_by_horse = {
        horse_id: np.sort(group[event_date].to_numpy(dtype="datetime64[D]"))
        for horse_id, group in events.groupby("horse_id", sort=False)
    }
    race_dates = frame["date"].to_numpy(dtype="datetime64[D]")
    for position, (horse_id, race_date) in enumerate(zip(frame["horse_id"], race_dates)):
        dates = dates_by_horse.get(horse_id)
        if dates is None:
            continue
        end = np.searchsorted(dates, race_date, side="left")
        if end:
            output.iat[position, output.columns.get_loc(f"days_since_{prefix}")] = float(
                (race_date - dates[end - 1]).astype("timedelta64[D]").astype(int)
            )
        for window in windows:
            start_date = race_date - np.timedelta64(window, "D")
            start = np.searchsorted(dates, start_date, side="left")
            output.iat[position, output.columns.get_loc(f"{prefix}_{window}d")] = float(end - start)
    return output


def _latest_event_values(
    frame: pd.DataFrame,
    events: pd.DataFrame,
    event_date: str,
    values: dict[str, str],
    availability: str,
) -> pd.DataFrame:
    output = pd.DataFrame(index=frame.index)
    output[availability] = 0.0
    for destination, source in values.items():
        if source in events and not pd.api.types.is_numeric_dtype(events[source]):
            output[destination] = pd.Series(pd.NA, index=frame.index, dtype=object)
        else:
            output[destination] = np.nan
    if events.empty:
        return output
    events = events.copy()
    events[event_date] = pd.to_datetime(events[event_date]).dt.normalize()
    output[availability] = frame["date"].between(events[event_date].min(), events[event_date].max()).astype(float)
    grouped = {}
    for horse_id, group in events.dropna(subset=["horse_id", event_date]).groupby("horse_id", sort=False):
        ordered = group.sort_values(event_date, kind="stable")
        grouped[horse_id] = (ordered[event_date].to_numpy(dtype="datetime64[D]"), ordered)
    race_dates = frame["date"].to_numpy(dtype="datetime64[D]")
    for position, (horse_id, race_date) in enumerate(zip(frame["horse_id"], race_dates)):
        item = grouped.get(horse_id)
        if item is None:
            continue
        dates, group = item
        event_index = np.searchsorted(dates, race_date, side="left") - 1
        if event_index < 0:
            continue
        row = group.iloc[event_index]
        for destination, source in values.items():
            output.iat[position, output.columns.get_loc(destination)] = row.get(source)
    return output


def prepare_rich_runner_dataset(
    source: pd.DataFrame,
    trackwork: pd.DataFrame | None = None,
    barriers: pd.DataFrame | None = None,
    sectionals: pd.DataFrame | None = None,
    profiles: pd.DataFrame | None = None,
    veterinary: pd.DataFrame | None = None,
    movements: pd.DataFrame | None = None,
    *, strict_before_meeting: bool = False,
    require_complete_market: bool = True,
) -> pd.DataFrame:
    frame = source.copy()
    frame["date"] = pd.to_datetime(frame["date"]).dt.normalize()
    frame["result"] = pd.to_numeric(frame["result"], errors="coerce")
    frame["win_odds"] = pd.to_numeric(frame["win_odds"], errors="coerce")
    frame["place_odds"] = pd.to_numeric(_series(frame, "place_odds"), errors="coerce")
    known_nonfinisher = _series(frame, "finishing_status", "").isin({"PU", "UR", "FE", "DNF", "DISQ", "TNP"})
    frame = frame[frame["result"].notna() | known_nonfinisher].copy()
    frame["target_win"] = frame["result"].eq(1).astype(int)
    frame["target_top3"] = frame["result"].le(3).astype(int)
    frame["target_second"] = frame["result"].eq(2).astype(int)
    frame["target_third"] = frame["result"].eq(3).astype(int)
    winner_count = frame.groupby("race_id")["target_win"].transform("sum")
    frame = frame[winner_count.gt(0)].copy()
    valid_market = frame["win_odds"].gt(1).groupby(frame["race_id"]).transform("all")
    frame["market_eligible"] = valid_market.astype(float)
    frame["target_probability"] = frame["target_win"] / frame.groupby("race_id")["target_win"].transform("sum")
    frame["market_raw"] = np.where(valid_market, 1.0 / frame["win_odds"], np.nan)
    frame["market_probability"] = frame["market_raw"] / frame.groupby("race_id")["market_raw"].transform("sum")
    frame["field_size"] = frame.groupby("race_id")["horse_id"].transform("size").astype(float)
    frame["place_market_raw"] = np.where(frame["place_odds"].gt(1), 1.0 / frame["place_odds"], np.nan)
    paid_places = np.minimum(frame["field_size"], np.where(frame["field_size"].ge(7), 3.0, 2.0))
    place_total = frame.groupby("race_id")["place_market_raw"].transform("sum")
    frame["place_market_probability"] = frame["place_market_raw"] / place_total * paid_places
    frame["race_no"] = pd.to_numeric(frame["race_no"], errors="coerce").fillna(0).astype(int)
    frame["horse_no"] = pd.to_numeric(_series(frame, "horse_no"), errors="coerce")
    frame["horse_no"] = frame["horse_no"].fillna(frame.groupby("race_id").cumcount().add(100))
    for column in (
        "horse_age", "horse_rating", "declared_weight", "actual_weight", "draw", "distance", "prize",
    ):
        frame[column] = pd.to_numeric(_series(frame, column), errors="coerce")
    if "rating" in frame:
        frame["horse_rating"] = frame["horse_rating"].combine_first(
            pd.to_numeric(frame["rating"], errors="coerce")
        )
    frame["horse_gear"] = _extract_horse_gear(frame)
    frame["race_class"] = pd.to_numeric(
        _series(frame, "race_class").astype("string").str.extract(r"(\d+)")[0], errors="coerce"
    )
    for column in ("venue", "course", "going"):
        frame[column] = _series(frame, column, "UNKNOWN").fillna("UNKNOWN").astype(str)
    frame["horse_colour"] = _series(frame, "horse_colour", "UNKNOWN").fillna("UNKNOWN").astype(str)
    frame["surface"] = [
        _surface(course, surface)
        for course, surface in zip(frame["course"], _series(frame, "surface"))
    ]
    frame["official_source"] = _series(frame, "source", "").astype(str).eq("official:hkjc-results").astype(float)
    frame["jockey_key"] = _series(frame, "jockey_id").fillna(_series(frame, "jockey_name")).fillna("UNKNOWN").astype(str)
    frame["trainer_key"] = _series(frame, "trainer_id").fillna(_series(frame, "trainer_name")).fillna("UNKNOWN").astype(str)
    frame["distance_band"] = (frame["distance"] / 200).round().mul(200).fillna(-1).astype(int)
    frame["finish_seconds"] = _finish_time_seconds(_series(frame, "finish_time"))
    winner_time = frame.groupby("race_id")["finish_seconds"].transform("min")
    frame["speed_ratio_raw"] = winner_time / frame["finish_seconds"]
    frame["lengths_raw"] = _series(frame, "lengths_behind").map(parse_lengths)
    frame["late_gain_raw"] = [
        _late_gain(value, result)
        for value, result in zip(_series(frame, "running_position"), frame["result"])
    ]
    positions = _series(frame, "running_position").map(_running_positions)
    for section in range(4):
        frame[f"position_sec{section + 1}_raw"] = positions.map(
            lambda values, index=section: values[index] if len(values) > index else np.nan
        )
    frame = frame.sort_values(["date", "race_no", "race_id", "horse_no"], kind="stable").reset_index(drop=True)

    horse = frame.groupby("horse_id", sort=False)
    frame["prior_starts"] = horse.cumcount().astype(float)
    denominator = frame["prior_starts"].replace(0, np.nan)
    frame["prior_win_rate"] = (horse["target_win"].cumsum() - frame["target_win"]) / denominator
    frame["prior_top3_rate"] = (horse["target_top3"].cumsum() - frame["target_top3"]) / denominator
    frame["prior_second_count"] = horse["target_second"].cumsum() - frame["target_second"]
    frame["prior_third_count"] = horse["target_third"].cumsum() - frame["target_third"]
    frame["prior_second_rate"] = frame["prior_second_count"] / denominator
    frame["prior_third_rate"] = frame["prior_third_count"] / denominator
    frame["debut_flag"] = frame["prior_starts"].eq(0).astype(float)
    frame["prior_avg_result"] = horse["result"].transform(lambda values: values.shift().expanding().mean())
    frame["prior_avg_odds"] = horse["win_odds"].transform(lambda values: values.shift().expanding().mean())
    frame["days_since_last_race"] = horse["date"].diff().dt.days
    lag_columns = {
        "last_result": "result", "last_speed_ratio": "speed_ratio_raw",
        "last_lengths_behind": "lengths_raw", "last_late_position_gain": "late_gain_raw",
        "last_distance": "distance", "last_carried_weight": "actual_weight",
        "last_body_weight": "declared_weight", "last_rating": "horse_rating",
        "last_class": "race_class", "last_win_odds": "win_odds",
        "last_place_odds": "place_odds",
        "last_position_sec1": "position_sec1_raw", "last_position_sec2": "position_sec2_raw",
        "last_position_sec3": "position_sec3_raw", "last_position_sec4": "position_sec4_raw",
    }
    for destination, column in lag_columns.items():
        frame[destination] = horse[column].shift()
    for window in (2, 3, 5, 6):
        frame[f"avg_result_{window}"] = _rolling_shift(frame, "result", window)
    for window in (2, 3, 4, 5, 6):
        frame[f"avg_speed_ratio_{window}"] = _rolling_shift(frame, "speed_ratio_raw", window)
    for window in (2, 3, 4, 6):
        frame[f"avg_win_odds_{window}"] = _rolling_shift(frame, "win_odds", window)
        frame[f"avg_place_odds_{window}"] = _rolling_shift(frame, "place_odds", window)
    frame["total_distance_4"] = horse["distance"].transform(
        lambda values: values.shift().rolling(4, min_periods=1).sum()
    )
    frame["avg_lengths_behind_3"] = _rolling_shift(frame, "lengths_raw", 3)
    frame["avg_late_position_gain_3"] = _rolling_shift(frame, "late_gain_raw", 3)
    if strict_before_meeting:
        frame["avg_late_position_gain_3"] = frame.groupby(
            ["horse_id", "date"], dropna=False, sort=False
        )["avg_late_position_gain_3"].transform(lambda values: values.iloc[0])
    frame["distance_change"] = frame["distance"] - frame["last_distance"]
    frame["carried_weight_change"] = frame["actual_weight"] - frame["last_carried_weight"]
    frame["body_weight_change"] = frame["declared_weight"] - frame["last_body_weight"]
    frame["body_weight_change_pct"] = frame["body_weight_change"] / frame["last_body_weight"].replace(0, np.nan)
    frame["rating_change"] = frame["horse_rating"] - frame["last_rating"]
    frame["class_change"] = frame["race_class"] - frame["last_class"]
    frame["weight_change_per_day"] = (
        frame["body_weight_change"] / frame["days_since_last_race"].replace(0, np.nan)
    )

    for days in (84, 112, 168, 183):
        frame[f"avg_result_{days}d"] = _time_rolling_shift(
            frame, "result", days, strict_before_meeting=strict_before_meeting
        )
    for operation, destination in (
        ("median", "median_result_183d"),
        ("min", "best_result_183d"),
        ("max", "worst_result_183d"),
    ):
        frame[destination] = _time_rolling_shift(
            frame, "result", 183, operation, strict_before_meeting=strict_before_meeting
        )
    frame["avg_speed_ratio_183d"] = _time_rolling_shift(
        frame, "speed_ratio_raw", 183, strict_before_meeting=strict_before_meeting
    )
    frame["avg_same_distance_finish_time_183d"] = _time_rolling_shift(
        frame, "finish_seconds", 183, keys=("horse_id", "distance_band"),
        strict_before_meeting=strict_before_meeting,
    )

    frame["season_id"] = np.where(
        frame["date"].dt.month.ge(7), frame["date"].dt.year, frame["date"].dt.year - 1
    )
    horse_season = frame.groupby(["horse_id", "season_id"], sort=False)
    frame["current_season_starts"] = horse_season.cumcount().astype(float)
    frame["current_season_avg_result"] = horse_season["result"].transform(
        lambda values: values.shift().expanding().mean()
    )
    season_results = frame.groupby(["horse_id", "season_id"], as_index=False)["result"].mean()
    season_results["season_id"] += 1
    season_results = season_results.rename(columns={"result": "previous_season_avg_result"})
    frame = frame.merge(season_results, on=["horse_id", "season_id"], how="left", validate="many_to_one")

    frame["jockey_last_result"] = frame.groupby("jockey_key", sort=False)["result"].shift()
    frame["jockey_last_speed_ratio"] = frame.groupby("jockey_key", sort=False)["speed_ratio_raw"].shift()
    frame["jockey_avg_result_90d"] = _time_rolling_shift(
        frame, "result", 90, keys=("jockey_key",), strict_before_meeting=strict_before_meeting
    )
    frame["trainer_last_result"] = frame.groupby("trainer_key", sort=False)["result"].shift()
    frame["trainer_avg_result_90d"] = _time_rolling_shift(
        frame, "result", 90, keys=("trainer_key",), strict_before_meeting=strict_before_meeting
    )
    if strict_before_meeting:
        for entity, columns in (
            ("jockey_key", ["jockey_last_result", "jockey_last_speed_ratio", "jockey_avg_result_90d"]),
            ("trainer_key", ["trainer_last_result", "trainer_avg_result_90d"]),
        ):
            frame[columns] = frame.groupby([entity, "date"], sort=False, dropna=False)[columns].transform(lambda values: values.iloc[0])

    histories = (
        (["horse_id", "distance_band"], "distance_band"), (["horse_id", "venue"], "venue"),
        (["horse_id", "course"], "course"), (["horse_id", "going"], "going"),
        (["horse_id", "surface"], "surface"), (["jockey_key"], "jockey"),
        (["trainer_key"], "trainer"), (["jockey_key", "trainer_key"], "jockey_trainer"),
        (["horse_id", "jockey_key"], "horse_jockey"),
        (["venue", "surface", "distance_band", "draw"], "draw_bias"),
    )
    for keys, prefix in histories:
        frame = _merge_history(frame, keys, prefix, strict_before_meeting=strict_before_meeting)

    track = _event_windows(
        frame, trackwork if trackwork is not None else pd.DataFrame(),
        "event_date", (7, 14, 30), "trackwork",
    )
    frame[track.columns] = track

    barriers = barriers.copy() if barriers is not None else pd.DataFrame()
    if not barriers.empty:
        barriers["trial_finish_seconds"] = _finish_time_seconds(barriers["finish_time"])
        barriers["last_trial_speed"] = pd.to_numeric(barriers["distance"], errors="coerce") / barriers["trial_finish_seconds"]
    trial_counts = _event_windows(frame, barriers, "event_date", (90,), "trial")
    frame["barrier_available"] = trial_counts["trial_available"]
    frame["days_since_trial"] = trial_counts["days_since_trial"]
    frame["trials_90d"] = trial_counts["trial_90d"]
    trial_values = _latest_event_values(
        frame, barriers, "event_date",
        {"last_trial_placing": "placing", "last_trial_speed": "last_trial_speed"},
        "_trial_values_available",
    )
    frame[["last_trial_placing", "last_trial_speed"]] = trial_values[["last_trial_placing", "last_trial_speed"]]

    sectionals = sectionals.copy() if sectionals is not None else pd.DataFrame()
    if not sectionals.empty:
        sectionals["section_index"] = pd.to_numeric(sectionals["section_index"], errors="coerce")
        final = sectionals.sort_values("section_index").groupby(["horse_id", "race_date"], as_index=False).tail(1)
    else:
        final = sectionals
    sectional_values = _latest_event_values(
        frame, final, "race_date",
        {"last_sectional_time": "section_time", "last_sectional_position": "position"},
        "sectionals_available",
    )
    frame[sectional_values.columns] = sectional_values

    profiles = profiles.copy() if profiles is not None else pd.DataFrame()
    if not profiles.empty:
        profiles["profile_date"] = pd.to_datetime(profiles["snapshot_at"], errors="coerce").dt.normalize()
    profile_values = _latest_event_values(
        frame,
        profiles,
        "profile_date",
        {
            "season_stakes": "season_stake", "total_stakes": "total_stake",
            "start_of_season_rating": "start_of_season_rating",
            "starts_past_10_meetings": "no_of_start_past_10_meetings",
            "profile_colour": "colour", "import_type": "import_type",
            "sire": "sire", "dam_sire": "dam_sire",
        },
        "profile_available",
    )
    frame[profile_values.columns] = profile_values
    for column in (
        "season_stakes", "total_stakes", "start_of_season_rating", "starts_past_10_meetings",
    ):
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame["horse_colour"] = frame["horse_colour"].where(
        frame["horse_colour"].ne("UNKNOWN"), frame["profile_colour"]
    )
    frame["rating_change_from_season_start"] = (
        frame["horse_rating"] - pd.to_numeric(frame["start_of_season_rating"], errors="coerce")
    )

    veterinary = veterinary.copy() if veterinary is not None else pd.DataFrame()
    if not veterinary.empty:
        veterinary["event_date"] = pd.to_datetime(veterinary["event_date"], errors="coerce")
    vet_windows = _event_windows(frame, veterinary, "event_date", (30, 90), "veterinary")
    frame["veterinary_available"] = vet_windows["veterinary_available"]
    frame["days_since_veterinary"] = vet_windows["days_since_veterinary"]
    frame["veterinary_events_30d"] = vet_windows["veterinary_30d"]
    frame["veterinary_events_90d"] = vet_windows["veterinary_90d"]
    for keyword in ("injury", "fracture", "surgery"):
        matching = veterinary[
            _series(veterinary, "details", "").astype(str).str.contains(keyword, case=False, na=False)
        ] if not veterinary.empty else veterinary
        window = _event_windows(frame, matching, "event_date", (365,), keyword)
        frame[f"{keyword}_events_365d"] = window[f"{keyword}_365d"]

    movements = movements.copy() if movements is not None else pd.DataFrame()
    if not movements.empty:
        movements["event_date"] = pd.to_datetime(
            _series(movements, "event_date").fillna(_series(movements, "arrival_date")),
            errors="coerce",
        )
    movement_windows = _event_windows(frame, movements, "event_date", (365,), "movement")
    frame["movement_available"] = movement_windows["movement_available"]
    frame["days_since_movement"] = movement_windows["days_since_movement"]
    frame["movements_365d"] = movement_windows["movement_365d"]
    hk_arrivals = movements[
        _series(movements, "to", "").astype(str).str.contains("HONG KONG|SHA TIN", case=False, na=False)
    ] if not movements.empty else movements
    arrival_windows = _event_windows(frame, hk_arrivals, "event_date", (), "hk_arrival")
    frame["days_since_hk_arrival"] = arrival_windows["days_since_hk_arrival"]

    rank_specs = {
        "age_rank": ("horse_age", False),
        "rating_rank": ("horse_rating", False),
        "carried_weight_rank": ("actual_weight", True),
        "body_weight_rank": ("declared_weight", True),
        "carried_weight_change_rank": ("carried_weight_change", True),
        "prior_speed_rank": ("last_speed_ratio", False),
        "distance_experience_rank": ("distance_band_starts", False),
        "prior_form_rank": ("prior_avg_result", True),
        "last_position_sec1_rank": ("last_position_sec1", True),
        "last_position_sec2_rank": ("last_position_sec2", True),
        "last_position_sec3_rank": ("last_position_sec3", True),
        "last_position_sec4_rank": ("last_position_sec4", True),
    }
    for destination, (source_column, ascending) in rank_specs.items():
        frame[destination] = _within_race_rank(frame, source_column, ascending)

    frame["poly_age_sq"] = frame["horse_age"].pow(2)
    frame["poly_rating_sq"] = frame["horse_rating"].pow(2)
    frame["poly_distance_sq"] = frame["distance"].pow(2)
    frame["poly_draw_sq"] = frame["draw"].pow(2)
    frame["poly_rating_prior_win"] = frame["horse_rating"] * frame["prior_win_rate"]
    frame["poly_rating_recent_speed"] = frame["horse_rating"] * frame["last_speed_ratio"]
    frame["poly_age_distance"] = frame["horse_age"] * frame["distance"]
    frame["poly_draw_distance"] = frame["draw"] * frame["distance"]
    frame["poly_weight_change_distance"] = frame["carried_weight_change"] * frame["distance"]
    frame["poly_jockey_trainer_win"] = frame["jockey_win_rate"] * frame["trainer_win_rate"]

    frame = enrich_domain_features_from_frame(frame, events=None, strict_before_meeting=strict_before_meeting)

    for feature in NOTEBOOK_RICH_V3_SCHEMA.features:
        if feature not in frame:
            frame[feature] = np.nan if feature in NOTEBOOK_RICH_V3_SCHEMA.numeric else "UNKNOWN"
    for feature in NOTEBOOK_RICH_V3_SCHEMA.categorical:
        frame[feature] = frame[feature].fillna("UNKNOWN").astype(str)
    if require_complete_market:
        frame = frame[frame["market_eligible"].eq(1.0)].copy()
    return frame.drop(columns=[
        "target_top3", "target_second", "target_third", "last_class", "profile_colour",
    ])


def load_full_rich_history(
    legacy_runs_path: Path,
    legacy_races_path: Path,
    canonical_runners_path: Path,
    trackwork_path: Path | None = None,
    barriers_path: Path | None = None,
    sectionals_path: Path | None = None,
    profiles_path: Path | None = None,
    veterinary_path: Path | None = None,
    movements_path: Path | None = None,
) -> pd.DataFrame:
    runs = pd.read_csv(legacy_runs_path)
    races = pd.read_csv(legacy_races_path)
    legacy = runs.merge(races, on="race_id", how="inner", validate="many_to_one")
    legacy = legacy[pd.to_datetime(legacy["date"]).lt("2005-01-01")].copy()
    legacy["race_id"] = "legacy:" + legacy["race_id"].astype(str)
    legacy["horse_id"] = "legacy:" + legacy["horse_id"].astype(str)
    legacy["source"] = "kaggle:gdaley-hkracing"
    legacy["horse_age_reference_source"] = "kaggle:gdaley-hkracing-race-row"
    legacy["horse_age_reference_year"] = np.nan
    legacy["horse_age_reference_value"] = legacy["horse_age"]
    legacy["horse_age_year_offset"] = 0.0
    legacy["horse_age_identity_method"] = "source-anonymized-horse-id"
    legacy["course"] = legacy["config"]
    position_columns = [column for column in runs.columns if column.startswith("position_sec")]
    legacy["running_position"] = legacy[position_columns].apply(
        lambda row: " ".join(str(int(value)) for value in row.dropna()), axis=1
    )

    canonical = pd.read_csv(canonical_runners_path, low_memory=False)
    canonical["date"] = canonical["race_date"]
    canonical["horse_rating"] = canonical["rating"]
    canonical["race_id"] = (
        "canonical:" + canonical["race_date"].astype(str) + "|" + canonical["venue"].astype(str)
        + "|" + canonical["race_no"].astype(int).astype(str)
    )
    canonical["horse_id"] = "canonical:" + canonical["horse_id"].astype(str)
    columns = sorted(set(legacy.columns) | set(canonical.columns))
    source = pd.concat([legacy.reindex(columns=columns), canonical.reindex(columns=columns)], ignore_index=True)

    def optional(path: Path | None) -> pd.DataFrame:
        data = pd.read_csv(path, low_memory=False) if path and path.exists() else pd.DataFrame()
        if not data.empty:
            data["horse_id"] = "canonical:" + data["horse_id"].astype(str)
        return data

    return prepare_rich_runner_dataset(
        source,
        optional(trackwork_path),
        optional(barriers_path),
        optional(sectionals_path),
        optional(profiles_path),
        optional(veterinary_path),
        optional(movements_path),
    )
