"""Read-only development-fold residual diagnostics and feature-coverage inspection."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

EPSILON = 1e-12

SUPPORTED_SLICE_DIMENSIONS = (
    "layoff_bucket",
    "distance_band",
    "venue",
    "surface",
    "race_class",
    "field_size_bucket",
    "draw_bucket",
    "class_change_bucket",
    "favorite_bucket",
)


def load_trial_predictions(trial_dir: Path) -> pd.DataFrame | None:
    """Load saved development-fold predictions from a completed trial directory."""
    import json
    trial_dir = Path(trial_dir)
    result_path = trial_dir / "result.json"
    if result_path.is_file():
        try:
            rec = json.loads(result_path.read_text())
            pred_ref = (rec.get("artifacts") or {}).get("predictions") if isinstance(rec, dict) else None
            if isinstance(pred_ref, str) and pred_ref:
                pred_path = Path(pred_ref)
                if pred_path.is_file():
                    return pd.read_parquet(pred_path) if pred_path.suffix == ".parquet" else pd.read_csv(pred_path, low_memory=False)
        except (OSError, ValueError):
            pass
    csv_path = trial_dir / "predictions.csv"
    parquet_path = trial_dir / "predictions.parquet"
    if csv_path.is_file():
        return pd.read_csv(csv_path, low_memory=False)
    if parquet_path.is_file():
        return pd.read_parquet(parquet_path)
    return None


def _float_array(series: pd.Series) -> np.ndarray:
    return pd.to_numeric(series, errors="coerce").to_numpy(dtype=float, na_value=np.nan)


def _bucket_layoff(series: pd.Series) -> pd.Series:
    vals = _float_array(series)
    return pd.Series(
        np.select(
            [np.isnan(vals), vals <= 14, vals <= 35, vals <= 90, vals <= 183, vals > 183],
            ["first_start_or_unknown", "<=14d", "15-35d", "36-90d", "91-183d", ">183d"],
            default="unknown",
        ),
        index=series.index,
    )


def _bucket_field_size(series: pd.Series) -> pd.Series:
    vals = _float_array(series)
    return pd.Series(
        np.select(
            [vals <= 8, vals <= 11, vals >= 12],
            ["small_<=8", "medium_9-11", "large_12+"],
            default="unknown",
        ),
        index=series.index,
    )


def _bucket_draw(series: pd.Series) -> pd.Series:
    vals = _float_array(series)
    return pd.Series(
        np.select(
            [vals <= 4, vals <= 9, vals >= 10],
            ["inside_1_4", "mid_5_9", "outside_10+"],
            default="unknown",
        ),
        index=series.index,
    )


def _bucket_class_change(series: pd.Series) -> pd.Series:
    vals = _float_array(series)
    return pd.Series(
        np.select(
            [np.isnan(vals), vals > 0, vals == 0, vals < 0],
            ["unknown", "class_drop", "same_class", "class_rise"],
            default="unknown",
        ),
        index=series.index,
    )


def _meeting_block_se(race_df: pd.DataFrame, col: str) -> float | None:
    """Clustered standard error of race-level delta grouped by meeting date."""
    if "date" not in race_df.columns or len(race_df) < 2:
        return None
    meeting_means = race_df.groupby("date", sort=False)[col].mean().dropna()
    n = len(meeting_means)
    if n < 2:
        return None
    return float(meeting_means.std(ddof=1) / math.sqrt(n))


def _per_race_frame(predictions: pd.DataFrame, features: pd.DataFrame | None = None) -> pd.DataFrame:
    df = predictions.copy()
    prob_col = "model_probability" if "model_probability" in df.columns else "selected_probability"
    if prob_col not in df.columns or "target_win" not in df.columns:
        raise ValueError("Predictions must contain model_probability/selected_probability and target_win")
    df["race_id"] = df["race_id"].astype(str)
    df["horse_no"] = pd.to_numeric(df["horse_no"], errors="coerce")
    df["target_win"] = pd.to_numeric(df["target_win"], errors="coerce").fillna(0.0)
    df["_model_p"] = pd.to_numeric(df[prob_col], errors="coerce").clip(EPSILON, 1.0)
    if "market_probability" in df.columns:
        df["_market_p"] = pd.to_numeric(df["market_probability"], errors="coerce").clip(EPSILON, 1.0)
    else:
        df["_market_p"] = np.nan

    if features is not None and not features.empty:
        join_cols = [
            c for c in (
                "race_id", "horse_no", "venue", "surface", "distance", "distance_band",
                "race_class", "field_size", "draw", "days_since_last_race", "class_change",
            )
            if c in features.columns
        ]
        if {"race_id", "horse_no"} <= set(join_cols):
            feat_sub = features[join_cols].copy()
            feat_sub["race_id"] = feat_sub["race_id"].astype(str)
            feat_sub["horse_no"] = pd.to_numeric(feat_sub["horse_no"], errors="coerce")
            feat_sub = feat_sub.drop_duplicates(subset=["race_id", "horse_no"], keep="first")
            extra_cols = [c for c in join_cols if c not in {"race_id", "horse_no"} and c not in df.columns]
            if extra_cols:
                df = df.merge(
                    feat_sub[["race_id", "horse_no", *extra_cols]],
                    on=["race_id", "horse_no"],
                    how="left",
                    validate="many_to_one",
                )

    # Compute race-level field size & favorite rank for the winner.
    df["_field_size"] = df["field_size"] if "field_size" in df.columns else df.groupby("race_id")["horse_no"].transform("size")
    df["_market_rank"] = df.groupby("race_id")["_market_p"].rank(ascending=False, method="min")

    # Winner-weighted race log loss (handles dead-heats cleanly via target_win sum).
    winners = df[df["target_win"] > 0].copy()
    if winners.empty:
        return pd.DataFrame()
    winners["_w"] = winners["target_win"] / winners.groupby("race_id")["target_win"].transform("sum")
    winners["model_loss"] = -np.log(winners["_model_p"]) * winners["_w"]
    winners["market_loss"] = -np.log(winners["_market_p"]) * winners["_w"]

    agg: dict[str, Any] = {
        "model_loss": "sum",
        "market_loss": "sum",
        "_field_size": "first",
        "_market_rank": "min",
    }
    if "date" in winners.columns:
        agg["date"] = "first"
    for col in ("venue", "surface", "distance_band", "race_class", "draw", "days_since_last_race", "class_change"):
        if col in winners.columns:
            agg[col] = "first"

    races = winners.groupby("race_id", as_index=False).agg(agg)
    races["gap_vs_market"] = races["model_loss"] - races["market_loss"]
    races["field_size_bucket"] = _bucket_field_size(races["_field_size"])
    mkt_rank = _float_array(races["_market_rank"])
    races["favorite_bucket"] = np.select(
        [mkt_rank <= 1, mkt_rank <= 3, mkt_rank > 3],
        ["favorite_rank_1", "contender_rank_2_3", "longshot_rank_4+"],
        default="unknown",
    )
    if "days_since_last_race" in races.columns:
        races["layoff_bucket"] = _bucket_layoff(races["days_since_last_race"])
    if "draw" in races.columns:
        races["draw_bucket"] = _bucket_draw(races["draw"])
    if "class_change" in races.columns:
        races["class_change_bucket"] = _bucket_class_change(races["class_change"])
    return races


def slice_champion_errors(
    predictions: pd.DataFrame,
    features: pd.DataFrame | None = None,
    *,
    dimension: str = "all",
    top_k: int = 8,
    min_races: int = 5,
) -> dict[str, Any]:
    """Identify development-fold race slices where champion loses the most log-loss vs market."""
    if dimension != "all" and dimension not in SUPPORTED_SLICE_DIMENSIONS:
        raise ValueError(f"Unsupported slice dimension: {dimension}. Allowed: {SUPPORTED_SLICE_DIMENSIONS}")
    races = _per_race_frame(predictions, features)
    if races.empty:
        return {"total_races": 0, "overall": {}, "slices": []}

    overall = {
        "races": int(len(races)),
        "champion_log_loss": round(float(races["model_loss"].mean()), 6),
        "market_log_loss": round(float(races["market_loss"].mean()), 6) if races["market_loss"].notna().any() else None,
        "gap_vs_market": round(float(races["gap_vs_market"].mean()), 6) if races["gap_vs_market"].notna().any() else None,
        "meeting_block_se": _meeting_block_se(races, "gap_vs_market"),
    }

    dims = SUPPORTED_SLICE_DIMENSIONS if dimension == "all" else (dimension,)
    rows = []
    for dim in dims:
        if dim not in races.columns:
            continue
        for value, group in races.groupby(dim, dropna=False):
            if len(group) < min_races:
                continue
            gap = float(group["gap_vs_market"].mean()) if group["gap_vs_market"].notna().any() else None
            se = _meeting_block_se(group, "gap_vs_market")
            rows.append({
                "dimension": dim,
                "slice": "missing" if pd.isna(value) else str(value),
                "races": int(len(group)),
                "champion_log_loss": round(float(group["model_loss"].mean()), 6),
                "market_log_loss": round(float(group["market_loss"].mean()), 6) if group["market_loss"].notna().any() else None,
                "gap_vs_market": round(gap, 6) if gap is not None else None,
                "meeting_block_se": round(se, 6) if se is not None else None,
            })
    rows.sort(key=lambda r: (-(r["gap_vs_market"] if r["gap_vs_market"] is not None else r["champion_log_loss"]), -r["races"]))
    return {
        "scope": "development_folds_only",
        "total_races": int(len(races)),
        "overall": overall,
        "available_dimensions": [d for d in SUPPORTED_SLICE_DIMENSIONS if d in races.columns],
        "slices": rows[:max(1, int(top_k))],
    }


def inspect_feature_coverage(features: pd.DataFrame, columns: list[str], *, max_columns: int = 30) -> dict[str, Any]:
    """Return non-null coverage, distinct counts, and date span for requested dev predictors."""
    requested = list(columns)[:max_columns]
    has_date = "date" in features.columns
    dates = pd.to_datetime(features["date"], errors="coerce") if has_date else None
    report = {}
    total = len(features)
    for col in requested:
        if col not in features.columns:
            report[col] = {"present": False}
            continue
        series = features[col]
        nonnull_mask = series.notna()
        nonnull = int(nonnull_mask.sum())
        entry: dict[str, Any] = {
            "present": True,
            "dtype": str(series.dtype),
            "nonnull": nonnull,
            "total": total,
            "coverage_rate": round(nonnull / total, 4) if total else 0.0,
            "distinct": int(series.nunique(dropna=True)),
        }
        if pd.api.types.is_numeric_dtype(series) and nonnull > 0:
            numeric = pd.to_numeric(series, errors="coerce").dropna()
            if not numeric.empty:
                entry.update(
                    mean=round(float(numeric.mean()), 6),
                    std=round(float(numeric.std()), 6) if len(numeric) > 1 else 0.0,
                    min=round(float(numeric.min()), 6),
                    max=round(float(numeric.max()), 6),
                )
        if has_date and nonnull > 0 and dates is not None:
            valid_dates = dates.loc[nonnull_mask].dropna()
            if not valid_dates.empty:
                entry["first_date"] = str(valid_dates.min().date())
                entry["last_date"] = str(valid_dates.max().date())
        report[col] = entry
    return {"total_rows": total, "columns": report}
