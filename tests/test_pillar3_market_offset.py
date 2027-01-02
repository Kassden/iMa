"""Comprehensive tests for Pillar 3: Stage-2 Benter market-offset & multi-market blends."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from ima.feature_sets import BASELINE_SCHEMA, FeatureSchema
from ima.modeling import (
    MarketBlend,
    MultiMarketBlend,
    RaceConditionalLogitModel,
    TemperatureCalibrator,
    extract_place_market_probability,
    fit_multi_market_blend,
    group_softmax,
    race_log_loss,
)
from ima.pipeline_graph import PipelineGraph, fit_graph
from ima.research_executor import RecipeExecutionRequest, execute_recipe
from ima.research_model_package import load_research_package
from ima.research_models import (
    LinearMarketOffsetBlend,
    RaceGroupedSoftmaxOffsetGBDT,
    _filter_offset_schema,
    apply_stage2_blend,
    fit_stage2_blend,
)
from ima.research_specs import (
    BlendSpec,
    PipelineRecipe,
    RecipeValidationError,
    V6_PORTFOLIO_VERSION,
)


def _make_synthetic_market_dataset(
    *,
    n_races: int = 360,
    field_size: int = 8,
    seed: int = 2027,
    mode: str = "nonlinear_mispricing",
) -> pd.DataFrame:
    """Create a multi-date horse racing dataset with controlled market pricing structure."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    start_date = pd.Timestamp("2022-01-01")
    for r in range(n_races):
        day = start_date + pd.Timedelta(days=int(r // 4) * 3)
        race_id = f"R{r:04d}"
        x1 = rng.normal(0.0, 1.0, size=field_size)
        x2 = rng.normal(0.0, 1.0, size=field_size)
        x3 = rng.normal(0.0, 1.0, size=field_size)
        x4 = rng.normal(0.0, 1.0, size=field_size)
        gear_choices = rng.choice(["B", "TT", "NONE"], size=field_size, p=[0.3, 0.3, 0.4])
        gear_bonus = np.where(gear_choices == "B", 0.9, np.where(gear_choices == "TT", -0.4, 0.0))

        z_private = rng.normal(0.0, 1.0, size=field_size)
        market_logit = 1.4 * x1 + 1.1 * x2 + 1.8 * z_private
        if mode == "nonlinear_mispricing":
            # Nonlinear closing-kick x hot-pace interaction systematically unpriced by market,
            # while market has strong private information z_private unavailable to fundamental model.
            mispricing = 1.3 * (x3 * x4) + 0.9 * ((x3 > 0.6) & (x4 > 0.6)).astype(float)
            true_logit = market_logit + mispricing
        elif mode == "linear_mispricing":
            mispricing = 1.1 * x3 + gear_bonus
            true_logit = market_logit + mispricing
        elif mode == "bayes_optimal_market":
            true_logit = market_logit
        elif mode == "place_market_edge":
            # Win market misses a hidden signal captured by the place pool.
            hidden_place_signal = rng.normal(0.0, 1.2, size=field_size)
            true_logit = 0.7 * market_logit + 1.2 * hidden_place_signal
            place_logit = 0.4 * market_logit + 1.5 * hidden_place_signal
        else:
            raise ValueError(f"Unknown mode: {mode}")

        market_probs = np.exp(market_logit - np.max(market_logit))
        market_probs /= market_probs.sum()
        true_probs = np.exp(true_logit - np.max(true_logit))
        true_probs /= true_probs.sum()

        if mode == "place_market_edge":
            place_probs = np.exp(place_logit - np.max(place_logit))
            place_probs /= place_probs.sum()
        else:
            place_probs = np.full(field_size, np.nan)

        winner = int(rng.choice(field_size, p=true_probs))
        order = np.argsort(-true_logit)
        ranks = np.empty(field_size, dtype=int)
        # Ensure winner is rank 1.
        other = [i for i in order if i != winner]
        ranks[winner] = 1
        for pos, idx in enumerate(other, start=2):
            ranks[idx] = pos

        for i in range(field_size):
            rows.append({
                "date": day,
                "race_id": race_id,
                "race_no": (r % 4) + 1,
                "horse_no": i + 1,
                "horse_id": f"H{(r * field_size + i) % 120:03d}",
                "field_size": field_size,
                "venue": "ST" if r % 2 == 0 else "HV",
                "config": "A",
                "course": "A",
                "going": "GOOD",
                "surface": 0.0,
                "horse_country": "AUS",
                "horse_type": "G",
                "horse_gear": str(gear_choices[i]),
                "horse_age": float(4 + (i % 4)),
                "horse_rating": float(60.0 + 8.0 * x1[i]),
                "declared_weight": float(1100.0 + 30.0 * x2[i]),
                "actual_weight": float(122.0 + 5.0 * x3[i]),
                "draw": float(i + 1),
                "distance": 1400.0,
                "race_class": 3.0,
                "prize": 1_000_000.0,
                "prior_starts": float(5 + (i % 6)),
                "prior_win_rate": float(np.clip(0.15 + 0.05 * x4[i], 0.01, 0.9)),
                "prior_top3_rate": float(np.clip(0.40 + 0.05 * x1[i], 0.01, 0.95)),
                "prior_avg_result": float(np.clip(5.0 - x2[i], 1.0, 12.0)),
                "prior_avg_odds": float(np.clip(8.0 - x3[i], 1.5, 40.0)),
                "last_result": float(np.clip(4.0 - x4[i], 1.0, 12.0)),
                "days_since_last_race": 21.0,
                "jockey_starts": 50.0,
                "jockey_win_rate": float(np.clip(0.12 + 0.03 * x1[i], 0.01, 0.5)),
                "jockey_top3_rate": 0.35,
                "trainer_starts": 50.0,
                "trainer_win_rate": float(np.clip(0.11 + 0.03 * x2[i], 0.01, 0.5)),
                "trainer_top3_rate": 0.33,
                "x1": float(x1[i]),
                "x2": float(x2[i]),
                "x3": float(x3[i]),
                "x4": float(x4[i]),
                "market_probability": float(market_probs[i]),
                "win_odds": float(1.0 / np.clip(market_probs[i], 1e-6, 1.0)),
                "place_market_probability": float(place_probs[i]) if np.isfinite(place_probs[i]) else np.nan,
                "place_odds": float(1.0 / np.clip(place_probs[i] * 2.5, 1e-6, 1.0)) if np.isfinite(place_probs[i]) else np.nan,
                "result": float(ranks[i]),
                "target_win": 1.0 if i == winner else 0.0,
                "target_probability": 1.0 if i == winner else 0.0,
                "finish_seconds": float(82.0 + 0.2 * ranks[i]),
            })
    return pd.DataFrame(rows)


class Pillar3MarketOffsetTests(unittest.TestCase):
    def test_gbdt_market_offset_captures_nonlinear_mispricing_and_beats_calibrated_market(self):
        frame = _make_synthetic_market_dataset(n_races=420, field_size=8, seed=101, mode="nonlinear_mispricing")
        schema = FeatureSchema("synthetic-nonlinear", ("x1", "x2", "x3", "x4"), ("horse_gear",))
        races = frame["race_id"].unique()
        train = frame[frame["race_id"].isin(races[:240])].reset_index(drop=True)
        cal = frame[frame["race_id"].isin(races[240:330])].reset_index(drop=True)
        score = frame[frame["race_id"].isin(races[330:])].reset_index(drop=True)

        # Standalone linear fundamental model misses the nonlinear x3 * x4 interaction.
        fund_model = RaceConditionalLogitModel(l2=1.0, feature_schema=schema).fit(train)
        cal_fund = fund_model.predict_proba(cal)
        score_fund = fund_model.predict_proba(score)

        # Calibrated market baseline & 2-scalar market_softmax blend.
        mkt_cal = TemperatureCalibrator.fit(cal["market_probability"].to_numpy(), cal)
        score_cal_mkt = mkt_cal.transform(score["market_probability"].to_numpy(), score["race_id"])
        cal_mkt_loss = race_log_loss(score_cal_mkt, score)

        two_scalar = MarketBlend.fit(cal_fund, cal["market_probability"].to_numpy(), cal)
        two_scalar_probs = two_scalar.transform(score_fund, score["market_probability"].to_numpy(), score["race_id"])
        two_scalar_loss = race_log_loss(two_scalar_probs, score)

        # Stage-2 GBDT market-offset residual learner.
        gbdt_offset = RaceGroupedSoftmaxOffsetGBDT(
            parameters={
                "n_estimators": 140,
                "learning_rate": 0.05,
                "num_leaves": 15,
                "max_depth": 4,
                "min_child_samples": 20,
                "reg_lambda": 10.0,
                "colsample_bytree": 1.0,
                "l2": 1e-3,
            },
            random_state=42,
        ).fit(train, cal, cal_fund, schema)

        offset_probs = gbdt_offset.transform(score_fund, score["market_probability"].to_numpy(), score)
        offset_loss = race_log_loss(offset_probs, score)

        totals = pd.Series(offset_probs).groupby(score["race_id"]).sum()
        np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-10)
        self.assertGreater(gbdt_offset.residual_weight, 0.1)
        self.assertLess(two_scalar.fundamental_weight, 0.35)
        self.assertLess(offset_loss, cal_mkt_loss - 0.05)
        self.assertLess(offset_loss, two_scalar_loss - 0.05)
        self.assertEqual(
            set(gbdt_offset.weights.keys()),
            {"market_weight", "fundamental_weight", "residual_weight"},
        )

    def test_linear_market_offset_captures_linear_and_categorical_mispricing(self):
        frame = _make_synthetic_market_dataset(n_races=360, field_size=8, seed=202, mode="linear_mispricing")
        # Inject missing values to verify imputation path cleanly.
        frame.loc[frame.index % 17 == 0, "x2"] = np.nan
        schema = FeatureSchema("synthetic-linear", ("x1", "x2", "x3", "x4"), ("horse_gear",))
        races = frame["race_id"].unique()
        train = frame[frame["race_id"].isin(races[:200])].reset_index(drop=True)
        cal = frame[frame["race_id"].isin(races[200:280])].reset_index(drop=True)
        score = frame[frame["race_id"].isin(races[280:])].reset_index(drop=True)

        # Deliberately weak fundamental model (uses only x1, x2) so residual carries the mispricing.
        weak_schema = FeatureSchema("weak", ("x1", "x2"), ())
        fund_model = RaceConditionalLogitModel(l2=2.0, feature_schema=weak_schema).fit(train)
        cal_fund = fund_model.predict_proba(cal)
        score_fund = fund_model.predict_proba(score)

        mkt_cal = TemperatureCalibrator.fit(cal["market_probability"].to_numpy(), cal)
        cal_mkt_loss = race_log_loss(
            mkt_cal.transform(score["market_probability"].to_numpy(), score["race_id"]), score
        )

        lin_offset = LinearMarketOffsetBlend(
            parameters={"l2": 2.0, "gate_l2": 1e-3}
        ).fit(train, cal, cal_fund, schema)
        offset_probs = lin_offset.transform(score_fund, score["market_probability"].to_numpy(), score)
        offset_loss = race_log_loss(offset_probs, score)

        totals = pd.Series(offset_probs).groupby(score["race_id"]).sum()
        np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-10)
        self.assertGreater(lin_offset.residual_weight, 0.1)
        self.assertLess(offset_loss, cal_mkt_loss - 0.05)

    def test_noise_immunity_shrinks_residual_weight_when_market_is_bayes_optimal(self):
        gbdt_weights: list[float] = []
        lin_weights: list[float] = []
        gbdt_deltas: list[float] = []
        lin_deltas: list[float] = []

        for seed in (10, 20, 50):
            frame = _make_synthetic_market_dataset(n_races=640, field_size=8, seed=seed, mode="bayes_optimal_market")
            rng = np.random.default_rng(seed + 1000)
            for col in ("noise_a", "noise_b", "noise_c", "noise_d"):
                frame[col] = rng.normal(0.0, 1.0, size=len(frame))
            noise_schema = FeatureSchema("pure-noise", ("noise_a", "noise_b", "noise_c", "noise_d"), ())
            races = frame["race_id"].unique()
            train = frame[frame["race_id"].isin(races[:200])].reset_index(drop=True)
            cal = frame[frame["race_id"].isin(races[200:500])].reset_index(drop=True)
            score = frame[frame["race_id"].isin(races[500:])].reset_index(drop=True)

            uniform_cal = np.full(len(cal), 1.0 / 8.0)
            uniform_score = np.full(len(score), 1.0 / 8.0)
            mkt_cal = TemperatureCalibrator.fit(cal["market_probability"].to_numpy(), cal)
            cal_mkt_loss = race_log_loss(
                mkt_cal.transform(score["market_probability"].to_numpy(), score["race_id"]), score
            )

            gbdt_offset = RaceGroupedSoftmaxOffsetGBDT(random_state=42).fit(
                train, cal, uniform_cal, noise_schema
            )
            gbdt_loss = race_log_loss(
                gbdt_offset.transform(uniform_score, score["market_probability"].to_numpy(), score),
                score,
            )
            lin_offset = LinearMarketOffsetBlend(parameters={"l2": 50.0, "gate_l2": 1e-3}).fit(
                train, cal, uniform_cal, noise_schema
            )
            lin_loss = race_log_loss(
                lin_offset.transform(uniform_score, score["market_probability"].to_numpy(), score),
                score,
            )
            gbdt_weights.append(gbdt_offset.residual_weight)
            lin_weights.append(lin_offset.residual_weight)
            gbdt_deltas.append(gbdt_loss - cal_mkt_loss)
            lin_deltas.append(lin_loss - cal_mkt_loss)

        # Calibration shrinkage drives residual weights near zero and prevents blowup on pure noise.
        self.assertLess(float(np.mean(gbdt_weights)), 0.15)
        self.assertLess(float(np.mean(lin_weights)), 0.15)
        self.assertLess(float(np.max(gbdt_deltas)), 0.01)
        self.assertLess(float(np.max(lin_deltas)), 0.01)

    def test_offset_learners_forbid_market_and_target_columns_as_split_features(self):
        frame = _make_synthetic_market_dataset(n_races=90, field_size=6, seed=404, mode="nonlinear_mispricing")
        tainted_schema = FeatureSchema(
            "tainted",
            ("x1", "x3", "market_probability", "win_odds", "place_odds", "target_win"),
            ("horse_gear",),
        )
        races = frame["race_id"].unique()
        train = frame[frame["race_id"].isin(races[:50])].reset_index(drop=True)
        cal = frame[frame["race_id"].isin(races[50:75])].reset_index(drop=True)
        cal_fund = np.full(len(cal), 1.0 / 6.0)

        gbdt = RaceGroupedSoftmaxOffsetGBDT(parameters={"n_estimators": 20}).fit(
            train, cal, cal_fund, tainted_schema
        )
        lin = LinearMarketOffsetBlend(parameters={"l2": 10.0}).fit(
            train, cal, cal_fund, tainted_schema
        )
        self.assertEqual(gbdt.numeric_columns, ("x1", "x3"))
        self.assertEqual(lin.numeric_columns, ("x1", "x3"))

    def test_filter_offset_schema_adversarial_market_odds_and_outcome_rejection(self):
        adversarial_numeric = (
            "calibrated_market_probability",
            "raw_market_probability",
            "market_odds",
            "morning_odds",
            "live_odds",
            "win_market_probability",
            "finishing_status",
            "dividend",
            "dividends",
            "lengths_behind",
            "lengths_raw",
            "running_position",
            "speed_ratio_raw",
            "late_gain_raw",
            "position_sec1_raw",
            "position_sec2_raw",
            "position_sec3_raw",
            "position_sec4_raw",
            "finish_time",
            "finish_time_seconds",
            "result",
            "finish_position",
            "target_top3",
            "Market_Consensus_Prob",
            "Closing_Odds",
        )
        legitimate_numeric = (
            "x1",
            "last_win_odds",
            "prior_odds_mean",
            "avg_win_odds_3",
            "prior_avg_odds",
        )
        adversarial_cat = ("finishing_status", "running_position", "market_tier")
        legitimate_cat = ("horse_gear", "venue")

        filtered = _filter_offset_schema(
            FeatureSchema(
                "adversarial-offset",
                (*legitimate_numeric, *adversarial_numeric),
                (*legitimate_cat, *adversarial_cat),
            )
        )
        self.assertEqual(filtered.numeric, legitimate_numeric)
        self.assertEqual(filtered.categorical, legitimate_cat)
        for col in adversarial_numeric:
            self.assertNotIn(col, filtered.numeric)
        for col in adversarial_cat:
            self.assertNotIn(col, filtered.categorical)

    def test_multi_market_blend_with_place_signal_and_graceful_nan_fallback(self):
        frame = _make_synthetic_market_dataset(n_races=240, field_size=8, seed=505, mode="place_market_edge")
        races = frame["race_id"].unique()
        cal = frame[frame["race_id"].isin(races[:140])].reset_index(drop=True)
        score = frame[frame["race_id"].isin(races[140:])].reset_index(drop=True)

        cal_fund = np.full(len(cal), 1.0 / 8.0)
        score_fund = np.full(len(score), 1.0 / 8.0)

        blend = fit_multi_market_blend(cal_fund, cal["market_probability"].to_numpy(), cal)
        self.assertIsInstance(blend, MultiMarketBlend)
        self.assertGreater(blend.place_market_weight, 0.2)
        self.assertIsNotNone(blend.fallback_blend)

        multi_probs = apply_stage2_blend(blend, score_fund, score["market_probability"].to_numpy(), score)
        two_probs = blend.fallback_blend.transform(
            score_fund, score["market_probability"].to_numpy(), score["race_id"]
        )
        self.assertLess(race_log_loss(multi_probs, score), race_log_loss(two_probs, score) - 0.05)

        # Score-time graceful fallback when place_market_probability & place_odds are missing/all-NaN.
        score_missing = score.drop(columns=["place_market_probability", "place_odds"])
        fallback_probs = apply_stage2_blend(
            blend, score_fund, score_missing["market_probability"].to_numpy(), score_missing
        )
        np.testing.assert_allclose(fallback_probs, two_probs, rtol=1e-12, atol=1e-12)

        # Fit-time graceful fallback when calibration lacks place_market_probability and place_odds.
        cal_missing = cal.drop(columns=["place_market_probability", "place_odds"])
        fit_fallback = fit_multi_market_blend(
            cal_fund, cal_missing["market_probability"].to_numpy(), cal_missing
        )
        self.assertIsInstance(fit_fallback, MarketBlend)

        # All-NaN place columns also fall back cleanly.
        cal_nan = cal.copy()
        cal_nan["place_market_probability"] = np.nan
        cal_nan["place_odds"] = np.nan
        fit_nan_fallback = fit_multi_market_blend(
            cal_fund, cal_nan["market_probability"].to_numpy(), cal_nan
        )
        self.assertIsInstance(fit_nan_fallback, MarketBlend)

        # Fallback to 1 / place_odds when place_market_probability is absent.
        cal_odds_only = cal.drop(columns=["place_market_probability"])
        extracted, cov = extract_place_market_probability(cal_odds_only)
        self.assertIsNotNone(extracted)
        self.assertAlmostEqual(cov, 1.0)
        odds_blend = fit_multi_market_blend(
            cal_fund, cal_odds_only["market_probability"].to_numpy(), cal_odds_only
        )
        self.assertIsInstance(odds_blend, MultiMarketBlend)
        self.assertGreater(odds_blend.place_market_weight, 0.2)

    def test_bit_for_bit_fundamental_isolation_and_package_replay_across_all_blends(self):
        frame = _make_synthetic_market_dataset(n_races=96, field_size=6, seed=606, mode="nonlinear_mispricing")
        # Include valid place odds on half the dataset tests and verify full replay.
        frame["place_market_probability"] = frame["market_probability"] * 0.8 + 0.2 / 6.0

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            dataset_path = tmp_path / "races.csv"
            frame.to_csv(dataset_path, index=False)

            scrambled = frame.copy()
            rng = np.random.default_rng(777)
            raw_m = rng.uniform(0.05, 1.0, size=len(scrambled))
            scrambled["market_probability"] = group_softmax(np.log(raw_m), scrambled["race_id"])
            scrambled["win_odds"] = 1.0 / scrambled["market_probability"]
            scrambled_path = tmp_path / "races_scrambled.csv"
            scrambled.to_csv(scrambled_path, index=False)

            protocol = {
                "max_folds": 2,
                "score_races": 16,
                "calibration_races": 16,
                "min_train_races": 32,
                "whole_meeting_boundaries": False,
            }

            results = {}
            for blend_kind in (
                "none",
                "market_softmax",
                "multi_market_softmax",
                "linear_market_offset",
                "gbdt_market_offset",
            ):
                blend_params = {"n_estimators": 25, "min_child_samples": 10} if blend_kind == "gbdt_market_offset" else {}
                recipe = PipelineRecipe.model_validate({
                    "schema_version": 3,
                    "feature_schema": "baseline-v1",
                    "model": {"kind": "benter_conditional_logit", "parameters": {"l2": 1.0}},
                    "calibration": {"kind": "temperature", "parameters": {}},
                    "blend": {"kind": blend_kind, "parameters": blend_params},
                    "seed": 42,
                })
                req = RecipeExecutionRequest(
                    attempt_id=f"att-{blend_kind}",
                    proposal_id="prop-iso",
                    trial_number=1,
                    recipe=recipe,
                    dataset_path=dataset_path,
                    output_dir=tmp_path / f"out-{blend_kind}",
                    protocol_parameters=protocol,
                    portfolio_version=V6_PORTFOLIO_VERSION,
                )
                res = execute_recipe(req)
                self.assertEqual(res.status, "completed", res.error)
                results[blend_kind] = res

            # Also run gbdt_market_offset on scrambled market_probability / win_odds.
            scrambled_recipe = PipelineRecipe.model_validate({
                "schema_version": 3,
                "feature_schema": "baseline-v1",
                "model": {"kind": "benter_conditional_logit", "parameters": {"l2": 1.0}},
                "calibration": {"kind": "temperature", "parameters": {}},
                "blend": {"kind": "gbdt_market_offset", "parameters": {"n_estimators": 25, "min_child_samples": 10}},
                "seed": 42,
            })
            scrambled_res = execute_recipe(RecipeExecutionRequest(
                attempt_id="att-scrambled",
                proposal_id="prop-iso",
                trial_number=2,
                recipe=scrambled_recipe,
                dataset_path=scrambled_path,
                output_dir=tmp_path / "out-scrambled",
                protocol_parameters=protocol,
                portfolio_version=V6_PORTFOLIO_VERSION,
            ))
            self.assertEqual(scrambled_res.status, "completed", scrambled_res.error)

            baseline_obj = results["none"].objective_value
            baseline_fold_losses = [f["model"]["race_log_loss"] for f in results["none"].metrics["folds"]]
            for name, res in list(results.items()) + [("scrambled_gbdt", scrambled_res)]:
                self.assertEqual(res.objective_name, "development_fundamental_race_log_loss")
                self.assertEqual(res.objective_value, baseline_obj, f"Objective drifted for {name}")
                fold_losses = [f["model"]["race_log_loss"] for f in res.metrics["folds"]]
                self.assertEqual(fold_losses, baseline_fold_losses, f"Fold model loss drifted for {name}")

            # Verify fold telemetry & persisted FittedWinRecipeModel replay parity.
            for blend_kind in ("multi_market_softmax", "linear_market_offset", "gbdt_market_offset"):
                res = results[blend_kind]
                last_fold = res.metrics["folds"][-1]
                self.assertEqual(last_fold["blend_kind"], blend_kind)
                self.assertIsNotNone(last_fold["blend_market_weight"])
                self.assertIsNotNone(last_fold["blend_fundamental_weight"])
                if blend_kind in {"linear_market_offset", "gbdt_market_offset"}:
                    self.assertIsNotNone(last_fold["blend_residual_weight"])
                else:
                    self.assertIsNotNone(last_fold["blend_place_market_weight"])

                package = load_research_package(Path(res.artifacts["package"]))
                preds = pd.read_csv(res.artifacts["predictions"])
                last_fold_id = last_fold["fold_id"]
                last_preds = preds[preds["fold_id"] == last_fold_id].reset_index(drop=True)
                score_slice = frame[frame["race_id"].isin(last_preds["race_id"].unique())].copy()
                # Match predictions row ordering.
                score_slice = score_slice.sort_values(
                    ["date", "race_no", "race_id", "horse_no"], kind="stable"
                ).reset_index(drop=True)
                replayed_fund = package.model.predict_fundamental_proba(score_slice)
                replayed_sel = package.model.predict_proba(score_slice)
                np.testing.assert_allclose(
                    replayed_fund, last_preds["model_probability"].to_numpy(), rtol=1e-10, atol=1e-10
                )
                np.testing.assert_allclose(
                    replayed_sel, last_preds["selected_probability"].to_numpy(), rtol=1e-10, atol=1e-10
                )

    def test_pipeline_graph_market_blend_nodes_and_validation(self):
        frame = _make_synthetic_market_dataset(n_races=80, field_size=6, seed=808, mode="nonlinear_mispricing")
        frame["place_market_probability"] = frame["market_probability"] * 0.85 + 0.15 / 6.0
        races = frame["race_id"].unique()
        train = frame[frame["race_id"].isin(races[:44])].reset_index(drop=True)
        cal = frame[frame["race_id"].isin(races[44:64])].reset_index(drop=True)
        score = frame[frame["race_id"].isin(races[64:])].reset_index(drop=True)
        schema = FeatureSchema("graph-test", ("x1", "x2", "x3", "x4"), ("horse_gear",))

        fundamental_outputs = {}
        for blend_kind in ("market_softmax", "multi_market_softmax", "linear_market_offset", "gbdt_market_offset"):
            node_params = {"kind": blend_kind}
            if blend_kind == "gbdt_market_offset":
                node_params.update({"n_estimators": 20, "min_child_samples": 10})
            graph_dict = {
                "graph_id": f"graph-{blend_kind}",
                "primary_node_id": "base",
                "fundamental_node_id": "base",
                "output_node_id": "blend",
                "date_column": "date",
                "n_splits": 3,
                "min_train_dates": 2,
                "nodes": [
                    {
                        "node_id": "base",
                        "kind": "estimator",
                        "parameters": {"model_kind": "benter_conditional_logit", "model_parameters": {"l2": 1.0}},
                    },
                    {
                        "node_id": "blend",
                        "kind": "market_blend",
                        "inputs": ["base"],
                        "parameters": node_params,
                        "output": {"kind": "win_probability", "target": "win_probability", "unit": "probability", "market": True},
                    },
                ],
            }
            # Validate via PipelineRecipe schema_version=3 too.
            recipe = PipelineRecipe.model_validate({
                "schema_version": 3,
                "model": {"kind": "benter_conditional_logit"},
                "calibration": {"kind": "none"},
                "blend": {"kind": "none"},
                "pipeline_graph": graph_dict,
            })
            self.assertEqual(recipe.blend.kind, "none")

            fitted = fit_graph(graph_dict, train, cal, schema, seed=42)
            fund = fitted.predict_fundamental_proba(score)
            sel = fitted.predict_proba(score)
            fundamental_outputs[blend_kind] = fund
            totals = pd.Series(sel).groupby(score["race_id"]).sum()
            np.testing.assert_allclose(totals.to_numpy(), 1.0, atol=1e-10)
            blend_fits = [c for c in fitted.fit_report["component_fits"] if c["node_id"] == "blend"]
            self.assertEqual(blend_fits[-1]["blend_kind"], blend_kind)

        # Fundamental predictions are bit-for-bit identical across all graph market_blend kinds.
        ref = fundamental_outputs["market_softmax"]
        for blend_kind, fund in fundamental_outputs.items():
            np.testing.assert_array_equal(fund, ref, err_msg=f"Fundamental output changed for {blend_kind}")

        # Validation rejects market_blend with market=False or as fundamental_node_id or unknown kind.
        bad_graph_market_false = {
            "graph_id": "bad-market-false",
            "primary_node_id": "base",
            "fundamental_node_id": "base",
            "output_node_id": "blend",
            "nodes": [
                {"node_id": "base", "kind": "estimator", "parameters": {"model_kind": "benter_conditional_logit"}},
                {
                    "node_id": "blend",
                    "kind": "market_blend",
                    "inputs": ["base"],
                    "parameters": {"kind": "gbdt_market_offset"},
                    "output": {"kind": "win_probability", "target": "win_probability", "unit": "probability", "market": False},
                },
            ],
        }
        with self.assertRaises(ValueError):
            PipelineGraph.from_dict(bad_graph_market_false).validate()

        bad_graph_kind = {
            "graph_id": "bad-kind",
            "primary_node_id": "base",
            "fundamental_node_id": "base",
            "output_node_id": "blend",
            "nodes": [
                {"node_id": "base", "kind": "estimator", "parameters": {"model_kind": "benter_conditional_logit"}},
                {
                    "node_id": "blend",
                    "kind": "market_blend",
                    "inputs": ["base"],
                    "parameters": {"kind": "nonexistent_blend"},
                    "output": {"kind": "win_probability", "target": "win_probability", "unit": "probability", "market": True},
                },
            ],
        }
        with self.assertRaises(ValueError):
            PipelineGraph.from_dict(bad_graph_kind).validate()

    def test_blend_spec_version_gating_and_parameter_validation(self):
        # Schema v2 rejects new Stage-2 blend kinds.
        for kind in ("multi_market_softmax", "linear_market_offset", "gbdt_market_offset"):
            with self.assertRaises(ValueError):
                PipelineRecipe.model_validate({
                    "schema_version": 2,
                    "blend": {"kind": kind, "parameters": {}},
                })
            # Schema v3 accepts them.
            recipe = PipelineRecipe.model_validate({
                "schema_version": 3,
                "blend": {"kind": kind, "parameters": {}},
            })
            self.assertEqual(recipe.blend.kind, kind)

        # Unknown or invalid blend parameters are rejected.
        with self.assertRaises(ValueError):
            BlendSpec(kind="gbdt_market_offset", parameters={"unknown_param": 1})
        with self.assertRaises(ValueError):
            BlendSpec(kind="gbdt_market_offset", parameters={"learning_rate": -0.1})
        with self.assertRaises(ValueError):
            BlendSpec(kind="linear_market_offset", parameters={"l2": -5.0})
        with self.assertRaises(ValueError):
            BlendSpec(kind="none", parameters={"l2": 1.0})


if __name__ == "__main__":
    unittest.main()
