"""Comprehensive unit and Armageddon tests for Pillar 1 methodology upgrades."""

from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import ValidationError

from ima.belief_ledger import build_belief_ledger
from ima.feature_sets import BASELINE_SCHEMA, FeatureSchema
from ima.modeling import (
    FieldSizeTemperatureCalibrator,
    LightGBMRaceSoftmaxModel,
    MarketBlend,
    RaceConditionalLogitModel,
    RaceProbabilityModel,
    TemperatureCalibrator,
    compute_exponential_time_decay_weights,
    conditional_loss_gradient,
    group_softmax,
    race_log_loss,
)
from ima.performance_probit import GaussianRaceProbit, _race_groups
from ima.pipeline_graph import PipelineGraph, fit_pipeline_graph
from ima.planner_request_guard import semantic_preflight
from ima.proposal_audit import audit_decisions
from ima.research_executor import (
    RecipeExecutionRequest,
    execute_recipe,
    preparation_dependency_id,
)
from ima.research_expansion import PlannerDecision, _native_threads
from ima.research_planner_examples import (
    adapter_recipe_examples,
    heterogeneous_pool_recipe_examples,
)
from ima.research_resources import JobWorkload, _family_cost
from ima.research_search import _default_space
from ima.research_specs import (
    CALIBRATION_PARAMETER_CONTRACTS,
    CalibrationSpec,
    MODEL_PARAMETER_CONTRACTS,
    PipelineRecipe,
    ResearchProposal,
)
from ima.research_planner_tools import ScientistToolContext
from ima.research_store import ResearchLedger


def _make_synthetic_conditional_logit_races(
    n_races: int = 240,
    *,
    field_sizes: tuple[int, ...] = (4, 6, 12, 14),
    seed: int = 7,
    start_date: str = "2024-01-01",
    days_per_meeting: int = 4,
    races_per_meeting: int = 4,
    signal_strength: float = 2.2,
    flip_after_race: int | None = None,
) -> pd.DataFrame:
    """Generate deterministic multi-race dataset from a true conditional logit DGP."""
    rng = np.random.default_rng(seed)
    rows: list[dict[str, object]] = []
    base_ts = pd.Timestamp(start_date)
    for r in range(n_races):
        meeting_idx = r // races_per_meeting
        race_no = (r % races_per_meeting) + 1
        race_date = base_ts + pd.Timedelta(days=meeting_idx * days_per_meeting)
        race_id = f"R{r:04d}"
        n_runners = field_sizes[r % len(field_sizes)]
        f1 = rng.normal(0.0, 1.0, size=n_runners)
        f2 = rng.normal(0.0, 1.0, size=n_runners)
        f3 = rng.normal(0.0, 1.0, size=n_runners)
        sign = -1.0 if (flip_after_race is not None and r >= flip_after_race) else 1.0
        # Nonlinear interaction + strong linear strength so trees and softmax both shine.
        logits = sign * signal_strength * (0.9 * f1 + 0.5 * f2 + 0.35 * np.tanh(f1 * f2))
        logits = logits - np.max(logits)
        true_probs = np.exp(logits) / np.sum(np.exp(logits))
        winner_idx = int(rng.choice(n_runners, p=true_probs))

        # Market probability is a noisy version of true probability.
        mkt_logits = np.log(np.clip(true_probs, 1e-12, 1.0)) + rng.normal(0.0, 0.35, size=n_runners)
        mkt_logits = mkt_logits - np.max(mkt_logits)
        mkt_probs = np.exp(mkt_logits) / np.sum(np.exp(mkt_logits))

        venue = "ST" if r % 2 == 0 else "HV"
        for i in range(n_runners):
            win = 1 if i == winner_idx else 0
            rows.append({
                "race_id": race_id,
                "date": race_date,
                "race_no": race_no,
                "horse_no": i + 1,
                "horse_id": f"H{(r * 17 + i) % 180:04d}",
                "field_size": n_runners,
                "target_win": win,
                "target_probability": float(win),
                "market_probability": float(mkt_probs[i]),
                "win_odds": float(1.0 / max(mkt_probs[i], 1e-3)),
                "result": 1 if win else (i + 2),
                "finishing_status": "FINISHED",
                "f1": float(f1[i]),
                "f2": float(f2[i]),
                "f3": float(f3[i]),
                "venue": venue,
                "course": "A" if i % 2 == 0 else "B",
                "surface": "turf",
                "horse_rating": float(60.0 + 10.0 * f1[i]),
                "actual_weight": float(120.0 + 4.0 * f2[i]),
                "declared_weight": float(1100.0 + 30.0 * f3[i]),
                "draw": i + 1,
                "distance": 1200 if r % 2 == 0 else 1600,
                "race_class": 3,
                "prior_win_rate": float(np.clip(0.15 + 0.08 * f1[i], 0.01, 0.9)),
                "days_since_last_race": float(21.0 + 5.0 * abs(f3[i])),
                "last_speed_ratio": float(1.0 + 0.02 * f2[i]),
            })
    return pd.DataFrame(rows)


SYNTH_SCHEMA = FeatureSchema(
    name="synth-v1",
    numeric=("f1", "f2", "f3"),
    categorical=("venue", "course"),
)


class LightGBMRaceSoftmaxTests(unittest.TestCase):
    def test_exact_simplex_edge_cases_and_unordered_races(self) -> None:
        df = _make_synthetic_conditional_logit_races(n_races=40, field_sizes=(2, 6, 12), seed=11)
        # Add an all-NaN numeric column and shuffle rows so races are non-contiguous.
        df["all_nan"] = np.nan
        df = df.sample(frac=1.0, random_state=3).reset_index(drop=True)
        schema = FeatureSchema("edge", numeric=("f1", "f2", "all_nan"), categorical=("venue",))
        model = RaceProbabilityModel(
            kind="lightgbm_race_softmax",
            parameters={"n_estimators": 25, "learning_rate": 0.08, "num_leaves": 7, "min_child_samples": 10},
            random_state=42,
            feature_schema=schema,
        ).fit(df)

        # Predict on single-horse race, ties, and unseen categorical value.
        test_rows = pd.DataFrame([
            {"race_id": "SINGLE", "f1": 0.5, "f2": -0.2, "all_nan": np.nan, "venue": "UNSEEN_TRACK"},
            {"race_id": "TIE", "f1": 1.0, "f2": 1.0, "all_nan": np.nan, "venue": "ST"},
            {"race_id": "TIE", "f1": 1.0, "f2": 1.0, "all_nan": np.nan, "venue": "ST"},
            {"race_id": "INTERLEAVED_A", "f1": 2.0, "f2": 0.5, "all_nan": np.nan, "venue": "HV"},
            {"race_id": "INTERLEAVED_B", "f1": -1.0, "f2": 0.1, "all_nan": np.nan, "venue": "ST"},
            {"race_id": "INTERLEAVED_A", "f1": -2.0, "f2": -0.5, "all_nan": np.nan, "venue": "HV"},
            {"race_id": "INTERLEAVED_B", "f1": 1.0, "f2": 0.2, "all_nan": np.nan, "venue": "ST"},
        ])
        probs = model.predict_proba(test_rows)
        self.assertTrue(np.isfinite(probs).all())
        self.assertTrue(np.all((probs > 0.0) & (probs <= 1.0)))
        sums = pd.Series(probs).groupby(test_rows["race_id"].to_numpy()).sum()
        np.testing.assert_allclose(sums.to_numpy(), np.ones(len(sums)), atol=1e-12)
        self.assertAlmostEqual(float(probs[0]), 1.0, places=12)
        self.assertAlmostEqual(float(probs[1]), 0.5, places=12)
        self.assertAlmostEqual(float(probs[2]), 0.5, places=12)

        # Pickle round-trip produces bit-identical predictions.
        restored = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(probs, restored.predict_proba(test_rows), atol=0.0, rtol=0.0)

    def test_tiny_fixture_clamps_min_child_samples_and_learns_splits(self) -> None:
        tiny = _make_synthetic_conditional_logit_races(n_races=4, field_sizes=(4,), seed=5)
        model = LightGBMRaceSoftmaxModel(
            parameters={"n_estimators": 20, "learning_rate": 0.1, "num_leaves": 7, "min_child_samples": 100},
            random_state=42,
            feature_schema=SYNTH_SCHEMA,
        ).fit(tiny)
        raw = model.predict_raw_margin(tiny)
        self.assertGreater(float(np.std(raw)), 1e-4)

    def test_all_constant_or_nan_features_fallback_cleanly_to_uniform(self) -> None:
        tiny = _make_synthetic_conditional_logit_races(n_races=6, field_sizes=(4,), seed=9)
        tiny["const_num"] = 1.0
        tiny["nan_num"] = np.nan
        tiny["const_cat"] = "ONLY"
        schema = FeatureSchema("const", numeric=("const_num", "nan_num"), categorical=("const_cat",))
        model = LightGBMRaceSoftmaxModel(feature_schema=schema).fit(tiny)
        probs = model.predict_proba(tiny)
        np.testing.assert_allclose(probs, np.full(len(tiny), 0.25), atol=1e-12)

    def test_race_softmax_beats_rowwise_boosted_on_conditional_logit_dgp(self) -> None:
        full = _make_synthetic_conditional_logit_races(
            n_races=360, field_sizes=(4, 14), seed=21, signal_strength=2.5
        )
        train = full.loc[full["race_id"] < "R0240"].reset_index(drop=True)
        test = full.loc[full["race_id"] >= "R0240"].reset_index(drop=True)

        lgbm = RaceProbabilityModel(
            kind="lightgbm_race_softmax",
            parameters={
                "n_estimators": 120,
                "learning_rate": 0.05,
                "num_leaves": 15,
                "min_child_samples": 15,
                "reg_lambda": 2.0,
            },
            random_state=42,
            feature_schema=SYNTH_SCHEMA,
        ).fit(train)
        boosted = RaceProbabilityModel(
            kind="boosted",
            parameters={"max_iter": 120, "learning_rate": 0.05, "max_leaf_nodes": 15, "l2_regularization": 2.0},
            random_state=42,
            feature_schema=SYNTH_SCHEMA,
        ).fit(train)

        p_lgbm = lgbm.predict_proba(test)
        p_boosted = boosted.predict_proba(test)
        loss_lgbm = race_log_loss(p_lgbm, test)
        loss_boosted = race_log_loss(p_boosted, test)
        self.assertLess(loss_lgbm, loss_boosted)

        # Favorite rank-1 calibration error: |mean(p_fav) - mean(y_fav)| should be tighter for race softmax.
        def fav_cal_error(probs: np.ndarray) -> float:
            ranked = test.assign(_p=probs).sort_values(["race_id", "_p"], ascending=[True, False])
            favs = ranked.groupby("race_id").head(1)
            return abs(float(favs["_p"].mean() - favs["target_win"].mean()))

        self.assertLess(fav_cal_error(p_lgbm), fav_cal_error(p_boosted) + 0.03)

    def test_specs_search_guard_and_resources_registration(self) -> None:
        # V2 rejects lightgbm_race_softmax; V3 accepts it.
        with self.assertRaises(ValidationError):
            PipelineRecipe(schema_version=2, model={"kind": "lightgbm_race_softmax"})
        recipe = PipelineRecipe(
            schema_version=3,
            model={
                "kind": "lightgbm_race_softmax",
                "parameters": {
                    "learning_rate": 0.04,
                    "n_estimators": 150,
                    "num_leaves": 31,
                    "max_depth": 6,
                    "min_child_samples": 20,
                    "reg_lambda": 2.0,
                    "reg_alpha": 0.1,
                    "colsample_bytree": 0.8,
                    "subsample": 0.85,
                    "min_split_gain": 0.01,
                },
            },
        )
        self.assertEqual(recipe.model.kind, "lightgbm_race_softmax")
        with self.assertRaises(ValidationError):
            PipelineRecipe(
                schema_version=3,
                target={"kind": "ranking_strength"},
                model={"kind": "lightgbm_race_softmax"},
                calibration={"kind": "none"},
                blend={"kind": "none"},
            )
        space = _default_space("lightgbm_race_softmax")
        self.assertTrue(set(space) <= set(MODEL_PARAMETER_CONTRACTS["lightgbm_race_softmax"]))
        proposal = ResearchProposal(
            proposal_id="p-lgbm",
            evidence_ids=("ev1",),
            hypothesis="Test native race softmax GBDT",
            changed_axes=("model_family",),
            recipe=recipe,
            search_space=space,
            expected_observation="Lower race log loss",
            falsification_rule="Worse than boosted",
            max_trials=2,
        )
        self.assertEqual(proposal.recipe.model.kind, "lightgbm_race_softmax")

        # Planner request guard allows lightgbm_race_softmax in fold-local learned-feature graphs.
        graph_recipe = PipelineRecipe(
            schema_version=3,
            model={"kind": "lightgbm_race_softmax"},
            transforms=({"kind": "signed_log1p", "parameters": {"columns": ["prior_win_rate"]}},),
            pipeline_graph={
                "graph_id": "lgbm-graph",
                "primary_node_id": "lgbm",
                "fundamental_node_id": "lgbm",
                "output_node_id": "lgbm",
                "nodes": [
                    {"node_id": "lgbm", "kind": "estimator", "parameters": {"model_kind": "lightgbm_race_softmax"}},
                ],
            },
        )
        decision = PlannerDecision(
            decision_id="D000001",
            evidence_id="ev1",
            trial_budget=1,
            programs=(ResearchProposal(
                proposal_id="p-graph",
                evidence_ids=("ev1",),
                hypothesis="Fold-local transform + race softmax graph",
                changed_axes=("pipeline_composition", "transform"),
                recipe=graph_recipe,
                expected_observation="Valid preflight",
                falsification_rule="Worse log loss",
                max_trials=1,
                fixed_parameters=True,
            ),),
        )
        validated = semantic_preflight(decision, {"decision_id": "D000001", "evidence_id": "ev1", "completed_trial_index": []})
        self.assertEqual(len(validated.programs), 1)

        # Resource cost & thread allocation support lightgbm_race_softmax.
        workload = JobWorkload(
            stage="fit",
            family="lightgbm_race_softmax",
            rows=5000,
            generated_features=0,
            selected_features=20,
            folds=3,
            search_settings={"n_estimators": 300},
            implementation_revision="rev",
            dependency_versions={"python": "3.12"},
        )
        _, wall = _family_cost(workload)
        self.assertGreater(wall, 0.0)
        self.assertGreaterEqual(_native_threads(recipe, 5000, 4), 2)


class FieldSizeCalibrationAndParamsTests(unittest.TestCase):
    def test_field_size_calibrator_recovers_slope_and_beats_constant_temperature(self) -> None:
        rng = np.random.default_rng(101)
        rows = []
        raw_probs = []
        true_a = 0.05
        true_b = -0.65  # Small fields need sharper scale; large fields need flatter scale.
        for r in range(400):
            n_runners = 4 if r % 2 == 0 else 14
            race_id = f"C{r:04d}"
            raw_logits = rng.normal(0.0, 1.3, size=n_runners)
            p_raw = group_softmax(raw_logits, np.array([race_id] * n_runners))
            scale = np.exp(true_a + true_b * np.log(n_runners / 12.0))
            p_true = group_softmax(scale * np.log(np.clip(p_raw, 1e-12, 1.0)), np.array([race_id] * n_runners))
            winner = int(rng.choice(n_runners, p=p_true))
            for i in range(n_runners):
                rows.append({
                    "race_id": race_id,
                    "target_win": 1 if i == winner else 0,
                    "target_probability": 1.0 if i == winner else 0.0,
                })
                raw_probs.append(float(p_raw[i]))
        frame = pd.DataFrame(rows)
        probs = np.asarray(raw_probs, dtype=float)
        split = frame["race_id"] < "C0250"
        cal_frame, eval_frame = frame.loc[split].reset_index(drop=True), frame.loc[~split].reset_index(drop=True)
        cal_p, eval_p = probs[split.to_numpy()], probs[~split.to_numpy()]

        fs_cal = FieldSizeTemperatureCalibrator.fit(cal_p, cal_frame, l2=0.05)
        const_cal = TemperatureCalibrator.fit(cal_p, cal_frame)

        self.assertLess(fs_cal.b, -0.25)
        q_fs = fs_cal.transform(eval_p, eval_frame["race_id"])
        q_const = const_cal.transform(eval_p, eval_frame["race_id"])
        np.testing.assert_allclose(
            pd.Series(q_fs).groupby(eval_frame["race_id"].to_numpy()).sum().to_numpy(),
            1.0,
            atol=1e-12,
        )
        self.assertLess(race_log_loss(q_fs, eval_frame), race_log_loss(q_const, eval_frame))

    def test_executor_honors_calibration_and_blend_parameters_and_graph_calibrate(self) -> None:
        df = _make_synthetic_conditional_logit_races(n_races=96, field_sizes=(6, 12), seed=33)
        protocol = {"min_train_races": 24, "calibration_races": 12, "score_races": 12, "max_folds": 2}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = root / "features.parquet"
            df.to_parquet(dataset_path, index=False)

            def run(attempt_id: str, recipe: PipelineRecipe):
                req = RecipeExecutionRequest(
                    attempt_id=attempt_id,
                    proposal_id="p1",
                    trial_number=1,
                    recipe=recipe,
                    dataset_path=dataset_path,
                    output_dir=root / "trials" / attempt_id,
                    protocol_parameters=protocol,
                )
                res = execute_recipe(req)
                self.assertEqual(res.status, "completed", res.error)
                return res, pd.read_csv(res.artifacts["predictions"])

            # 1) Mutating recipe.calibration.parameters["temperature"] changes model_probability.
            r_sharp = PipelineRecipe(
                schema_version=3,
                model={"kind": "lightgbm_race_softmax", "parameters": {"n_estimators": 20, "num_leaves": 7}},
                calibration={"kind": "temperature", "parameters": {"temperature": 0.4}},
                blend={"kind": "market_softmax", "parameters": {"fundamental_weight": 0.2, "market_weight": 0.8}},
            )
            r_flat = PipelineRecipe(
                schema_version=3,
                model={"kind": "lightgbm_race_softmax", "parameters": {"n_estimators": 20, "num_leaves": 7}},
                calibration={"kind": "temperature", "parameters": {"temperature": 2.5}},
                blend={"kind": "market_softmax", "parameters": {"fundamental_weight": 0.9, "market_weight": 0.1}},
            )
            res_sharp, pred_sharp = run("a-sharp", r_sharp)
            res_flat, pred_flat = run("a-flat", r_flat)
            self.assertGreater(
                float(np.max(np.abs(pred_sharp["model_probability"] - pred_flat["model_probability"]))),
                0.05,
            )
            self.assertAlmostEqual(res_sharp.metrics["folds"][0]["blend_fundamental_weight"], 0.2, places=6)
            self.assertAlmostEqual(res_sharp.metrics["folds"][0]["blend_market_weight"], 0.8, places=6)
            self.assertAlmostEqual(res_flat.metrics["folds"][0]["blend_fundamental_weight"], 0.9, places=6)

            # 2) field_size_temperature flat recipe and graph calibrate node both execute cleanly.
            r_fs = PipelineRecipe(
                schema_version=3,
                model={"kind": "lightgbm_race_softmax", "parameters": {"n_estimators": 20, "num_leaves": 7}},
                calibration={"kind": "field_size_temperature", "parameters": {"l2": 0.5}},
                blend={"kind": "market_softmax", "parameters": {"l2": 0.5, "max_weight": 2.0}},
            )
            _, pred_fs = run("a-fs", r_fs)
            sums = pred_fs.groupby(["fold_id", "race_id"])["model_probability"].sum()
            np.testing.assert_allclose(sums.to_numpy(), 1.0, atol=1e-8)

            # 3) Graph calibrate node with field_size_temperature and heterogeneous pool.
            r_graph = PipelineRecipe(
                schema_version=3,
                model={"kind": "lightgbm_race_softmax", "parameters": {"n_estimators": 15, "num_leaves": 7}},
                calibration={"kind": "none"},
                blend={"kind": "none"},
                pipeline_graph={
                    "graph_id": "het-fs-cal",
                    "primary_node_id": "lgbm",
                    "fundamental_node_id": "cal",
                    "output_node_id": "cal",
                    "date_column": "date",
                    "n_splits": 2,
                    "min_train_dates": 2,
                    "nodes": [
                        {"node_id": "benter", "kind": "estimator", "parameters": {
                            "model_kind": "benter_conditional_logit", "model_parameters": {"l2": 1.0},
                        }},
                        {"node_id": "lgbm", "kind": "estimator", "parameters": {
                            "model_kind": "lightgbm_race_softmax",
                            "model_parameters": {"n_estimators": 15, "num_leaves": 7},
                        }},
                        {"node_id": "pool", "kind": "weighted_probability_pool",
                         "inputs": ["benter", "lgbm"], "parameters": {"weights": [0.5, 0.5]}},
                        {"node_id": "cal", "kind": "calibrate", "inputs": ["pool"],
                         "parameters": {"kind": "field_size_temperature", "l2": 0.5}},
                    ],
                },
            )
            res_graph, pred_graph = run("a-graph", r_graph)
            self.assertEqual(res_graph.status, "completed")
            sums_g = pred_graph.groupby(["fold_id", "race_id"])["model_probability"].sum()
            np.testing.assert_allclose(sums_g.to_numpy(), 1.0, atol=1e-8)


class TimeDecayWeightingTests(unittest.TestCase):
    def test_exponential_time_decay_weights_properties_and_validation(self) -> None:
        self.assertIsNone(compute_exponential_time_decay_weights(pd.DataFrame(), None))
        frame = pd.DataFrame({
            "race_id": ["R1", "R1", "R2", "R2", "R3", "R3"],
            "date": ["2024-01-01", "2024-01-01", "2024-04-10", "2024-04-10", "2024-07-19", "2024-07-19"],
        })
        w = compute_exponential_time_decay_weights(frame, half_life_days=100.0)
        self.assertIsNotNone(w)
        self.assertAlmostEqual(float(np.mean(w)), 1.0, places=12)
        self.assertAlmostEqual(float(w[0]), float(w[1]), places=12)
        self.assertAlmostEqual(float(w[2]), float(w[3]), places=12)
        self.assertAlmostEqual(float(w[4]), float(w[5]), places=12)
        # 100-day gap -> exact factor of 0.5.
        self.assertAlmostEqual(float(w[2] / w[4]), 0.5, places=6)
        self.assertAlmostEqual(float(w[0] / w[2]), 0.5, places=6)

        # Identical dates -> all 1.0.
        same_date = pd.DataFrame({"race_id": ["R1", "R1", "R2", "R2"], "date": ["2024-05-01"] * 4})
        np.testing.assert_allclose(compute_exponential_time_decay_weights(same_date, 30.0), np.ones(4))

        # Extreme half-lives remain finite, positive, mean 1.0.
        for hl in (7.0, 10000.0):
            w_ext = compute_exponential_time_decay_weights(frame, half_life_days=hl)
            self.assertTrue(np.isfinite(w_ext).all() and np.all(w_ext > 0.0))
            self.assertAlmostEqual(float(np.mean(w_ext)), 1.0, places=12)

        for bad in (0.0, -10.0, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                compute_exponential_time_decay_weights(frame, half_life_days=bad)  # type: ignore[arg-type]

    def test_weighted_analytic_gradients_match_finite_differences(self) -> None:
        df = _make_synthetic_conditional_logit_races(n_races=12, field_sizes=(4, 6), seed=41)
        weights = compute_exponential_time_decay_weights(df, half_life_days=14.0)
        assert weights is not None

        # 1) Conditional logit weighted gradient parity.
        x = df[["f1", "f2", "f3"]].to_numpy(dtype=float)
        y = df["target_win"].to_numpy(dtype=float)
        codes, races = pd.factorize(df["race_id"], sort=False)
        race_counts = np.bincount(codes, minlength=len(races))
        race_w = np.bincount(codes, weights=weights, minlength=len(races)) / race_counts
        coef = np.array([0.4, -0.3, 0.2], dtype=float)
        loss0, grad = conditional_loss_gradient(coef, x, y, codes, len(races), l2=0.5, race_weights=race_w)
        eps = 1e-6
        fd = np.zeros_like(coef)
        for j in range(len(coef)):
            step = np.zeros_like(coef)
            step[j] = eps
            lp, _ = conditional_loss_gradient(coef + step, x, y, codes, len(races), l2=0.5, race_weights=race_w)
            lm, _ = conditional_loss_gradient(coef - step, x, y, codes, len(races), l2=0.5, race_weights=race_w)
            fd[j] = (lp - lm) / (2 * eps)
        np.testing.assert_allclose(grad, fd, rtol=1e-5, atol=1e-6)

        # 2) GaussianRaceProbit weighted gradient parity (heteroscedastic=True).
        probit = GaussianRaceProbit(("f1", "f2"), heteroscedastic=True, l2=0.2, scale_l2=0.3, quadrature_order=32)
        px, pcodes = probit._matrix(df, fit=True)
        pgroups = _race_groups(pcodes)
        pwinners = [int(np.argmax(y[g])) for g in pgroups]
        params = np.array([0.3, -0.2, 0.15, -0.1], dtype=float)
        _, pgrad = probit._objective_and_gradient(params, px, pcodes, pgroups, pwinners, sample_weight=weights)
        pfd = np.zeros_like(params)
        for j in range(len(params)):
            step = np.zeros_like(params)
            step[j] = eps
            lp, _ = probit._objective_and_gradient(params + step, px, pcodes, pgroups, pwinners, sample_weight=weights)
            lm, _ = probit._objective_and_gradient(params - step, px, pcodes, pgroups, pwinners, sample_weight=weights)
            pfd[j] = (lp - lm) / (2 * eps)
        np.testing.assert_allclose(pgrad, pfd, rtol=1e-4, atol=1e-5)

    def test_time_decay_adapts_to_regime_shift_across_all_estimators(self) -> None:
        # First 160 races have positive signal; last 60 training races + 40 test races have flipped signal!
        full = _make_synthetic_conditional_logit_races(
            n_races=260,
            field_sizes=(6,),
            seed=77,
            days_per_meeting=7,
            races_per_meeting=2,
            signal_strength=2.5,
            flip_after_race=160,
        )
        train = full.loc[full["race_id"] < "R0220"].reset_index(drop=True)
        test = full.loc[full["race_id"] >= "R0220"].reset_index(drop=True)
        weights = compute_exponential_time_decay_weights(train, half_life_days=45.0)
        assert weights is not None

        for kind, params in (
            ("lightgbm_race_softmax", {"n_estimators": 50, "learning_rate": 0.08, "num_leaves": 7}),
            ("boosted", {"max_iter": 50, "learning_rate": 0.08, "max_leaf_nodes": 7}),
            ("benter_conditional_logit", {"l2": 0.5}),
            ("logit", {"C": 1.0}),
        ):
            with self.subTest(kind=kind):
                unweighted = RaceProbabilityModel(kind=kind, parameters=params, random_state=42, feature_schema=SYNTH_SCHEMA).fit(train)
                weighted = RaceProbabilityModel(kind=kind, parameters=params, random_state=42, feature_schema=SYNTH_SCHEMA).fit(
                    train, sample_weight=weights
                )
                loss_unw = race_log_loss(unweighted.predict_proba(test), test)
                loss_w = race_log_loss(weighted.predict_proba(test), test)
                self.assertLess(loss_w, loss_unw - 0.15)

        # Also test GaussianRaceProbit directly.
        probit_unw = GaussianRaceProbit(("f1", "f2"), l2=0.5, max_iter=100, quadrature_order=32).fit(train)
        probit_w = GaussianRaceProbit(("f1", "f2"), l2=0.5, max_iter=100, quadrature_order=32).fit(
            train, sample_weight=weights
        )
        self.assertLess(
            race_log_loss(probit_w.predict_proba(test), test),
            race_log_loss(probit_unw.predict_proba(test), test) - 0.15,
        )

    def test_time_decay_spec_cache_sharing_and_proposal_audit(self) -> None:
        with self.assertRaises(ValidationError):
            PipelineRecipe(schema_version=2, time_decay_half_life_days=180.0)
        with self.assertRaises(ValidationError):
            PipelineRecipe(schema_version=3, time_decay_half_life_days=0.0)
        with self.assertRaises(ValidationError):
            PipelineRecipe(schema_version=3, time_decay_half_life_days=True)  # type: ignore[arg-type]

        base = PipelineRecipe(schema_version=3, model={"kind": "lightgbm_race_softmax"})
        decayed = PipelineRecipe(
            schema_version=3,
            model={"kind": "lightgbm_race_softmax"},
            time_decay_half_life_days=180.0,
        )
        self.assertNotEqual(base.recipe_hash(), decayed.recipe_hash())
        self.assertEqual(
            preparation_dependency_id(base, "ds-hash", {"n_folds": 3}),
            preparation_dependency_id(decayed, "ds-hash", {"n_folds": 3}),
        )

        # proposal_audit accepts time_decay_half_life_days under dataset_window or hyperparameters.
        evidence = {
            "evidence_id": "e1",
            "completed_trial_index": [{"attempt_id": "parent-1", "recipe": base.canonical_payload()}],
        }
        decision = {
            "decision_id": "D000001",
            "evidence_id": "e1",
            "trial_budget": 1,
            "programs": [
                ResearchProposal(
                    proposal_id="p-decay",
                    parent_trial_ids=("parent-1",),
                    evidence_ids=("e1",),
                    hypothesis="Test exponential recency weighting",
                    changed_axes=("dataset_window",),
                    recipe=decayed,
                    expected_observation="Better recent-fold log loss",
                    falsification_rule="No improvement",
                    max_trials=1,
                    fixed_parameters=True,
                ).model_dump(mode="json")
            ],
        }
        audit = audit_decisions([decision], evidence)
        undeclared = [f for f in audit["findings"] if f["code"] == "undeclared_recipe_changes"]
        self.assertEqual(undeclared, [])


class PlannerExamplesLedgerAndPruningTests(unittest.TestCase):
    def test_adapter_and_heterogeneous_pool_examples_validate(self) -> None:
        adapter_validated = [PipelineRecipe.model_validate(item) for item in adapter_recipe_examples()]
        self.assertEqual(len(adapter_validated), 3)
        pool_validated = [PipelineRecipe.model_validate(item) for item in heterogeneous_pool_recipe_examples()]
        self.assertTrue(any(
            r.model.kind == "lightgbm_race_softmax"
            and r.pipeline_graph is not None
            and any(n["kind"] == "weighted_probability_pool" for n in r.pipeline_graph["nodes"])
            for r in pool_validated
        ))
        self.assertTrue(any(
            r.model.kind == "lightgbm_race_softmax"
            and r.pipeline_graph is not None
            and any(n["kind"] == "learned_probability_pool" for n in r.pipeline_graph["nodes"])
            for r in pool_validated
        ))

    def test_belief_ledger_winning_single_mutations_fold_deltas_paired_se_and_byte_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            campaign = Path(tmp)
            ledger = ResearchLedger(campaign / "ledger.sqlite")

            # Build parent + 2 children predictions across 6 meetings (2 folds x 3 meetings).
            def write_preds(attempt_id: str, win_probs: list[float]) -> None:
                rows = []
                for idx, p_win in enumerate(win_probs):
                    fold_id = "fold-1" if idx < 6 else "fold-2"
                    date = f"2025-01-{(idx // 2) + 1:02d}"
                    race_id = f"R{idx:03d}"
                    rows.extend([
                        {"fold_id": fold_id, "race_id": race_id, "date": date, "race_no": 1, "horse_no": 1,
                         "target_win": 1, "model_probability": p_win, "market_probability": 0.55},
                        {"fold_id": fold_id, "race_id": race_id, "date": date, "race_no": 1, "horse_no": 2,
                         "target_win": 0, "model_probability": 1.0 - p_win, "market_probability": 0.45},
                    ])
                tdir = campaign / "trials" / attempt_id
                tdir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(rows).to_csv(tdir / "predictions.csv", index=False)

            rec_parent = ledger.reserve_attempt("sig-parent", {
                "program_id": "P0",
                "recipe": {"model": {"kind": "boosted"}, "target": {"kind": "win_probability"}},
                "changed_axes": ["model_family"],
            })
            write_preds(rec_parent.attempt_id, [0.45] * 12)
            ledger.complete_attempt(rec_parent.attempt_id, {
                "status": "completed",
                "objective_name": "development_fundamental_race_log_loss",
                "objective_value": 0.80,
                "metrics": {
                    "objective_source": "model",
                    "folds": [
                        {"fold_id": "fold-1", "model": {"race_log_loss": 0.82}},
                        {"fold_id": "fold-2", "model": {"race_log_loss": 0.78}},
                    ],
                },
            })

            # Write programs.jsonl for child1 so parent resolution works via programs.jsonl too!
            (campaign / "search").mkdir(parents=True, exist_ok=True)
            (campaign / "search" / "programs.jsonl").write_text(json.dumps({
                "program_id": "P1",
                "proposal": {
                    "parent_trial_ids": [rec_parent.attempt_id],
                    "changed_axes": ["model_family"],
                },
            }) + "\n")

            rec_win = ledger.reserve_attempt("sig-win", {
                "program_id": "P1",
                "recipe": {"model": {"kind": "lightgbm_race_softmax"}, "target": {"kind": "win_probability"}},
            })
            write_preds(rec_win.attempt_id, [0.60, 0.58, 0.62, 0.59, 0.61, 0.57, 0.63, 0.60, 0.58, 0.64, 0.59, 0.61])
            ledger.complete_attempt(rec_win.attempt_id, {
                "status": "completed",
                "objective_name": "development_fundamental_race_log_loss",
                "objective_value": 0.52,
                "metrics": {
                    "objective_source": "model",
                    "folds": [
                        {"fold_id": "fold-1", "model": {"race_log_loss": 0.54}},
                        {"fold_id": "fold-2", "model": {"race_log_loss": 0.50}},
                    ],
                },
            })

            # Worsening child must NOT appear in winning_single_mutations.
            rec_lose = ledger.reserve_attempt("sig-lose", {
                "program_id": "P2",
                "parent_trial_ids": [rec_parent.attempt_id],
                "changed_axes": ["calibration"],
                "recipe": {"model": {"kind": "boosted"}, "target": {"kind": "win_probability"}},
            })
            write_preds(rec_lose.attempt_id, [0.35] * 12)
            ledger.complete_attempt(rec_lose.attempt_id, {
                "status": "completed",
                "objective_name": "development_fundamental_race_log_loss",
                "objective_value": 0.95,
                "metrics": {
                    "objective_source": "model",
                    "folds": [
                        {"fold_id": "fold-1", "model": {"race_log_loss": 0.96}},
                        {"fold_id": "fold-2", "model": {"race_log_loss": 0.94}},
                    ],
                },
            })

            belief = build_belief_ledger(campaign)
            winners = belief["winning_single_mutations"]
            self.assertEqual(len(winners), 1)
            w0 = winners[0]
            self.assertEqual(w0["attempt_id"], rec_win.attempt_id)
            self.assertEqual(w0["parent_attempt_id"], rec_parent.attempt_id)
            self.assertEqual(w0["changed_axes"], ["model_family"])
            self.assertAlmostEqual(w0["improvement"], 0.28, places=6)
            self.assertEqual(w0["folds_improved"], 2)
            self.assertEqual(w0["n_folds"], 2)
            self.assertEqual(w0["fold_deltas"], [-0.28, -0.28])
            self.assertIn("paired_meeting_se", w0)
            self.assertIn("paired_z_score", w0)
            self.assertLess(w0["paired_z_score"], -3.0)

            # recent_outcomes also carries fold_deltas and paired stats.
            win_recent = next(r for r in belief["recent_outcomes"] if r["attempt_id"] == rec_win.attempt_id)
            self.assertEqual(win_recent["fold_deltas"], [-0.28, -0.28])
            self.assertEqual(win_recent["folds_improved"], 2)

            # Byte budget cap is strictly respected even under a tight cap.
            compact = build_belief_ledger(campaign, max_bytes=2048)
            self.assertLessEqual(len(json.dumps(compact, separators=(",", ":"), default=str).encode("utf-8")), 2048)

    def test_opt_in_fold1_prune_margin_terminates_early_and_preserves_cache_id(self) -> None:
        df = _make_synthetic_conditional_logit_races(n_races=120, field_sizes=(6,), seed=55)
        recipe = PipelineRecipe(
            schema_version=3,
            model={"kind": "lightgbm_race_softmax", "parameters": {"n_estimators": 15, "num_leaves": 7}},
        )
        base_protocol = {"min_train_races": 24, "calibration_races": 12, "score_races": 12, "max_folds": 3}
        prune_protocol = base_protocol | {"fold1_prune_margin": 0.01, "reference_fold1_race_log_loss": 0.01}

        # preparation_dependency_id must not bust cache when fold1 pruning args are set.
        self.assertEqual(
            preparation_dependency_id(recipe, "ds-hash", base_protocol),
            preparation_dependency_id(recipe, "ds-hash", prune_protocol),
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dataset_path = root / "features.parquet"
            df.to_parquet(dataset_path, index=False)

            # 1) Default (no pruning) completes all 3 folds.
            res_full = execute_recipe(RecipeExecutionRequest(
                attempt_id="full-3f",
                proposal_id="p1",
                trial_number=1,
                recipe=recipe,
                dataset_path=dataset_path,
                output_dir=root / "trials" / "full-3f",
                protocol_parameters=base_protocol,
            ))
            self.assertEqual(res_full.status, "completed")
            self.assertEqual(len(res_full.metrics["folds"]), 3)
            self.assertNotIn("pruned_after_fold_1", res_full.metrics)

            # 2) Tight Fold-1 margin prunes after Fold 1 without running Folds 2..3.
            res_pruned = execute_recipe(RecipeExecutionRequest(
                attempt_id="pruned-1f",
                proposal_id="p1",
                trial_number=2,
                recipe=recipe,
                dataset_path=dataset_path,
                output_dir=root / "trials" / "pruned-1f",
                protocol_parameters=prune_protocol,
            ))
            self.assertEqual(res_pruned.status, "pruned")
            self.assertTrue(res_pruned.metrics.get("pruned_after_fold_1"))
            self.assertEqual(len(res_pruned.metrics["folds"]), 1)

            # 3) Generous margin completes all 3 folds cleanly.
            res_pass = execute_recipe(RecipeExecutionRequest(
                attempt_id="pass-3f",
                proposal_id="p1",
                trial_number=3,
                recipe=recipe,
                dataset_path=dataset_path,
                output_dir=root / "trials" / "pass-3f",
                protocol_parameters=base_protocol,
                fold1_prune_margin=5.0,
                reference_fold1_race_log_loss=10.0,
            ))
            self.assertEqual(res_pass.status, "completed")
            self.assertEqual(len(res_pass.metrics["folds"]), 3)

    def test_v3_drop_feature_families_and_calibration_parameter_contracts(self) -> None:
        v3_only_families = (
            "gear_changes",
            "pace_pressure_map",
            "empirical_bayes_context",
            "sectionals_and_steward_nlp",
        )
        with tempfile.TemporaryDirectory() as tmp:
            ctx = ScientistToolContext(
                Path(tmp),
                evidence_bundle={"decision_id": "D000010", "evidence_id": "EV-10"},
                limits={"trial_ceiling": 10, "max_new_programs": 4},
            )
            for fam in v3_only_families:
                with self.subTest(v3_family=fam):
                    recipe = PipelineRecipe(
                        schema_version=3,
                        feature_schema="notebook-rich-v3",
                        drop_feature_families=(fam,),
                        model={"kind": "lightgbm_race_softmax"},
                    )
                    self.assertEqual(recipe.drop_feature_families, (fam,))

                    draft = {
                        "decision_id": "D000010",
                        "evidence_id": "EV-10",
                        "trial_budget": 1,
                        "programs": [
                            {
                                "proposal_id": f"p-drop-{fam}",
                                "evidence_ids": ["EV-10"],
                                "hypothesis": f"Ablate {fam} on notebook-rich-v3",
                                "changed_axes": ["feature_family"],
                                "recipe": recipe.canonical_payload(),
                                "expected_observation": "Measure family ablation impact",
                                "falsification_rule": "Log loss worsens",
                                "max_trials": 1,
                                "fixed_parameters": True,
                            }
                        ],
                    }
                    res = ctx.validate_proposal_draft(decision=draft)
                    self.assertTrue(res["valid"], f"Expected valid draft for {fam}, got {res}")

                    # v1/v2 schemas must still reject v3-only families via validate_recipe().
                    for legacy_schema in ("baseline-v1", "benter-rich-v1", "notebook-rich-v2"):
                        with self.assertRaises(ValidationError):
                            PipelineRecipe(
                                schema_version=3,
                                feature_schema=legacy_schema,
                                drop_feature_families=(fam,),
                            )

        # CalibrationSpec parameter contracts accept every valid fit_calibrator key.
        self.assertEqual(set(CALIBRATION_PARAMETER_CONTRACTS), {"none", "temperature", "field_size_temperature"})
        self.assertEqual(CalibrationSpec(kind="none", parameters={}).parameters, {})
        self.assertEqual(CalibrationSpec(kind="temperature", parameters={"temperature": 1.25}).parameters, {"temperature": 1.25})
        self.assertEqual(
            CalibrationSpec(kind="temperature", parameters={"min_temperature": 0.1, "max_temperature": 5.0}).parameters,
            {"min_temperature": 0.1, "max_temperature": 5.0},
        )
        self.assertEqual(
            CalibrationSpec(kind="temperature", parameters={"min_temperature": None, "max_temperature": None}).parameters,
            {"min_temperature": None, "max_temperature": None},
        )
        self.assertEqual(
            CalibrationSpec(kind="field_size_temperature", parameters={"l2": 0.0, "a": -0.2, "b": 0.35}).parameters,
            {"l2": 0.0, "a": -0.2, "b": 0.35},
        )

        # Invalid CalibrationSpec parameters are rejected.
        invalid_cases = [
            ("field_size_temperature", {"l2": -1.0}),
            ("field_size_temperature", {"l2": True}),
            ("field_size_temperature", {"l2": float("nan")}),
            ("field_size_temperature", {"a": float("inf")}),
            ("field_size_temperature", {"bogus": 1}),
            ("temperature", {"bogus": 1}),
            ("temperature", {"temperature": 0.0}),
            ("temperature", {"temperature": -0.5}),
            ("temperature", {"temperature": True}),
            ("temperature", {"temperature": float("inf")}),
            ("temperature", {"min_temperature": 0.0}),
            ("temperature", {"max_temperature": -1.0}),
            ("temperature", {"min_temperature": 2.0, "max_temperature": 1.0}),
            ("temperature", {"min_temperature": 1.5, "max_temperature": 1.5}),
            ("none", {"l2": 1.0}),
        ]
        for kind, params in invalid_cases:
            with self.subTest(cal_kind=kind, params=params):
                with self.assertRaises(ValidationError):
                    CalibrationSpec(kind=kind, parameters=params)

    def test_market_softmax_accepts_legacy_weight_for_campaign_replay(self) -> None:
        from pydantic import ValidationError
        from ima.research_specs import BlendSpec

        spec = BlendSpec(kind="market_softmax", parameters={"weight": 0.7})
        self.assertEqual(spec.parameters, {"weight": 0.7})
        for bad in ({"weight": -0.1}, {"weight": 1.5}, {"weight": True}, {"bogus": 0.5}):
            with self.assertRaises(ValidationError):
                BlendSpec(kind="market_softmax", parameters=bad)


if __name__ == "__main__":
    unittest.main()
