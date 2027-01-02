"""Race-normalized probability models, calibration, and market blending."""

from __future__ import annotations

from dataclasses import dataclass
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CATEGORICAL_FEATURES, FEATURES, NUMERIC_FEATURES
from .feature_sets import BASELINE_SCHEMA, FeatureSchema


def normalize_by_race(values: np.ndarray, race_ids: pd.Series | np.ndarray) -> np.ndarray:
    frame = pd.DataFrame({"race_id": np.asarray(race_ids), "value": np.asarray(values, dtype=float)})
    frame["value"] = frame["value"].clip(lower=1e-12)
    totals = frame.groupby("race_id")["value"].transform("sum")
    return (frame["value"] / totals).to_numpy()


def group_softmax(scores: np.ndarray, race_ids: pd.Series | np.ndarray) -> np.ndarray:
    """Vectorized numerically stable race-grouped softmax summing to 1.0 per race."""
    raw = np.asarray(scores, dtype=float)
    ids = np.asarray(race_ids)
    if raw.ndim != 1 or ids.ndim != 1 or raw.shape != ids.shape:
        raise ValueError("Scores and race IDs must be aligned one-dimensional arrays")
    if len(raw) == 0:
        return np.empty(0, dtype=float)
    if not np.isfinite(raw).all() or pd.isna(ids).any():
        raise ValueError("Scores must be finite and race IDs must not be missing")
    codes, races = pd.factorize(ids, sort=False)
    return _conditional_softmax(raw, codes, len(races))


def compute_exponential_time_decay_weights(
    frame: pd.DataFrame,
    half_life_days: float | None,
) -> np.ndarray | None:
    """Compute fold-relative exponential recency weights normalized to mean 1.0.

    All runners within the same race receive identical weight based on the race date
    relative to the latest date in `frame`.
    """
    if half_life_days is None:
        return None
    if isinstance(half_life_days, bool) or not isinstance(half_life_days, (int, float)):
        raise ValueError("time_decay_half_life_days must be a positive finite number")
    half_life = float(half_life_days)
    if not np.isfinite(half_life) or half_life <= 0.0:
        raise ValueError("time_decay_half_life_days must be a positive finite number")
    if len(frame) == 0:
        return np.empty(0, dtype=float)
    if "date" in frame.columns:
        date_col = "date"
    elif "race_date" in frame.columns:
        date_col = "race_date"
    else:
        raise ValueError("Exponential time decay requires a 'date' or 'race_date' column")
    dates = pd.to_datetime(frame[date_col], errors="raise")
    if dates.isna().any():
        raise ValueError("Exponential time decay requires non-missing race dates")
    if "race_id" in frame.columns:
        race_dates = dates.groupby(frame["race_id"]).transform("max")
    else:
        race_dates = dates
    max_date = race_dates.max()
    age_days = np.maximum(
        0.0,
        (max_date - race_dates).dt.total_seconds().to_numpy(dtype=float) / 86400.0,
    )
    weights = np.maximum(np.power(0.5, age_days / half_life), 1e-12)
    return weights / float(np.mean(weights))


def _validated_sample_weight(
    sample_weight: np.ndarray | None,
    expected_length: int,
) -> np.ndarray | None:
    if sample_weight is None:
        return None
    weights = np.asarray(sample_weight, dtype=float)
    if (
        weights.ndim != 1
        or len(weights) != expected_length
        or not np.isfinite(weights).all()
        or np.any(weights < 0.0)
        or float(np.sum(weights)) <= 0.0
    ):
        raise ValueError("sample_weight must be a finite, nonnegative 1D array with positive sum")
    return weights


def apply_public_fallback(
    fundamental: np.ndarray,
    market: np.ndarray,
    race_ids: pd.Series | np.ndarray,
    ratable: np.ndarray,
) -> np.ndarray:
    """Use public probability for unratable runners and rescale rated runners.

    This preserves first-time runners in the race without pretending that the
    fundamental model has information about them.
    """
    result = np.zeros(len(fundamental), dtype=float)
    race_ids = np.asarray(race_ids)
    ratable = np.asarray(ratable, dtype=bool)
    market = normalize_by_race(np.asarray(market, dtype=float), race_ids)
    for race_id in pd.unique(race_ids):
        mask = race_ids == race_id
        rated_mask = mask & ratable
        unrated_mask = mask & ~ratable
        result[unrated_mask] = market[unrated_mask]
        remaining = max(0.0, 1.0 - result[unrated_mask].sum())
        if rated_mask.any():
            rated = np.clip(np.asarray(fundamental)[rated_mask], 1e-12, None)
            result[rated_mask] = remaining * rated / rated.sum()
        elif unrated_mask.any():
            result[unrated_mask] = market[unrated_mask] / market[unrated_mask].sum()
    return result


def _preprocessor(feature_schema: FeatureSchema = BASELINE_SCHEMA) -> ColumnTransformer:
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=20, sparse_output=False)),
    ])
    return ColumnTransformer([
        ("numeric", numeric, list(feature_schema.numeric)),
        ("categorical", categorical, list(feature_schema.categorical)),
    ])


@dataclass
class LightGBMRaceSoftmaxModel:
    """Gradient boosted trees trained directly with race-grouped multinomial softmax NLL."""

    parameters: dict[str, Any] | None = None
    random_state: int = 17
    feature_schema: FeatureSchema = BASELINE_SCHEMA
    booster: Any = None
    numeric_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    categorical_categories: dict[str, list[str]] | None = None
    _constant_zero: bool = False

    def _prepare_features(self, frame: pd.DataFrame, *, fit: bool) -> pd.DataFrame:
        if fit:
            self.numeric_columns = tuple(self.feature_schema.numeric)
            self.categorical_columns = tuple(self.feature_schema.categorical)
            self.categorical_categories = {}
        elif self.categorical_categories is None:
            raise RuntimeError("LightGBMRaceSoftmaxModel has not been fitted")
        columns: dict[str, Any] = {}
        n_rows = len(frame)
        for col in self.numeric_columns:
            if col in frame.columns:
                columns[col] = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
            else:
                columns[col] = np.full(n_rows, np.nan, dtype=np.float64)
        for col in self.categorical_columns:
            if col in frame.columns:
                raw = frame[col].fillna("UNKNOWN").astype(str)
            else:
                raw = pd.Series(["UNKNOWN"] * n_rows, dtype=str)
            if fit:
                cats = sorted(raw.unique().tolist())
                self.categorical_categories[col] = cats
            else:
                cats = self.categorical_categories[col]
            columns[col] = pd.Categorical(raw, categories=cats)
        if not columns:
            raise ValueError("LightGBMRaceSoftmaxModel requires at least one feature column")
        return pd.DataFrame(columns)

    def fit(
        self,
        frame: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> "LightGBMRaceSoftmaxModel":
        import lightgbm as lgb

        if len(frame) == 0:
            raise ValueError("LightGBMRaceSoftmaxModel requires a non-empty training frame")
        if "race_id" not in frame.columns or "target_win" not in frame.columns:
            raise ValueError("LightGBMRaceSoftmaxModel requires 'race_id' and 'target_win' columns")
        race_ids = np.asarray(frame["race_id"])
        if pd.isna(race_ids).any():
            raise ValueError("race_id must not contain missing values")
        y = frame["target_win"].to_numpy(dtype=float)
        if not np.isfinite(y).all() or np.any(y < 0.0):
            raise ValueError("target_win must be finite and nonnegative")
        weights = _validated_sample_weight(sample_weight, len(frame))
        race_codes, races = pd.factorize(race_ids, sort=False)
        race_count = len(races)
        race_y_sum = np.bincount(race_codes, weights=y, minlength=race_count)[race_codes]

        X = self._prepare_features(frame, fit=True)
        has_signal = any(X[col].nunique(dropna=True) > 1 for col in X.columns)
        if not has_signal:
            self.booster = None
            self._constant_zero = True
            return self
        self._constant_zero = False
        params: dict[str, Any] = {
            "learning_rate": 0.05,
            "n_estimators": 200,
            "num_leaves": 31,
            "max_depth": -1,
            "min_child_samples": 20,
            "reg_lambda": 1.0,
            "reg_alpha": 0.0,
            "colsample_bytree": 1.0,
            "subsample": 1.0,
            "min_split_gain": 0.0,
        }
        params.update(self.parameters or {})

        num_boost_round = int(params.pop("n_estimators", 200))
        requested_mcs = int(params.pop("min_child_samples", 20))
        if len(X) < requested_mcs * 2:
            effective_mcs = min(requested_mcs, max(1, len(X) // 4))
        else:
            effective_mcs = requested_mcs

        raw_max_depth = params.pop("max_depth", -1)
        max_depth = -1 if raw_max_depth is None else int(raw_max_depth)
        subsample = float(params.pop("subsample", 1.0))
        colsample = float(params.pop("colsample_bytree", 1.0))
        reg_lambda = float(params.pop("reg_lambda", 1.0))
        reg_alpha = float(params.pop("reg_alpha", 0.0))
        min_split_gain = float(params.pop("min_split_gain", 0.0))
        learning_rate = float(params.pop("learning_rate", 0.05))
        num_leaves = int(params.pop("num_leaves", 31))

        try:
            num_threads = max(1, int(os.environ.get("IMA_RESEARCH_THREADS", "1")))
        except ValueError:
            num_threads = 1

        def _race_softmax_objective(preds: np.ndarray, dataset: Any) -> tuple[np.ndarray, np.ndarray]:
            maxima = np.full(race_count, -np.inf)
            np.maximum.at(maxima, race_codes, preds)
            exp_s = np.exp(preds - maxima[race_codes])
            totals = np.bincount(race_codes, weights=exp_s, minlength=race_count)
            probs = exp_s / totals[race_codes]
            w = dataset.get_weight()
            if w is None:
                grad = probs * race_y_sum - y
                hess = np.maximum(race_y_sum * probs * (1.0 - probs), 1e-6)
            else:
                w_arr = np.asarray(w, dtype=float)
                grad = w_arr * (probs * race_y_sum - y)
                hess = np.maximum(w_arr * race_y_sum * probs * (1.0 - probs), 1e-6)
            return grad, hess

        lgb_params: dict[str, Any] = {
            "objective": _race_softmax_objective,
            "learning_rate": learning_rate,
            "num_leaves": num_leaves,
            "max_depth": max_depth,
            "min_data_in_leaf": effective_mcs,
            "min_data_in_bin": 1 if len(X) < 100 else 3,
            "lambda_l2": reg_lambda,
            "lambda_l1": reg_alpha,
            "feature_fraction": colsample,
            "bagging_fraction": subsample,
            "bagging_freq": 1 if subsample < 1.0 else 0,
            "min_gain_to_split": min_split_gain,
            "seed": int(self.random_state),
            "feature_fraction_seed": int(self.random_state),
            "bagging_seed": int(self.random_state),
            "data_random_seed": int(self.random_state),
            "deterministic": True,
            "force_col_wise": True,
            "num_threads": num_threads,
            "verbosity": -1,
        }
        dataset = lgb.Dataset(
            X,
            label=y,
            weight=weights,
            categorical_feature=list(self.categorical_columns),
            free_raw_data=False,
        )
        try:
            self.booster = lgb.train(lgb_params, dataset, num_boost_round=num_boost_round)
        except lgb.basic.LightGBMError as exc:
            if "num_features()" in str(exc):
                self.booster = None
                self._constant_zero = True
                return self
            raise
        return self

    def predict_raw_margin(self, frame: pd.DataFrame) -> np.ndarray:
        if self._constant_zero:
            return np.zeros(len(frame), dtype=float)
        if self.booster is None:
            raise RuntimeError("LightGBMRaceSoftmaxModel has not been fitted")
        if len(frame) == 0:
            return np.empty(0, dtype=float)
        X = self._prepare_features(frame, fit=False)
        return np.asarray(self.booster.predict(X, raw_score=True), dtype=float).ravel()

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.predict_raw_margin(frame)
        return group_softmax(raw, frame["race_id"])


@dataclass
class RaceProbabilityModel:
    kind: str = "logit"
    random_state: int = 17
    parameters: dict[str, Any] | None = None
    pipeline: Pipeline | None = None
    feature_schema: FeatureSchema = BASELINE_SCHEMA
    conditional: "RaceConditionalLogitModel | None" = None
    lgbm_softmax: "LightGBMRaceSoftmaxModel | None" = None

    def fit(
        self,
        frame: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> "RaceProbabilityModel":
        weights = _validated_sample_weight(sample_weight, len(frame))
        if self.kind == "lightgbm_race_softmax":
            self.lgbm_softmax = LightGBMRaceSoftmaxModel(
                parameters=dict(self.parameters or {}),
                random_state=self.random_state,
                feature_schema=self.feature_schema,
            ).fit(frame, sample_weight=weights)
            return self
        if self.kind == "benter_conditional_logit":
            self.conditional = RaceConditionalLogitModel(
                l2=float((self.parameters or {}).get("l2", 1.0)),
                max_iter=int((self.parameters or {}).get("max_iter", 300)),
                feature_schema=self.feature_schema,
            ).fit(frame, sample_weight=weights)
            return self
        if self.kind == "logit":
            parameters = {"max_iter": 1000, "C": 0.5, "class_weight": "balanced"}
            parameters.update(self.parameters or {})
            estimator: Any = LogisticRegression(**parameters)
        elif self.kind == "boosted":
            parameters = {
                "learning_rate": 0.06,
                "max_iter": 180,
                "max_leaf_nodes": 31,
                "l2_regularization": 1.0,
                "random_state": self.random_state,
            }
            parameters.update(self.parameters or {})
            estimator = HistGradientBoostingClassifier(**parameters)
        else:
            raise ValueError(f"Unknown model kind: {self.kind}")
        self.pipeline = Pipeline([("features", _preprocessor(self.feature_schema)), ("model", estimator)])
        fit_kwargs = {"model__sample_weight": weights} if weights is not None else {}
        self.pipeline.fit(frame[list(self.feature_schema.features)], frame["target_win"], **fit_kwargs)
        return self

    def predict_raw_margin(self, frame: pd.DataFrame) -> np.ndarray:
        if self.kind == "lightgbm_race_softmax":
            if self.lgbm_softmax is None:
                raise RuntimeError("Model has not been fitted")
            return self.lgbm_softmax.predict_raw_margin(frame)
        raise TypeError(f"Model kind {self.kind!r} does not expose raw race margins")

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if self.kind == "lightgbm_race_softmax":
            if self.lgbm_softmax is None:
                raise RuntimeError("Model has not been fitted")
            return self.lgbm_softmax.predict_proba(frame)
        if self.kind == "benter_conditional_logit":
            if self.conditional is None:
                raise RuntimeError("Model has not been fitted")
            return self.conditional.predict_proba(frame)
        if self.pipeline is None:
            raise RuntimeError("Model has not been fitted")
        raw = self.pipeline.predict_proba(frame[list(self.feature_schema.features)])[:, 1]
        return normalize_by_race(raw, frame["race_id"])


@dataclass
class RaceConditionalLogitModel:
    """Race-level multinomial likelihood with no intercept or market features."""

    l2: float = 1.0
    max_iter: int = 300
    feature_schema: FeatureSchema = BASELINE_SCHEMA
    preprocessor: ColumnTransformer | None = None
    coefficients: np.ndarray | None = None

    def fit(
        self,
        frame: pd.DataFrame,
        sample_weight: np.ndarray | None = None,
    ) -> "RaceConditionalLogitModel":
        if self.l2 < 0 or self.max_iter < 1:
            raise ValueError("Invalid conditional-logit regularization or iteration count")
        winners = frame.groupby("race_id")["target_win"].sum()
        if len(winners) == 0 or not np.allclose(winners.to_numpy(dtype=float), 1.0):
            raise ValueError("Conditional logit requires exactly one winner per race")
        weights = _validated_sample_weight(sample_weight, len(frame))
        numeric = Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ])
        categorical = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=20)),
        ])
        self.preprocessor = ColumnTransformer([
            ("numeric", numeric, list(self.feature_schema.numeric)),
            ("categorical", categorical, list(self.feature_schema.categorical)),
        ], sparse_threshold=1.0)
        x = self.preprocessor.fit_transform(frame[list(self.feature_schema.features)])
        race_codes = pd.factorize(frame["race_id"], sort=False)[0]
        y = frame["target_win"].to_numpy(dtype=float)
        race_count = len(winners)
        race_weights = None
        if weights is not None:
            race_counts = np.maximum(np.bincount(race_codes, minlength=race_count), 1)
            race_weights = np.bincount(race_codes, weights=weights, minlength=race_count) / race_counts

        def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
            return conditional_loss_gradient(
                coef, x, y, race_codes, race_count, self.l2, race_weights=race_weights
            )

        result = minimize(
            objective, np.zeros(x.shape[1], dtype=float), jac=True,
            method="L-BFGS-B", options={"maxiter": self.max_iter},
        )
        if not result.success and result.status != 1:
            raise RuntimeError(f"Conditional-logit fit failed: {result.message}")
        self.coefficients = np.asarray(result.x, dtype=float)
        return self

    def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
        if self.preprocessor is None or self.coefficients is None:
            raise RuntimeError("Conditional-logit model has not been fitted")
        x = self.preprocessor.transform(frame[list(self.feature_schema.features)])
        codes, races = pd.factorize(frame["race_id"], sort=False)
        return _conditional_softmax(np.asarray(x @ self.coefficients).ravel(), codes, len(races))


def _conditional_softmax(scores: np.ndarray, race_codes: np.ndarray, race_count: int) -> np.ndarray:
    maxima = np.full(race_count, -np.inf)
    np.maximum.at(maxima, race_codes, scores)
    weights = np.exp(scores - maxima[race_codes])
    totals = np.bincount(race_codes, weights=weights, minlength=race_count)
    return weights / totals[race_codes]


def conditional_loss_gradient(
    coefficients: np.ndarray, x: Any, target: np.ndarray,
    race_codes: np.ndarray, race_count: int, l2: float,
    *, race_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray]:
    scores = np.asarray(x @ coefficients).ravel()
    probabilities = _conditional_softmax(scores, race_codes, race_count)
    if race_weights is None:
        loss = -float(target @ np.log(np.clip(probabilities, 1e-12, 1.0))) / race_count
        gradient = np.asarray(x.T @ (probabilities - target)).ravel() / race_count
    else:
        total_weight = float(np.sum(race_weights))
        if total_weight <= 0.0:
            raise ValueError("Total race weight must be positive")
        runner_weights = race_weights[race_codes]
        loss = -float((runner_weights * target) @ np.log(np.clip(probabilities, 1e-12, 1.0))) / total_weight
        gradient = np.asarray(x.T @ (runner_weights * (probabilities - target))).ravel() / total_weight
    loss += 0.5 * l2 * float(coefficients @ coefficients)
    return loss, gradient + l2 * coefficients


def _probability_log_features(columns, race_ids):
    """Arrays are positional: callers must align every column to the same runners."""
    ids = np.asarray(race_ids)
    if ids.ndim != 1 or not len(ids) or pd.isna(ids).any():
        raise ValueError("Race IDs must be a nonempty one-dimensional array without missing IDs")
    features = []
    for column in columns:
        values = np.asarray(column, dtype=float)
        if values.shape != ids.shape or not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("Probabilities must be finite, nonnegative and aligned to race IDs")
        features.append(np.log(np.clip(values, 1e-12, 1.0)))
    codes, races = pd.factorize(ids, sort=False)
    return np.column_stack(features), codes, len(races)


def _group_log_softmax(scores, codes, race_count):
    if not np.isfinite(scores).all():
        raise ValueError("Log probability scores must be finite")
    maxima = np.full(race_count, -np.inf)
    np.maximum.at(maxima, codes, scores)
    shifted = scores - maxima[codes]
    totals = np.bincount(codes, weights=np.exp(shifted), minlength=race_count)
    return shifted - np.log(totals[codes])


def _calibration_target(frame, codes, race_count):
    target = frame["target_probability"].to_numpy(dtype=float)
    if (target.shape != codes.shape or not np.isfinite(target).all()
            or (target < 0).any()
            or not np.allclose(np.bincount(codes, weights=target, minlength=race_count),
                               1.0, rtol=0, atol=1e-10)):
        raise ValueError("Calibration targets must be finite, nonnegative and sum to one per race")
    return target


def _blend_loss_gradient(weights, features, target, codes, race_count, *, l2: float = 0.0):
    log_probability = _group_log_softmax(features @ weights, codes, race_count)
    loss = -float(target @ log_probability) / race_count
    gradient = features.T @ (np.exp(log_probability) - target) / race_count
    if l2 > 0.0:
        loss += 0.5 * l2 * float(weights @ weights)
        gradient = gradient + l2 * weights
    return loss, gradient


def _fit_blend(columns, frame, initial, *, l2: float = 0.0, max_weight: float = 4.0):
    if not np.isfinite(l2) or l2 < 0.0:
        raise ValueError("Blend l2 regularization must be finite and nonnegative")
    if not np.isfinite(max_weight) or max_weight <= 0.0:
        raise ValueError("Blend max_weight must be finite and positive")
    features, codes, race_count = _probability_log_features(columns, frame["race_id"])
    target = _calibration_target(frame, codes, race_count)
    upper = float(max_weight)

    def objective(weights):
        return _blend_loss_gradient(weights, features, target, codes, race_count, l2=l2)

    x0 = np.clip(np.asarray(initial, dtype=float), 0.0, upper)
    result = minimize(objective, x0, jac=True,
                      method="L-BFGS-B", bounds=[(0.0, upper)] * len(initial),
                      options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 1000})
    weights = np.asarray(result.x, dtype=float)
    if (not result.success or weights.shape != (len(initial),)
            or not np.isfinite(weights).all() or not np.isfinite(result.fun)
            or (weights < 0).any() or (weights > upper + 1e-12).any()):
        raise RuntimeError(f"Market blend fit failed: {result.message}")
    loss, gradient = objective(weights)
    # This residual is zero at a valid constrained optimum, including zero weights.
    projected = weights - np.clip(weights - gradient, 0.0, upper)
    if (not np.isfinite(loss) or not np.isfinite(gradient).all()
            or not np.isclose(result.fun, loss, rtol=1e-8, atol=1e-10)
            or np.max(np.abs(projected)) > 1e-5):
        raise RuntimeError("Market blend fit failed finite/objective/projected-gradient checks")
    return weights


def _blend_transform(columns, race_ids, weights):
    features, codes, race_count = _probability_log_features(columns, race_ids)
    weights = np.asarray(weights, dtype=float)
    if not np.isfinite(weights).all():
        raise ValueError("Blend weights must be finite")
    return np.exp(_group_log_softmax(features @ weights, codes, race_count))


@dataclass(frozen=True)
class TemperatureCalibrator:
    temperature: float

    @classmethod
    def fit(
        cls,
        probabilities: np.ndarray,
        frame: pd.DataFrame,
        *,
        min_temperature: float | None = None,
        max_temperature: float | None = None,
    ) -> "TemperatureCalibrator":
        features, codes, race_count = _probability_log_features([probabilities], frame["race_id"])
        target = _calibration_target(frame, codes, race_count)
        lower_log_t = -2.5 if min_temperature is None else float(np.log(min_temperature))
        upper_log_t = 2.5 if max_temperature is None else float(np.log(max_temperature))
        if (
            not np.isfinite(lower_log_t)
            or not np.isfinite(upper_log_t)
            or lower_log_t >= upper_log_t
        ):
            raise ValueError("Temperature bounds must be positive, finite, and ordered")

        def objective(log_t):
            log_probability = _group_log_softmax(features[:, 0] * np.exp(-log_t), codes, race_count)
            return -float(target @ log_probability) / race_count

        result = minimize_scalar(
            objective,
            bounds=(lower_log_t, upper_log_t),
            method="bounded",
        )
        if (not result.success or not np.isfinite(result.x) or not np.isfinite(result.fun)
                or not lower_log_t <= result.x <= upper_log_t
                or not np.isclose(result.fun, objective(result.x), rtol=1e-8, atol=1e-10)):
            raise RuntimeError(f"Temperature calibration failed: {result.message}")
        return cls(float(np.exp(result.x)))

    def transform(self, probabilities: np.ndarray, race_ids: pd.Series | np.ndarray) -> np.ndarray:
        return temperature_scale(probabilities, race_ids, self.temperature)


@dataclass(frozen=True)
class FieldSizeTemperatureCalibrator:
    """Field-size-aware logit calibration: scale(N_r) = exp(a + b * log(max(N_r, 1) / 12))."""

    a: float
    b: float
    l2: float = 1.0

    @classmethod
    def fit(
        cls,
        probabilities: np.ndarray,
        frame: pd.DataFrame,
        *,
        l2: float = 1.0,
    ) -> "FieldSizeTemperatureCalibrator":
        if isinstance(l2, bool) or not isinstance(l2, (int, float)) or not np.isfinite(l2) or float(l2) < 0.0:
            raise ValueError("FieldSizeTemperatureCalibrator l2 must be finite and nonnegative")
        l2_val = float(l2)
        features, codes, race_count = _probability_log_features([probabilities], frame["race_id"])
        log_p = features[:, 0]
        target = _calibration_target(frame, codes, race_count)
        field_sizes = np.bincount(codes, minlength=race_count)[codes]
        z = np.log(np.maximum(field_sizes.astype(float), 1.0) / 12.0)

        def objective(params: np.ndarray) -> tuple[float, np.ndarray]:
            a_val, b_val = float(params[0]), float(params[1])
            scale = np.exp(a_val + b_val * z)
            scores = scale * log_p
            log_prob = _group_log_softmax(scores, codes, race_count)
            probs = np.exp(log_prob)
            residual = probs - target
            loss = -float(target @ log_prob) / race_count + 0.5 * l2_val * (b_val ** 2)
            grad_a = float(np.dot(residual, scores)) / race_count
            grad_b = float(np.dot(residual, z * scores)) / race_count + l2_val * b_val
            return loss, np.array([grad_a, grad_b], dtype=float)

        bounds = [(-2.5, 2.5), (-2.0, 2.0)]
        result = minimize(
            objective,
            np.array([0.0, 0.0], dtype=float),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 1000},
        )
        params = np.asarray(result.x, dtype=float)
        if not result.success or params.shape != (2,) or not np.isfinite(params).all():
            raise RuntimeError(f"Field-size temperature calibration failed: {result.message}")
        return cls(a=float(params[0]), b=float(params[1]), l2=l2_val)

    def scale_for_field_size(self, field_size: np.ndarray | float) -> np.ndarray | float:
        return np.exp(self.a + self.b * np.log(np.maximum(field_size, 1.0) / 12.0))

    def transform(self, probabilities: np.ndarray, race_ids: pd.Series | np.ndarray) -> np.ndarray:
        if not np.isfinite(self.a) or not np.isfinite(self.b):
            raise ValueError("FieldSizeTemperatureCalibrator parameters must be finite")
        features, codes, race_count = _probability_log_features([probabilities], race_ids)
        field_sizes = np.bincount(codes, minlength=race_count)[codes]
        scale = np.exp(self.a + self.b * np.log(np.maximum(field_sizes.astype(float), 1.0) / 12.0))
        scores = features[:, 0] * scale
        return np.exp(_group_log_softmax(scores, codes, race_count))


def fit_calibrator(
    kind: str,
    probabilities: np.ndarray,
    frame: pd.DataFrame,
    parameters: dict[str, Any] | None = None,
) -> TemperatureCalibrator | FieldSizeTemperatureCalibrator | None:
    """Dispatch calibration kind and honor explicit CalibrationSpec.parameters."""
    params = dict(parameters or {})
    if kind == "none":
        return None
    if kind == "temperature":
        if "temperature" in params:
            temp = float(params["temperature"])
            if not np.isfinite(temp) or temp <= 0.0:
                raise ValueError("Calibration temperature must be finite and positive")
            return TemperatureCalibrator(temp)
        return TemperatureCalibrator.fit(
            probabilities,
            frame,
            min_temperature=params.get("min_temperature"),
            max_temperature=params.get("max_temperature"),
        )
    if kind == "field_size_temperature":
        l2 = float(params.get("l2", 1.0))
        if "a" in params and "b" in params:
            return FieldSizeTemperatureCalibrator(a=float(params["a"]), b=float(params["b"]), l2=l2)
        return FieldSizeTemperatureCalibrator.fit(probabilities, frame, l2=l2)
    raise ValueError(f"Unknown calibration kind: {kind}")


def fit_market_blend(
    fundamental: np.ndarray,
    market: np.ndarray,
    frame: pd.DataFrame,
    parameters: dict[str, Any] | None = None,
) -> "MarketBlend":
    """Fit or construct MarketBlend while honoring BlendSpec.parameters."""
    params = dict(parameters or {})
    if "fundamental_weight" in params and "market_weight" in params:
        fw = float(params["fundamental_weight"])
        mw = float(params["market_weight"])
        if not np.isfinite(fw) or not np.isfinite(mw) or fw < 0.0 or mw < 0.0:
            raise ValueError("Fixed blend weights must be finite and nonnegative")
        return MarketBlend(fw, mw)
    return MarketBlend.fit(
        fundamental,
        market,
        frame,
        l2=float(params.get("l2", 0.0)),
        max_weight=float(params.get("max_weight", 4.0)),
    )


def temperature_scale(
    probabilities: np.ndarray,
    race_ids: pd.Series | np.ndarray,
    temperature: float,
) -> np.ndarray:
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive")
    return _blend_transform([probabilities], race_ids, [1.0 / temperature])


@dataclass(frozen=True)
class MarketBlend:
    fundamental_weight: float
    market_weight: float

    @classmethod
    def fit(
        cls,
        fundamental: np.ndarray,
        market: np.ndarray,
        frame: pd.DataFrame,
        *,
        l2: float = 0.0,
        max_weight: float = 4.0,
    ) -> "MarketBlend":
        weights = _fit_blend([fundamental, market], frame, [1.0, 1.0], l2=l2, max_weight=max_weight)
        return cls(float(weights[0]), float(weights[1]))

    def transform(
        self,
        fundamental: np.ndarray,
        market: np.ndarray,
        race_ids: pd.Series | np.ndarray,
    ) -> np.ndarray:
        return blend_probabilities(
            fundamental, market, race_ids, self.fundamental_weight, self.market_weight
        )


@dataclass(frozen=True)
class MultiMarketBlend:
    fundamental_weight: float
    win_market_weight: float
    place_market_weight: float
    fallback_blend: MarketBlend | None = None

    @property
    def market_weight(self) -> float:
        return self.win_market_weight

    @classmethod
    def fit(
        cls,
        fundamental: np.ndarray,
        win_market: np.ndarray,
        place_market: np.ndarray,
        frame: pd.DataFrame,
        *,
        l2: float = 0.0,
        max_weight: float = 4.0,
        fallback_blend: MarketBlend | None = None,
    ) -> "MultiMarketBlend":
        columns = _multi_market_columns(fundamental, win_market, place_market, frame["race_id"])
        weights = _fit_blend(columns, frame, [1.0, 1.0, 0.5], l2=l2, max_weight=max_weight)
        return cls(
            float(weights[0]),
            float(weights[1]),
            float(weights[2]),
            fallback_blend=fallback_blend,
        )

    def transform(
        self,
        fundamental: np.ndarray,
        win_market: np.ndarray,
        race_ids: pd.Series | np.ndarray,
        place_market: np.ndarray | None = None,
    ) -> np.ndarray:
        if place_market is None and self.fallback_blend is not None:
            return self.fallback_blend.transform(fundamental, win_market, race_ids)
        place = win_market if place_market is None else place_market
        return blend_multi_market_probabilities(
            fundamental,
            win_market,
            place,
            race_ids,
            self.fundamental_weight,
            self.win_market_weight,
            self.place_market_weight,
        )


def extract_place_market_probability(
    frame: pd.DataFrame,
    *,
    min_coverage: float = 0.5,
) -> tuple[np.ndarray | None, float]:
    """Extract positive finite place-market probabilities from a frame.

    Prefers ``place_market_probability``; falls back to normalized ``1 / place_odds``.
    Returns ``(values, coverage)`` when valid coverage meets ``min_coverage``, else ``(None, coverage)``.
    """
    n_rows = len(frame)
    if n_rows == 0:
        return None, 0.0
    raw: np.ndarray | None = None
    if "place_market_probability" in frame.columns:
        candidate = pd.to_numeric(frame["place_market_probability"], errors="coerce").to_numpy(dtype=float)
        if np.any(np.isfinite(candidate) & (candidate > 0.0)):
            raw = candidate
    if raw is None and "place_odds" in frame.columns:
        odds = pd.to_numeric(frame["place_odds"], errors="coerce").to_numpy(dtype=float)
        valid_odds = np.isfinite(odds) & (odds > 0.0)
        if np.any(valid_odds):
            raw = np.where(valid_odds, 1.0 / np.where(valid_odds, odds, 1.0), np.nan)
    if raw is None:
        return None, 0.0
    valid = np.isfinite(raw) & (raw > 0.0)
    coverage = float(np.mean(valid))
    if coverage < float(min_coverage):
        return None, coverage
    return raw, coverage


def fit_multi_market_blend(
    fundamental: np.ndarray,
    win_market: np.ndarray,
    frame: pd.DataFrame,
    parameters: dict[str, Any] | None = None,
) -> MultiMarketBlend | MarketBlend:
    """Fit MultiMarketBlend when >=50% valid place probabilities exist, else fall back to MarketBlend."""
    params = dict(parameters or {})
    l2 = float(params.get("l2", 0.0))
    max_weight = float(params.get("max_weight", 4.0))
    place_probs, _ = extract_place_market_probability(frame, min_coverage=0.5)
    fallback_params: dict[str, Any] = {"l2": l2, "max_weight": max_weight}
    if "fundamental_weight" in params and ("market_weight" in params or "win_market_weight" in params):
        fallback_params["fundamental_weight"] = float(params["fundamental_weight"])
        fallback_params["market_weight"] = float(
            params.get("win_market_weight", params.get("market_weight"))
        )
    fallback = fit_market_blend(fundamental, win_market, frame, fallback_params)
    if place_probs is None:
        return fallback
    if (
        "fundamental_weight" in params
        and ("win_market_weight" in params or "market_weight" in params)
        and "place_market_weight" in params
    ):
        fw = float(params["fundamental_weight"])
        ww = float(params.get("win_market_weight", params.get("market_weight")))
        pw = float(params["place_market_weight"])
        if not np.isfinite(fw) or not np.isfinite(ww) or not np.isfinite(pw) or fw < 0.0 or ww < 0.0 or pw < 0.0:
            raise ValueError("Fixed multi-market blend weights must be finite and nonnegative")
        return MultiMarketBlend(fw, ww, pw, fallback_blend=fallback)
    return MultiMarketBlend.fit(
        fundamental,
        win_market,
        place_probs,
        frame,
        l2=l2,
        max_weight=max_weight,
        fallback_blend=fallback,
    )


def blend_probabilities(
    fundamental: np.ndarray,
    market: np.ndarray,
    race_ids: pd.Series | np.ndarray,
    fundamental_weight: float,
    market_weight: float,
) -> np.ndarray:
    return _blend_transform([fundamental, market], race_ids, [fundamental_weight, market_weight])


def _multi_market_columns(fundamental, win_market, place_market, race_ids):
    _probability_log_features([fundamental, win_market], race_ids)
    win = normalize_by_race(np.asarray(win_market, dtype=float), race_ids)
    place = np.asarray(place_market, dtype=float)
    if place.shape != win.shape:
        raise ValueError("Place probabilities must be aligned to race IDs")
    valid_place = np.isfinite(place) & (place > 0)
    place = normalize_by_race(np.where(valid_place, place, win), race_ids)
    return [fundamental, win, place]


def blend_multi_market_probabilities(
    fundamental: np.ndarray,
    win_market: np.ndarray,
    place_market: np.ndarray,
    race_ids: pd.Series | np.ndarray,
    fundamental_weight: float,
    win_market_weight: float,
    place_market_weight: float,
) -> np.ndarray:
    columns = _multi_market_columns(fundamental, win_market, place_market, race_ids)
    return _blend_transform(columns, race_ids, [fundamental_weight, win_market_weight, place_market_weight])


def race_log_loss(probabilities: np.ndarray, frame: pd.DataFrame) -> float:
    losses = -frame["target_probability"].to_numpy() * np.log(np.clip(probabilities, 1e-12, 1.0))
    return float(pd.Series(losses).groupby(frame["race_id"].to_numpy()).sum().mean())


def race_brier_score(probabilities: np.ndarray, frame: pd.DataFrame) -> float:
    squared = np.square(probabilities - frame["target_probability"].to_numpy())
    return float(pd.Series(squared).groupby(frame["race_id"].to_numpy()).sum().mean())


def expected_calibration_error(
    probabilities: np.ndarray,
    frame: pd.DataFrame,
    bins: int = 10,
) -> float:
    bucket = np.minimum((np.asarray(probabilities) * bins).astype(int), bins - 1)
    target = frame["target_probability"].to_numpy()
    total = len(target)
    error = 0.0
    for index in range(bins):
        mask = bucket == index
        if mask.any():
            error += mask.sum() / total * abs(probabilities[mask].mean() - target[mask].mean())
    return float(error)


def evaluate_probabilities(probabilities: np.ndarray, frame: pd.DataFrame) -> dict[str, float]:
    predicted = frame.assign(_probability=probabilities).sort_values(
        ["race_id", "_probability"], ascending=[True, False]
    )
    top_pick_win_rate = float(predicted.groupby("race_id").head(1)["target_win"].mean())
    top_three = predicted.groupby("race_id").head(3).groupby("race_id")["target_win"].max()
    winner_top3_rate = float(top_three.mean())
    winner_rank = predicted.assign(
        _rank=predicted.groupby("race_id").cumcount().add(1)
    ).loc[lambda item: item["target_win"].eq(1)].groupby("race_id")["_rank"].min()
    return {
        "race_log_loss": race_log_loss(probabilities, frame),
        "race_brier": race_brier_score(probabilities, frame),
        "ece": expected_calibration_error(probabilities, frame),
        "top_pick_win_rate": top_pick_win_rate,
        "winner_top3_rate": winner_top3_rate,
        "mean_winner_rank": float(winner_rank.mean()),
        "pseudo_r2": pseudo_r2(probabilities, frame),
    }


def pseudo_r2(probabilities: np.ndarray, frame: pd.DataFrame) -> float:
    target = frame["target_probability"].to_numpy()
    model_ll = float(np.sum(target * np.log(np.clip(probabilities, 1e-12, 1.0))))
    random_probability = 1.0 / frame.groupby("race_id")["race_id"].transform("size").to_numpy()
    random_ll = float(np.sum(target * np.log(random_probability)))
    return 1.0 - model_ll / random_ll


def incremental_pseudo_r2(
    combined: np.ndarray,
    market: np.ndarray,
    frame: pd.DataFrame,
) -> float:
    return pseudo_r2(combined, frame) - pseudo_r2(market, frame)


def disagreement_report(
    fundamental: np.ndarray,
    market: np.ndarray,
    combined: np.ndarray,
    frame: pd.DataFrame,
    bins: int = 5,
) -> list[dict[str, float | int | str]]:
    log_ratio = np.log(np.clip(fundamental, 1e-12, 1.0)) - np.log(np.clip(market, 1e-12, 1.0))
    quantiles = pd.qcut(log_ratio, q=bins, duplicates="drop")
    work = pd.DataFrame({
        "bucket": quantiles.astype(str),
        "fundamental": fundamental,
        "market": market,
        "combined": combined,
        "actual": frame["target_probability"].to_numpy(),
    })
    report = []
    for bucket, group in work.groupby("bucket", observed=True):
        report.append({
            "bucket": str(bucket),
            "runners": int(len(group)),
            "fundamental_mean": float(group["fundamental"].mean()),
            "market_mean": float(group["market"].mean()),
            "combined_mean": float(group["combined"].mean()),
            "actual_win_frequency": float(group["actual"].mean()),
        })
    return report
