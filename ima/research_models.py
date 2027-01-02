"""Research-only model components for matched cohort experiments."""

from __future__ import annotations

import os

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import check_grad, minimize
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .feature_sets import FeatureSchema
from .modeling import (
    MarketBlend,
    MultiMarketBlend,
    TemperatureCalibrator,
    extract_place_market_probability,
    fit_market_blend,
    fit_multi_market_blend,
    group_softmax,
    normalize_by_race,
    race_log_loss,
)
from .research_evaluation import placing_metrics, ranking_metrics, regression_metrics
from .research_targets import TargetContract, apply_target_contract, target_contract

_FORBIDDEN_OFFSET_FEATURES = frozenset({
    "market_probability",
    "market_raw",
    "win_odds",
    "place_odds",
    "place_market_probability",
    "place_market_raw",
    "odds",
    "final_odds",
    "future_market_probability",
    "target_win",
    "target_probability",
    "result",
    "place",
    "placing",
    "won",
    "finish_time",
    "finish_time_seconds",
    "finish_seconds",
    "finish_position",
    "dividend",
    "dividends",
    "finishing_status",
    "lengths_behind",
    "lengths_raw",
    "running_position",
    "speed_ratio_raw",
    "late_gain_raw",
    "position_sec1_raw",
    "position_sec2_raw",
    "position_sec3_raw",
    "position_sec4_raw",
})

_HISTORICAL_ODDS_PREFIXES = ("last_", "prior_", "avg_")


def _thread_override(parameter: str) -> dict[str, int]:
    value = os.environ.get("IMA_RESEARCH_THREADS")
    if value is None:
        return {}
    try:
        threads = int(value)
    except ValueError as exc:
        raise ValueError("IMA_RESEARCH_THREADS must be a positive integer") from exc
    if threads < 1 or threads > (os.cpu_count() or 1):
        raise ValueError("IMA_RESEARCH_THREADS exceeds the host CPU count")
    return {parameter: threads}


@dataclass(frozen=True)
class OffsetFitResult:
    coefficients: tuple[float, ...]
    loss: float
    gradient_check_error: float


class RaceSoftmaxOffsetModel:
    """Linear market-offset model: softmax(log(market) + Xw) by race."""

    def __init__(self, l2: float = 1.0) -> None:
        self.l2 = float(l2)
        self.coefficients: np.ndarray | None = None
        self.feature_columns: tuple[str, ...] = ()
        self.fit_result: OffsetFitResult | None = None

    def fit(
        self,
        frame: pd.DataFrame,
        feature_columns: tuple[str, ...] | list[str],
        *,
        market_column: str = "market_probability",
    ) -> "RaceSoftmaxOffsetModel":
        if self.l2 < 0:
            raise ValueError("l2 must be non-negative")
        self.feature_columns = tuple(feature_columns)
        x = _centered_numeric_features(frame, self.feature_columns)
        y = frame["target_probability"].to_numpy(dtype=float)
        market = np.log(np.clip(frame[market_column].to_numpy(dtype=float), 1e-12, 1.0))
        race_ids = frame["race_id"].to_numpy()

        def objective(weights: np.ndarray) -> float:
            probabilities = _race_softmax(market + x @ weights, race_ids)
            return _mean_race_nll(probabilities, y, race_ids) + 0.5 * self.l2 * float(weights @ weights)

        def gradient(weights: np.ndarray) -> np.ndarray:
            probabilities = _race_softmax(market + x @ weights, race_ids)
            residual = probabilities - y
            race_count = pd.Series(race_ids).nunique()
            return (x.T @ residual) / race_count + self.l2 * weights

        start = np.zeros(x.shape[1], dtype=float)
        result = minimize(objective, start, jac=gradient, method="L-BFGS-B")
        self.coefficients = np.asarray(result.x, dtype=float)
        grad_error = float(check_grad(objective, gradient, self.coefficients))
        self.fit_result = OffsetFitResult(
            coefficients=tuple(float(value) for value in self.coefficients),
            loss=float(result.fun),
            gradient_check_error=grad_error,
        )
        return self

    def predict_proba(self, frame: pd.DataFrame, *, market_column: str = "market_probability") -> np.ndarray:
        if self.coefficients is None:
            raise RuntimeError("Offset model has not been fitted")
        x = _centered_numeric_features(frame, self.feature_columns)
        market = np.log(np.clip(frame[market_column].to_numpy(dtype=float), 1e-12, 1.0))
        return _race_softmax(market + x @ self.coefficients, frame["race_id"].to_numpy())


@dataclass
class ResearchRegressor:
    kind: str = "ridge_regressor"
    parameters: dict[str, Any] | None = None
    pipeline: Pipeline | None = None
    native_model: Any = None
    native_preprocessor: Any = None
    native_feature_schema: FeatureSchema | None = None
    catboost_medians: dict[str, float] | None = None

    def fit(
        self,
        frame: pd.DataFrame,
        feature_schema: FeatureSchema,
        label_column: str,
    ) -> "ResearchRegressor":
        if self.kind == "catboost_regressor":
            from catboost import CatBoostRegressor

            self.native_feature_schema = feature_schema
            prepared, self.catboost_medians = _catboost_frame(frame, feature_schema)
            self.native_model = CatBoostRegressor(
                **({"iterations": 160, "depth": 5, "learning_rate": 0.05,
                    "thread_count": 1, "verbose": False, "random_seed": 42,
                    "allow_writing_files": False} | dict(self.parameters or {}) | _thread_override("thread_count"))
            )
            self.native_model.fit(
                prepared, frame[label_column], cat_features=list(feature_schema.categorical)
            )
            return self
        if self.kind == "lightgbm_lambdarank":
            from lightgbm import LGBMRanker

            self.native_feature_schema = feature_schema
            ordered = frame.sort_values("race_id", kind="stable")
            self.native_preprocessor = _sparse_preprocessor(feature_schema)
            x = self.native_preprocessor.fit_transform(ordered[list(feature_schema.features)])
            groups = ordered.groupby("race_id", sort=False).size().to_numpy()
            relevance = np.rint(
                np.clip(ordered[label_column].to_numpy(dtype=float), 0.0, 1.0) * 15
            ).astype(int)
            self.native_model = LGBMRanker(
                **({"objective": "lambdarank", "n_estimators": 160, "learning_rate": 0.05,
                    "num_leaves": 15, "min_child_samples": 20, "n_jobs": 1,
                    "verbosity": -1, "random_state": 42} | dict(self.parameters or {}) | _thread_override("n_jobs"))
            )
            self.native_model.fit(x, relevance, group=groups)
            return self
        numeric = list(feature_schema.numeric)
        categorical = list(feature_schema.categorical)
        preprocessor = ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]), numeric),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), categorical),
        ], remainder="drop")
        params = dict(self.parameters or {})
        if self.kind == "ridge_regressor":
            estimator: Any = Ridge(**({"alpha": 1.0} | params))
        elif self.kind == "hist_gradient_regressor":
            estimator = HistGradientBoostingRegressor(**({"random_state": 42} | params))
        elif self.kind == "pairwise_ranker":
            estimator = HistGradientBoostingRegressor(**({"random_state": 42} | params))
        else:
            raise ValueError(f"Unknown research regressor: {self.kind}")
        self.pipeline = Pipeline([("features", preprocessor), ("model", estimator)])
        self.pipeline.fit(frame[list(feature_schema.features)], frame[label_column])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.native_model is not None:
            assert self.native_feature_schema is not None
            if self.kind == "catboost_regressor":
                prepared, _ = _catboost_frame(
                    frame, self.native_feature_schema, self.catboost_medians
                )
                return np.asarray(self.native_model.predict(prepared), dtype=float)
            x = self.native_preprocessor.transform(
                frame[list(self.native_feature_schema.features)]
            )
            return np.asarray(self.native_model.predict(x), dtype=float)
        if self.pipeline is None:
            raise RuntimeError("Regressor has not been fitted")
        return np.asarray(self.pipeline.predict(frame), dtype=float)


@dataclass
class ResearchClassifier:
    kind: str = "logit"
    parameters: dict[str, Any] | None = None
    pipeline: Pipeline | None = None
    feature_schema: FeatureSchema | None = None
    native_model: Any = None
    catboost_medians: dict[str, float] | None = None

    def fit(
        self,
        frame: pd.DataFrame,
        feature_schema: FeatureSchema,
        label_column: str,
    ) -> "ResearchClassifier":
        self.feature_schema = feature_schema
        if self.kind == "catboost_classifier":
            from catboost import CatBoostClassifier

            prepared, self.catboost_medians = _catboost_frame(frame, feature_schema)
            self.native_model = CatBoostClassifier(
                **({"iterations": 160, "depth": 5, "learning_rate": 0.05,
                    "thread_count": 1, "verbose": False, "random_seed": 42,
                    "allow_writing_files": False} | dict(self.parameters or {}) | _thread_override("thread_count"))
            )
            self.native_model.fit(
                prepared, frame[label_column], cat_features=list(feature_schema.categorical)
            )
            return self
        preprocessor = ColumnTransformer([
            ("numeric", Pipeline([
                ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                ("scale", StandardScaler()),
            ]), list(feature_schema.numeric)),
            ("categorical", Pipeline([
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]), list(feature_schema.categorical)),
        ], remainder="drop")
        params = dict(self.parameters or {})
        if self.kind == "logit":
            estimator: Any = LogisticRegression(**({"max_iter": 1000, "C": 0.5} | params))
        elif self.kind == "boosted":
            from sklearn.ensemble import HistGradientBoostingClassifier
            estimator = HistGradientBoostingClassifier(**({"random_state": 42} | params))
        else:
            raise ValueError(f"Unknown research classifier: {self.kind}")
        self.pipeline = Pipeline([("features", preprocessor), ("model", estimator)])
        self.pipeline.fit(frame[list(feature_schema.features)], frame[label_column])
        return self

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        if self.native_model is not None:
            assert self.feature_schema is not None
            prepared, _ = _catboost_frame(frame, self.feature_schema, self.catboost_medians)
            return np.asarray(self.native_model.predict_proba(prepared)[:, 1], dtype=float)
        if self.pipeline is None or self.feature_schema is None:
            raise RuntimeError("Classifier has not been fitted")
        return np.asarray(
            self.pipeline.predict_proba(frame[list(self.feature_schema.features)])[:, 1],
            dtype=float,
        )


def secondary_target_diagnostics(
    frame: pd.DataFrame,
    contract: TargetContract,
    predictions: np.ndarray,
) -> dict[str, float]:
    labelled = apply_target_contract(frame, contract)
    values = np.asarray(predictions, dtype=float)
    if contract.kind == "adjusted_finish_time_or_speed":
        metrics = regression_metrics(values, labelled, label_column=contract.label_column)
        return metrics | {
            "mae": metrics["race_mae"],
            "spearman": metrics["race_spearman"],
        }
    if contract.kind == "ranking_strength":
        metrics = ranking_metrics(values, labelled, label_column=contract.label_column)
        return metrics | {"spearman": metrics["race_spearman"]}
    if contract.kind == "placing_top_k":
        metrics = placing_metrics(
            values,
            labelled,
            label_column=contract.label_column,
            top_k=int(contract.parameters["top_k"]),
        )
        return metrics | {"brier": metrics["race_brier"]}
    if contract.kind == "win_probability":
        return {"race_log_loss": race_log_loss(values, labelled)}
    if contract.kind == "market_odds_forecast":
        metrics = regression_metrics(
            values,
            labelled,
            label_column=contract.label_column,
            include_rank_metrics=False,
        )
        return metrics | {"mae": metrics["race_mae"]}
    if contract.kind == "recorded_final_win_odds":
        metrics = regression_metrics(
            values, labelled, label_column=contract.label_column,
        )
        return metrics | {"log_odds_mae": metrics["race_mae"]}
    raise ValueError(f"Unsupported target diagnostics: {contract.kind}")


def _sparse_preprocessor(schema: FeatureSchema) -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", Pipeline([
            ("impute", SimpleImputer(strategy="median", add_indicator=True)),
            ("scale", StandardScaler()),
        ]), list(schema.numeric)),
        ("categorical", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore")),
        ]), list(schema.categorical)),
    ], sparse_threshold=1.0)


def _catboost_frame(
    frame: pd.DataFrame, schema: FeatureSchema,
    medians: dict[str, float] | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    prepared = pd.DataFrame(index=frame.index)
    fitted = dict(medians or {})
    for column in schema.numeric:
        values = pd.to_numeric(frame[column], errors="coerce")
        if medians is None:
            median = values.median()
            fitted[column] = float(median) if pd.notna(median) else 0.0
        prepared[column] = values.fillna(fitted[column]).astype(float)
    for column in schema.categorical:
        prepared[column] = frame[column].fillna("__missing__").astype(str)
    return prepared, fitted


def offset_gradient_check(
    frame: pd.DataFrame,
    feature_columns: tuple[str, ...] | list[str],
    *,
    l2: float = 1.0,
) -> float:
    model = RaceSoftmaxOffsetModel(l2=l2).fit(frame, feature_columns)
    assert model.fit_result is not None
    return model.fit_result.gradient_check_error


def _centered_numeric_features(frame: pd.DataFrame, columns: tuple[str, ...]) -> np.ndarray:
    if not columns:
        raise ValueError("At least one feature column is required")
    missing = [column for column in columns if column not in frame.columns]
    if missing:
        raise ValueError(f"Missing offset feature columns: {missing}")
    values = frame[list(columns)].apply(pd.to_numeric, errors="coerce")
    values = values.fillna(values.median()).fillna(0.0)
    matrix = values.to_numpy(dtype=float)
    means = pd.DataFrame(matrix).groupby(frame["race_id"].to_numpy()).transform("mean").to_numpy()
    return matrix - means


def _race_softmax(scores: np.ndarray, race_ids: np.ndarray) -> np.ndarray:
    frame = pd.DataFrame({"race_id": race_ids, "score": scores})
    max_by_race = frame.groupby("race_id")["score"].transform("max").to_numpy()
    return normalize_by_race(np.exp(scores - max_by_race), race_ids)


def _mean_race_nll(probabilities: np.ndarray, target: np.ndarray, race_ids: np.ndarray) -> float:
    losses = -target * np.log(np.clip(probabilities, 1e-12, 1.0))
    return float(pd.Series(losses).groupby(race_ids).sum().mean())


def _filter_offset_schema(schema: FeatureSchema) -> FeatureSchema:
    def _allowed(name: str) -> bool:
        lower = name.lower()
        if lower in _FORBIDDEN_OFFSET_FEATURES:
            return False
        if lower.startswith("target_"):
            return False
        if "market" in lower:
            return False
        if "odds" in lower and not lower.startswith(_HISTORICAL_ODDS_PREFIXES):
            return False
        return True

    return FeatureSchema(
        name=schema.name,
        numeric=tuple(col for col in schema.numeric if _allowed(col)),
        categorical=tuple(col for col in schema.categorical if _allowed(col)),
    )


def _race_center(values: np.ndarray, race_ids: pd.Series | np.ndarray) -> np.ndarray:
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return np.empty(0, dtype=float)
    codes, races = pd.factorize(np.asarray(race_ids), sort=False)
    counts = np.maximum(np.bincount(codes, minlength=len(races)), 1)
    means = np.bincount(codes, weights=arr, minlength=len(races)) / counts
    return arr - means[codes]


def _target_probabilities(frame: pd.DataFrame) -> np.ndarray:
    if "target_probability" in frame.columns:
        target = frame["target_probability"].to_numpy(dtype=float)
    elif "target_win" in frame.columns:
        target = frame["target_win"].to_numpy(dtype=float)
    else:
        raise ValueError("Market-offset fitting requires target_probability or target_win")
    if not np.isfinite(target).all() or np.any(target < 0.0):
        raise ValueError("Targets must be finite and nonnegative")
    return target


def _fit_market_temp_scale(
    market_probs: np.ndarray,
    frame: pd.DataFrame,
    override: float | None = None,
) -> float:
    if override is not None:
        val = float(override)
        if not np.isfinite(val) or val <= 0.0:
            raise ValueError("mkt_temp_scale must be finite and positive")
        return val
    try:
        cal_frame = frame if "target_probability" in frame.columns else frame.assign(
            target_probability=frame["target_win"].to_numpy(dtype=float)
        )
        calibrator = TemperatureCalibrator.fit(market_probs, cal_frame)
        scale = 1.0 / float(calibrator.temperature)
        return scale if np.isfinite(scale) and scale > 0.0 else 1.0
    except (RuntimeError, ValueError):
        return 1.0


def _fit_residual_gate(
    market_probs: np.ndarray,
    fundamental_probs: np.ndarray,
    residual_scores: np.ndarray,
    frame: pd.DataFrame,
    *,
    l2: float = 1e-3,
    max_weight: float = 4.0,
) -> tuple[float, float, float]:
    """Fit nonnegative calibration shrinkage weights (w_m, w_f, w_res) on calibration fold."""
    if not np.isfinite(l2) or l2 < 0.0:
        raise ValueError("Calibration gate l2 must be finite and nonnegative")
    if not np.isfinite(max_weight) or max_weight <= 0.0:
        raise ValueError("Calibration gate max_weight must be finite and positive")
    race_ids = np.asarray(frame["race_id"])
    if len(race_ids) == 0 or pd.isna(race_ids).any():
        raise ValueError("Calibration gate requires nonempty non-missing race_id")
    mkt = np.asarray(market_probs, dtype=float)
    fund = np.asarray(fundamental_probs, dtype=float)
    res = np.asarray(residual_scores, dtype=float)
    if mkt.shape != race_ids.shape or fund.shape != race_ids.shape or res.shape != race_ids.shape:
        raise ValueError("Calibration gate inputs must align with race_id")
    if not (np.isfinite(mkt).all() and np.isfinite(fund).all() and np.isfinite(res).all()):
        raise ValueError("Calibration gate inputs must be finite")
    if np.any(mkt < 0.0) or np.any(fund < 0.0):
        raise ValueError("Calibration gate probabilities must be nonnegative")

    target = _target_probabilities(frame)
    codes, races = pd.factorize(race_ids, sort=False)
    race_count = len(races)
    if not np.allclose(np.bincount(codes, weights=target, minlength=race_count), 1.0, rtol=0, atol=1e-10):
        raise ValueError("Calibration gate targets must sum to 1.0 per race")

    log_mkt = np.log(np.clip(mkt, 1e-12, 1.0))
    log_fund = np.log(np.clip(fund, 1e-12, 1.0))
    centered_res = _race_center(res, race_ids)
    zero_res = bool(np.max(np.abs(centered_res)) < 1e-12)
    features = np.column_stack([log_mkt, log_fund, centered_res])
    reg_mask = np.array([0.0, float(l2), float(l2)], dtype=float)
    upper = float(max_weight)

    def objective(weights: np.ndarray) -> tuple[float, np.ndarray]:
        scores = features @ weights
        maxima = np.full(race_count, -np.inf)
        np.maximum.at(maxima, codes, scores)
        shifted = scores - maxima[codes]
        totals = np.bincount(codes, weights=np.exp(shifted), minlength=race_count)
        log_prob = shifted - np.log(totals[codes])
        probs = np.exp(log_prob)
        loss = -float(target @ log_prob) / race_count + 0.5 * float(np.sum(reg_mask * (weights ** 2)))
        grad = (features.T @ (probs - target)) / race_count + reg_mask * weights
        return loss, grad

    bounds = [(0.0, upper), (0.0, upper), (0.0, 0.0 if zero_res else upper)]
    x0 = np.array([min(1.0, upper), min(0.1, upper), 0.0 if zero_res else min(0.1, upper)], dtype=float)
    result = minimize(
        objective,
        x0,
        jac=True,
        method="L-BFGS-B",
        bounds=bounds,
        options={"gtol": 1e-8, "ftol": 1e-12, "maxiter": 1000},
    )
    weights = np.asarray(result.x, dtype=float)
    if (
        not result.success
        or weights.shape != (3,)
        or not np.isfinite(weights).all()
        or np.any(weights < -1e-12)
    ):
        raise RuntimeError(f"Residual gate optimization failed: {result.message}")
    weights = np.clip(weights, 0.0, upper)
    if zero_res:
        weights[2] = 0.0
    return float(weights[0]), float(weights[1]), float(weights[2])


@dataclass
class RaceGroupedSoftmaxOffsetGBDT:
    """Stage-2 Benter market-residual GBDT trained with market logit init_score + calibration gate."""

    parameters: dict[str, Any] | None = None
    random_state: int = 17
    booster: Any = None
    numeric_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    categorical_categories: dict[str, list[str]] | None = None
    mkt_temp_scale: float = 1.0
    market_weight: float = 1.0
    fundamental_weight: float = 0.0
    residual_weight: float = 0.0
    _constant_zero: bool = False
    _fitted: bool = False

    @property
    def weights(self) -> dict[str, float]:
        return {
            "market_weight": self.market_weight,
            "fundamental_weight": self.fundamental_weight,
            "residual_weight": self.residual_weight,
        }

    def _prepare_features(
        self,
        frame: pd.DataFrame,
        *,
        feature_schema: FeatureSchema | None = None,
        fit: bool,
    ) -> pd.DataFrame:
        if fit:
            if feature_schema is None:
                raise ValueError("feature_schema is required when fitting RaceGroupedSoftmaxOffsetGBDT")
            clean_schema = _filter_offset_schema(feature_schema)
            self.numeric_columns = tuple(clean_schema.numeric)
            self.categorical_columns = tuple(clean_schema.categorical)
            self.categorical_categories = {}
        elif self.categorical_categories is None:
            raise RuntimeError("RaceGroupedSoftmaxOffsetGBDT has not been fitted")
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
            return pd.DataFrame(index=range(n_rows))
        return pd.DataFrame(columns)

    def fit(
        self,
        train_frame: pd.DataFrame,
        calibration_frame: pd.DataFrame,
        fundamental_cal_probs: np.ndarray,
        feature_schema: FeatureSchema,
        *,
        sample_weight: np.ndarray | None = None,
        market_column: str = "market_probability",
    ) -> "RaceGroupedSoftmaxOffsetGBDT":
        import lightgbm as lgb

        if len(train_frame) == 0 or len(calibration_frame) == 0:
            raise ValueError("RaceGroupedSoftmaxOffsetGBDT requires non-empty train and calibration frames")
        if market_column not in train_frame.columns or market_column not in calibration_frame.columns:
            raise ValueError(f"Missing market column: {market_column}")

        params: dict[str, Any] = {
            "n_estimators": 120,
            "learning_rate": 0.03,
            "num_leaves": 15,
            "max_depth": 4,
            "min_child_samples": 40,
            "reg_lambda": 25.0,
            "reg_alpha": 0.0,
            "colsample_bytree": 0.7,
            "subsample": 1.0,
            "min_split_gain": 0.0,
            "l2": 1e-3,
            "max_weight": 4.0,
            "mkt_temp_scale": None,
        }
        params.update(self.parameters or {})
        gate_l2 = float(params.pop("gate_l2", params.pop("l2", 1e-3)))
        max_weight = float(params.pop("max_weight", 4.0))
        mkt_temp_override = params.pop("mkt_temp_scale", None)

        p_mkt_train = np.clip(train_frame[market_column].to_numpy(dtype=float), 1e-12, 1.0)
        self.mkt_temp_scale = _fit_market_temp_scale(p_mkt_train, train_frame, override=mkt_temp_override)
        init_score = self.mkt_temp_scale * np.log(p_mkt_train)

        X_train = self._prepare_features(train_frame, feature_schema=feature_schema, fit=True)
        has_signal = X_train.shape[1] > 0 and any(X_train[col].nunique(dropna=True) > 1 for col in X_train.columns)
        if not has_signal:
            self.booster = None
            self._constant_zero = True
        else:
            self._constant_zero = False
            race_ids = np.asarray(train_frame["race_id"])
            y = _target_probabilities(train_frame)
            race_codes, races = pd.factorize(race_ids, sort=False)
            race_count = len(races)
            race_y_sum = np.bincount(race_codes, weights=y, minlength=race_count)[race_codes]

            num_boost_round = int(params.pop("n_estimators", 120))
            requested_mcs = int(params.pop("min_child_samples", 40))
            if len(X_train) < requested_mcs * 2:
                effective_mcs = min(requested_mcs, max(1, len(X_train) // 4))
            else:
                effective_mcs = requested_mcs

            raw_max_depth = params.pop("max_depth", 4)
            max_depth = -1 if raw_max_depth is None else int(raw_max_depth)
            subsample = float(params.pop("subsample", 1.0))
            colsample = float(params.pop("colsample_bytree", 0.7))
            reg_lambda = float(params.pop("reg_lambda", 25.0))
            reg_alpha = float(params.pop("reg_alpha", 0.0))
            min_split_gain = float(params.pop("min_split_gain", 0.0))
            learning_rate = float(params.pop("learning_rate", 0.03))
            num_leaves = int(params.pop("num_leaves", 15))

            try:
                num_threads = max(1, int(os.environ.get("IMA_RESEARCH_THREADS", "1")))
            except ValueError:
                num_threads = 1

            def _offset_softmax_objective(preds: np.ndarray, dataset: Any) -> tuple[np.ndarray, np.ndarray]:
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
                "objective": _offset_softmax_objective,
                "learning_rate": learning_rate,
                "num_leaves": num_leaves,
                "max_depth": max_depth,
                "min_data_in_leaf": effective_mcs,
                "min_data_in_bin": 1 if len(X_train) < 100 else 3,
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
                X_train,
                label=y,
                init_score=init_score,
                weight=sample_weight,
                categorical_feature=list(self.categorical_columns),
                free_raw_data=False,
            )
            try:
                self.booster = lgb.train(lgb_params, dataset, num_boost_round=num_boost_round)
            except lgb.basic.LightGBMError as exc:
                if "num_features()" in str(exc):
                    self.booster = None
                    self._constant_zero = True
                else:
                    raise

        self._fitted = True
        cal_residual = self.predict_residual(calibration_frame)
        p_mkt_cal = calibration_frame[market_column].to_numpy(dtype=float)
        self.market_weight, self.fundamental_weight, self.residual_weight = _fit_residual_gate(
            p_mkt_cal,
            np.asarray(fundamental_cal_probs, dtype=float),
            cal_residual,
            calibration_frame,
            l2=gate_l2,
            max_weight=max_weight,
        )
        return self

    def predict_residual(self, frame: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("RaceGroupedSoftmaxOffsetGBDT has not been fitted")
        if len(frame) == 0:
            return np.empty(0, dtype=float)
        if self._constant_zero or self.booster is None:
            return np.zeros(len(frame), dtype=float)
        X = self._prepare_features(frame, fit=False)
        return np.asarray(self.booster.predict(X, raw_score=True), dtype=float).ravel()

    def transform(
        self,
        fundamental_probs: np.ndarray,
        market_probs: np.ndarray,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("RaceGroupedSoftmaxOffsetGBDT has not been fitted")
        race_ids = frame["race_id"]
        delta_s = _race_center(self.predict_residual(frame), race_ids)
        scores = (
            self.market_weight * np.log(np.clip(np.asarray(market_probs, dtype=float), 1e-12, 1.0))
            + self.fundamental_weight * np.log(np.clip(np.asarray(fundamental_probs, dtype=float), 1e-12, 1.0))
            + self.residual_weight * delta_s
        )
        return group_softmax(scores, race_ids)


@dataclass
class LinearMarketOffsetBlend:
    """Stage-2 L2-regularized linear market-offset residual + calibration shrinkage gate."""

    parameters: dict[str, Any] | None = None
    preprocessor: ColumnTransformer | None = None
    coefficients: np.ndarray | None = None
    numeric_columns: tuple[str, ...] = ()
    categorical_columns: tuple[str, ...] = ()
    mkt_temp_scale: float = 1.0
    market_weight: float = 1.0
    fundamental_weight: float = 0.0
    residual_weight: float = 0.0
    _constant_zero: bool = False
    _fitted: bool = False

    @property
    def weights(self) -> dict[str, float]:
        return {
            "market_weight": self.market_weight,
            "fundamental_weight": self.fundamental_weight,
            "residual_weight": self.residual_weight,
        }

    def _prepare_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        n_rows = len(frame)
        cols: dict[str, Any] = {}
        for col in self.numeric_columns:
            if col in frame.columns:
                cols[col] = pd.to_numeric(frame[col], errors="coerce").to_numpy(dtype=np.float64)
            else:
                cols[col] = np.full(n_rows, np.nan, dtype=np.float64)
        for col in self.categorical_columns:
            if col in frame.columns:
                cols[col] = frame[col].fillna("UNKNOWN").astype(str).to_numpy()
            else:
                cols[col] = np.full(n_rows, "UNKNOWN", dtype=object)
        return pd.DataFrame(cols)

    def fit(
        self,
        train_frame: pd.DataFrame,
        calibration_frame: pd.DataFrame,
        fundamental_cal_probs: np.ndarray,
        feature_schema: FeatureSchema,
        *,
        sample_weight: np.ndarray | None = None,
        market_column: str = "market_probability",
    ) -> "LinearMarketOffsetBlend":
        if len(train_frame) == 0 or len(calibration_frame) == 0:
            raise ValueError("LinearMarketOffsetBlend requires non-empty train and calibration frames")
        if market_column not in train_frame.columns or market_column not in calibration_frame.columns:
            raise ValueError(f"Missing market column: {market_column}")

        params: dict[str, Any] = {
            "l2": 50.0,
            "max_iter": 300,
            "gate_l2": 1e-3,
            "max_weight": 4.0,
            "mkt_temp_scale": None,
        }
        params.update(self.parameters or {})
        l2 = float(params.get("l2", 50.0))
        max_iter = int(params.get("max_iter", 300))
        gate_l2 = float(params.get("gate_l2", 1e-3))
        max_weight = float(params.get("max_weight", 4.0))
        mkt_temp_override = params.get("mkt_temp_scale")
        if l2 < 0.0 or max_iter < 1:
            raise ValueError("Invalid linear_market_offset l2 or max_iter")

        clean_schema = _filter_offset_schema(feature_schema)
        self.numeric_columns = tuple(
            col for col in clean_schema.numeric
            if col in train_frame.columns and pd.to_numeric(train_frame[col], errors="coerce").notna().any()
        )
        self.categorical_columns = tuple(
            col for col in clean_schema.categorical if col in train_frame.columns
        )

        p_mkt_train = np.clip(train_frame[market_column].to_numpy(dtype=float), 1e-12, 1.0)
        self.mkt_temp_scale = _fit_market_temp_scale(p_mkt_train, train_frame, override=mkt_temp_override)
        init_score = self.mkt_temp_scale * np.log(p_mkt_train)

        transformers: list[tuple[str, Any, list[str]]] = []
        if self.numeric_columns:
            transformers.append((
                "numeric",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median", add_indicator=True)),
                    ("scale", StandardScaler()),
                ]),
                list(self.numeric_columns),
            ))
        if self.categorical_columns:
            min_freq = 20 if len(train_frame) >= 200 else 1
            transformers.append((
                "categorical",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("encode", OneHotEncoder(handle_unknown="ignore", min_frequency=min_freq)),
                ]),
                list(self.categorical_columns),
            ))

        if not transformers:
            self.preprocessor = None
            self.coefficients = None
            self._constant_zero = True
        else:
            self.preprocessor = ColumnTransformer(transformers, sparse_threshold=1.0)
            X_train = self.preprocessor.fit_transform(self._prepare_frame(train_frame))
            if X_train.shape[1] == 0:
                self.coefficients = None
                self._constant_zero = True
            else:
                self._constant_zero = False
                race_ids = np.asarray(train_frame["race_id"])
                y = _target_probabilities(train_frame)
                race_codes, races = pd.factorize(race_ids, sort=False)
                race_count = len(races)
                race_weights: np.ndarray | None = None
                if sample_weight is not None:
                    w = np.asarray(sample_weight, dtype=float)
                    race_counts = np.maximum(np.bincount(race_codes, minlength=race_count), 1)
                    race_weights = np.bincount(race_codes, weights=w, minlength=race_count) / race_counts

                def objective(coef: np.ndarray) -> tuple[float, np.ndarray]:
                    scores = init_score + np.asarray(X_train @ coef).ravel()
                    maxima = np.full(race_count, -np.inf)
                    np.maximum.at(maxima, race_codes, scores)
                    shifted = scores - maxima[race_codes]
                    totals = np.bincount(race_codes, weights=np.exp(shifted), minlength=race_count)
                    log_prob = shifted - np.log(totals[race_codes])
                    probs = np.exp(log_prob)
                    if race_weights is None:
                        loss = -float(y @ log_prob) / race_count
                        grad = np.asarray(X_train.T @ (probs - y)).ravel() / race_count
                    else:
                        total_w = float(np.sum(race_weights))
                        runner_w = race_weights[race_codes]
                        loss = -float((runner_w * y) @ log_prob) / total_w
                        grad = np.asarray(X_train.T @ (runner_w * (probs - y))).ravel() / total_w
                    loss += 0.5 * l2 * float(coef @ coef)
                    return loss, grad + l2 * coef

                result = minimize(
                    objective,
                    np.zeros(X_train.shape[1], dtype=float),
                    jac=True,
                    method="L-BFGS-B",
                    options={"maxiter": max_iter},
                )
                if not result.success and result.status != 1:
                    raise RuntimeError(f"Linear market-offset fit failed: {result.message}")
                self.coefficients = np.asarray(result.x, dtype=float)

        self._fitted = True
        cal_residual = self.predict_residual(calibration_frame)
        p_mkt_cal = calibration_frame[market_column].to_numpy(dtype=float)
        self.market_weight, self.fundamental_weight, self.residual_weight = _fit_residual_gate(
            p_mkt_cal,
            np.asarray(fundamental_cal_probs, dtype=float),
            cal_residual,
            calibration_frame,
            l2=gate_l2,
            max_weight=max_weight,
        )
        return self

    def predict_residual(self, frame: pd.DataFrame) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LinearMarketOffsetBlend has not been fitted")
        if len(frame) == 0:
            return np.empty(0, dtype=float)
        if self._constant_zero or self.preprocessor is None or self.coefficients is None:
            return np.zeros(len(frame), dtype=float)
        X = self.preprocessor.transform(self._prepare_frame(frame))
        return np.asarray(X @ self.coefficients, dtype=float).ravel()

    def transform(
        self,
        fundamental_probs: np.ndarray,
        market_probs: np.ndarray,
        frame: pd.DataFrame,
    ) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("LinearMarketOffsetBlend has not been fitted")
        race_ids = frame["race_id"]
        delta_s = _race_center(self.predict_residual(frame), race_ids)
        scores = (
            self.market_weight * np.log(np.clip(np.asarray(market_probs, dtype=float), 1e-12, 1.0))
            + self.fundamental_weight * np.log(np.clip(np.asarray(fundamental_probs, dtype=float), 1e-12, 1.0))
            + self.residual_weight * delta_s
        )
        return group_softmax(scores, race_ids)


def fit_stage2_blend(
    kind: str,
    *,
    train_frame: pd.DataFrame,
    calibration_frame: pd.DataFrame,
    fundamental_cal_probs: np.ndarray,
    feature_schema: FeatureSchema,
    parameters: dict[str, Any] | None = None,
    sample_weight: np.ndarray | None = None,
    seed: int = 42,
    market_column: str = "market_probability",
) -> MarketBlend | MultiMarketBlend | LinearMarketOffsetBlend | RaceGroupedSoftmaxOffsetGBDT | None:
    """Unified Stage-2 market blend/offset dispatcher strictly downstream of fundamental models."""
    if kind == "none":
        return None
    params = dict(parameters or {})
    cal_market = calibration_frame[market_column].to_numpy(dtype=float)
    if kind == "market_softmax":
        return fit_market_blend(fundamental_cal_probs, cal_market, calibration_frame, params)
    if kind == "multi_market_softmax":
        return fit_multi_market_blend(fundamental_cal_probs, cal_market, calibration_frame, params)
    if kind == "linear_market_offset":
        return LinearMarketOffsetBlend(parameters=params).fit(
            train_frame,
            calibration_frame,
            fundamental_cal_probs,
            feature_schema,
            sample_weight=sample_weight,
            market_column=market_column,
        )
    if kind == "gbdt_market_offset":
        return RaceGroupedSoftmaxOffsetGBDT(parameters=params, random_state=seed).fit(
            train_frame,
            calibration_frame,
            fundamental_cal_probs,
            feature_schema,
            sample_weight=sample_weight,
            market_column=market_column,
        )
    raise ValueError(f"Unknown blend kind: {kind}")


def apply_stage2_blend(
    blend: Any,
    fundamental_probs: np.ndarray,
    market_probs: np.ndarray,
    frame: pd.DataFrame,
) -> np.ndarray:
    """Apply any fitted Stage-2 blend/offset object to score/inference rows."""
    if blend is None:
        return np.asarray(fundamental_probs, dtype=float)
    if isinstance(blend, (RaceGroupedSoftmaxOffsetGBDT, LinearMarketOffsetBlend)):
        return blend.transform(fundamental_probs, market_probs, frame)
    if isinstance(blend, MultiMarketBlend):
        place_probs, _ = extract_place_market_probability(frame, min_coverage=0.5)
        return blend.transform(fundamental_probs, market_probs, frame["race_id"], place_probs)
    return blend.transform(fundamental_probs, market_probs, frame["race_id"])


def target_contract_for_kind(kind: str, parameters: dict[str, Any] | None = None) -> TargetContract:
    return target_contract(kind, parameters)
