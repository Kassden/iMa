"""Executable adapter recipes and compatibility guidance for research planning."""


def adapter_recipe_examples() -> list[dict]:
    examples = []
    for model, distribution in (
        ("ridge_regressor", "shared_residual"),
        ("hist_gradient_regressor", "shared_residual"),
        ("catboost_regressor", "catboost_uncertainty"),
    ):
        graph = {
            "graph_id": f"{model}-speed-distribution-to-win",
            "primary_node_id": "speed", "fundamental_node_id": "win",
            "output_node_id": "win", "date_column": "date",
            "nodes": [
                {"node_id": "speed", "kind": "estimator", "parameters": {
                    "model_kind": model,
                    "performance_distribution": {
                        "kind": distribution, "coordinate": "log_speed_mps",
                    },
                }, "output": {"kind": "performance_distribution", "target": "target_speed",
                              "unit": "log_mps"}},
                {"node_id": "win", "kind": "probabilistic_adapter", "inputs": ["speed"]},
            ],
        }
        examples.append({
            "schema_version": 3, "target": {"kind": "win_probability"},
            "model": {"kind": model}, "calibration": {"kind": "none"},
            "blend": {"kind": "none"}, "pipeline_graph": graph,
        })
    return examples


def heterogeneous_pool_recipe_examples() -> list[dict]:
    """Compact schema_version=3 heterogeneous multi-estimator pipeline_graph pool templates."""
    return [
        {
            "schema_version": 3,
            "target": {"kind": "win_probability"},
            "model": {"kind": "lightgbm_race_softmax"},
            "calibration": {"kind": "none"},
            "blend": {"kind": "none"},
            "pipeline_graph": {
                "graph_id": "benter-lgbm-race-softmax-pool",
                "primary_node_id": "lgbm",
                "fundamental_node_id": "pool",
                "output_node_id": "pool",
                "date_column": "date",
                "nodes": [
                    {"node_id": "benter", "kind": "estimator", "parameters": {
                        "model_kind": "benter_conditional_logit",
                        "model_parameters": {"l2": 1.0},
                    }},
                    {"node_id": "lgbm", "kind": "estimator", "parameters": {
                        "model_kind": "lightgbm_race_softmax",
                        "model_parameters": {"learning_rate": 0.05, "n_estimators": 200, "num_leaves": 31},
                    }},
                    {"node_id": "pool", "kind": "weighted_probability_pool",
                     "inputs": ["benter", "lgbm"], "parameters": {"weights": [0.5, 0.5]}},
                ],
            },
        },
        {
            "schema_version": 3,
            "target": {"kind": "win_probability"},
            "model": {"kind": "lightgbm_race_softmax"},
            "calibration": {"kind": "none"},
            "blend": {"kind": "none"},
            "pipeline_graph": {
                "graph_id": "benter-lgbm-learned-pool",
                "primary_node_id": "lgbm",
                "fundamental_node_id": "pool",
                "output_node_id": "pool",
                "date_column": "date",
                "nodes": [
                    {"node_id": "benter", "kind": "estimator", "parameters": {
                        "model_kind": "benter_conditional_logit",
                        "model_parameters": {"l2": 1.0},
                    }},
                    {"node_id": "lgbm", "kind": "estimator", "parameters": {
                        "model_kind": "lightgbm_race_softmax",
                        "model_parameters": {"learning_rate": 0.05, "n_estimators": 200, "num_leaves": 31},
                    }},
                    {"node_id": "pool", "kind": "learned_probability_pool",
                     "inputs": ["benter", "lgbm"],
                     "parameters": {"selection_mode": "development_selected"}},
                ],
            },
        },
    ]


MODEL_TARGET_GUIDANCE = {
    "bare_regressor_win": "Invalid: ridge_regressor, hist_gradient_regressor and catboost_regressor "
        "cannot directly predict win_probability. Use a complete adapter graph example; "
        "its speed estimator learns observed physical speed, while the outer target remains win_probability.",
    "speed_distribution": "Use output target=target_speed, kind=performance_distribution, unit=log_mps. "
        "shared_residual learns scale from later chronological calibration observations; "
        "catboost_uncertainty learns conditional mean and variance. Speed labels are training-only.",
    "adapter": "probabilistic_adapter takes one performance_distribution parent and produces "
        "race-normalized win probabilities. Normalizing raw point predictions is not a substitute.",
    "distribution_preprocessing": "Distribution graph examples currently require transforms=[] and "
        "feature_discovery=null: fold-local graph transform/discovery factories do not support "
        "distribution ancestors. Registered numeric features and typed feature formulas are still "
        "available. Do not combine these adapters with that unsupported learned-preprocessing path.",
    "native_probit": "gaussian_probit directly supports win_probability, including its heteroscedastic "
        "option; it does not require an explicit adapter node.",
    "lightgbm_race_softmax": "lightgbm_race_softmax directly optimizes race-grouped multinomial softmax "
        "NLL on win_probability (schema_version=3) and supports time_decay_half_life_days and "
        "field_size_temperature calibration.",
    "stage2_market_offset": "Stage-2 blends (schema_version=3) support market_softmax, multi_market_softmax "
        "(win + place market with graceful 2-input fallback), linear_market_offset, and gbdt_market_offset "
        "(LightGBM race-grouped softmax initialized at calibrated market logit + calibration shrinkage gate). "
        "All Stage-2 blends run strictly downstream of standalone fundamental predictions.",
    "heterogeneous_pool": "Combine orthogonal win-probability estimators (e.g., benter_conditional_logit + "
        "lightgbm_race_softmax) via weighted_probability_pool or learned_probability_pool inside a "
        "pipeline_graph with outer calibration=none and blend=none.",
    "ranking": "Bare ranking models use ranking_strength. A supported graph ranking_score estimator "
        "can feed race_normalize, which fits a chronological probability adapter. Do not assume every "
        "standalone ranking backend is executable inside a graph.",
    "graph_model": "Outer model.kind must equal the primary estimator model_kind; use registered "
        "model_parameters there. Graph recipes use outer calibration=none and blend=none. "
        "Any market stage must be explicit, never a fundamental ancestor.",
    "selection": "Examples describe available choices, not required allocations. Select only when "
        "the dataset supplies the observed target and the hypothesis justifies the cost. Preserve 80/20 policy.",
}
