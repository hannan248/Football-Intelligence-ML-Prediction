
import json
import joblib
import numpy as np
import pandas as pd
import lightgbm as lgb

from pathlib import Path
from functools import lru_cache
from scipy.stats import poisson


MODEL_PATH = Path(__file__).resolve().parent


@lru_cache(maxsize=1)
def load_artifacts():

    with open(MODEL_PATH / "model_config.json") as f:
        config = json.load(f)

    with open(MODEL_PATH / "probability_config.json") as f:
        probability_config = json.load(f)

    return {
        "config": config,
        "probability_config": probability_config,

        "preprocessor": joblib.load(
            MODEL_PATH / "poisson_preprocessor.joblib"
        ),

        "poisson_home": joblib.load(
            MODEL_PATH / "poisson_home.joblib"
        ),

        "poisson_away": joblib.load(
            MODEL_PATH / "poisson_away.joblib"
        ),

        "lightgbm_home": lgb.Booster(
            model_file=str(
                MODEL_PATH / "lightgbm_home.txt"
            )
        ),

        "lightgbm_away": lgb.Booster(
            model_file=str(
                MODEL_PATH / "lightgbm_away.txt"
            )
        )
    }


def prepare_inputs(data):

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a dictionary or pandas DataFrame"
        )

    if data.empty:
        raise ValueError("Input data is empty")

    if data.columns.duplicated().any():
        raise ValueError("Duplicate input columns")

    artifacts = load_artifacts()

    features = artifacts["config"]["features"]

    missing = [
        feature for feature in features
        if feature not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required features: {missing}"
        )

    X_raw = data[features].apply(
        pd.to_numeric,
        errors="raise"
    ).replace(
        [np.inf, -np.inf],
        np.nan
    ).astype("float32")

    if X_raw.isna().all(axis=1).any():
        raise ValueError(
            "At least one match has no available features"
        )

    X_poisson = pd.DataFrame(
        artifacts["preprocessor"].transform(X_raw),
        columns=features,
        index=X_raw.index
    ).astype("float32")

    return X_raw, X_poisson


def predict_expected_goals(data):

    artifacts = load_artifacts()

    config = artifacts["config"]

    X_raw, X_poisson = prepare_inputs(data)

    poisson_weight = config["poisson_weight"]

    lightgbm_weight = config["lightgbm_weight"]

    poisson_home = artifacts[
        "poisson_home"
    ].predict(X_poisson)

    poisson_away = artifacts[
        "poisson_away"
    ].predict(X_poisson)

    lightgbm_home = artifacts[
        "lightgbm_home"
    ].predict(X_raw)

    lightgbm_away = artifacts[
        "lightgbm_away"
    ].predict(X_raw)

    home = (
        poisson_weight * poisson_home
        + lightgbm_weight * lightgbm_home
    )

    away = (
        poisson_weight * poisson_away
        + lightgbm_weight * lightgbm_away
    )

    home = np.clip(
        home,
        config["minimum_lambda"],
        config["maximum_lambda"]
    )

    away = np.clip(
        away,
        config["minimum_lambda"],
        config["maximum_lambda"]
    )

    if not np.isfinite(home).all():
        raise ValueError("Invalid home goal predictions")

    if not np.isfinite(away).all():
        raise ValueError("Invalid away goal predictions")

    return home, away


def build_score_matrix(home_lambda, away_lambda):

    artifacts = load_artifacts()

    config = artifacts["config"]

    probability_config = artifacts[
        "probability_config"
    ]

    maximum_goals = config[
        "maximum_score_matrix_goals"
    ]

    rho = probability_config["rho"]

    if rho != 0.0:
        raise ValueError(
            "This exported model requires independent Poisson"
        )

    if not np.isfinite([home_lambda, away_lambda]).all():
        raise ValueError("Goal rates must be finite")

    if min(home_lambda, away_lambda) <= 0:
        raise ValueError("Goal rates must be positive")

    goals = np.arange(maximum_goals + 1)

    home_probabilities = poisson.pmf(
        goals,
        home_lambda
    )

    away_probabilities = poisson.pmf(
        goals,
        away_lambda
    )

    matrix = np.outer(
        home_probabilities,
        away_probabilities
    )

    total = matrix.sum()

    if total <= 0:
        raise ValueError("Invalid probability matrix")

    matrix = matrix / total

    assert np.isclose(matrix.sum(), 1.0)

    assert (matrix >= 0).all()

    return matrix


def summarize_score_matrix(matrix, top_k=5):

    if not 1 <= top_k <= matrix.size:
        raise ValueError("Invalid top_k value")

    home_win = float(
        np.tril(matrix, k=-1).sum()
    )

    draw = float(
        np.trace(matrix)
    )

    away_win = float(
        np.triu(matrix, k=1).sum()
    )

    result_probabilities = {
        "Home Win": home_win,
        "Draw": draw,
        "Away Win": away_win
    }

    predicted_result = max(
        ["Away Win", "Draw", "Home Win"],
        key=result_probabilities.get
    )

    flat = matrix.ravel()

    indices = np.argsort(
        -flat,
        kind="stable"
    )[:top_k]

    top_scores = []

    for index in indices:

        home_goals, away_goals = np.unravel_index(
            index,
            matrix.shape
        )

        top_scores.append({
            "score": f"{home_goals}-{away_goals}",
            "home_goals": int(home_goals),
            "away_goals": int(away_goals),
            "probability": float(flat[index]),
            "probability_percent": float(
                flat[index] * 100
            )
        })

    home_grid, away_grid = np.indices(
        matrix.shape
    )

    return {
        "predicted_result": predicted_result,
        "result_probabilities": result_probabilities,

        "result_probability_percent": {
            key: value * 100
            for key, value in result_probabilities.items()
        },

        "most_probable_score": top_scores[0]["score"],

        "most_probable_score_probability": (
            top_scores[0]["probability"]
        ),

        "top_scores": top_scores,

        "over_2_5_probability": float(
            matrix[
                home_grid + away_grid >= 3
            ].sum()
        ),

        "under_2_5_probability": float(
            matrix[
                home_grid + away_grid <= 2
            ].sum()
        ),

        "both_teams_to_score_probability": float(
            matrix[1:, 1:].sum()
        ),

        "home_clean_sheet_probability": float(
            matrix[:, 0].sum()
        ),

        "away_clean_sheet_probability": float(
            matrix[0, :].sum()
        ),

        "matrix_probability_sum": float(
            matrix.sum()
        )
    }


def predict_matches(data, top_k=5, return_matrix=False):

    if isinstance(data, dict):
        data = pd.DataFrame([data])

    home_rates, away_rates = predict_expected_goals(
        data
    )

    predictions = []

    metadata_columns = [
        "match_id",
        "home_team_id",
        "away_team_id",
        "home_team_name",
        "away_team_name",
        "local_date",
        "kickoff_utc"
    ]

    for i in range(len(data)):

        matrix = build_score_matrix(
            home_rates[i],
            away_rates[i]
        )

        result = summarize_score_matrix(
            matrix,
            top_k=top_k
        )

        result["expected_home_goals"] = float(
            home_rates[i]
        )

        result["expected_away_goals"] = float(
            away_rates[i]
        )

        for column in metadata_columns:

            if column not in data.columns:
                continue

            value = data.iloc[i][column]

            if pd.isna(value):
                result[column] = None

            elif isinstance(value, np.generic):
                result[column] = value.item()

            elif isinstance(value, pd.Timestamp):
                result[column] = value.isoformat()

            else:
                result[column] = value

        if return_matrix:
            result["score_matrix"] = matrix

        predictions.append(result)

    return predictions


def predict_match(data, top_k=5, return_matrix=False):

    predictions = predict_matches(
        data,
        top_k=top_k,
        return_matrix=return_matrix
    )

    if len(predictions) != 1:
        raise ValueError(
            "predict_match requires exactly one match"
        )

    return predictions[0]


def convert_log_contributions(contributions, base_log):

    total = contributions.sum(axis=1)

    base_rate = np.exp(base_log)

    scale = np.ones_like(
        total,
        dtype=np.float64
    )

    mask = np.abs(total) > 1e-10

    scale[mask] = (
        np.expm1(total[mask]) / total[mask]
    )

    rate_contributions = (
        contributions
        * base_rate[:, None]
        * scale[:, None]
    )

    return base_rate, rate_contributions


def explain_match(data, top_n=10):

    artifacts = load_artifacts()

    config = artifacts["config"]

    features = config["features"]

    X_raw, X_poisson = prepare_inputs(data)

    if len(X_raw) != 1:
        raise ValueError(
            "explain_match requires exactly one match"
        )

    if not 1 <= top_n <= len(features):
        raise ValueError("Invalid top_n value")

    poisson_weight = config["poisson_weight"]

    lightgbm_weight = config["lightgbm_weight"]

    explanations = {}

    for side in ["home", "away"]:

        linear_model = artifacts[
            f"poisson_{side}"
        ]

        tree_model = artifacts[
            f"lightgbm_{side}"
        ]

        linear_log_contributions = (
            X_poisson.to_numpy(dtype=np.float64)
            * linear_model.coef_[None, :]
        )

        linear_base_log = np.full(
            len(X_poisson),
            float(linear_model.intercept_)
        )

        linear_base, linear_contributions = (
            convert_log_contributions(
                linear_log_contributions,
                linear_base_log
            )
        )

        tree_shap = np.asarray(
            tree_model.predict(
                X_raw,
                pred_contrib=True
            ),
            dtype=np.float64
        )

        tree_base, tree_contributions = (
            convert_log_contributions(
                tree_shap[:, :-1],
                tree_shap[:, -1]
            )
        )

        base = (
            poisson_weight * linear_base
            + lightgbm_weight * tree_base
        )

        contributions = (
            poisson_weight * linear_contributions
            + lightgbm_weight * tree_contributions
        )

        raw_prediction = (
            poisson_weight * linear_model.predict(X_poisson)
            + lightgbm_weight * tree_model.predict(X_raw)
        )

        prediction = np.clip(
            raw_prediction,
            config["minimum_lambda"],
            config["maximum_lambda"]
        )

        clipping_adjustment = (
            prediction - raw_prediction
        )

        reconstructed = (
            base
            + contributions.sum(axis=1)
            + clipping_adjustment
        )

        error = float(
            np.abs(
                reconstructed - prediction
            ).max()
        )

        assert error < 1e-5

        report = pd.DataFrame({
            "feature": features,
            "goal_contribution": contributions[0]
        })

        report["absolute_contribution"] = (
            report["goal_contribution"].abs()
        )

        report = report.sort_values(
            "absolute_contribution",
            ascending=False
        )

        explanations[side] = {
            "base_expected_goals": float(base[0]),

            "predicted_expected_goals": float(
                prediction[0]
            ),

            "clipping_adjustment": float(
                clipping_adjustment[0]
            ),

            "reconstruction_error": error,

            "top_features": report.head(
                top_n
            ).to_dict(orient="records"),

            "all_feature_contributions": (
                report.to_dict(orient="records")
            )
        }

    explanations["method"] = (
        "Weighted additive goal-rate contributions "
        "derived from linear log-rate contributions "
        "and LightGBM TreeSHAP"
    )

    explanations["exact_ensemble_shap"] = False

    return explanations
