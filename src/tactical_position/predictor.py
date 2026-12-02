
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

from pathlib import Path
from collections import Counter
from scipy.optimize import linear_sum_assignment
from functools import lru_cache

MODEL_DIR = Path(__file__).resolve().parent

PLAYER_KEYS = ["match_id", "team_id", "player_id"]

FIXTURE_KEYS = ["match_id", "team_id"]


@lru_cache(maxsize=1)
def load_artifacts():

    with open(
        MODEL_DIR / "preprocessing_config.json"
    ) as f:
        preprocessing = json.load(f)

    with open(
        MODEL_DIR / "assignment_config.json"
    ) as f:
        assignment = json.load(f)

    model = lgb.Booster(
        model_file=str(
            MODEL_DIR / "lightgbm_model.txt"
        )
    )

    if model.feature_name() != preprocessing["final_features"]:

        raise ValueError(
            "Model and preprocessing feature mismatch"
        )

    return model, preprocessing, assignment


def prepare_inputs(data):

    _, config, _ = load_artifacts()

    missing = set(
        config["final_features"]
    ) - set(data.columns)

    if missing:

        raise ValueError(
            f"Missing features: {sorted(missing)}"
        )

    processed = {}

    for feature in config["numerical_features"]:

        processed[feature] = (
            pd.to_numeric(
                data[feature],
                errors="coerce"
            )
            .replace(
                [np.inf, -np.inf],
                np.nan
            )
            .astype("float32")
        )

    for feature in config["categorical_features"]:

        categories = config[
            "category_mapping"
        ][feature]

        unknown = config["unknown_category"]

        values = (
            data[feature]
            .astype("string")
            .fillna(unknown)
        )

        values = values.where(
            values.isin(categories),
            unknown
        )

        processed[feature] = pd.Categorical(
            values,
            categories=categories
        )

    return pd.DataFrame(
        processed,
        index=data.index
    )[config["final_features"]]


@lru_cache(maxsize=1)
def load_position_snapshots():

    _, config, _ = load_artifacts()

    history_features = [
        feature
        for feature in config["original_features"]
        if feature.startswith("historical_position_")
        and feature.endswith("_rate")
    ]

    history_features.append(
        "last_known_tactical_position"
    )

    columns = [
        "player_id",
        "team_id",
        "position_available_at"
    ] + history_features

    snapshots = pd.read_parquet(
        MODEL_DIR / "historical_position_snapshots.parquet",
        columns=columns
    )

    snapshots["position_available_at"] = pd.to_datetime(
        snapshots["position_available_at"],
        utc=True
    )

    snapshots = snapshots.dropna(
        subset=["position_available_at"]
    )

    snapshots = snapshots.sort_values(
        ["position_available_at", "player_id", "team_id"]
    ).reset_index(drop=True)

    if snapshots.duplicated(
        ["player_id", "team_id", "position_available_at"]
    ).any():

        raise ValueError(
            "Duplicate historical position snapshots"
        )

    return snapshots, history_features


def rebuild_position_history(data):

    snapshots, history_features = (
        load_position_snapshots()
    )

    if "kickoff_utc" not in data.columns:

        raise ValueError(
            "kickoff_utc is required"
        )

    result = data.copy()

    result["kickoff_utc"] = pd.to_datetime(
        result["kickoff_utc"],
        utc=True
    )

    if result["kickoff_utc"].isna().any():

        raise ValueError(
            "Invalid kickoff timestamps"
        )

    result = result.drop(
        columns=history_features + [
            "position_available_at"
        ],
        errors="ignore"
    )

    result["_original_order"] = np.arange(
        len(result)
    )

    result = result.sort_values(
        ["kickoff_utc", "player_id", "team_id"]
    )

    result = pd.merge_asof(
        result,
        snapshots,
        left_on="kickoff_utc",
        right_on="position_available_at",
        by=["player_id", "team_id"],
        direction="backward",
        allow_exact_matches=False
    )

    matched = result["position_available_at"].notna()

    if not (
        result.loc[matched, "position_available_at"]
        < result.loc[matched, "kickoff_utc"]
    ).all():

        raise ValueError(
            "Historical position cutoff violation"
        )

    result = (
        result.sort_values("_original_order")
        .drop(
            columns=[
                "_original_order",
                "position_available_at"
            ]
        )
        .reset_index(drop=True)
    )

    return result


def predict_position_probabilities(data):

    model, config, _ = load_artifacts()

    X = prepare_inputs(data)

    probabilities = model.predict(X)

    expected_shape = (
        len(data),
        len(config["classes"])
    )

    if probabilities.shape != expected_shape:

        raise ValueError(
            "Unexpected probability shape"
        )

    if not np.isfinite(probabilities).all():

        raise ValueError(
            "Non-finite model probabilities"
        )

    if not np.allclose(
        probabilities.sum(axis=1),
        1,
        atol=1e-6
    ):

        raise ValueError(
            "Invalid probability distribution"
        )

    return probabilities


def assign_tactical_positions(
    probabilities,
    formation_probabilities
):

    _, config, assignment = load_artifacts()

    classes = config["classes"]

    templates = assignment["formation_templates"]

    class_index = {
        position: index
        for index, position in enumerate(classes)
    }

    probabilities = np.asarray(
        probabilities,
        dtype=float
    )

    if probabilities.shape != (11, len(classes)):

        raise ValueError(
            "Exactly 11 selected players are required"
        )

    if (
        not np.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not np.allclose(
            probabilities.sum(axis=1),
            1,
            atol=1e-6
        )
    ):

        raise ValueError(
            "Invalid position probabilities"
        )

    if not formation_probabilities:

        raise ValueError(
            "Formation probabilities are required"
        )

    ranking = sorted(
        [
            (str(formation), float(probability))
            for formation, probability
            in formation_probabilities.items()
        ],
        key=lambda item: item[1],
        reverse=True
    )

    formation_values = np.array(
        [value for _, value in ranking]
    )

    if (
        not np.isfinite(formation_values).all()
        or (formation_values < 0).any()
        or (formation_values > 1).any()
        or not np.isclose(
            formation_values.sum(),
            1,
            atol=1e-5
        )
    ):

        raise ValueError(
            "Invalid formation probability distribution"
        )

    independent = np.array(classes)[
        probabilities.argmax(axis=1)
    ]

    result = {
        "positions": independent,
        "position_probability": probabilities.max(axis=1),
        "predicted_formation": ranking[0][0],
        "formation_confidence": ranking[0][1],
        "assigned_formation": None,
        "assigned_formation_confidence": None,
        "formation_rank": None,
        "template_valid": False,
        "assignment_method": "unsupported_formation_fallback"
    }

    for rank, (formation, confidence) in enumerate(
        ranking,
        start=1
    ):

        if formation not in templates:
            continue

        slots = templates[formation]

        if len(slots) != 11 or slots.count("GK") != 1:

            raise ValueError(
                f"Invalid template: {formation}"
            )

        slot_indices = [
            class_index[position]
            for position in slots
        ]

        slot_probabilities = probabilities[
            :,
            slot_indices
        ]

        cost = -np.log(
            np.clip(
                slot_probabilities,
                1e-12,
                1.0
            )
        )

        rows, columns = linear_sum_assignment(
            cost
        )

        positions = np.empty(
            11,
            dtype=object
        )

        assigned_probabilities = np.zeros(11)

        positions[rows] = [
            slots[column]
            for column in columns
        ]

        assigned_probabilities[rows] = (
            slot_probabilities[rows, columns]
        )

        if Counter(positions) != Counter(slots):

            raise ValueError(
                "Formation template mismatch"
            )

        result.update({
            "positions": positions,
            "position_probability": assigned_probabilities,
            "assigned_formation": formation,
            "assigned_formation_confidence": confidence,
            "formation_rank": rank,
            "template_valid": True,
            "assignment_method": (
                "hungarian_top_1"
                if rank == 1
                else "hungarian_supported_fallback"
            )
        })

        return result

    return result


def predict_tactical_lineup(
    selected_players,
    formation_probabilities,
    refresh_position_history=True,
    include_probabilities=True
):

    _, config, _ = load_artifacts()

    missing_keys = set(
        PLAYER_KEYS
    ) - set(selected_players.columns)

    if missing_keys:

        raise ValueError(
            f"Missing player identifiers: {missing_keys}"
        )

    if selected_players.empty:

        raise ValueError(
            "No selected players provided"
        )

    if selected_players[PLAYER_KEYS].isna().any().any():

        raise ValueError(
            "Missing player identifiers"
        )

    if selected_players.duplicated(PLAYER_KEYS).any():

        raise ValueError(
            "Duplicate selected players"
        )

    sizes = selected_players.groupby(
        FIXTURE_KEYS
    ).size()

    if not sizes.eq(11).all():

        raise ValueError(
            "Every team fixture must contain exactly 11 players"
        )

    data = selected_players.copy().reset_index(drop=True)

    if refresh_position_history:

        data = rebuild_position_history(data)

    probabilities = predict_position_probabilities(
        data
    )

    optional_columns = [
        column
        for column in [
            "player_name",
            "team_name",
            "opponent_id",
            "local_date",
            "kickoff_utc",
            "starting_probability",
            "selection_method"
        ]
        if column in data.columns
    ]

    output = data[
        PLAYER_KEYS + optional_columns
    ].copy()

    classes = config["classes"]

    output["independent_position"] = (
        np.array(classes)[
            probabilities.argmax(axis=1)
        ]
    )

    output["independent_probability"] = (
        probabilities.max(axis=1)
    )

    output["predicted_position"] = (
        output["independent_position"]
    )

    output["position_probability"] = (
        output["independent_probability"]
    )

    output["predicted_formation"] = None

    output["assigned_formation"] = None

    output["formation_confidence"] = np.nan

    output["assigned_formation_confidence"] = np.nan

    output["formation_rank"] = np.nan

    output["template_valid"] = False

    output["assignment_method"] = None

    for fixture, group in output.groupby(
        FIXTURE_KEYS,
        sort=False
    ):

        if fixture not in formation_probabilities:

            raise ValueError(
                f"Missing formation probabilities for {fixture}"
            )

        indices = group.index.to_numpy()

        result = assign_tactical_positions(
            probabilities[indices],
            formation_probabilities[fixture]
        )

        output.loc[
            indices,
            "predicted_position"
        ] = result["positions"]

        output.loc[
            indices,
            "position_probability"
        ] = result["position_probability"]

        for column in [
            "predicted_formation",
            "assigned_formation",
            "formation_confidence",
            "assigned_formation_confidence",
            "formation_rank",
            "template_valid",
            "assignment_method"
        ]:

            output.loc[
                indices,
                column
            ] = result[column]

    output["position_changed"] = (
        output["predicted_position"]
        != output["independent_position"]
    )

    output["position_probability_percent"] = (
        output["position_probability"] * 100
    )

    if include_probabilities:

        for index, position in enumerate(classes):

            output[
                f"probability_{position}"
            ] = probabilities[:, index]

    return output
