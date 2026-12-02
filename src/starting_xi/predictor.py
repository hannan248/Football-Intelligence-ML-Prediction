
import json
import numpy as np
import pandas as pd
import lightgbm as lgb

from pathlib import Path
from scipy.optimize import milp, Bounds, LinearConstraint

MODEL_PATH = Path(__file__).resolve().parent

with open(MODEL_PATH / "preprocessing_config.json") as file:
    preprocessing_config = json.load(file)

with open(MODEL_PATH / "selection_config.json") as file:
    selection_config = json.load(file)

xi_final_features = preprocessing_config["final_features"]

xi_final_numeric = preprocessing_config["numerical_features"]

xi_final_categorical = preprocessing_config["categorical_features"]

xi_category_mapping = preprocessing_config["category_mapping"]

UNKNOWN_CATEGORY = preprocessing_config["unknown_category"]

position_groups = selection_config["position_groups"]

position_lookup = {
    position: group
    for group, positions in position_groups.items()
    for position in positions
}

model = lgb.Booster(
    model_file=str(MODEL_PATH / "lightgbm_model.txt")
)

group_keys = ["match_id", "team_id"]


def prepare_xi_inputs(data):

    missing_features = [
        column for column in xi_final_features
        if column not in data.columns
    ]

    if missing_features:
        raise ValueError(f"Missing features: {missing_features}")

    prepared_columns = {}

    for column in xi_final_features:

        if column in xi_final_numeric:

            prepared_columns[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            ).astype("float32")

        elif column in xi_final_categorical:

            categories = xi_category_mapping[column]

            values = (
                data[column]
                .astype("string")
                .fillna(UNKNOWN_CATEGORY)
            )

            values = values.where(
                values.isin(categories),
                UNKNOWN_CATEGORY
            )

            prepared_columns[column] = pd.Categorical(
                values,
                categories=categories
            )

    return pd.DataFrame(
        prepared_columns,
        index=data.index
    )



def prepare_selection_data(metadata, features, probabilities):

    data = metadata.copy()

    data["starting_probability"] = probabilities

    data["last_known_position"] = features[
        "last_known_tactical_position"
    ].astype("string")

    for group, positions in position_groups.items():

        columns = [
            f"historical_position_{position}_rate"
            for position in positions
            if f"historical_position_{position}_rate"
            in features.columns
        ]

        data[f"{group}_rate"] = (
            features[columns]
            .fillna(0)
            .sum(axis=1)
        )

    rate_columns = [
        "GK_rate",
        "DEF_rate",
        "MID_rate",
        "FWD_rate"
    ]

    data["position_group"] = (
        data[rate_columns]
        .idxmax(axis=1)
        .str.replace("_rate", "", regex=False)
    )

    unknown_mask = (
        data[rate_columns].sum(axis=1).eq(0)
    )

    data.loc[
        unknown_mask,
        "position_group"
    ] = "UNKNOWN"

    known_groups = data[
        "last_known_position"
    ].map(position_lookup)

    known_mask = known_groups.notna()

    data.loc[
        known_mask,
        "position_group"
    ] = known_groups[known_mask]

    return data



def optimize_team_selection(team_data):

    probabilities = team_data[
        "starting_probability"
    ].to_numpy(dtype=float)

    positions = team_data[
        "position_group"
    ].to_numpy()

    n_players = len(team_data)

    if n_players < 11:
        raise ValueError("Candidate pool contains fewer than 11 players")

    objective = -probabilities

    goalkeeper_mask = (
        positions == "GK"
    ).astype(float)

    defender_mask = (
        positions == "DEF"
    ).astype(float)

    midfielder_mask = (
        positions == "MID"
    ).astype(float)

    forward_mask = (
        positions == "FWD"
    ).astype(float)

    attempts = []

    if goalkeeper_mask.sum() >= 1:

        attempts.append({
            "name": "Full positional constraints",

            "matrix": np.vstack([
                np.ones(n_players),
                goalkeeper_mask,
                defender_mask,
                midfielder_mask,
                forward_mask
            ]),

            "lower": [11, 1, 3, 2, 1],

            "upper": [11, 1, 5, 6, 4]
        })

        attempts.append({
            "name": "Goalkeeper constraint only",

            "matrix": np.vstack([
                np.ones(n_players),
                goalkeeper_mask
            ]),

            "lower": [11, 1],

            "upper": [11, 1]
        })

    for attempt in attempts:

        constraints = LinearConstraint(
            attempt["matrix"],
            lb=np.array(attempt["lower"]),
            ub=np.array(attempt["upper"])
        )

        result = milp(
            c=objective,

            integrality=np.ones(
                n_players,
                dtype=int
            ),

            bounds=Bounds(
                np.zeros(n_players),
                np.ones(n_players)
            ),

            constraints=constraints,

            options={
                "time_limit": 5.0,
                "mip_rel_gap": 0.0
            }
        )

        if result.x is not None:

            selected = (
                result.x > 0.5
            ).astype(int)

            constraint_values = (
                attempt["matrix"] @ selected
            )

            valid_selection = (
                selected.sum() == 11

                and np.all(
                    constraint_values
                    >= np.array(attempt["lower"])
                )

                and np.all(
                    constraint_values
                    <= np.array(attempt["upper"])
                )
            )

            if valid_selection:

                selected_indices = (
                    team_data.index[selected == 1]
                )

                return (
                    selected_indices,
                    attempt["name"]
                )

    fallback_selection = (
        team_data.sort_values(
            ["starting_probability", "player_id"],
            ascending=[False, True]
        )
        .head(11)
        .index
    )

    return (
        fallback_selection,
        "Unconstrained fallback"
    )



def run_constrained_selection(data):

    predictions = pd.Series(
        0,
        index=data.index,
        dtype="int8"
    )

    methods = []

    for (match_id, team_id), team_data in data.groupby(
        ["match_id", "team_id"],
        sort=False
    ):

        selected_indices, method = (
            optimize_team_selection(team_data)
        )

        predictions.loc[selected_indices] = 1

        methods.append({
            "match_id": match_id,
            "team_id": team_id,
            "selection_method": method
        })

    return predictions, pd.DataFrame(methods)



def predict_starting_xi(candidate_data, return_all=False):

    if not isinstance(candidate_data, pd.DataFrame):
        raise TypeError("candidate_data must be a DataFrame")

    if candidate_data.empty:
        raise ValueError("Candidate data cannot be empty")

    required_metadata = [
        "match_id",
        "team_id",
        "player_id"
    ]

    required_columns = (
        required_metadata + xi_final_features
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in candidate_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    data = candidate_data.copy().reset_index(drop=True)

    if data[required_metadata].isna().any().any():
        raise ValueError("Player and fixture IDs cannot be missing")

    if data.duplicated(required_metadata).any():
        raise ValueError("Duplicate candidate players found")

    candidate_counts = data.groupby(
        ["match_id", "team_id"]
    ).size()

    if candidate_counts.lt(11).any():
        raise ValueError(
            "Every team must contain at least 11 candidates"
        )

    features = prepare_xi_inputs(data)

    probabilities = model.predict(
        features,
        num_threads=2
    )

    if not np.isfinite(probabilities).all():
        raise ValueError("Invalid model probabilities")

    if not (
        (probabilities >= 0)
        & (probabilities <= 1)
    ).all():
        raise ValueError("Probabilities outside valid range")

    metadata_columns = required_metadata + [
        column
        for column in [
            "player_name",
            "team_name",
            "local_date",
            "kickoff_utc"
        ]
        if column in data.columns
    ]

    metadata = data[metadata_columns].copy()

    selection_data = prepare_selection_data(
        metadata,
        features,
        probabilities
    )

    predictions, methods = run_constrained_selection(
        selection_data
    )

    selection_data["selected"] = predictions

    selection_data = selection_data.merge(
        methods,
        on=["match_id", "team_id"],
        how="left",
        validate="many_to_one"
    )

    selection_data["starting_probability_percent"] = (
        selection_data["starting_probability"] * 100
    )

    selected_players = selection_data[
        selection_data["selected"].eq(1)
    ].copy()

    selected_counts = selected_players.groupby(
        ["match_id", "team_id"]
    ).size()

    if not selected_counts.eq(11).all():
        raise RuntimeError(
            "Selection failed to produce exactly 11 players"
        )

    if len(selected_counts) != len(candidate_counts):
        raise RuntimeError("Missing predicted team lineups")

    position_order = {
        "GK": 0,
        "DEF": 1,
        "MID": 2,
        "FWD": 3,
        "UNKNOWN": 4
    }

    selection_data["position_order"] = (
        selection_data["position_group"]
        .map(position_order)
    )

    selection_data = selection_data.sort_values(
        [
            "match_id",
            "team_id",
            "position_order",
            "starting_probability"
        ],
        ascending=[True, True, True, False]
    ).drop(columns="position_order")

    if return_all:
        return selection_data.reset_index(drop=True)

    return selection_data[
        selection_data["selected"].eq(1)
    ].reset_index(drop=True)
