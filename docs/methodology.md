# Project Methodology

## Formation Prediction

XGBoost predicts team formation probabilities.

## Starting XI Prediction

LightGBM predicts individual starting probabilities.

## Tactical Position Prediction

Multiclass LightGBM predicts 13 tactical positions.

## Joint Optimization

Rectangular Hungarian assignment jointly selects players
and assigns them to formation-compatible slots.

Cost(i,j) = -log(P_start(i)) - log(P_position(i,j))

Equal weights are used experimentally.

## Exact Score Prediction

Poisson-based modeling estimates expected goal distributions
and calculates score and match outcome probabilities.

## Explainability

SHAP measures the contribution of engineered features
to individual tactical position predictions.

## Reproducibility

Full retraining and standalone inference require the
original datasets and private trained model artifacts.
