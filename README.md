# Football Intelligence & Match Prediction

An end-to-end machine learning project combining football
analytics, tactical intelligence, predictive modeling,
mathematical optimization and explainable AI.

## Match Prediction

### Barcelona vs Atletico Madrid

**Most probable score: Barcelona 2-1 Atletico Madrid**

| Outcome | Probability |
|---|---:|
| Barcelona Win | 72.53% |
| Draw | 15.35% |
| Atletico Madrid Win | 12.12% |

- Exact score probability: 8.93%
- Barcelona expected goals: 2.728
- Atletico expected goals: 1.056
- Barcelona formation: 4-3-3
- Atletico formation: 4-4-2

![Dashboard](visualizations/match_prediction_dashboard.png)

## Predicted Starting XIs

![Tactical Lineups](visualizations/tactical_lineups.png)

These are provisional pre-match predictions,
not official lineups or confirmed results.

## Project Objectives

- Predict team formations.
- Predict starting players.
- Predict individual tactical positions.
- Generate formation-compatible lineups.
- Estimate expected goals.
- Calculate exact score probabilities.
- Predict win, draw and loss probabilities.

## Dataset Statistics

| Metric | Value |
|---|---:|
| Historical matches | 9,639 |
| Tactical training records | 104,963 |
| Engineered player features | 191 |
| Exact score features | 251 |
| Tactical position classes | 13 |
| Formation templates | 14 |
| Optuna trials | 20 |

## Machine Learning Architecture

1. Historical data collection and cleaning.
2. Feature engineering.
3. XGBoost formation prediction.
4. LightGBM Starting XI prediction.
5. Multiclass LightGBM tactical position prediction.
6. Availability-aware candidate filtering.
7. Rectangular Hungarian joint optimization.
8. Poisson-based score prediction.
9. Unified match prediction.

## Technologies

Python, Pandas, NumPy, Scikit-learn, XGBoost,
LightGBM, SciPy, Optuna, SHAP and Matplotlib.

## Historical Evaluation

| Metric | Test Season | Recent Season |
|---|---:|---:|
| Starting XI accuracy | 75.68% | 73.05% |
| Conditional position accuracy | 78.88% | 77.32% |
| Top-3 position accuracy | 93.85% | 92.20% |
| End-to-end tactical accuracy | 57.83% | 54.70% |

Conditional position evaluation assumes that actual
starting players are known.

End-to-end evaluation predicts both players and positions.

## Joint Tactical Optimization

The rectangular Hungarian Algorithm jointly considers
starting probabilities and tactical position probabilities.

For the target match, the system evaluated 50 provisionally
eligible candidates across 13 tactical position classes.

| Metric | Before | After |
|---|---:|---:|
| Mean assigned position probability | 67.15% | 74.83% |
| Mean starting probability | 77.09% | 74.79% |
| Low-probability assignments | 2 | 0 |
| Formation validity | 100% | 100% |
| Joint objective cost | 22.58 | 15.32 |

Joint objective cost reduction: **32.17%**

![Optimization](visualizations/joint_optimization_comparison.png)

These metrics describe model scores and optimization
performance, not historically measured accuracy improvements.

## Explainable AI

SHAP analysis was used to explain tactical position
predictions across 191 engineered features.

Historical positions contributed 52.11% of relative
feature-group importance.

## Score Probability Matrix

![Score Matrix](visualizations/score_probability_matrix.png)

## Repository Contents

- notebooks: Original sanitized development notebook.
- src: Available model prediction source code.
- configs: Feature and model configurations.
- results: Final match prediction CSV and JSON files.
- evaluation: Historical evaluation and SHAP reports.
- visualizations: Prediction and performance graphics.
- docs: Project methodology.

## Installation

Install the Python dependencies using:

    pip install -r requirements.txt

The project was developed using Google Colab.

Raw datasets, private checkpoints and trained model
binaries are not included in this portfolio export.

Some predictor modules require these external artifacts.
Standalone inference has not been verified.

Original Colab paths may require modification.

## Limitations

- All predictions are probabilistic.
- Full squad membership verification is incomplete.
- Medical availability verification is incomplete.
- Some tactical position labels were inferred.
- Joint optimization weights are experimental.
- Historical joint optimization validation is pending.
- Score predictions are not injury-adjusted.
- Structural validity does not imply prediction accuracy.
- Model probability calibration remains a future improvement.

## Future Improvements

- Historical joint optimization validation.
- Probability calibration.
- Automated injury and suspension integration.
- Player-aware goal prediction.
- Interactive football analytics dashboard.

## Data Availability

Original data is excluded from this public export.
Access and redistribution remain subject to the
original data providers' terms.
