#!/usr/bin/env python3
"""Random Forest feature importance on held-out participants (Figure 6 of the paper).

``ml_and_pysr_analysis.py`` uses the same functions. To redraw only the figure
(takes seconds, needs no PyTorch, TabPFN or Julia), run from the repository root::

    python rf_importance.py
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from plotting_style import save_fig

REPO_ROOT = Path(__file__).resolve().parent
DATA_PATH = REPO_ROOT / "data" / "all_combined_prepared_with_demographics.xlsx"
ML_RESULTS_DIR = REPO_ROOT / "results" / "ML-Approaches"

NUMERIC = ["mIoU", "Age", "License"]
CATEGORICAL = [
    "INTRODUCTION",
    "SCENARIO",
    "Gender",
    "Education",
    "Job",
    "DrivingFrequency",
    "Distance",
]

# One label per one-hot column. The answer codes are explained in the README (Data Schema).
FEATURE_LABELS = {
    "mIoU": "mIoU",
    "Age": "Age",
    "License": "Years with driver's license",
    "INTRODUCTION_ambiguous": "Introduction: ambiguous",
    "INTRODUCTION_boasting": "Introduction: boasting",
    "SCENARIO_City": "Scenario: city",
    "SCENARIO_Cross-country": "Scenario: cross-country",
    "SCENARIO_Highway": "Scenario: highway",
    "SCENARIO_Walking Zone": "Scenario: walking zone",
    "Gender_A1": "Gender: woman",
    "Gender_A2": "Gender: man",
    "Gender_A3": "Gender: non-binary",
    "Education_A3": "Education: high school",
    "Education_A4": "Education: college",
    "Education_A5": "Education: vocational training",
    "Job_A2": "Job: college student",
    "Job_A3": "Job: employee",
    "Job_A4": "Job: self-employed",
    "Job_A5": "Job: jobseeker",
    "Job_A6": "Job: other",
    "DrivingFrequency_A1": "Drives daily",
    "DrivingFrequency_A2": "Drives on working days",
    "DrivingFrequency_A3": "Drives 3–4 times a week",
    "DrivingFrequency_A4": "Drives once a week",
    "DrivingFrequency_A5": "Drives 1–3 times a month",
    "DrivingFrequency_A6": "Drives less than once a month",
    "Distance_A1": "Distance: under 7,000 km/year",
    "Distance_A2": "Distance: 7,000–14,999 km/year",
    "Distance_A3": "Distance: 15,000–24,999 km/year",
    "Distance_A4": "Distance: 25,000–32,999 km/year",
    "Distance_A5": "Distance: 33,000 km/year or more",
}

# Sizes for one column of the ACM two-column format (3.33 in).
COLUMN_STYLE = {
    "font.size": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.major.size": 3,
    "xtick.major.width": 0.6,
    "pdf.fonttype": 42,
    "savefig.bbox": "tight",
    "savefig.dpi": 400,
}


def load_features(path: Path = DATA_PATH) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Return the one-hot features, the trust ratings and the participant IDs."""
    df = pd.read_excel(path)
    features = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, dtype=float)
    return features, df["trust"].to_numpy(dtype=float), df["HumanID"].astype(str).to_numpy()


def fit_random_forest(
    features: pd.DataFrame, trust: np.ndarray, participants: np.ndarray
) -> tuple[RandomForestRegressor, np.ndarray, np.ndarray, dict[str, float]]:
    """Fit on 80 % of the participants and score the other 20 %.

    Returns the forest, the training rows, the test rows and the test scores.
    """
    split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=42)
    train, test = next(split.split(features, trust, groups=participants))
    forest = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
    forest.fit(features.iloc[train], trust[train])
    predicted = forest.predict(features.iloc[test])
    mse = mean_squared_error(trust[test], predicted)
    scores = {
        "mae": mean_absolute_error(trust[test], predicted),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "r2": r2_score(trust[test], predicted),
    }
    return forest, train, test, scores


def plot_rf_importance(importances: pd.Series, scores: dict[str, float], stem: Path) -> None:
    """Draw the impurity importances as horizontal bars and save them as PDF and PNG."""
    ordered = importances.sort_values()
    r2 = f"{scores['r2']:.4f}".replace("-", "\N{MINUS SIGN}")
    box = (
        "Held-out participants\n"
        f"MAE = {scores['mae']:.4f}\n"
        f"MSE = {scores['mse']:.4f}\n"
        f"RMSE = {scores['rmse']:.4f}\n"
        f"$R^2$ = {r2}"
    )
    if scores["r2"] < 0:
        box += "\n(does not beat\nthe test mean)"

    with plt.rc_context(COLUMN_STYLE):
        fig, ax = plt.subplots(figsize=(3.33, 4.75), layout="constrained")
        rows = range(len(ordered))
        ax.barh(rows, ordered.to_numpy(), color="#2B5B84", height=0.72)
        ax.set_yticks(rows, [FEATURE_LABELS[name] for name in ordered.index])
        ax.tick_params(axis="y", length=0)
        ax.set_ylim(-0.7, len(ordered) - 0.3)
        ax.set_xlim(0, max(0.215, 1.05 * ordered.iloc[-1]))
        ax.set_xlabel("Mean decrease in impurity", loc="right")
        ax.xaxis.grid(True, color="0.88", linewidth=0.5)
        ax.set_axisbelow(True)
        ax.text(
            0.98,
            0.33,
            box,
            transform=ax.transAxes,
            ha="right",
            va="center",
            fontsize=7.5,
            bbox={
                "boxstyle": "round,pad=0.4",
                "facecolor": "#F8F9FA",
                "edgecolor": "#ADB5BD",
                "linewidth": 0.6,
            },
        )
        save_fig(fig, stem)
        plt.close(fig)


def main() -> None:
    features, trust, participants = load_features()
    forest, _, _, scores = fit_random_forest(features, trust, participants)
    stem = ML_RESULTS_DIR / "rf_feature_importance"
    plot_rf_importance(pd.Series(forest.feature_importances_, features.columns), scores, stem)
    print(", ".join(f"{name.upper()} = {value:.4f}" for name, value in scores.items()))
    print(f"Wrote {stem}.pdf and {stem}.png")


if __name__ == "__main__":
    main()
