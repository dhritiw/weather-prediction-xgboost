"""
Train an XGBoost weather prediction model with Grid Search Cross Validation.

Run from the project root:
    python src/model_training.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from sklearn.model_selection import GridSearchCV
from xgboost import XGBClassifier

# Allow this script to be run from the repository root without package installation.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT / "src"))

from data_preprocessing import generate_synthetic_weather_data, prepare_features
from evaluation import (
    plot_confusion_matrix,
    plot_feature_importance,
    plot_roc_curve,
    save_classification_metrics,
)


def train_weather_prediction_model():
    """Generate data, train XGBoost, tune hyperparameters and save outputs."""
    output_dir = PROJECT_ROOT / "outputs"
    processed_dir = PROJECT_ROOT / "data" / "processed"
    output_dir.mkdir(exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    weather_df = generate_synthetic_weather_data(n_samples=1500, random_state=42)
    weather_df.to_csv(output_dir / "synthetic_weather_data.csv", index=False)
    weather_df.to_csv(processed_dir / "weather_data_processed.csv", index=False)

    X_train, X_test, y_train, y_test, scaler = prepare_features(weather_df)

    base_model = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1,
    )

    param_grid = {
        "n_estimators": [80, 120],
        "max_depth": [3, 4],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
    }

    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        scoring="roc_auc",
        cv=3,
        verbose=0,
        n_jobs=1,
    )

    grid_search.fit(X_train, y_train)
    best_model = grid_search.best_estimator_

    metrics = save_classification_metrics(
        best_model,
        X_test,
        y_test,
        str(output_dir / "model_metrics.txt"),
    )

    with open(output_dir / "best_parameters.txt", "w", encoding="utf-8") as file:
        file.write("Best Parameters from Grid Search CV:\n")
        file.write(str(grid_search.best_params_))
        file.write(f"\nBest CV ROC-AUC Score: {grid_search.best_score_:.4f}\n")
        file.write(f"Test ROC-AUC Score: {metrics['roc_auc']:.4f}\n")

    plot_confusion_matrix(best_model, X_test, y_test, str(output_dir / "confusion_matrix.png"))
    plot_roc_curve(best_model, X_test, y_test, str(output_dir / "roc_curve.png"))
    feature_importance = plot_feature_importance(
        best_model,
        X_train.columns,
        str(output_dir / "feature_importance.png"),
    )
    feature_importance.to_csv(output_dir / "feature_importance.csv", index=False)

    print("Weather prediction model training completed successfully.")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Test ROC-AUC score: {metrics['roc_auc']:.4f}")
    print(f"Outputs saved to: {output_dir}")

    return best_model


if __name__ == "__main__":
    train_weather_prediction_model()
