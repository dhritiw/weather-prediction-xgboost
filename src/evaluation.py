"""Evaluation utilities for the Weather Prediction using XGBoost project."""

from __future__ import annotations

import os
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, RocCurveDisplay, classification_report, roc_auc_score


def save_classification_metrics(model, X_test, y_test, output_path: str) -> dict:
    """Evaluate the model and save key metrics to a text file."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, predictions)
    roc_auc = roc_auc_score(y_test, probabilities)

    metrics_text = f"Classification Report:\n{report}\nROC-AUC Score: {roc_auc:.4f}\n"

    with open(output_path, "w", encoding="utf-8") as file:
        file.write(metrics_text)

    return {"classification_report": report, "roc_auc": roc_auc}


def plot_confusion_matrix(model, X_test, y_test, output_path: str) -> None:
    """Save a confusion matrix plot."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title("Confusion Matrix - Weather Prediction")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(model, X_test, y_test, output_path: str) -> None:
    """Save a ROC curve plot."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.set_title("ROC Curve - Weather Prediction")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_feature_importance(model, feature_names: Iterable[str], output_path: str) -> pd.DataFrame:
    """Save a feature importance bar chart and return the importance table."""
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    importance_df = pd.DataFrame(
        {
            "feature": list(feature_names),
            "importance": model.feature_importances_,
        }
    ).sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(importance_df["feature"], importance_df["importance"])
    ax.set_title("XGBoost Feature Importance")
    ax.set_xlabel("Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)

    return importance_df.sort_values("importance", ascending=False)
