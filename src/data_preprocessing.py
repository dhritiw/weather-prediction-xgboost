"""
Data preprocessing utilities for the Weather Prediction using XGBoost project.

This module creates a synthetic weather dataset and prepares it for supervised
classification. The target variable is `rain_tomorrow`, where 1 indicates likely
rain and 0 indicates no rain.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def generate_synthetic_weather_data(n_samples: int = 1500, random_state: int = 42) -> pd.DataFrame:
    """Generate a realistic synthetic weather dataset for portfolio demonstration.

    Parameters
    ----------
    n_samples:
        Number of rows to generate.
    random_state:
        Random seed for reproducibility.

    Returns
    -------
    pandas.DataFrame
        Synthetic weather dataset with predictors and a binary target.
    """
    rng = np.random.default_rng(random_state)

    month = rng.integers(1, 13, size=n_samples)
    seasonal_temperature = 15 + 10 * np.sin((month - 3) / 12 * 2 * np.pi)

    temperature = seasonal_temperature + rng.normal(0, 4, size=n_samples)
    humidity = np.clip(rng.normal(65, 18, size=n_samples), 20, 100)
    pressure = rng.normal(1013, 10, size=n_samples)
    wind_speed = np.clip(rng.gamma(2.2, 4.0, size=n_samples), 0, 45)
    cloud_cover = np.clip(rng.normal(55, 25, size=n_samples), 0, 100)
    previous_day_rainfall = np.clip(rng.gamma(1.4, 2.0, size=n_samples), 0, 40)
    visibility = np.clip(12 - (humidity / 20) - (cloud_cover / 35) + rng.normal(0, 1.2, size=n_samples), 1, 15)

    # Construct a rain probability from intuitive weather relationships.
    # Higher humidity, cloud cover, wind speed and previous rainfall increase rain likelihood.
    # Higher pressure and visibility decrease rain likelihood.
    logit = (
        -6.0
        + 0.045 * humidity
        + 0.035 * cloud_cover
        + 0.060 * wind_speed
        + 0.120 * previous_day_rainfall
        - 0.022 * (pressure - 1013)
        - 0.220 * visibility
        - 0.018 * temperature
    )

    rain_probability = 1 / (1 + np.exp(-logit))
    rain_tomorrow = rng.binomial(1, rain_probability)

    df = pd.DataFrame(
        {
            "month": month,
            "temperature_c": temperature.round(2),
            "humidity_percent": humidity.round(2),
            "pressure_hpa": pressure.round(2),
            "wind_speed_kmh": wind_speed.round(2),
            "cloud_cover_percent": cloud_cover.round(2),
            "previous_day_rainfall_mm": previous_day_rainfall.round(2),
            "visibility_km": visibility.round(2),
            "rain_tomorrow": rain_tomorrow,
        }
    )

    return df


def prepare_features(df: pd.DataFrame):
    """Split the dataset into train/test sets and scale numerical features.

    XGBoost does not strictly require scaling, but including a scaler demonstrates
    a clean reusable preprocessing workflow.
    """
    target = "rain_tomorrow"
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test), columns=X.columns, index=X_test.index
    )

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler
