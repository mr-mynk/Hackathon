"""
Anomaly detection on weather time-series data.

Two approaches:
  1. Isolation Forest  — unsupervised, catches multivariate outliers
  2. Z-score on rolling window — simple threshold-based for single variables
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import ANOMALY_CONTAMINATION


def detect_isolation_forest(records: list) -> list[dict]:
    """
    Run Isolation Forest on multi-variate weather features.
    Returns list of anomalous records with anomaly scores.
    """
    if len(records) < 20:
        return []

    features = np.array([
        [r.temperature_c or 0, r.humidity_pct or 0, r.rainfall_mm or 0, r.wind_speed_kmh or 0]
        for r in records
    ])

    clf = IsolationForest(contamination=ANOMALY_CONTAMINATION, random_state=42)
    labels = clf.fit_predict(features)
    scores = clf.decision_function(features)

    anomalies = []
    for i, (label, score) in enumerate(zip(labels, scores)):
        if label == -1:
            r = records[i]
            anomalies.append({
                "date": r.date.isoformat() if hasattr(r.date, "isoformat") else str(r.date),
                "region": r.region,
                "temperature_c": r.temperature_c,
                "humidity_pct": r.humidity_pct,
                "rainfall_mm": r.rainfall_mm,
                "wind_speed_kmh": r.wind_speed_kmh,
                "anomaly_score": round(float(score), 4),
            })
    return anomalies


def detect_zscore(records: list, field: str = "rainfall_mm",
                  window: int = 30, threshold: float = 2.5) -> list[dict]:
    """
    Flag values that deviate more than `threshold` standard deviations
    from the rolling mean.
    """
    if len(records) < window:
        return []

    values = pd.Series([getattr(r, field) or 0 for r in records])
    rolling_mean = values.rolling(window, min_periods=10).mean()
    rolling_std = values.rolling(window, min_periods=10).std()

    zscores = (values - rolling_mean) / rolling_std.replace(0, np.nan)

    anomalies = []
    for i, z in enumerate(zscores):
        if pd.notna(z) and abs(z) > threshold:
            r = records[i]
            anomalies.append({
                "date": r.date.isoformat() if hasattr(r.date, "isoformat") else str(r.date),
                "region": r.region,
                "field": field,
                "value": getattr(r, field),
                "z_score": round(float(z), 3),
                "direction": "high" if z > 0 else "low",
            })
    return anomalies
