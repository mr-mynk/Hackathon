"""
Crop yield prediction using Random Forest regression.

Model is trained once per region and cached for 10 minutes.
"""

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

from ml.cache import get, put, make_key


def train_yield_model(crop_records: list) -> dict:
    """
    Train (or retrieve cached) yield prediction model.
    """
    if len(crop_records) < 5:
        return {"model": None, "error": "Insufficient data (need >= 5 records)"}

    region = crop_records[0].region if crop_records else "unknown"
    cache_key = make_key("crop_model", region)
    cached = get(cache_key)
    if cached:
        return cached

    X = np.array([
        [r.rainfall_mm or 0, r.avg_temp_c or 0, r.area_hectares or 0, r.year]
        for r in crop_records
    ])
    y = np.array([r.yield_tons_per_ha for r in crop_records])

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = RandomForestRegressor(n_estimators=50, random_state=42, max_depth=4)
    model.fit(X_scaled, y)

    feature_importance = dict(zip(
        ["rainfall", "temperature", "area", "year"],
        [round(float(v), 4) for v in model.feature_importances_],
    ))

    result = {
        "model": model,
        "scaler": scaler,
        "cv_r2": round(float(model.score(X_scaled, y)), 4),
        "feature_importance": feature_importance,
    }
    put(cache_key, result)
    return result


def predict_yield(model_bundle: dict, rainfall_mm: float, avg_temp_c: float,
                  area_hectares: float, year: int) -> dict:
    """Predict crop yield given weather conditions and context."""
    model = model_bundle.get("model")
    scaler = model_bundle.get("scaler")
    if model is None or scaler is None:
        return {"error": "Model not available"}

    X = np.array([[rainfall_mm, avg_temp_c, area_hectares, year]])
    X_scaled = scaler.transform(X)

    prediction = model.predict(X_scaled)[0]
    tree_preds = np.array([tree.predict(X_scaled)[0] for tree in model.estimators_])
    std = tree_preds.std()

    return {
        "predicted_yield_tons_per_ha": round(float(prediction), 2),
        "lower_bound": round(float(prediction - 1.96 * std), 2),
        "upper_bound": round(float(prediction + 1.96 * std), 2),
        "std": round(float(std), 3),
    }
