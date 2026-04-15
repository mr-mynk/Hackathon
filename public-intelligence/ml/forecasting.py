"""
Time-series forecasting for weather variables.

Uses ARIMA (statsmodels) for rainfall and temperature prediction.
Falls back to seasonal naive if ARIMA fails to converge.
Results are cached for 10 minutes to avoid re-fitting on every request.
"""

import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from statsmodels.tsa.arima.model import ARIMA

from config import FORECAST_HORIZON_DAYS
from ml.cache import get, put, make_key

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)


def _prepare_series(records: list, field: str) -> pd.Series:
    """Convert DB records to a daily time-series, forward-filling gaps."""
    df = pd.DataFrame([{"date": r.date, "value": getattr(r, field)} for r in records])
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date").sort_index()
    df = df.resample("D").mean().ffill()
    return df["value"]


def forecast_arima(
    records: list,
    field: str = "rainfall_mm",
    horizon: int = FORECAST_HORIZON_DAYS,
    order: tuple = (2, 1, 1),
) -> dict:
    """
    Fit ARIMA and forecast `horizon` days.
    Cached by (region, field, horizon) — reuses result within TTL.
    """
    if not records:
        return _empty_forecast(field, horizon)

    region = records[0].region if records else "unknown"
    cache_key = make_key("arima", region, field, horizon)
    cached = get(cache_key)
    if cached:
        return cached

    # Use only last 90 days for faster fitting
    series = _prepare_series(records[-90:], field)
    if len(series) < 14:
        return _naive_forecast(series, field, horizon)

    try:
        model = ARIMA(series, order=order)
        fit = model.fit(method_kwargs={"maxiter": 50})
        pred = fit.get_forecast(steps=horizon)
        mean = pred.predicted_mean
        ci = pred.conf_int(alpha=0.2)

        last_date = series.index[-1]
        points = []
        for i in range(horizon):
            target = last_date + timedelta(days=i + 1)
            val = max(0.0, float(mean.iloc[i])) if field == "rainfall_mm" else float(mean.iloc[i])
            points.append({
                "date": target.strftime("%Y-%m-%d"),
                "value": round(val, 2),
                "lower": round(float(ci.iloc[i, 0]), 2),
                "upper": round(float(ci.iloc[i, 1]), 2),
            })

        result = {
            "prediction_type": field,
            "model": f"ARIMA{order}",
            "forecast": points,
            "aic": round(fit.aic, 2),
        }
        put(cache_key, result)
        return result
    except Exception:
        return _naive_forecast(series, field, horizon)


def _naive_forecast(series: pd.Series, field: str, horizon: int) -> dict:
    """Seasonal naive: repeat the last 7-day pattern."""
    last_week = series.values[-7:]
    last_date = series.index[-1]
    points = []
    for i in range(horizon):
        val = float(last_week[i % 7])
        if field == "rainfall_mm":
            val = max(0.0, val)
        target = last_date + timedelta(days=i + 1)
        points.append({
            "date": target.strftime("%Y-%m-%d"),
            "value": round(val, 2),
            "lower": round(val * 0.7, 2),
            "upper": round(val * 1.3, 2),
        })
    return {"prediction_type": field, "model": "SeasonalNaive", "forecast": points, "aic": None}


def _empty_forecast(field: str, horizon: int) -> dict:
    return {"prediction_type": field, "model": "N/A", "forecast": [], "aic": None}


def get_seasonal_stats(records: list, field: str = "rainfall_mm") -> dict:
    """Monthly aggregation — cached."""
    if not records:
        return {}
    region = records[0].region if records else "unknown"
    cache_key = make_key("seasonal", region, field)
    cached = get(cache_key)
    if cached:
        return cached

    series = _prepare_series(records, field)
    monthly = series.groupby(series.index.month).agg(["mean", "std", "min", "max"])
    result = {
        int(month): {
            "mean": round(row["mean"], 2),
            "std": round(row["std"], 2),
            "min": round(row["min"], 2),
            "max": round(row["max"], 2),
        }
        for month, row in monthly.iterrows()
    }
    put(cache_key, result)
    return result
