"""Prediction endpoints — direct access to ML forecasts."""

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from db.database import get_db
from db.crud import get_latest_weather, get_crop_data
from ml.forecasting import forecast_arima, get_seasonal_stats
from ml.crop_yield import train_yield_model, predict_yield
from api.schemas import PredictionRequest, PredictionResponse, PredictionPoint

router = APIRouter(prefix="/predictions", tags=["Predictions"])


@router.post("/rainfall", response_model=PredictionResponse)
def predict_rainfall(req: PredictionRequest, db: Session = Depends(get_db)):
    """
    Forecast daily rainfall for a region using ARIMA.

    Example:
        POST /predictions/rainfall
        {"region": "maharashtra", "days": 14}
    """
    records = get_latest_weather(db, req.region, days=365)
    if not records:
        raise HTTPException(404, f"No weather data for region '{req.region}'")

    result = forecast_arima(records, "rainfall_mm", horizon=req.days)
    return PredictionResponse(
        prediction_type="rainfall_mm",
        region=req.region,
        model=result["model"],
        forecast=[PredictionPoint(**p) for p in result["forecast"]],
    )


@router.post("/temperature", response_model=PredictionResponse)
def predict_temperature(req: PredictionRequest, db: Session = Depends(get_db)):
    """
    Forecast daily temperature for a region using ARIMA.

    Example:
        POST /predictions/temperature
        {"region": "punjab", "days": 7}
    """
    records = get_latest_weather(db, req.region, days=365)
    if not records:
        raise HTTPException(404, f"No weather data for region '{req.region}'")

    result = forecast_arima(records, "temperature_c", horizon=req.days)
    return PredictionResponse(
        prediction_type="temperature_c",
        region=req.region,
        model=result["model"],
        forecast=[PredictionPoint(**p) for p in result["forecast"]],
    )


@router.get("/seasonal/{region}")
def seasonal_statistics(region: str, db: Session = Depends(get_db)):
    """
    Monthly rainfall statistics for understanding seasonal patterns.

    Example:
        GET /predictions/seasonal/maharashtra
    """
    records = get_latest_weather(db, region, days=730)
    if not records:
        raise HTTPException(404, f"No weather data for region '{region}'")

    return {
        "region": region,
        "rainfall": get_seasonal_stats(records, "rainfall_mm"),
        "temperature": get_seasonal_stats(records, "temperature_c"),
    }


@router.post("/crop-yield")
def predict_crop_yield(
    region: str = "maharashtra",
    crop: str = "rice",
    rainfall_mm: float = 1000.0,
    avg_temp_c: float = 28.0,
    area_hectares: float = 20000.0,
    year: int = 2025,
    db: Session = Depends(get_db),
):
    """
    Predict crop yield given weather conditions and context.

    Example:
        POST /predictions/crop-yield?region=maharashtra&crop=rice&rainfall_mm=1100&avg_temp_c=27
    """
    crop_data = get_crop_data(db, region, crop)
    if not crop_data:
        raise HTTPException(404, f"No crop data for '{crop}' in '{region}'")

    bundle = train_yield_model(crop_data)
    if bundle.get("error"):
        raise HTTPException(400, bundle["error"])

    result = predict_yield(bundle, rainfall_mm, avg_temp_c, area_hectares, year)
    return {
        "crop": crop,
        "region": region,
        "conditions": {
            "rainfall_mm": rainfall_mm,
            "avg_temp_c": avg_temp_c,
            "area_hectares": area_hectares,
            "year": year,
        },
        "prediction": result,
        "model_performance": {
            "cv_r2": bundle["cv_r2"],
            "feature_importance": bundle["feature_importance"],
        },
    }
