"""Data endpoints — ingestion and retrieval of weather/crop data."""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from db.database import get_db
from db.crud import get_latest_weather, get_crop_data, save_feedback, get_feedback_stats
from services.data_ingestion import ingest_weather_batch
from services.weather import fetch_current_weather
from api.schemas import WeatherInput, IngestResponse, FeedbackRequest, FeedbackResponse

router = APIRouter(prefix="/data", tags=["Data"])


@router.post("/ingest/weather", response_model=IngestResponse)
def ingest_weather(records: list[WeatherInput], db: Session = Depends(get_db)):
    """
    Ingest a batch of weather records.

    Example:
        POST /data/ingest/weather
        [{"date": "2025-06-15", "region": "maharashtra", "temperature_c": 32.5,
          "humidity_pct": 78, "rainfall_mm": 15.2, "wind_speed_kmh": 12}]
    """
    data = [r.model_dump() for r in records]
    count = ingest_weather_batch(db, data)
    return IngestResponse(records_inserted=count, message=f"Inserted {count} weather records")


@router.get("/weather/{region}")
def get_weather_data(region: str, days: int = 30, db: Session = Depends(get_db)):
    """
    Retrieve recent weather data for a region.

    Example:
        GET /data/weather/maharashtra?days=7
    """
    records = get_latest_weather(db, region, days=days)
    if not records:
        raise HTTPException(404, f"No weather data for '{region}'")
    return [
        {
            "date": r.date.isoformat(),
            "temperature_c": r.temperature_c,
            "humidity_pct": r.humidity_pct,
            "rainfall_mm": r.rainfall_mm,
            "wind_speed_kmh": r.wind_speed_kmh,
        }
        for r in records
    ]


@router.get("/weather/{region}/live")
async def get_live_weather(region: str):
    """
    Fetch current weather from OpenWeatherMap API.
    Returns null if no API key is configured.

    Example:
        GET /data/weather/maharashtra/live
    """
    result = await fetch_current_weather(region)
    if result is None:
        raise HTTPException(503, "Weather API unavailable (check WEATHER_API_KEY)")
    return result


@router.get("/crops/{region}")
def get_crops(region: str, crop: Optional[str] = None, db: Session = Depends(get_db)):
    """
    Retrieve historical crop data for a region.

    Example:
        GET /data/crops/maharashtra
        GET /data/crops/punjab?crop=wheat
    """
    records = get_crop_data(db, region, crop)
    if not records:
        raise HTTPException(404, f"No crop data for '{region}'")
    return [
        {
            "year": r.year,
            "season": r.season,
            "crop": r.crop,
            "yield_tons_per_ha": r.yield_tons_per_ha,
            "rainfall_mm": r.rainfall_mm,
            "avg_temp_c": r.avg_temp_c,
        }
        for r in records
    ]


@router.post("/feedback", response_model=FeedbackResponse)
def submit_feedback(req: FeedbackRequest, db: Session = Depends(get_db)):
    """
    Submit feedback on a chat response (1-5 rating).
    Used for the feedback loop to improve predictions.

    Example:
        POST /data/feedback
        {"query": "...", "response": "...", "rating": 4, "comment": "Very helpful!"}
    """
    fb = save_feedback(db, req.query, req.response, req.rating, req.comment)
    return FeedbackResponse(id=fb.id)


@router.get("/feedback/stats")
def feedback_stats(db: Session = Depends(get_db)):
    """Aggregate feedback statistics."""
    return get_feedback_stats(db)


@router.get("/regions")
def list_regions():
    """List all supported regions."""
    return {
        "regions": [
            {"id": "maharashtra", "name": "Maharashtra", "lat": 19.07, "lon": 72.87},
            {"id": "punjab", "name": "Punjab", "lat": 30.73, "lon": 76.78},
            {"id": "tamil_nadu", "name": "Tamil Nadu", "lat": 13.08, "lon": 80.27},
            {"id": "rajasthan", "name": "Rajasthan", "lat": 26.92, "lon": 75.79},
            {"id": "assam", "name": "Assam", "lat": 26.14, "lon": 91.73},
        ]
    }


@router.get("/languages")
def list_languages():
    """
    List all 22+1 supported languages (Sarvam AI).

    Example:
        GET /data/languages
    """
    from services.translation import list_languages
    return {"languages": list_languages()}
