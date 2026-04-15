"""
Data ingestion service — accepts batch or single-record weather data
and persists it to the database.
"""

from datetime import datetime
from sqlalchemy.orm import Session

from db.crud import insert_weather_records


def ingest_weather_batch(db: Session, records: list[dict]) -> int:
    """Parse and insert a batch of weather records. Returns count inserted."""
    cleaned = []
    for r in records:
        cleaned.append({
            "date": datetime.fromisoformat(r["date"]) if isinstance(r["date"], str) else r["date"],
            "region": r["region"].lower().strip(),
            "temperature_c": float(r["temperature_c"]),
            "humidity_pct": float(r["humidity_pct"]),
            "rainfall_mm": float(r["rainfall_mm"]),
            "wind_speed_kmh": float(r.get("wind_speed_kmh", 0)),
            "source": r.get("source", "api_ingest"),
        })
    return insert_weather_records(db, cleaned)
