"""
Weather data service.
Primary: OpenWeatherMap API.
Fallback: synthetic data from the DB.
"""

import httpx
from datetime import datetime

from config import WEATHER_API_KEY, WEATHER_API_BASE


# Rough lat/lon for supported regions
REGION_COORDS = {
    "maharashtra": (19.07, 72.87),
    "punjab": (30.73, 76.78),
    "tamil_nadu": (13.08, 80.27),
    "rajasthan": (26.92, 75.79),
    "assam": (26.14, 91.73),
}


async def fetch_current_weather(region: str) -> dict | None:
    """Fetch live weather from OpenWeatherMap. Returns None if unavailable."""
    if not WEATHER_API_KEY:
        return None

    coords = REGION_COORDS.get(region)
    if not coords:
        return None

    lat, lon = coords
    url = f"{WEATHER_API_BASE}/weather"
    params = {"lat": lat, "lon": lon, "appid": WEATHER_API_KEY, "units": "metric"}

    try:
        async with httpx.AsyncClient(timeout=10) as client:
            resp = await client.get(url, params=params)
            resp.raise_for_status()
            data = resp.json()
            return {
                "date": datetime.utcnow().isoformat(),
                "region": region,
                "temperature_c": data["main"]["temp"],
                "humidity_pct": data["main"]["humidity"],
                "rainfall_mm": data.get("rain", {}).get("1h", 0.0),
                "wind_speed_kmh": data["wind"]["speed"] * 3.6,
                "source": "openweathermap",
            }
    except Exception:
        return None
