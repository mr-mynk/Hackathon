"""
Generate realistic synthetic weather and crop data, then seed into the DB.

Weather model: seasonal sinusoid + noise + monsoon rainfall spike.
Crop model: yield correlated with rainfall + temperature + random noise.

Run standalone:  python -m scripts.seed_data
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from db.database import init_db, SessionLocal
from db.models import WeatherRecord, CropRecord


REGIONS = ["maharashtra", "punjab", "tamil_nadu", "rajasthan", "assam"]
CROPS = {
    "maharashtra": ["rice", "sugarcane", "cotton"],
    "punjab": ["wheat", "rice", "maize"],
    "tamil_nadu": ["rice", "groundnut", "sugarcane"],
    "rajasthan": ["bajra", "wheat", "mustard"],
    "assam": ["rice", "tea", "jute"],
}

# Climate profiles per region: (avg_temp, temp_amplitude, annual_rainfall_mm)
CLIMATE = {
    "maharashtra":  (28, 6, 1200),
    "punjab":       (24, 12, 650),
    "tamil_nadu":   (30, 4, 1000),
    "rajasthan":    (26, 14, 350),
    "assam":        (25, 8, 2200),
}


def generate_weather(region: str, start: datetime, days: int, rng: np.random.Generator) -> list[dict]:
    avg_temp, temp_amp, annual_rain = CLIMATE[region]
    records = []
    for i in range(days):
        date = start + timedelta(days=i)
        day_of_year = date.timetuple().tm_yday

        # Temperature: sinusoidal seasonality + daily noise
        temp = avg_temp + temp_amp * np.sin(2 * np.pi * (day_of_year - 100) / 365) + rng.normal(0, 2)

        # Rainfall: monsoon peak (days 150-270) modelled as a skewed bump
        monsoon_factor = np.exp(-0.5 * ((day_of_year - 210) / 40) ** 2)
        daily_rain_mean = (annual_rain / 365) * (1 + 4 * monsoon_factor)
        rainfall = max(0.0, rng.exponential(daily_rain_mean))

        humidity = np.clip(50 + 30 * monsoon_factor + rng.normal(0, 8), 10, 100)
        wind = max(0.0, 12 + rng.normal(0, 5))

        records.append({
            "date": date,
            "region": region,
            "temperature_c": round(temp, 1),
            "humidity_pct": round(humidity, 1),
            "rainfall_mm": round(rainfall, 1),
            "wind_speed_kmh": round(wind, 1),
            "source": "synthetic",
        })
    return records


def generate_crops(region: str, rng: np.random.Generator) -> list[dict]:
    """Generate 10 years of crop records per crop in the region."""
    records = []
    _, _, annual_rain = CLIMATE[region]
    crops = CROPS[region]
    for year in range(2015, 2026):
        rain_factor = rng.normal(1.0, 0.15)  # year-to-year rainfall variation
        for crop in crops:
            # Base yield varies by crop
            base_yield = {"rice": 3.0, "wheat": 4.5, "sugarcane": 70.0, "cotton": 1.5,
                          "maize": 5.0, "groundnut": 1.8, "bajra": 1.2, "mustard": 1.0,
                          "tea": 2.0, "jute": 2.5}.get(crop, 2.0)
            season = "kharif" if crop in ("rice", "cotton", "bajra", "jute", "sugarcane", "groundnut", "tea") else "rabi"
            rainfall = annual_rain * rain_factor * (0.7 if season == "rabi" else 1.0)
            avg_temp = CLIMATE[region][0] + rng.normal(0, 1)

            # Yield model: base * rainfall effect * noise
            rain_effect = min(1.3, max(0.5, rainfall / (annual_rain * 0.8)))
            yield_val = base_yield * rain_effect * rng.normal(1.0, 0.08)

            records.append({
                "year": year,
                "season": season,
                "region": region,
                "crop": crop,
                "area_hectares": round(rng.uniform(5000, 50000), 0),
                "yield_tons_per_ha": round(yield_val, 2),
                "rainfall_mm": round(rainfall, 1),
                "avg_temp_c": round(avg_temp, 1),
            })
    return records


def seed():
    init_db()
    db = SessionLocal()
    rng = np.random.default_rng(42)

    # Clear existing synthetic data
    db.query(WeatherRecord).filter(WeatherRecord.source == "synthetic").delete()
    db.query(CropRecord).delete()
    db.commit()

    start = datetime(2023, 1, 1)
    # Generate data from 2023-01-01 up through today
    days = (datetime.utcnow() - start).days

    total_weather = 0
    total_crop = 0
    for region in REGIONS:
        weather = generate_weather(region, start, days, rng)
        db.add_all([WeatherRecord(**w) for w in weather])
        total_weather += len(weather)

        crops = generate_crops(region, rng)
        db.add_all([CropRecord(**c) for c in crops])
        total_crop += len(crops)

    db.commit()
    db.close()
    print(f"Seeded {total_weather} weather records and {total_crop} crop records across {len(REGIONS)} regions.")


if __name__ == "__main__":
    seed()
