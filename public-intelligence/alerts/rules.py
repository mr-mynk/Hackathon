"""
Rule-based alert triggers.

Each rule checks recent weather data against predefined thresholds
and returns alert dicts when conditions are met.
"""

from datetime import datetime, timedelta
from sqlalchemy.orm import Session

from db.crud import get_latest_weather
from config import ALERT_THRESHOLDS


def check_drought(db: Session, region: str) -> dict | None:
    """Trigger drought alert if 7-day rainfall is critically low."""
    records = get_latest_weather(db, region, days=7)
    if not records:
        return None

    total_rain = sum(r.rainfall_mm or 0 for r in records)
    avg_humidity = sum(r.humidity_pct or 0 for r in records) / len(records)
    thresholds = ALERT_THRESHOLDS["drought"]

    if total_rain < thresholds["rainfall_mm_7d"] and avg_humidity < thresholds["humidity_pct"]:
        severity = "critical" if total_rain < 1.0 else "high"
        return {
            "alert_type": "drought",
            "severity": severity,
            "region": region,
            "message": (
                f"Drought warning for {region}: only {total_rain:.1f} mm rainfall "
                f"in the last 7 days (threshold: {thresholds['rainfall_mm_7d']} mm). "
                f"Average humidity: {avg_humidity:.1f}%."
            ),
            "data": {
                "rainfall_7d_mm": round(total_rain, 1),
                "avg_humidity_pct": round(avg_humidity, 1),
                "threshold_rainfall": thresholds["rainfall_mm_7d"],
            },
        }
    return None


def check_flood(db: Session, region: str) -> dict | None:
    """Trigger flood alert if 24h or 7-day rainfall exceeds thresholds."""
    records_24h = get_latest_weather(db, region, days=1)
    records_7d = get_latest_weather(db, region, days=7)
    thresholds = ALERT_THRESHOLDS["flood"]

    if records_24h:
        rain_24h = sum(r.rainfall_mm or 0 for r in records_24h)
        if rain_24h > thresholds["rainfall_mm_24h"]:
            return {
                "alert_type": "flood",
                "severity": "critical",
                "region": region,
                "message": (
                    f"Flood alert for {region}: {rain_24h:.1f} mm rainfall "
                    f"in the last 24 hours (threshold: {thresholds['rainfall_mm_24h']} mm)."
                ),
                "data": {"rainfall_24h_mm": round(rain_24h, 1)},
            }

    if records_7d:
        rain_7d = sum(r.rainfall_mm or 0 for r in records_7d)
        if rain_7d > thresholds["rainfall_mm_7d"]:
            return {
                "alert_type": "flood",
                "severity": "high",
                "region": region,
                "message": (
                    f"Flood risk for {region}: {rain_7d:.1f} mm cumulative rainfall "
                    f"over 7 days (threshold: {thresholds['rainfall_mm_7d']} mm)."
                ),
                "data": {"rainfall_7d_mm": round(rain_7d, 1)},
            }
    return None


def check_heatwave(db: Session, region: str) -> dict | None:
    """Trigger heatwave alert if temperature stays high for consecutive days."""
    thresholds = ALERT_THRESHOLDS["heatwave"]
    records = get_latest_weather(db, region, days=thresholds["consecutive_days"])
    if len(records) < thresholds["consecutive_days"]:
        return None

    hot_days = sum(1 for r in records if (r.temperature_c or 0) > thresholds["temp_c"])
    if hot_days >= thresholds["consecutive_days"]:
        max_temp = max(r.temperature_c or 0 for r in records)
        return {
            "alert_type": "heatwave",
            "severity": "high",
            "region": region,
            "message": (
                f"Heatwave alert for {region}: temperature exceeded "
                f"{thresholds['temp_c']}°C for {hot_days} consecutive days. "
                f"Maximum recorded: {max_temp:.1f}°C."
            ),
            "data": {"max_temp_c": round(max_temp, 1), "consecutive_hot_days": hot_days},
        }
    return None


def check_cold_wave(db: Session, region: str) -> dict | None:
    """Trigger cold wave alert if temperature stays low for consecutive days."""
    thresholds = ALERT_THRESHOLDS["cold_wave"]
    records = get_latest_weather(db, region, days=thresholds["consecutive_days"])
    if len(records) < thresholds["consecutive_days"]:
        return None

    cold_days = sum(1 for r in records if (r.temperature_c or 0) < thresholds["temp_c"])
    if cold_days >= thresholds["consecutive_days"]:
        min_temp = min(r.temperature_c or 0 for r in records)
        return {
            "alert_type": "cold_wave",
            "severity": "high",
            "region": region,
            "message": (
                f"Cold wave alert for {region}: temperature below "
                f"{thresholds['temp_c']}°C for {cold_days} consecutive days. "
                f"Minimum recorded: {min_temp:.1f}°C."
            ),
            "data": {"min_temp_c": round(min_temp, 1), "consecutive_cold_days": cold_days},
        }
    return None


ALL_RULE_CHECKS = [check_drought, check_flood, check_heatwave, check_cold_wave]
