"""
ML-based alert triggers using anomaly detection.

Complements rule-based alerts by detecting unusual patterns
that fixed thresholds might miss.
"""

from sqlalchemy.orm import Session

from db.crud import get_latest_weather
from ml.anomaly import detect_isolation_forest, detect_zscore


def check_weather_anomalies(db: Session, region: str) -> list[dict]:
    """
    Run anomaly detection on recent weather data and convert
    significant anomalies into alert dicts.
    """
    records = get_latest_weather(db, region, days=60)
    if len(records) < 30:
        return []

    alerts = []

    # Multivariate anomaly detection
    anomalies = detect_isolation_forest(records)
    recent_anomalies = anomalies[-5:]  # only flag the most recent ones
    if recent_anomalies:
        worst = min(recent_anomalies, key=lambda a: a["anomaly_score"])
        alerts.append({
            "alert_type": "weather_anomaly",
            "severity": "medium" if worst["anomaly_score"] > -0.3 else "high",
            "region": region,
            "message": (
                f"Unusual weather pattern detected in {region}: "
                f"temp {worst['temperature_c']}°C, rainfall {worst['rainfall_mm']}mm, "
                f"humidity {worst['humidity_pct']}% (anomaly score: {worst['anomaly_score']})."
            ),
            "data": worst,
        })

    # Extreme rainfall Z-score check
    rain_anomalies = detect_zscore(records, "rainfall_mm", threshold=3.0)
    recent_rain = [a for a in rain_anomalies if a["direction"] == "high"][-3:]
    for anom in recent_rain:
        alerts.append({
            "alert_type": "extreme_rainfall",
            "severity": "high" if anom["z_score"] > 4.0 else "medium",
            "region": region,
            "message": (
                f"Extreme rainfall event in {region} on {anom['date']}: "
                f"{anom['value']:.1f} mm (z-score: {anom['z_score']})."
            ),
            "data": anom,
        })

    # Extreme temperature check
    temp_anomalies = detect_zscore(records, "temperature_c", threshold=3.0)
    recent_temp = temp_anomalies[-3:]
    for anom in recent_temp:
        label = "extreme_heat" if anom["direction"] == "high" else "extreme_cold"
        alerts.append({
            "alert_type": label,
            "severity": "medium",
            "region": region,
            "message": (
                f"Extreme temperature in {region} on {anom['date']}: "
                f"{anom['value']:.1f}°C (z-score: {anom['z_score']})."
            ),
            "data": anom,
        })

    return alerts
