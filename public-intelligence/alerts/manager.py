"""
Alert manager — orchestrates rule-based and ML-based alert checks
and persists new alerts to the database.
"""

from sqlalchemy.orm import Session

from db.crud import create_alert, get_active_alerts
from alerts.rules import ALL_RULE_CHECKS
from alerts.ml_alerts import check_weather_anomalies


REGIONS = ["maharashtra", "punjab", "tamil_nadu", "rajasthan", "assam"]


def run_alert_check(db: Session, region: str) -> list[dict]:
    """
    Run all alert checks for a given region.
    Deduplicates by alert_type — won't create a new alert if an identical
    active alert already exists.
    """
    existing = get_active_alerts(db, region)
    existing_types = {a.alert_type for a in existing}

    new_alerts = []

    # Rule-based checks
    for check_fn in ALL_RULE_CHECKS:
        result = check_fn(db, region)
        if result and result["alert_type"] not in existing_types:
            alert = create_alert(
                db,
                alert_type=result["alert_type"],
                severity=result["severity"],
                region=result["region"],
                message=result["message"],
                data=result.get("data"),
            )
            new_alerts.append(result)
            existing_types.add(result["alert_type"])

    # ML-based checks
    ml_alerts = check_weather_anomalies(db, region)
    for result in ml_alerts:
        if result["alert_type"] not in existing_types:
            alert = create_alert(
                db,
                alert_type=result["alert_type"],
                severity=result["severity"],
                region=result["region"],
                message=result["message"],
                data=result.get("data"),
            )
            new_alerts.append(result)
            existing_types.add(result["alert_type"])

    return new_alerts


def run_all_regions(db: Session) -> dict:
    """Run alert checks across all monitored regions."""
    results = {}
    for region in REGIONS:
        results[region] = run_alert_check(db, region)
    return results
