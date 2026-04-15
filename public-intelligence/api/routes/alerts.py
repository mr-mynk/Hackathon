"""Alert endpoints — view active alerts and trigger checks."""

from typing import Optional
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from db.database import get_db
from db.crud import get_active_alerts, resolve_alert
from alerts.manager import run_alert_check, run_all_regions
from api.schemas import AlertOut, AlertCheckResponse

router = APIRouter(prefix="/alerts", tags=["Alerts"])


@router.get("", response_model=list[AlertOut])
def list_alerts(region: Optional[str] = None, db: Session = Depends(get_db)):
    """
    List all active alerts, optionally filtered by region.

    Example:
        GET /alerts
        GET /alerts?region=maharashtra
    """
    return get_active_alerts(db, region)


@router.post("/check", response_model=AlertCheckResponse)
def check_alerts(region: str = "maharashtra", db: Session = Depends(get_db)):
    """
    Run all alert checks (rule-based + ML-based) for a region.
    Returns newly created alerts.

    Example:
        POST /alerts/check?region=rajasthan
    """
    new_alerts = run_alert_check(db, region)
    all_active = get_active_alerts(db, region)
    alert_dicts = [AlertOut.model_validate(a) for a in all_active]
    return AlertCheckResponse(
        new_alerts=alert_dicts,
        total_active=len(all_active),
    )


@router.post("/check-all")
def check_all_regions(db: Session = Depends(get_db)):
    """
    Run alert checks for all monitored regions.

    Example:
        POST /alerts/check-all
    """
    results = run_all_regions(db)
    return {
        region: {
            "new_alerts": len(alerts),
            "alerts": alerts,
        }
        for region, alerts in results.items()
    }


@router.post("/{alert_id}/resolve")
def resolve(alert_id: int, db: Session = Depends(get_db)):
    """
    Mark an alert as resolved.

    Example:
        POST /alerts/42/resolve
    """
    resolve_alert(db, alert_id)
    return {"message": f"Alert {alert_id} resolved"}
