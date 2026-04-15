"""CRUD helpers that keep route handlers thin."""

from datetime import datetime, timedelta
from typing import Optional
import json

from sqlalchemy.orm import Session
from sqlalchemy import desc

from db.models import WeatherRecord, CropRecord, Alert, Prediction, Feedback


# ── Weather ─────────────────────────────────────────────

def insert_weather_records(db: Session, records: list[dict]):
    objs = [WeatherRecord(**r) for r in records]
    db.add_all(objs)
    db.commit()
    return len(objs)


def get_weather(
    db: Session,
    region: str,
    start: Optional[datetime] = None,
    end: Optional[datetime] = None,
    limit: int = 500,
) -> list[WeatherRecord]:
    q = db.query(WeatherRecord).filter(WeatherRecord.region == region)
    if start:
        q = q.filter(WeatherRecord.date >= start)
    if end:
        q = q.filter(WeatherRecord.date <= end)
    return q.order_by(WeatherRecord.date).limit(limit).all()


def get_latest_weather(db: Session, region: str, days: int = 30) -> list[WeatherRecord]:
    # Find the most recent record date for this region, then look back `days` from there.
    # This handles synthetic data that doesn't extend to today.
    latest = (
        db.query(WeatherRecord.date)
        .filter(WeatherRecord.region == region)
        .order_by(WeatherRecord.date.desc())
        .first()
    )
    if not latest:
        return []
    since = latest[0] - timedelta(days=days)
    return get_weather(db, region, start=since)


# ── Crops ───────────────────────────────────────────────

def insert_crop_records(db: Session, records: list[dict]):
    objs = [CropRecord(**r) for r in records]
    db.add_all(objs)
    db.commit()
    return len(objs)


def get_crop_data(
    db: Session, region: str, crop: Optional[str] = None
) -> list[CropRecord]:
    q = db.query(CropRecord).filter(CropRecord.region == region)
    if crop:
        q = q.filter(CropRecord.crop == crop)
    return q.order_by(CropRecord.year).all()


# ── Alerts ──────────────────────────────────────────────

def create_alert(db: Session, alert_type: str, severity: str, region: str,
                 message: str, data: Optional[dict] = None) -> Alert:
    alert = Alert(
        alert_type=alert_type,
        severity=severity,
        region=region,
        message=message,
        data=json.dumps(data) if data else None,
    )
    db.add(alert)
    db.commit()
    db.refresh(alert)
    return alert


def get_active_alerts(db: Session, region: Optional[str] = None) -> list[Alert]:
    q = db.query(Alert).filter(Alert.is_active == True)
    if region:
        q = q.filter(Alert.region == region)
    return q.order_by(desc(Alert.created_at)).all()


def resolve_alert(db: Session, alert_id: int):
    alert = db.query(Alert).get(alert_id)
    if alert:
        alert.is_active = False
        alert.resolved_at = datetime.utcnow()
        db.commit()


# ── Predictions ─────────────────────────────────────────

def store_predictions(db: Session, predictions: list[dict]):
    objs = [Prediction(**p) for p in predictions]
    db.add_all(objs)
    db.commit()
    return len(objs)


def get_predictions(
    db: Session, prediction_type: str, region: str, limit: int = 30
) -> list[Prediction]:
    return (
        db.query(Prediction)
        .filter(Prediction.prediction_type == prediction_type,
                Prediction.region == region)
        .order_by(desc(Prediction.created_at))
        .limit(limit)
        .all()
    )


# ── Feedback ────────────────────────────────────────────

def save_feedback(db: Session, query: str, response: str,
                  rating: int, comment: Optional[str] = None) -> Feedback:
    fb = Feedback(query=query, response=response, rating=rating, comment=comment)
    db.add(fb)
    db.commit()
    db.refresh(fb)
    return fb


def get_feedback_stats(db: Session) -> dict:
    feedbacks = db.query(Feedback).all()
    if not feedbacks:
        return {"count": 0, "avg_rating": 0}
    ratings = [f.rating for f in feedbacks if f.rating]
    return {
        "count": len(feedbacks),
        "avg_rating": sum(ratings) / len(ratings) if ratings else 0,
    }
