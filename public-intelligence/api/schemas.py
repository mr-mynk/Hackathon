"""Pydantic models for API request/response validation."""

from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field


# ── Chat ────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, examples=[
        "What is the rainfall forecast for Maharashtra?",
        "महाराष्ट्र में बारिश का पूर्वानुमान क्या है?",
    ])
    region: str = Field(default="maharashtra", examples=["maharashtra"])
    language: str = Field(
        default="en",
        description=(
            "Language code. Supported: en, hi, bn, te, mr, ta, gu, kn, ml, pa, "
            "od, as, ur, sa, sd, ne, kok, mai, doi, ks, mni, brx, sat"
        ),
        examples=["en", "hi", "ta", "bn", "te"],
    )


class ChatResponse(BaseModel):
    answer: str
    sources: list[str] = []
    predictions: Optional[dict] = None
    alerts: list[dict] = []
    agent_used: Optional[str] = None


# ── Predictions ─────────────────────────────────────────

class PredictionRequest(BaseModel):
    region: str = Field(default="maharashtra")
    days: int = Field(default=14, ge=1, le=90)


class PredictionPoint(BaseModel):
    date: str
    value: float
    lower: Optional[float] = None
    upper: Optional[float] = None


class PredictionResponse(BaseModel):
    prediction_type: str
    region: str
    model: str
    forecast: list[PredictionPoint]


# ── Alerts ──────────────────────────────────────────────

class AlertOut(BaseModel):
    id: int
    alert_type: str
    severity: str
    region: str
    message: str
    data: Optional[str] = None
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


class AlertCheckResponse(BaseModel):
    new_alerts: list[AlertOut]
    total_active: int


# ── Data ingestion ──────────────────────────────────────

class WeatherInput(BaseModel):
    date: str
    region: str
    temperature_c: float
    humidity_pct: float
    rainfall_mm: float
    wind_speed_kmh: float = 0.0


class IngestResponse(BaseModel):
    records_inserted: int
    message: str


# ── Feedback ────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    query: str
    response: str
    rating: int = Field(..., ge=1, le=5)
    comment: Optional[str] = None


class FeedbackResponse(BaseModel):
    id: int
    message: str = "Feedback recorded — thank you!"
