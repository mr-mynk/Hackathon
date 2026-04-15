"""SQLAlchemy ORM models for all persistent data."""

from datetime import datetime
from sqlalchemy import Column, Integer, Float, String, DateTime, Text, Boolean
from db.database import Base


class WeatherRecord(Base):
    __tablename__ = "weather_records"

    id = Column(Integer, primary_key=True, index=True)
    date = Column(DateTime, nullable=False, index=True)
    region = Column(String(100), nullable=False, index=True)
    temperature_c = Column(Float)
    humidity_pct = Column(Float)
    rainfall_mm = Column(Float)
    wind_speed_kmh = Column(Float)
    source = Column(String(50), default="synthetic")
    created_at = Column(DateTime, default=datetime.utcnow)


class CropRecord(Base):
    __tablename__ = "crop_records"

    id = Column(Integer, primary_key=True, index=True)
    year = Column(Integer, nullable=False)
    season = Column(String(20), nullable=False)  # kharif / rabi / zaid
    region = Column(String(100), nullable=False, index=True)
    crop = Column(String(100), nullable=False)
    area_hectares = Column(Float)
    yield_tons_per_ha = Column(Float)
    rainfall_mm = Column(Float)
    avg_temp_c = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)


class Alert(Base):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, index=True)
    alert_type = Column(String(50), nullable=False, index=True)
    severity = Column(String(20), nullable=False)  # low / medium / high / critical
    region = Column(String(100), nullable=False)
    message = Column(Text, nullable=False)
    data = Column(Text)  # JSON payload with supporting metrics
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    resolved_at = Column(DateTime, nullable=True)


class Prediction(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True)
    prediction_type = Column(String(50), nullable=False)
    region = Column(String(100), nullable=False)
    target_date = Column(DateTime, nullable=False)
    value = Column(Float, nullable=False)
    lower_bound = Column(Float)
    upper_bound = Column(Float)
    model_used = Column(String(50))
    created_at = Column(DateTime, default=datetime.utcnow)


class Feedback(Base):
    __tablename__ = "feedback"

    id = Column(Integer, primary_key=True, index=True)
    query = Column(Text, nullable=False)
    response = Column(Text, nullable=False)
    rating = Column(Integer)  # 1-5
    comment = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)
