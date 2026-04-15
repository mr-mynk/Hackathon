"""
Central configuration — all tunables in one place.
Environment variables override defaults via .env file.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

# ── LLM Provider ────────────────────────────────────────
# Supports OpenAI, Grok (xAI), or any OpenAI-compatible API.
# Set LLM_PROVIDER to switch: "openai" (default) or "grok"
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai")

_LLM_DEFAULTS = {
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "embedding_model": "text-embedding-3-small",
        "embedding_dim": 1536,
    },
    "grok": {
        "base_url": "https://api.x.ai/v1",
        "model": "grok-3-mini",
        "embedding_model": None,  # Grok doesn't offer embeddings; use TF-IDF fallback
        "embedding_dim": 1536,
    },
}

_defaults = _LLM_DEFAULTS.get(LLM_PROVIDER, _LLM_DEFAULTS["openai"])

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", _defaults["base_url"])
OPENAI_MODEL = os.getenv("OPENAI_MODEL", _defaults["model"])
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", _defaults["embedding_model"] or "")
EMBEDDING_DIMENSION = int(os.getenv("EMBEDDING_DIMENSION", str(_defaults["embedding_dim"])))

# ── Database ────────────────────────────────────────────
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'data' / 'intelligence.db'}")

# ── Sarvam AI (translation, 22 Indian languages) ───────
SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
SARVAM_API_BASE = os.getenv("SARVAM_API_BASE", "https://api.sarvam.ai")

# ── Weather API (OpenWeatherMap) ────────────────────────
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
WEATHER_API_BASE = "https://api.openweathermap.org/data/2.5"

# ── Paths ───────────────────────────────────────────────
KNOWLEDGE_DIR = BASE_DIR / "data" / "knowledge"
VECTOR_STORE_DIR = BASE_DIR / "data" / "vector_store"
SAMPLE_DATA_DIR = BASE_DIR / "data" / "sample"

# ── Alert thresholds ───────────────────────────────────
ALERT_THRESHOLDS = {
    "drought": {
        "rainfall_mm_7d": 5.0,       # <5 mm over 7 days
        "humidity_pct": 25.0,         # <25% avg humidity
    },
    "flood": {
        "rainfall_mm_24h": 100.0,    # >100 mm in 24 h
        "rainfall_mm_7d": 300.0,     # >300 mm over 7 days
    },
    "heatwave": {
        "temp_c": 42.0,              # >42 °C for 3+ days
        "consecutive_days": 3,
    },
    "cold_wave": {
        "temp_c": 4.0,               # <4 °C for 3+ days
        "consecutive_days": 3,
    },
    "crop_stress": {
        "temp_max_c": 40.0,
        "rainfall_deficit_pct": 50.0,  # 50% below normal
    },
}

# ── ML ──────────────────────────────────────────────────
FORECAST_HORIZON_DAYS = 14
ANOMALY_CONTAMINATION = 0.05  # expected fraction of anomalies

# ── Server ──────────────────────────────────────────────
API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", "8501"))
