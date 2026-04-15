# AI-Powered Public Intelligence System

A modular AI system providing predictive insights, natural language interaction, and proactive alerts across **agriculture**, **disaster management**, and **public health** — focused on Indian regions.

---

## System Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        FRONTEND (Streamlit)                        │
│  ┌──────────┐  ┌──────────────┐  ┌──────────┐  ┌───────────────┐  │
│  │   Chat   │  │ Predictions  │  │  Alerts  │  │ Weather/Crop  │  │
│  │   UI     │  │   Charts     │  │Dashboard │  │    Data       │  │
│  └────┬─────┘  └──────┬───────┘  └────┬─────┘  └──────┬────────┘  │
└───────┼────────────────┼───────────────┼───────────────┼───────────┘
        │                │               │               │
        ▼                ▼               ▼               ▼
┌─────────────────────────────────────────────────────────────────────┐
│                      FastAPI Backend (:8000)                        │
│                                                                     │
│  ┌──────────────────────────────────────────────────────────────┐   │
│  │                    QUERY ORCHESTRATOR                        │   │
│  │   classify_query() ──► route to appropriate agent            │   │
│  └──────────┬─────────────────────────────┬─────────────────────┘   │
│             │                             │                         │
│  ┌──────────▼──────────┐   ┌──────────────▼──────────────┐         │
│  │  Agriculture Agent  │   │     Disaster Agent          │         │
│  │  - crop advice      │   │  - flood/drought risk       │         │
│  │  - yield prediction │   │  - anomaly detection        │         │
│  │  - rainfall impact  │   │  - emergency response       │         │
│  └──────────┬──────────┘   └──────────────┬──────────────┘         │
│             │                             │                         │
│  ┌──────────▼─────────────────────────────▼──────────────────────┐  │
│  │                     SHARED SERVICES                           │  │
│  │                                                               │  │
│  │  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐ │  │
│  │  │  LLM Service│  │  RAG / FAISS │  │  ML Forecasting      │ │  │
│  │  │  (OpenAI)   │  │  Vector Store│  │  (ARIMA + RF)        │ │  │
│  │  └─────────────┘  └──────────────┘  └──────────────────────┘ │  │
│  │                                                               │  │
│  │  ┌─────────────┐  ┌──────────────┐  ┌──────────────────────┐ │  │
│  │  │Alert Manager│  │  Weather API │  │  Anomaly Detection   │ │  │
│  │  │(Rules + ML) │  │  Integration │  │  (Isolation Forest)  │ │  │
│  │  └─────────────┘  └──────────────┘  └──────────────────────┘ │  │
│  └───────────────────────────────────────────────────────────────┘  │
│                                                                     │
│  ┌───────────────────────────────────────────────────────────────┐  │
│  │                     DATA LAYER (SQLite)                       │  │
│  │  WeatherRecords │ CropRecords │ Alerts │ Predictions│Feedback│  │
│  └───────────────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Folder Structure

```
public-intelligence/
├── main.py                     # FastAPI entry point
├── config.py                   # Central configuration
├── requirements.txt            # Python dependencies
├── .env.example                # Environment variable template
│
├── api/                        # API layer
│   ├── schemas.py              # Pydantic request/response models
│   └── routes/
│       ├── chat.py             # POST /chat — conversational AI
│       ├── predictions.py      # Rainfall, temperature, crop yield forecasts
│       ├── alerts.py           # Alert management endpoints
│       └── data.py             # Data ingestion, retrieval, feedback
│
├── agents/                     # Domain-specific AI agents
│   ├── base.py                 # Abstract base agent
│   ├── agriculture.py          # Agriculture domain logic
│   ├── disaster.py             # Disaster management logic
│   └── orchestrator.py         # Query routing & classification
│
├── ml/                         # Machine learning models
│   ├── forecasting.py          # ARIMA time-series forecasting
│   ├── anomaly.py              # Isolation Forest + Z-score detection
│   └── crop_yield.py           # Random Forest yield prediction
│
├── rag/                        # Retrieval-Augmented Generation
│   └── vector_store.py         # FAISS index management & retrieval
│
├── alerts/                     # Alert system
│   ├── rules.py                # Rule-based triggers (drought, flood, etc.)
│   ├── ml_alerts.py            # ML-based anomaly alerts
│   └── manager.py              # Alert orchestration & persistence
│
├── services/                   # External integrations
│   ├── llm.py                  # OpenAI chat wrapper
│   ├── weather.py              # OpenWeatherMap API client
│   └── data_ingestion.py       # Batch data ingestion
│
├── db/                         # Database layer
│   ├── database.py             # SQLite engine & session
│   ├── models.py               # SQLAlchemy ORM models
│   └── crud.py                 # CRUD operations
│
├── data/
│   ├── knowledge/              # RAG knowledge base (markdown)
│   │   ├── agriculture.md
│   │   ├── disaster.md
│   │   └── health.md
│   ├── vector_store/           # FAISS index (auto-generated)
│   └── sample/                 # Sample datasets
│
├── frontend/
│   └── app.py                  # Streamlit dashboard
│
└── scripts/
    ├── seed_data.py            # Generate & seed synthetic data
    └── build_index.py          # Build FAISS vector index
```

---

## Quick Start

### 1. Prerequisites

- Python 3.11+
- An OpenAI API key (for chat & RAG features)

### 2. Setup

```bash
cd public-intelligence

# Create virtual environment
python -m venv venv
source venv/bin/activate   # macOS/Linux
# venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY
```

### 3. Seed Data & Build Index

```bash
# Generate synthetic weather & crop data (5 regions × 2.5 years)
python -m scripts.seed_data

# Build FAISS vector index from knowledge base
python -m scripts.build_index
```

### 4. Start the Backend

```bash
uvicorn main:app --reload --port 8000
```

API docs available at: http://localhost:8000/docs

### 5. Start the Dashboard

```bash
streamlit run frontend/app.py --server.port 8501
```

Dashboard at: http://localhost:8501

---

## API Endpoints

### Chat (Conversational AI)

```
POST /chat
```

**Request:**
```json
{
  "query": "What is the rainfall forecast for Maharashtra next week?",
  "region": "maharashtra",
  "language": "en"
}
```

**Response:**
```json
{
  "answer": "Based on the ARIMA forecast, Maharashtra is expected to receive...",
  "sources": ["agriculture", "disaster"],
  "predictions": {
    "rainfall": { "model": "ARIMA(5,1,2)", "forecast": [...] }
  },
  "alerts": [],
  "agent_used": "agriculture"
}
```

### Predictions

```
POST /predictions/rainfall       — Rainfall forecast (ARIMA)
POST /predictions/temperature    — Temperature forecast (ARIMA)
POST /predictions/crop-yield     — Crop yield prediction (Random Forest)
GET  /predictions/seasonal/{region} — Monthly statistics
```

### Alerts

```
GET  /alerts                   — List active alerts
POST /alerts/check             — Run alert checks for a region
POST /alerts/check-all         — Scan all regions
POST /alerts/{id}/resolve      — Resolve an alert
```

### Data

```
GET  /data/weather/{region}    — Historical weather data
GET  /data/crops/{region}      — Historical crop data
POST /data/ingest/weather      — Ingest new weather records
POST /data/feedback            — Submit response feedback
GET  /data/regions             — List supported regions
```

---

## Sample Queries

| Query | Agent | Features Used |
|-------|-------|--------------|
| "What is the rainfall forecast for Maharashtra?" | Agriculture | ARIMA forecast + RAG |
| "Is there a flood risk in Assam?" | Disaster | Anomaly detection + rules |
| "What crops should I plant this kharif season?" | Agriculture | RAG + crop data |
| "Show drought conditions in Rajasthan" | Disaster | Rule-based alerts |
| "Predict rice yield for 1200mm rainfall" | Agriculture | Random Forest model |
| "What health risks come with the monsoon?" | Disaster | RAG knowledge base |

---

## Alert Logic

### Rule-Based Triggers

| Alert Type | Condition | Severity |
|-----------|-----------|----------|
| Drought | 7-day rainfall < 5mm AND humidity < 25% | High/Critical |
| Flood | 24h rainfall > 100mm OR 7-day > 300mm | High/Critical |
| Heatwave | Temperature > 42°C for 3+ consecutive days | High |
| Cold Wave | Temperature < 4°C for 3+ consecutive days | High |

### ML-Based Triggers

| Method | What It Detects |
|--------|----------------|
| Isolation Forest | Multivariate weather anomalies |
| Z-Score (rolling) | Extreme single-variable deviations |

---

## Key Design Decisions

1. **ARIMA over Prophet**: Lighter dependency, works well for structured time-series with clear seasonality
2. **Random Forest for crop yield**: Handles non-linear relationships, provides feature importance and prediction intervals via tree variance
3. **FAISS flat index**: Exact search is fine for <10k knowledge chunks; no need for approximate NN
4. **Agent routing via keywords**: Simple but effective for MVP; can be upgraded to embedding-based or LLM-based classification
5. **SQLite**: Zero-config for MVP; swap to PostgreSQL by changing `DATABASE_URL`
6. **OpenAI embeddings**: High quality for RAG; falls back to random vectors if no API key (ML predictions still work)

---

## Extending the System

- **Add a new domain agent**: Subclass `BaseAgent` in `agents/`, add keywords, implement `handle()`, register in `orchestrator.py`
- **Add new alert rules**: Add a check function in `alerts/rules.py` and append to `ALL_RULE_CHECKS`
- **Switch to PostgreSQL**: Change `DATABASE_URL` in `.env` and install `psycopg2`
- **Add new knowledge**: Drop `.md` files in `data/knowledge/` and rebuild the index
- **Integrate live data**: Implement a scheduler (APScheduler) calling the weather API and ingestion endpoint
- **Add multilingual support**: Set `language: "hi"` in chat requests for Hindi responses via LLM

---

## Supported Regions

| Region | Climate Profile | Annual Rainfall |
|--------|----------------|-----------------|
| Maharashtra | Tropical, moderate | ~1200 mm |
| Punjab | Semi-arid, continental | ~650 mm |
| Tamil Nadu | Tropical, coastal | ~1000 mm |
| Rajasthan | Arid, extreme temps | ~350 mm |
| Assam | Humid subtropical | ~2200 mm |
