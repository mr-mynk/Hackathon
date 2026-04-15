"""
Disaster management domain agent.

Handles queries about floods, droughts, cyclones, heatwaves,
emergency response, and risk assessment.
"""

import json
from sqlalchemy.orm import Session

from agents.base import BaseAgent
from db.crud import get_latest_weather, get_active_alerts
from ml.forecasting import forecast_arima
from rag.vector_store import retrieve
from services.llm import chat_completion


class DisasterAgent(BaseAgent):
    name = "disaster"
    description = "Handles disaster-related queries: floods, droughts, cyclones, heatwaves, emergency response"
    keywords = [
        "flood", "drought", "cyclone", "earthquake", "heatwave", "cold wave",
        "disaster", "emergency", "evacuation", "rescue", "relief", "warning",
        "alert", "risk", "danger", "damage", "casualty", "shelter",
        "NDRF", "NDMA", "storm", "landslide",
        "baadh", "sookha", "toofan",
    ]

    # Only run anomaly detection when query asks about risk/danger
    _anomaly_keywords = {"anomaly", "unusual", "risk", "danger", "abnormal", "extreme"}

    async def handle(self, query: str, region: str, db: Session, language: str = "en") -> dict:
        rag_results = retrieve(query, top_k=3)
        context = "\n---\n".join([r["text"] for r in rag_results])
        sources = list({r["source"] for r in rag_results})

        weather = get_latest_weather(db, region, days=30)
        predictions = None
        prediction_text = ""

        if weather:
            rainfall_forecast = forecast_arima(weather, "rainfall_mm", horizon=7)
            predictions = {"rainfall": rainfall_forecast}
            prediction_text = f"Rainfall forecast: {json.dumps(rainfall_forecast['forecast'][:3])}"

            # Anomaly detection only when explicitly relevant
            query_lower = query.lower()
            if any(kw in query_lower for kw in self._anomaly_keywords):
                from ml.anomaly import detect_isolation_forest
                anomalies = detect_isolation_forest(weather)
                if anomalies:
                    predictions["anomalies"] = anomalies[:3]
                    prediction_text += f"\nAnomalies: {json.dumps(anomalies[:2])}"

        alerts = get_active_alerts(db, region)
        alert_data = [{"type": a.alert_type, "severity": a.severity, "message": a.message} for a in alerts]
        alert_text = json.dumps(alert_data) if alert_data else ""

        answer = await chat_completion(
            user_message=query,
            context=context,
            prediction_data=prediction_text,
            alert_data=alert_text,
            language=language,
        )

        return {
            "answer": answer,
            "sources": sources,
            "predictions": predictions,
            "alerts": alert_data,
        }
