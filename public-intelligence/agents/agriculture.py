"""
Agriculture domain agent.

Handles queries about crops, rainfall, soil, farming advice,
yield predictions, and drought impact on agriculture.
"""

import json
from sqlalchemy.orm import Session

from agents.base import BaseAgent
from db.crud import get_latest_weather, get_crop_data, get_active_alerts
from ml.forecasting import forecast_arima
from rag.vector_store import retrieve
from services.llm import chat_completion


class AgricultureAgent(BaseAgent):
    name = "agriculture"
    description = "Handles agriculture-related queries: crops, rainfall, soil, yield, drought"
    keywords = [
        "crop", "agriculture", "farm", "rainfall", "harvest", "yield",
        "soil", "irrigation", "drought", "monsoon", "kharif", "rabi",
        "wheat", "rice", "cotton", "sugarcane", "sowing", "pest",
        "fertilizer", "seed", "fasal", "kheti",
    ]

    # Only run crop yield model when the query explicitly asks for it
    _yield_keywords = {"yield", "production", "predict", "forecast crop", "utpadan", "paidavar"}

    async def handle(self, query: str, region: str, db: Session, language: str = "en") -> dict:
        rag_results = retrieve(query, top_k=3)
        context = "\n---\n".join([r["text"] for r in rag_results])
        sources = list({r["source"] for r in rag_results})

        # Only fetch last 30 days for chat (90 days was overkill)
        weather = get_latest_weather(db, region, days=30)
        predictions = None
        prediction_text = ""
        if weather:
            rainfall_forecast = forecast_arima(weather, "rainfall_mm", horizon=7)
            predictions = {"rainfall": rainfall_forecast}
            prediction_text = (
                f"Rainfall forecast (next 7 days): "
                f"{json.dumps(rainfall_forecast['forecast'][:3])}"
            )

        # Crop yield only when explicitly requested
        query_lower = query.lower()
        if any(kw in query_lower for kw in self._yield_keywords):
            from ml.crop_yield import train_yield_model, predict_yield
            crop_data = get_crop_data(db, region)
            if crop_data:
                model_bundle = train_yield_model(crop_data)
                if model_bundle.get("model") and weather:
                    avg_rain = sum(w.rainfall_mm or 0 for w in weather)
                    avg_temp = sum(w.temperature_c or 0 for w in weather) / max(len(weather), 1)
                    yield_pred = predict_yield(model_bundle, avg_rain, avg_temp, 20000, 2026)
                    predictions = predictions or {}
                    predictions["crop_yield"] = yield_pred
                    prediction_text += f"\nCrop yield: {json.dumps(yield_pred)}"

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
