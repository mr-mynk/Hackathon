"""
Streamlit dashboard for the Public Intelligence System.

Run:  streamlit run frontend/app.py --server.port 8501
Requires the FastAPI backend to be running on port 8000.
"""

import os
os.environ.pop("HTTP_PROXY", None)
os.environ.pop("HTTPS_PROXY", None)
os.environ.pop("http_proxy", None)
os.environ.pop("https_proxy", None)

import streamlit as st
import httpx
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd

API_BASE = "http://127.0.0.1:8000"
_http_client = httpx.Client(timeout=90)

# ── Theme & global styles ──────────────────────────────

st.set_page_config(
    page_title="Public Intelligence System",
    page_icon="🛰️",
    layout="wide",
    initial_sidebar_state="expanded",
)

CHART_TEMPLATE = "plotly_dark"
COLORS = {
    "primary": "#6C63FF",
    "rain": "#4FC3F7",
    "rain_fill": "rgba(79,195,247,0.12)",
    "temp": "#FF7043",
    "temp_fill": "rgba(255,112,67,0.12)",
    "humidity": "#66BB6A",
    "accent": "#AB47BC",
    "surface": "#1E1E2E",
    "text_muted": "#9E9E9E",
}

st.markdown("""
<style>
    /* Sidebar polish */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1a1a2e 0%, #16213e 100%);
    }
    [data-testid="stSidebar"] .stMarkdown h1 {
        background: linear-gradient(135deg, #6C63FF, #AB47BC);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 1.6rem;
    }

    /* Card-like containers */
    [data-testid="stMetric"] {
        background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
        border: 1px solid #333;
        border-radius: 12px;
        padding: 16px 20px;
        box-shadow: 0 2px 8px rgba(0,0,0,0.3);
    }
    [data-testid="stMetric"] label {
        color: #9E9E9E !important;
        font-size: 0.8rem;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    [data-testid="stMetric"] [data-testid="stMetricValue"] {
        font-size: 1.8rem;
        font-weight: 700;
    }

    /* Expander styling */
    .streamlit-expanderHeader {
        font-weight: 600;
        font-size: 0.95rem;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 8px 8px 0 0;
        padding: 8px 20px;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(108,99,255,0.3);
    }

    /* Chat styling */
    [data-testid="stChatMessage"] {
        border-radius: 12px;
        padding: 12px 16px;
    }

    /* Divider */
    hr { border-color: #333 !important; }

    /* Hide Streamlit branding */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
</style>
""", unsafe_allow_html=True)


def chart_layout(fig, **kwargs):
    """Apply consistent dark theme to all charts."""
    fig.update_layout(
        template=CHART_TEMPLATE,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#E0E0E0", size=12),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(size=11)),
        margin=dict(l=10, r=10, t=30, b=10),
        xaxis=dict(gridcolor="#333", zerolinecolor="#444"),
        yaxis=dict(gridcolor="#333", zerolinecolor="#444"),
        **kwargs,
    )
    return fig


# ── Sidebar ─────────────────────────────────────────────

st.sidebar.markdown("# 🛰️ Public Intelligence")
st.sidebar.caption("AI-powered insights for agriculture, disaster management & public health")
st.sidebar.markdown("---")

try:
    regions_resp = _http_client.get(f"{API_BASE}/data/regions", timeout=5)
    regions_data = regions_resp.json()["regions"]
    region_map = {r["name"]: r["id"] for r in regions_data}
except Exception:
    region_map = {
        "Maharashtra": "maharashtra", "Punjab": "punjab",
        "Tamil Nadu": "tamil_nadu", "Rajasthan": "rajasthan", "Assam": "assam",
    }

selected_region_name = st.sidebar.selectbox("🌍 Region", list(region_map.keys()))
selected_region = region_map[selected_region_name]

NAV_ICONS = {"💬 Chat": "chat", "📈 Predictions": "pred", "🚨 Alerts": "alert",
             "🌦️ Weather": "weather", "🌾 Crops": "crops"}
page = st.sidebar.radio("Navigate", list(NAV_ICONS.keys()))

st.sidebar.markdown("---")
st.sidebar.markdown(
    '<p style="color:#666;font-size:0.75rem;line-height:1.4">'
    'Powered by ARIMA · FAISS · OpenAI · Sarvam AI<br>'
    '22 Indian languages supported<br>'
    'v1.0</p>',
    unsafe_allow_html=True,
)


# ── Helpers ─────────────────────────────────────────────

def api_post(path, json_data=None, params=None):
    import time
    for attempt in range(3):
        try:
            resp = _http_client.post(f"{API_BASE}{path}", json=json_data, params=params)
            resp.raise_for_status()
            return resp.json()
        except httpx.ConnectError:
            if attempt < 2: time.sleep(1); continue
            st.error("Cannot connect to API. Is the backend running?")
            return None
        except httpx.HTTPStatusError as e:
            if e.response.status_code in (502, 503, 504) and attempt < 2:
                time.sleep(2); continue
            st.error(f"Server error ({e.response.status_code}). Please try again.")
            return None
        except httpx.ReadTimeout:
            if attempt < 2: time.sleep(1); continue
            st.error("Request timed out. Try again.")
            return None
        except Exception as e:
            st.error(f"Error: {e}")
            return None
    return None


def api_get(path, params=None):
    try:
        resp = _http_client.get(f"{API_BASE}{path}", params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except httpx.ConnectError:
        st.error("Cannot connect to API. Is the backend running?")
        return None
    except Exception as e:
        st.error(f"API error: {e}")
        return None


# ── Language list ───────────────────────────────────────

try:
    _lang_resp = _http_client.get(f"{API_BASE}/data/languages", timeout=5)
    _lang_list = _lang_resp.json()["languages"]
    LANGUAGES = {f"{l['name']} ({l['native']})": l["code"] for l in _lang_list}
except Exception:
    LANGUAGES = {
        "English (English)": "en", "Hindi (हिन्दी)": "hi",
        "Bengali (বাংলা)": "bn", "Telugu (తెలుగు)": "te",
        "Marathi (मराठी)": "mr", "Tamil (தமிழ்)": "ta",
        "Gujarati (ગુજરાતી)": "gu", "Kannada (ಕನ್ನಡ)": "kn",
        "Malayalam (മലയാളം)": "ml", "Punjabi (ਪੰਜਾਬੀ)": "pa",
        "Odia (ଓଡ଼ିଆ)": "od", "Assamese (অসমীয়া)": "as",
        "Urdu (اردو)": "ur", "Sanskrit (संस्कृतम्)": "sa",
        "Sindhi (سنڌي)": "sd", "Nepali (नेपाली)": "ne",
        "Konkani (कोंकणी)": "kok", "Maithili (मैथिली)": "mai",
        "Dogri (डोगरी)": "doi", "Kashmiri (कॉशुर)": "ks",
        "Manipuri (মৈতৈলোন্)": "mni", "Bodo (बड़ो)": "brx",
        "Santali (ᱥᱟᱱᱛᱟᱲᱤ)": "sat",
    }


# ── Voice helpers ───────────────────────────────────────

def transcribe_audio(audio_bytes: bytes, lang: str) -> str | None:
    """Send audio to STT endpoint, return transcript."""
    try:
        resp = _http_client.post(
            f"{API_BASE}/voice/stt",
            files={"audio": ("recording.wav", audio_bytes, "audio/wav")},
            data={"language": lang},
            timeout=30,
        )
        resp.raise_for_status()
        data = resp.json()
        if "error" in data:
            st.error(data["error"])
            return None
        return data.get("transcript", "")
    except Exception as e:
        st.error(f"Transcription failed: {e}")
        return None


def synthesize_speech(text: str, lang: str) -> bytes | None:
    """Send text to TTS endpoint, return WAV bytes."""
    try:
        resp = _http_client.post(
            f"{API_BASE}/voice/tts",
            data={"text": text, "language": lang},
            timeout=30,
        )
        resp.raise_for_status()
        if resp.headers.get("content-type", "").startswith("audio"):
            return resp.content
        data = resp.json()
        if "error" in data:
            st.caption(f"🔇 Voice unavailable: {data['error']}")
        return None
    except Exception:
        return None


def process_query(prompt: str, lang_code: str):
    """Handle a chat query (from text or voice) and render the response."""
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("🔍 Analyzing..."):
            result = api_post("/chat", {
                "query": prompt,
                "region": selected_region,
                "language": lang_code,
            })

        if result:
            st.markdown(result["answer"])
            st.session_state.messages.append({"role": "assistant", "content": result["answer"]})

            meta_parts = []
            if result.get("agent_used"):
                meta_parts.append(f"🤖 {result['agent_used'].title()} Agent")
            if result.get("sources"):
                meta_parts.append(f"📚 {', '.join(result['sources'])}")
            if meta_parts:
                st.caption(" · ".join(meta_parts))

            if result.get("alerts"):
                for alert in result["alerts"]:
                    icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(alert.get("severity", ""), "⚪")
                    st.warning(f"{icon} **{alert.get('type', '')}**: {alert.get('message', '')}")

            # TTS after the text is already displayed — user sees answer immediately
            if voice_enabled:
                with st.spinner("🔊 Generating voice..."):
                    audio_data = synthesize_speech(result["answer"][:500], lang_code)
                if audio_data:
                    st.audio(audio_data, format="audio/wav")

            with st.expander("📝 Rate this response"):
                rating = st.slider("", 1, 5, 4, key=f"r_{len(st.session_state.messages)}", label_visibility="collapsed")
                cols = st.columns([1, 1, 3])
                stars = "⭐" * rating
                cols[0].markdown(f"**{stars}**")
                if cols[1].button("Submit", key=f"fb_{len(st.session_state.messages)}"):
                    api_post("/data/feedback", {"query": prompt, "response": result["answer"], "rating": rating})
                    st.success("Thanks for your feedback!")


# ════════════════════════════════════════════════════════
#  PAGE: CHAT
# ════════════════════════════════════════════════════════

if page == "💬 Chat":
    st.markdown("## 💬 Intelligence Chat")
    st.markdown(
        '<p style="color:#9E9E9E;margin-top:-10px">'
        'Ask questions by typing or speaking — in any of 22 Indian languages'
        '</p>', unsafe_allow_html=True,
    )

    col_lang, col_voice_toggle, col_clear = st.columns([4, 1.5, 1])
    with col_lang:
        selected_lang = st.selectbox("🌐 Language", list(LANGUAGES.keys()), index=0, label_visibility="collapsed")
        lang_code = LANGUAGES[selected_lang]
    with col_voice_toggle:
        voice_enabled = st.toggle("🎙️ Voice", value=False)
    with col_clear:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # Welcome screen
    if not st.session_state.messages:
        st.markdown(
            '<div style="text-align:center;padding:50px 20px;color:#666">'
            '<p style="font-size:2.5rem;margin-bottom:10px">🛰️</p>'
            '<p style="font-size:1.1rem;font-weight:500">Welcome to Public Intelligence</p>'
            '<p style="font-size:0.9rem;margin-bottom:15px">Type or speak your question</p>'
            '<p style="color:#6C63FF">"What is the rainfall forecast for Maharashtra?"</p>'
            '<p style="color:#6C63FF">"Is there a flood risk in Assam?"</p>'
            '<p style="color:#6C63FF">"What crops should I plant this season?"</p>'
            '</div>', unsafe_allow_html=True,
        )

    # Render chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # Voice input section
    if voice_enabled:
        st.markdown(
            '<div style="background:linear-gradient(135deg,#1a1a2e,#2a1a3e);'
            'border:1px solid #6C63FF33;border-radius:12px;padding:16px;margin-bottom:16px">'
            '<p style="color:#AB47BC;font-weight:600;margin-bottom:8px">🎙️ Voice Input</p>'
            '<p style="color:#999;font-size:0.85rem">Record your question below. '
            'The audio will be transcribed and answered with voice output.</p>'
            '</div>', unsafe_allow_html=True,
        )
        audio_input = st.audio_input("Record your question", label_visibility="collapsed")
        if audio_input is not None:
            audio_bytes = audio_input.read()
            with st.spinner("🎤 Transcribing..."):
                transcript = transcribe_audio(audio_bytes, lang_code)
            if transcript:
                st.info(f"🗣️ You said: **{transcript}**")
                process_query(transcript, lang_code)

    # Text input
    if prompt := st.chat_input("Ask a question..."):
        process_query(prompt, lang_code)


# ════════════════════════════════════════════════════════
#  PAGE: PREDICTIONS
# ════════════════════════════════════════════════════════

elif page == "📈 Predictions":
    st.markdown(f"## 📈 Forecasts — {selected_region_name}")
    forecast_days = st.slider("Forecast horizon (days)", 7, 60, 14)
    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### 🌧️ Rainfall Forecast")
        rain_data = api_post("/predictions/rainfall", {"region": selected_region, "days": forecast_days})
        if rain_data and rain_data.get("forecast"):
            df = pd.DataFrame(rain_data["forecast"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["date"], y=df["value"], mode="lines+markers",
                name="Forecast", line=dict(color=COLORS["rain"], width=2.5),
                marker=dict(size=5),
            ))
            if "lower" in df.columns and "upper" in df.columns:
                fig.add_trace(go.Scatter(x=df["date"], y=df["upper"], mode="lines", line=dict(width=0), showlegend=False))
                fig.add_trace(go.Scatter(x=df["date"], y=df["lower"], mode="lines", line=dict(width=0),
                                         fill="tonexty", fillcolor=COLORS["rain_fill"], name="80% CI"))
            chart_layout(fig, yaxis_title="Rainfall (mm)", height=360)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Model: `{rain_data.get('model', 'N/A')}`")

    with col2:
        st.markdown("#### 🌡️ Temperature Forecast")
        temp_data = api_post("/predictions/temperature", {"region": selected_region, "days": forecast_days})
        if temp_data and temp_data.get("forecast"):
            df = pd.DataFrame(temp_data["forecast"])
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["date"], y=df["value"], mode="lines+markers",
                name="Forecast", line=dict(color=COLORS["temp"], width=2.5),
                marker=dict(size=5),
            ))
            if "lower" in df.columns and "upper" in df.columns:
                fig.add_trace(go.Scatter(x=df["date"], y=df["upper"], mode="lines", line=dict(width=0), showlegend=False))
                fig.add_trace(go.Scatter(x=df["date"], y=df["lower"], mode="lines", line=dict(width=0),
                                         fill="tonexty", fillcolor=COLORS["temp_fill"], name="80% CI"))
            chart_layout(fig, yaxis_title="Temperature (°C)", height=360)
            st.plotly_chart(fig, use_container_width=True)
            st.caption(f"Model: `{temp_data.get('model', 'N/A')}`")

    st.markdown("---")
    st.markdown("#### 📊 Seasonal Rainfall Patterns")
    seasonal = api_get(f"/predictions/seasonal/{selected_region}")
    if seasonal:
        month_names = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
        rain_stats = seasonal.get("rainfall", {})
        if rain_stats:
            means = [rain_stats.get(str(m), {}).get("mean", 0) for m in range(1, 13)]
            fig = go.Figure(go.Bar(
                x=month_names, y=means,
                marker=dict(
                    color=means,
                    colorscale=[[0, "#1a237e"], [0.5, "#42a5f5"], [1, "#4FC3F7"]],
                    cornerradius=4,
                ),
            ))
            chart_layout(fig, yaxis_title="Mean daily rainfall (mm)", height=320, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("#### 🌾 Crop Yield Prediction")
    col1, col2, col3, col4 = st.columns([2, 2, 2, 1])
    with col1:
        crop = st.selectbox("Crop", ["rice", "wheat", "cotton", "sugarcane", "maize", "bajra"])
    with col2:
        rain_input = st.number_input("Rainfall (mm)", 100, 3000, 1000)
    with col3:
        temp_input = st.number_input("Avg Temp (°C)", 10, 45, 28)
    with col4:
        st.markdown("<br>", unsafe_allow_html=True)
        predict_btn = st.button("🔮 Predict", use_container_width=True)

    if predict_btn:
        yield_data = api_post("/predictions/crop-yield", params={
            "region": selected_region, "crop": crop,
            "rainfall_mm": rain_input, "avg_temp_c": temp_input,
        })
        if yield_data and yield_data.get("prediction"):
            pred = yield_data["prediction"]
            c1, c2, c3 = st.columns(3)
            c1.metric("🎯 Predicted Yield", f"{pred['predicted_yield_tons_per_ha']} t/ha")
            c2.metric("📉 Lower Bound", f"{pred['lower_bound']} t/ha")
            c3.metric("📈 Upper Bound", f"{pred['upper_bound']} t/ha")

            if yield_data.get("model_performance"):
                perf = yield_data["model_performance"]
                st.caption(f"Model R² = `{perf.get('cv_r2', 'N/A')}`")
                if perf.get("feature_importance"):
                    fi = perf["feature_importance"]
                    fig = go.Figure(go.Bar(
                        x=list(fi.values()), y=list(fi.keys()), orientation="h",
                        marker=dict(color=COLORS["primary"], cornerradius=4),
                    ))
                    chart_layout(fig, xaxis_title="Importance", height=220)
                    st.plotly_chart(fig, use_container_width=True)


# ════════════════════════════════════════════════════════
#  PAGE: ALERTS
# ════════════════════════════════════════════════════════

elif page == "🚨 Alerts":
    st.markdown("## 🚨 Alert Dashboard")

    col_title, col_btn = st.columns([4, 1])
    with col_btn:
        if st.button("🔄 Scan Region", use_container_width=True):
            with st.spinner("Checking..."):
                result = api_post("/alerts/check", params={"region": selected_region})
            if result:
                st.success(f"Done — {result['total_active']} active alert(s)")

    st.markdown("---")
    alerts = api_get("/alerts", params={"region": selected_region})
    if alerts:
        severity_order = {"critical": 0, "high": 1, "medium": 2, "low": 3}
        alerts.sort(key=lambda a: severity_order.get(a.get("severity", ""), 99))

        for alert in alerts:
            severity = alert.get("severity", "unknown")
            icon = {"critical": "🔴", "high": "🟠", "medium": "🟡", "low": "🟢"}.get(severity, "⚪")
            border = {"critical": "#f44336", "high": "#ff9800", "medium": "#ffeb3b", "low": "#4caf50"}.get(severity, "#666")

            st.markdown(
                f'<div style="border-left:4px solid {border};background:#1e1e2e;'
                f'padding:14px 18px;border-radius:0 8px 8px 0;margin-bottom:12px">'
                f'<strong>{icon} [{severity.upper()}] {alert["alert_type"]}</strong>'
                f'<span style="color:#888;float:right;font-size:0.8rem">{alert.get("created_at","")[:16]}</span>'
                f'<br><span style="color:#ccc;font-size:0.9rem">{alert["message"]}</span>'
                f'</div>', unsafe_allow_html=True,
            )
            if st.button(f"✅ Resolve", key=f"resolve_{alert['id']}"):
                api_post(f"/alerts/{alert['id']}/resolve")
                st.rerun()
    else:
        st.markdown(
            '<div style="text-align:center;padding:60px;color:#666">'
            '<p style="font-size:3rem">✅</p>'
            '<p style="font-size:1.1rem">No active alerts for this region</p>'
            '</div>', unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("#### 🗺️ Multi-Region Scan")
    if st.button("🔍 Scan All Regions", use_container_width=False):
        with st.spinner("Scanning all regions..."):
            result = api_post("/alerts/check-all")
        if result:
            cols = st.columns(len(result))
            for i, (region, data) in enumerate(result.items()):
                count = data.get("new_alerts", 0)
                with cols[i]:
                    if count > 0:
                        st.error(f"**{region.replace('_',' ').title()}**\n\n⚠️ {count} alert(s)")
                    else:
                        st.success(f"**{region.replace('_',' ').title()}**\n\n✅ Clear")


# ════════════════════════════════════════════════════════
#  PAGE: WEATHER DATA
# ════════════════════════════════════════════════════════

elif page == "🌦️ Weather":
    st.markdown(f"## 🌦️ Weather Data — {selected_region_name}")
    days = st.slider("Days of history", 7, 365, 30)
    weather = api_get(f"/data/weather/{selected_region}", params={"days": days})

    if weather:
        df = pd.DataFrame(weather)
        df["date"] = pd.to_datetime(df["date"])

        # Summary cards
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("🌡️ Avg Temp", f"{df['temperature_c'].mean():.1f} °C")
        c2.metric("🌧️ Total Rain", f"{df['rainfall_mm'].sum():.0f} mm")
        c3.metric("💧 Avg Humidity", f"{df['humidity_pct'].mean():.0f}%")
        c4.metric("💨 Avg Wind", f"{df['wind_speed_kmh'].mean():.1f} km/h")

        st.markdown("---")
        tab1, tab2, tab3 = st.tabs(["🌡️ Temperature", "🌧️ Rainfall", "💧 Humidity"])

        with tab1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["date"], y=df["temperature_c"], mode="lines",
                line=dict(color=COLORS["temp"], width=2),
                fill="tozeroy", fillcolor=COLORS["temp_fill"],
            ))
            chart_layout(fig, yaxis_title="Temperature (°C)", height=420)
            st.plotly_chart(fig, use_container_width=True)

        with tab2:
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=df["date"], y=df["rainfall_mm"],
                marker=dict(color=COLORS["rain"], cornerradius=2),
            ))
            chart_layout(fig, yaxis_title="Rainfall (mm)", height=420)
            st.plotly_chart(fig, use_container_width=True)

        with tab3:
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=df["date"], y=df["humidity_pct"], mode="lines",
                line=dict(color=COLORS["humidity"], width=2),
                fill="tozeroy", fillcolor="rgba(102,187,106,0.12)",
            ))
            chart_layout(fig, yaxis_title="Humidity (%)", height=420)
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("📋 Raw Data"):
            st.dataframe(df.style.format({
                "temperature_c": "{:.1f}", "humidity_pct": "{:.1f}",
                "rainfall_mm": "{:.1f}", "wind_speed_kmh": "{:.1f}",
            }), use_container_width=True, height=300)
    else:
        st.info("No weather data available for this region and date range.")


# ════════════════════════════════════════════════════════
#  PAGE: CROP DATA
# ════════════════════════════════════════════════════════

elif page == "🌾 Crops":
    st.markdown(f"## 🌾 Crop Data — {selected_region_name}")

    crops = api_get(f"/data/crops/{selected_region}")
    if crops:
        df = pd.DataFrame(crops)
        crop_list = sorted(df["crop"].unique().tolist())
        selected_crop = st.selectbox("Select crop", crop_list, format_func=str.title)

        crop_df = df[df["crop"] == selected_crop].copy()

        # Summary
        c1, c2, c3 = st.columns(3)
        c1.metric("📅 Years of Data", f"{crop_df['year'].nunique()}")
        c2.metric("📊 Avg Yield", f"{crop_df['yield_tons_per_ha'].mean():.2f} t/ha")
        c3.metric("📈 Best Year",
                  f"{crop_df.loc[crop_df['yield_tons_per_ha'].idxmax(), 'year']}"
                  f" ({crop_df['yield_tons_per_ha'].max():.2f} t/ha)")

        st.markdown("---")
        col1, col2 = st.columns(2)

        with col1:
            st.markdown(f"#### {selected_crop.title()} — Yield Trend")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=crop_df["year"], y=crop_df["yield_tons_per_ha"],
                mode="lines+markers",
                line=dict(color=COLORS["primary"], width=2.5),
                marker=dict(size=7, color=COLORS["primary"]),
                fill="tozeroy", fillcolor="rgba(108,99,255,0.08)",
            ))
            chart_layout(fig, yaxis_title="Yield (t/ha)", height=380)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Rainfall vs Yield")
            fig = px.scatter(
                crop_df, x="rainfall_mm", y="yield_tons_per_ha",
                color="year", size_max=12,
                labels={"rainfall_mm": "Rainfall (mm)", "yield_tons_per_ha": "Yield (t/ha)"},
                color_continuous_scale=[[0, "#1a237e"], [0.5, "#6C63FF"], [1, "#AB47BC"]],
            )
            chart_layout(fig, height=380)
            st.plotly_chart(fig, use_container_width=True)

        with st.expander("📋 Full Data Table"):
            st.dataframe(crop_df.style.format({
                "yield_tons_per_ha": "{:.2f}", "rainfall_mm": "{:.0f}", "avg_temp_c": "{:.1f}",
            }), use_container_width=True)
    else:
        st.info("No crop data available for this region.")
