"""
LLM service — wraps OpenAI chat completions with Sarvam multilingual support.

For non-English queries the pipeline is:
  1. Sarvam translate: user language → English
  2. OpenAI LLM generates answer in English
  3. Sarvam translate: English → user language
This gives high-quality answers in all 22 Indian languages.
"""

import asyncio
from openai import OpenAI

from config import OPENAI_API_KEY, OPENAI_MODEL, LLM_BASE_URL

_client: OpenAI | None = None


def _get_client() -> OpenAI | None:
    global _client
    if _client is None and OPENAI_API_KEY:
        _client = OpenAI(api_key=OPENAI_API_KEY, base_url=LLM_BASE_URL)
    return _client


SYSTEM_PROMPT = """You are an AI Public Intelligence Analyst specializing in agriculture, 
disaster management, and public health in India. 

Your role:
- Provide clear, actionable insights based on data and domain knowledge
- Interpret weather forecasts, crop predictions, and risk assessments
- Explain technical information in simple language
- Recommend specific actions when risks are detected
- Always cite the data or knowledge source when possible

Response guidelines:
- Be concise but thorough
- Use bullet points for lists of recommendations
- Include severity levels when discussing risks
- Mention confidence levels for predictions
- If data is insufficient, say so clearly
"""


async def chat_completion(
    user_message: str,
    context: str = "",
    prediction_data: str = "",
    alert_data: str = "",
    language: str = "en",
) -> str:
    """
    Generate a response using RAG context + prediction data + alert info.
    Automatically translates to/from the user's language via Sarvam AI.
    """
    from services.translation import translate_text, is_supported

    # Step 1: translate query to English if needed
    query_for_llm = user_message
    needs_translation = language != "en" and is_supported(language)
    if needs_translation:
        query_for_llm = await translate_text(user_message, language, "en")

    # Step 2: generate English answer via OpenAI
    english_answer = _generate_english(query_for_llm, context, prediction_data, alert_data)

    # Step 3: translate answer back to the user's language
    if needs_translation:
        return await translate_text(english_answer, "en", language)

    return english_answer


def _generate_english(
    user_message: str,
    context: str,
    prediction_data: str,
    alert_data: str,
) -> str:
    """Core LLM call — always in English."""
    client = _get_client()
    if client is None:
        return (
            "LLM service unavailable (no OPENAI_API_KEY configured). "
            "Prediction and alert features still work — check /predictions and /alerts endpoints."
        )

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    augmented = ""
    if context:
        augmented += f"\n### Relevant Knowledge\n{context}\n"
    if prediction_data:
        augmented += f"\n### Current Predictions\n{prediction_data}\n"
    if alert_data:
        augmented += f"\n### Active Alerts\n{alert_data}\n"

    full_message = f"{augmented}\n\nUser Question: {user_message}"
    messages.append({"role": "user", "content": full_message})

    try:
        response = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=messages,
            temperature=0.3,
            max_tokens=1500,
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"LLM error: {e}"
