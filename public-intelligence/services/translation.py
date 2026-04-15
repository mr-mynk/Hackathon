"""
Sarvam AI translation service — supports all 22 scheduled Indian languages.

Pipeline for non-English queries:
  1. Translate user query → English (for RAG + ML processing)
  2. Process in English (LLM, predictions, alerts)
  3. Translate response → user's language

Calls the Sarvam REST API directly (no MCP dependency at runtime).
"""

import httpx

from config import SARVAM_API_KEY, SARVAM_API_BASE

# Bypass system proxy for direct Sarvam API calls
_no_proxy = httpx.AsyncClient(proxy=None, timeout=30)

# All 22 scheduled languages + English, keyed by short code
SUPPORTED_LANGUAGES = {
    "en":  {"sarvam_code": "en-IN",  "name": "English",    "native": "English"},
    "hi":  {"sarvam_code": "hi-IN",  "name": "Hindi",      "native": "हिन्दी"},
    "bn":  {"sarvam_code": "bn-IN",  "name": "Bengali",    "native": "বাংলা"},
    "te":  {"sarvam_code": "te-IN",  "name": "Telugu",     "native": "తెలుగు"},
    "mr":  {"sarvam_code": "mr-IN",  "name": "Marathi",    "native": "मराठी"},
    "ta":  {"sarvam_code": "ta-IN",  "name": "Tamil",      "native": "தமிழ்"},
    "gu":  {"sarvam_code": "gu-IN",  "name": "Gujarati",   "native": "ગુજરાતી"},
    "kn":  {"sarvam_code": "kn-IN",  "name": "Kannada",    "native": "ಕನ್ನಡ"},
    "ml":  {"sarvam_code": "ml-IN",  "name": "Malayalam",  "native": "മലയാളം"},
    "pa":  {"sarvam_code": "pa-IN",  "name": "Punjabi",    "native": "ਪੰਜਾਬੀ"},
    "od":  {"sarvam_code": "od-IN",  "name": "Odia",       "native": "ଓଡ଼ିଆ"},
    "as":  {"sarvam_code": "as-IN",  "name": "Assamese",   "native": "অসমীয়া"},
    "ur":  {"sarvam_code": "ur-IN",  "name": "Urdu",       "native": "اردو"},
    "sa":  {"sarvam_code": "sa-IN",  "name": "Sanskrit",   "native": "संस्कृतम्"},
    "sd":  {"sarvam_code": "sd-IN",  "name": "Sindhi",     "native": "سنڌي"},
    "ne":  {"sarvam_code": "ne-IN",  "name": "Nepali",     "native": "नेपाली"},
    "kok": {"sarvam_code": "kok-IN", "name": "Konkani",    "native": "कोंकणी"},
    "mai": {"sarvam_code": "mai-IN", "name": "Maithili",   "native": "मैथिली"},
    "doi": {"sarvam_code": "doi-IN", "name": "Dogri",      "native": "डोगरी"},
    "ks":  {"sarvam_code": "ks-IN",  "name": "Kashmiri",   "native": "कॉशुर"},
    "mni": {"sarvam_code": "mni-IN", "name": "Manipuri",   "native": "মৈতৈলোন্"},
    "brx": {"sarvam_code": "brx-IN", "name": "Bodo",       "native": "बड़ो"},
    "sat": {"sarvam_code": "sat-IN", "name": "Santali",    "native": "ᱥᱟᱱᱛᱟᱲᱤ"},
}


def get_sarvam_code(lang: str) -> str | None:
    """Resolve a short code like 'hi' or a Sarvam code like 'hi-IN' to the canonical Sarvam code."""
    if lang in SUPPORTED_LANGUAGES:
        return SUPPORTED_LANGUAGES[lang]["sarvam_code"]
    # Already a Sarvam code?
    for info in SUPPORTED_LANGUAGES.values():
        if info["sarvam_code"] == lang:
            return lang
    return None


def is_supported(lang: str) -> bool:
    return get_sarvam_code(lang) is not None


def list_languages() -> list[dict]:
    """Return all supported languages for API/UI consumption."""
    return [
        {"code": code, "sarvam_code": info["sarvam_code"],
         "name": info["name"], "native": info["native"]}
        for code, info in SUPPORTED_LANGUAGES.items()
    ]


async def translate_text(
    text: str,
    source_lang: str,
    target_lang: str,
    mode: str = "formal",
) -> str:
    """
    Translate text using Sarvam AI's translate API.
    Returns original text unchanged if translation is unavailable.
    """
    if not SARVAM_API_KEY:
        return text
    if not text or not text.strip():
        return text

    src_code = get_sarvam_code(source_lang)
    tgt_code = get_sarvam_code(target_lang)
    if not src_code or not tgt_code or src_code == tgt_code:
        return text

    # Sarvam has a 1000-char limit per call; chunk if needed
    chunks = _chunk_for_translation(text, max_len=950)
    translated_chunks = []

    try:
        for chunk in chunks:
            resp = await _no_proxy.post(
                f"{SARVAM_API_BASE}/translate",
                headers={
                    "API-Subscription-Key": SARVAM_API_KEY,
                    "Content-Type": "application/json",
                },
                json={
                    "input": chunk,
                    "source_language_code": src_code,
                    "target_language_code": tgt_code,
                    "mode": mode,
                    "model": "mayura:v1",
                    "enable_preprocessing": True,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            translated_chunks.append(data.get("translated_text", chunk))
    except Exception as e:
        print(f"Sarvam translation failed ({e}), returning original text")
        return text

    return "\n".join(translated_chunks)


async def detect_language(text: str) -> str | None:
    """
    Detect the language of input text via Sarvam API.
    Returns the short language code (e.g. 'hi') or None on failure.
    """
    if not SARVAM_API_KEY or not text or not text.strip():
        return None

    try:
        resp = await _no_proxy.post(
            f"{SARVAM_API_BASE}/language-detect",
            headers={
                "API-Subscription-Key": SARVAM_API_KEY,
                "Content-Type": "application/json",
            },
            json={"input": text[:500]},
        )
        resp.raise_for_status()
        data = resp.json()
        sarvam_code = data.get("language_code", "")
        for code, info in SUPPORTED_LANGUAGES.items():
            if info["sarvam_code"] == sarvam_code:
                return code
        return None
    except Exception:
        return None


def _chunk_for_translation(text: str, max_len: int = 950) -> list[str]:
    """Split text on paragraph boundaries to respect the API's per-call limit."""
    if len(text) <= max_len:
        return [text]

    chunks = []
    current = ""
    for para in text.split("\n"):
        if len(current) + len(para) + 1 > max_len:
            if current:
                chunks.append(current)
            current = para[:max_len]
        else:
            current = f"{current}\n{para}" if current else para
    if current:
        chunks.append(current)
    return chunks
