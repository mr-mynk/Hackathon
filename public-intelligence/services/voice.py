"""
Sarvam AI voice services — speech-to-text and text-to-speech.

STT: accepts raw audio bytes (any format), converts to WAV, returns transcribed text.
TTS: accepts text + language, returns WAV audio bytes.
Both support all 22 Indian languages.
"""

import base64
import io
import httpx
from pydub import AudioSegment

from config import SARVAM_API_KEY, SARVAM_API_BASE
from services.translation import get_sarvam_code

# Bypass system proxy for direct API calls
_no_proxy = httpx.AsyncClient(proxy=None, timeout=60)


def _headers():
    return {
        "API-Subscription-Key": SARVAM_API_KEY,
        "Content-Type": "application/json",
    }


def _convert_to_wav(audio_bytes: bytes) -> bytes:
    """
    Convert any audio format (WebM, OGG, MP4, MP3) to 16-bit PCM WAV.
    Browsers typically record in WebM/Opus which Sarvam doesn't accept.
    """
    try:
        audio = AudioSegment.from_file(io.BytesIO(audio_bytes))
        audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
        buf = io.BytesIO()
        audio.export(buf, format="wav")
        return buf.getvalue()
    except Exception:
        return audio_bytes


async def speech_to_text(audio_bytes: bytes, language: str = "en") -> dict:
    """
    Transcribe audio to text via Sarvam AI.
    Converts browser audio (WebM/OGG) to WAV, then uploads as multipart file.
    """
    if not SARVAM_API_KEY:
        return {"error": "SARVAM_API_KEY not configured"}

    sarvam_code = get_sarvam_code(language) or "en-IN"
    wav_bytes = _convert_to_wav(audio_bytes)

    try:
        # Sarvam STT expects multipart file upload, not base64 JSON
        resp = await _no_proxy.post(
            f"{SARVAM_API_BASE}/speech-to-text",
            headers={"API-Subscription-Key": SARVAM_API_KEY},
            files={"file": ("audio.wav", wav_bytes, "audio/wav")},
            data={
                "language_code": sarvam_code,
                "model": "saarika:v2.5",
            },
        )
        if resp.status_code != 200:
            detail = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else resp.text
            return {"error": f"Sarvam STT error ({resp.status_code}): {detail}"}
        data = resp.json()
        return {
            "transcript": data.get("transcript", ""),
            "language": language,
        }
    except Exception as e:
        return {"error": f"STT failed: {e}"}


async def text_to_speech(
    text: str,
    language: str = "en",
    speaker: str = "anushka",
    pace: float = 1.0,
) -> dict:
    """
    Convert text to speech via Sarvam AI.
    Returns {"audio_bytes": bytes, "content_type": "audio/wav"} or {"error": str}.
    """
    if not SARVAM_API_KEY:
        return {"error": "SARVAM_API_KEY not configured"}
    if not text or not text.strip():
        return {"error": "No text provided"}

    sarvam_code = get_sarvam_code(language) or "en-IN"
    chunks = _chunk_for_tts(text, max_len=480)
    all_audio = b""

    try:
        for chunk in chunks:
            resp = await _no_proxy.post(
                f"{SARVAM_API_BASE}/text-to-speech",
                headers=_headers(),
                json={
                    "inputs": [chunk],
                    "target_language_code": sarvam_code,
                    "speaker": speaker,
                    "pace": pace,
                    "enable_preprocessing": True,
                    "model": "bulbul:v2",
                },
            )
            if resp.status_code != 200:
                detail = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else resp.text
                return {"error": f"Sarvam TTS error ({resp.status_code}): {detail}"}
            data = resp.json()
            audios = data.get("audios", [])
            if audios:
                all_audio += base64.b64decode(audios[0])

        if not all_audio:
            return {"error": "No audio generated"}

        return {"audio_bytes": all_audio, "content_type": "audio/wav"}
    except Exception as e:
        return {"error": f"TTS failed: {e}"}


def _chunk_for_tts(text: str, max_len: int = 480) -> list[str]:
    """Split text into chunks for TTS, breaking at sentence boundaries."""
    if len(text) <= max_len:
        return [text]

    chunks = []
    current = ""
    for sentence in text.replace("\n", " ").split(". "):
        candidate = f"{current}. {sentence}" if current else sentence
        if len(candidate) > max_len:
            if current:
                chunks.append(current.strip())
            current = sentence[:max_len]
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks
