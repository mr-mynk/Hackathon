"""Voice endpoints — speech-to-text and text-to-speech via Sarvam AI."""

from fastapi import APIRouter, UploadFile, File, Form
from fastapi.responses import Response

from services.voice import speech_to_text, text_to_speech

router = APIRouter(prefix="/voice", tags=["Voice"])


@router.post("/stt")
async def stt(
    audio: UploadFile = File(...),
    language: str = Form(default="en"),
):
    """
    Transcribe uploaded audio to text.
    Accepts WAV/MP3, max 2 minutes.

    Example (multipart form):
        POST /voice/stt
        audio=<file>  language=hi
    """
    audio_bytes = await audio.read()
    result = await speech_to_text(audio_bytes, language)
    return result


@router.post("/tts")
async def tts(
    text: str = Form(...),
    language: str = Form(default="en"),
    speaker: str = Form(default="anushka"),
):
    """
    Convert text to speech. Returns WAV audio bytes.

    Example (multipart form):
        POST /voice/tts
        text="Hello, how are you?"  language=en  speaker=anushka
    """
    result = await text_to_speech(text, language, speaker)
    if "error" in result:
        return result
    return Response(content=result["audio_bytes"], media_type="audio/wav")
