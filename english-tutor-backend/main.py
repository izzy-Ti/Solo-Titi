import asyncio
import json
import logging
import os
import re
from contextlib import asynccontextmanager
from typing import Any
from urllib.parse import quote

import edge_tts
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

logger = logging.getLogger("english_tutor")
logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite")
TTS_VOICE = os.getenv("TTS_VOICE", "en-US-AnaNeural")
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(10 * 1024 * 1024)))
MAX_HISTORY_ITEMS = 8  # Up to 4 user/assistant turn pairs.

FALLBACK_TUTOR_REPLY = "I didn't quite catch that, can you say it again?"

SYSTEM_INSTRUCTION = (
    "You are a friendly, patient English tutor for a beginner. Listen to what the user said. "
    "First, gently correct any major grammar or pronunciation mistake in 1 short sentence if needed, "
    "then respond naturally to keep the conversation going. Keep your entire reply under 35 words, "
    "use simple everyday vocabulary, and do not use emojis, markdown, or special symbols "
    "(because your text will be read aloud by TTS).\n\n"
    "Respond strictly as JSON matching this structure:\n"
    '{"user_transcript": "...", "tutor_reply": "..."}\n'
    'If the audio is empty, silent, noise-only, or unintelligible, set "user_transcript" to "" '
    f'and set "tutor_reply" to "{FALLBACK_TUTOR_REPLY}".'
)

TURN_PROMPT = (
    "Transcribe what the learner said in this audio clip into user_transcript, "
    "and write your spoken tutor response in tutor_reply."
)

# Gemini accepts video/3gpp for 3GP containers (including audio-only 3GP from Android MediaRecorder)
# while rejecting audio/3gpp on some endpoints. Map extensions and aliases to Gemini-supported MIME types.
EXTENSION_MIME_MAP: dict[str, str] = {
    ".3gp": "video/3gpp",
    ".3gpp": "video/3gpp",
    ".m4a": "audio/m4a",
    ".mp4": "audio/mp4",
    ".wav": "audio/wav",
    ".mp3": "audio/mp3",
    ".aac": "audio/aac",
    ".ogg": "audio/ogg",
    ".opus": "audio/opus",
    ".webm": "audio/webm",
    ".flac": "audio/flac",
}

CONTENT_TYPE_ALIASES: dict[str, str] = {
    "audio/3gpp": "video/3gpp",
    "audio/3gp": "video/3gpp",
    "video/3gpp": "video/3gpp",
    "audio/x-m4a": "audio/m4a",
    "audio/m4a": "audio/m4a",
    "audio/mp4": "audio/mp4",
    "video/mp4": "audio/mp4",
    "audio/x-wav": "audio/wav",
    "audio/wave": "audio/wav",
    "audio/wav": "audio/wav",
    "audio/mpeg": "audio/mpeg",
    "audio/mp3": "audio/mp3",
    "audio/x-aac": "audio/aac",
    "audio/aac": "audio/aac",
    "audio/ogg": "audio/ogg",
    "audio/opus": "audio/opus",
    "audio/webm": "audio/webm",
    "audio/flac": "audio/flac",
}

INAUDIBLE_MARKERS = {
    "",
    "...",
    "[inaudible]",
    "(inaudible)",
    "[silence]",
    "(silence)",
    "[no speech]",
    "(no speech)",
    "[unintelligible]",
    "(unintelligible)",
    "[music]",
    "[noise]",
    "<inaudible>",
    "<silence>",
}

_MARKDOWN_STRIP_RE = re.compile(r"[*_`#~]+")
_WHITESPACE_RE = re.compile(r"\s+")
_PUNCTUATION_TRANSLATION = str.maketrans(
    {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2026": "...",
    }
)
# Strip non-ASCII symbols/emojis outside basic Latin + common punctuation so TTS speaks cleanly.
_NON_TTS_CHAR_RE = re.compile(r"[^\x20-\x7E\u00C0-\u024F]")


class TutorTurnOutput(BaseModel):
    user_transcript: str = Field(
        description="Transcription of the user's speech, or empty string if silent/inaudible."
    )
    tutor_reply: str = Field(
        description="Friendly tutor reply under 35 words using plain text only."
    )


class _AppState:
    def __init__(self) -> None:
        self.genai_client: genai.Client | None = None
        self.fallback_mp3: bytes | None = None
        self.fallback_lock = asyncio.Lock()


state = _AppState()


def get_genai_client() -> genai.Client:
    """Return a shared Gemini client, initialized lazily so /health works without an API key."""
    if state.genai_client is None:
        api_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise HTTPException(
                status_code=500,
                detail="GEMINI_API_KEY is not configured on the server.",
            )
        state.genai_client = genai.Client(api_key=api_key)
    return state.genai_client


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        get_genai_client()
    try:
        yield
    finally:
        if state.genai_client is not None:
            try:
                await state.genai_client.aio.aclose()
            except Exception:
                logger.exception("Error closing Gemini async client")
            state.genai_client = None


app = FastAPI(
    title="English Voice Tutor Backend",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-User-Transcript", "X-Tutor-Reply"],
)


def resolve_audio_mime_type(
    filename: str | None,
    content_type: str | None,
    audio_bytes: bytes,
) -> str:
    """Determine a Gemini-compatible MIME type from content type, extension, or magic bytes."""
    normalized_ct = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_ct in CONTENT_TYPE_ALIASES:
        return CONTENT_TYPE_ALIASES[normalized_ct]

    if filename:
        _, ext = os.path.splitext(filename.lower())
        if ext in EXTENSION_MIME_MAP:
            return EXTENSION_MIME_MAP[ext]

    if normalized_ct.startswith(("audio/", "video/")):
        return normalized_ct

    # Fallback magic-byte sniffing when Android sends application/octet-stream without an extension.
    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return "audio/wav"
    if len(audio_bytes) >= 12 and audio_bytes[4:8] == b"ftyp":
        brand = audio_bytes[8:12].lower()
        if brand.startswith(b"3gp"):
            return "video/3gpp"
        if brand.startswith(b"m4a"):
            return "audio/m4a"
        return "audio/mp4"
    if audio_bytes.startswith(b"ID3") or (len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0):
        return "audio/mp3"
    if audio_bytes.startswith(b"OggS"):
        return "audio/ogg"
    if audio_bytes.startswith(b"fLaC"):
        return "audio/flac"

    return "audio/mp4"


def is_empty_audio(audio_bytes: bytes, mime_type: str) -> bool:
    """Detect zero-byte uploads and header-only WAV recordings with 0 PCM payload."""
    if not audio_bytes:
        return True
    if mime_type == "audio/wav" and len(audio_bytes) >= 44 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        # Check if all bytes after standard 44-byte header are empty or zero-length data chunk.
        pcm_payload = audio_bytes[44:]
        if len(pcm_payload) == 0:
            return True
    return False


def parse_history(raw_history: str | None) -> list[dict[str, str]]:
    """Parse and validate optional JSON conversation history, keeping the most recent turns."""
    if raw_history is None or not raw_history.strip():
        return []

    try:
        parsed: Any = json.loads(raw_history)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON in 'history' field.") from exc

    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail="'history' must be a JSON array of turns.")

    cleaned: list[dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            raise HTTPException(status_code=400, detail="Each history turn must be a JSON object.")
        role = str(item.get("role", "")).strip().lower()
        text = str(item.get("text", "")).strip()
        if role not in {"user", "assistant", "model"}:
            raise HTTPException(
                status_code=400,
                detail="Each history turn 'role' must be 'user' or 'assistant'.",
            )
        if text:
            cleaned.append(
                {
                    "role": "user" if role == "user" else "model",
                    "text": text,
                }
            )
    return cleaned[-MAX_HISTORY_ITEMS:]


def build_gemini_contents(
    history: list[dict[str, str]],
    audio_bytes: bytes,
    mime_type: str,
) -> list[types.Content]:
    """Assemble multi-turn conversation history followed by the current user audio turn."""
    contents: list[types.Content] = [
        types.Content(
            role=turn["role"],
            parts=[types.Part.from_text(text=turn["text"])],
        )
        for turn in history
    ]
    contents.append(
        types.Content(
            role="user",
            parts=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
                types.Part.from_text(text=TURN_PROMPT),
            ],
        )
    )
    return contents


def _strip_code_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_gemini_output(response: Any) -> TutorTurnOutput:
    """Extract structured TutorTurnOutput from Gemini response, falling back cleanly on empty output."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, TutorTurnOutput):
        return parsed
    if isinstance(parsed, dict):
        return TutorTurnOutput.model_validate(parsed)

    raw_text = getattr(response, "text", None) or ""
    cleaned_json = _strip_code_fences(raw_text)
    if not cleaned_json:
        return TutorTurnOutput(user_transcript="", tutor_reply=FALLBACK_TUTOR_REPLY)

    try:
        return TutorTurnOutput.model_validate_json(cleaned_json)
    except Exception:
        try:
            data = json.loads(cleaned_json)
            if isinstance(data, dict):
                return TutorTurnOutput(
                    user_transcript=str(data.get("user_transcript", "")),
                    tutor_reply=str(data.get("tutor_reply", "")) or FALLBACK_TUTOR_REPLY,
                )
        except Exception:
            pass

    logger.warning("Gemini returned non-JSON text; falling back safely.")
    return TutorTurnOutput(user_transcript="", tutor_reply=FALLBACK_TUTOR_REPLY)


def sanitize_for_tts(text: str) -> str:
    """Normalize text for clean TTS reading and remove accidental markdown or special symbols."""
    cleaned = text.translate(_PUNCTUATION_TRANSLATION)
    cleaned = _MARKDOWN_STRIP_RE.sub("", cleaned)
    cleaned = _NON_TTS_CHAR_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_turn_output(raw_output: TutorTurnOutput) -> tuple[str, str]:
    """Normalize transcripts and ensure empty/inaudible audio yields the friendly fallback reply."""
    transcript = _WHITESPACE_RE.sub(" ", raw_output.user_transcript or "").strip()
    if transcript.lower() in INAUDIBLE_MARKERS:
        return "", FALLBACK_TUTOR_REPLY

    reply = sanitize_for_tts(raw_output.tutor_reply or "")
    if not reply:
        return "", FALLBACK_TUTOR_REPLY

    return transcript, reply


async def synthesize_speech_mp3(text: str) -> bytes:
    """Synthesize speech into an in-memory MP3 buffer using Edge-TTS."""
    communicate = edge_tts.Communicate(text, TTS_VOICE)
    audio_buffer = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            audio_buffer.extend(chunk["data"])

    if not audio_buffer:
        raise HTTPException(status_code=502, detail="TTS engine returned empty audio.")
    return bytes(audio_buffer)


async def get_fallback_mp3() -> bytes:
    """Return cached fallback MP3 bytes, synthesizing lazily once on first need."""
    if state.fallback_mp3 is not None:
        return state.fallback_mp3

    async with state.fallback_lock:
        if state.fallback_mp3 is None:
            state.fallback_mp3 = await synthesize_speech_mp3(FALLBACK_TUTOR_REPLY)
        return state.fallback_mp3


def encode_header_value(value: str) -> str:
    """Percent-encode UTF-8 text into ASCII-safe HTTP header values."""
    return quote(value, safe="")


def build_audio_response(mp3_bytes: bytes, user_transcript: str, tutor_reply: str) -> Response:
    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={
            "X-User-Transcript": encode_header_value(user_transcript),
            "X-Tutor-Reply": encode_header_value(tutor_reply),
            "Cache-Control": "no-store",
        },
    )


@app.get("/health")
async def health() -> dict[str, str]:
    """Health check endpoint for Render and keep-alive monitors."""
    return {"status": "ok"}


@app.post("/talk")
async def talk(
    audio: UploadFile = File(...),
    history: str | None = Form(default=None),
) -> Response:
    """Transcribe learner audio, generate a beginner-friendly tutor reply, and return MP3 audio."""
    parsed_history = parse_history(history)

    try:
        audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    finally:
        await audio.close()

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file exceeds maximum allowed size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB.",
        )

    mime_type = resolve_audio_mime_type(audio.filename, audio.content_type, audio_bytes)

    if is_empty_audio(audio_bytes, mime_type):
        try:
            fallback_mp3 = await get_fallback_mp3()
        except HTTPException:
            raise
        except Exception as exc:
            logger.exception("Edge-TTS failed generating fallback audio")
            raise HTTPException(status_code=502, detail="Text-to-speech synthesis failed.") from exc
        return build_audio_response(fallback_mp3, "", FALLBACK_TUTOR_REPLY)

    client = get_genai_client()
    contents = build_gemini_contents(parsed_history, audio_bytes, mime_type)

    try:
        gemini_response = await client.aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                response_mime_type="application/json",
                response_schema=TutorTurnOutput,
                temperature=0.4,
            ),
        )
    except genai_errors.APIError as exc:
        logger.exception("Gemini API error during /talk (mime_type=%s)", mime_type)
        raise HTTPException(status_code=502, detail="Speech analysis service failed.") from exc
    except Exception as exc:
        logger.exception("Unexpected Gemini error during /talk")
        raise HTTPException(status_code=502, detail="Speech analysis service unavailable.") from exc

    raw_output = parse_gemini_output(gemini_response)
    user_transcript, tutor_reply = normalize_turn_output(raw_output)

    try:
        if tutor_reply == FALLBACK_TUTOR_REPLY and not user_transcript:
            mp3_bytes = await get_fallback_mp3()
        else:
            mp3_bytes = await synthesize_speech_mp3(tutor_reply)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Edge-TTS synthesis failed")
        raise HTTPException(status_code=502, detail="Text-to-speech synthesis failed.") from exc

    return build_audio_response(mp3_bytes, user_transcript, tutor_reply)
