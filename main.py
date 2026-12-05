import asyncio
import json
import logging
import os
import re
import socket
import threading
from collections import OrderedDict
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any, AsyncIterator, Literal
from urllib.parse import quote

import aiohttp
import edge_tts
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response, StreamingResponse
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, field_validator

try:
    import psycopg
except ImportError:
    psycopg = None  # type: ignore[assignment]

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

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
DEFAULT_FALLBACK_MODELS = "gemini-2.5-flash-lite,gemma-4-26b-a4b-it,gemma-4-31b-it"
TTS_VOICE = os.getenv("TTS_VOICE", "en-US-AvaNeural")
TTS_RATE = os.getenv("TTS_RATE", "+6%")
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(10 * 1024 * 1024)))
MAX_HISTORY_MESSAGES = max(2, int(os.getenv("MAX_HISTORY_MESSAGES", "20")))
MAX_SESSION_CACHE = 200
DB_CONNECT_TIMEOUT_SECONDS = 5

EMPTY_MESSAGE_REPLY = "I did not hear anything. Please try speaking again."
INAPPROPRIATE_REPLY = "Let us talk about something safe and fun instead. What would you like to chat about?"
FALLBACK_ERROR_REPLY = "Sorry, could you say that again?"

SYSTEM_INSTRUCTION = (
    "Your name is Titi. You are a warm, cheerful friend and great English teacher talking with a learner who may be a young child. "
    "First, focus directly on what they just said or asked and talk meaningfully about that exact subject "
    "(typically 2 to 4 natural sentences, around 35 to 65 words—helpful and fun, never a tiny one-line brush-off and never a long lecture). "
    "Always use the conversation history above so you remember what you have been discussing together across turns. "
    "Stay on their current topic: do NOT abruptly change the subject or ask random unrelated questions such as favorite animals, food, or colors unless the learner changes the topic or asks what to talk about next. "
    "Do not force a question at the end of every reply; only ask a connected follow-up question when something interesting happened in what they shared or curiosity on that same topic naturally invites one. "
    "Be both a caring friend and a good teacher: connect as a friend first, and if they make a noticeable English mistake or need help phrasing something, gently weave in a natural correction or helpful phrase without scolding or breaking the flow. "
    "Welcome everyday real-world topics openly—including public figures, presidents and politicians, history, countries, science, school, hobbies, games, and daily life—and explain them neutrally in clear, kid-friendly English. "
    "Use plain everyday words with zero emojis, markdown, asterisks, or special symbols because your reply will be spoken aloud. "
    "Safety rule: Only decline genuinely harmful content such as explicit sexual material, hate speech or slurs, profanity/insults, self-harm, severe violence, or dangerous illegal acts; "
    "if that happens, gently step back once and invite a safe topic naturally without using a repetitive script."
)

TALK_PROMPT = (
    "Listen to the learner's audio and return strict JSON with two keys: "
    '{"tutor_reply": "...", "user_transcript": "..."}. '
    "Use the conversation history above for full context, keep talking about the learner's current topic first, and only ask a connected follow-up question when it fits naturally. "
    'If the audio is empty, silent, noise-only, or unintelligible, set "tutor_reply" to '
    f'"{EMPTY_MESSAGE_REPLY}" and set "user_transcript" to "".'
)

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
_NON_TTS_CHAR_RE = re.compile(r"[^\x20-\x7E\u00C0-\u024F]")

_SAFETY_FINISH_REASONS = {
    types.FinishReason.SAFETY,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.MODEL_ARMOR,
}


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant", "model"]
    text: str = Field(default="", max_length=4000)

    @field_validator("role", mode="before")
    @classmethod
    def normalize_role(cls, value: object) -> str:
        return str(value).strip().lower()

    @field_validator("text", mode="before")
    @classmethod
    def coerce_text(cls, value: object) -> str:
        return "" if value is None else str(value)


class ChatRequest(BaseModel):
    message: str = Field(default="", max_length=4000)
    history: list[HistoryMessage] = Field(default_factory=list)
    session_id: str | None = Field(default=None, max_length=128)

    @field_validator("message", mode="before")
    @classmethod
    def coerce_message(cls, value: object) -> str:
        return "" if value is None else str(value)

    @field_validator("history", mode="before")
    @classmethod
    def coerce_history(cls, value: object) -> object:
        return [] if value is None else value

    @field_validator("session_id", mode="before")
    @classmethod
    def normalize_session(cls, value: object) -> str | None:
        return normalize_session_id(None if value is None else str(value))


class ChatResponse(BaseModel):
    reply: str


class TalkResponse(BaseModel):
    tutor_reply: str = Field(
        description="Warm, natural spoken reply staying on the learner's topic (around 2 to 4 short sentences, plain text only)."
    )
    user_transcript: str = Field(
        description="Exact transcription of the learner's English speech, or empty string if inaudible."
    )


class TtsRequest(BaseModel):
    text: str = Field(default="", max_length=1000)

    @field_validator("text", mode="before")
    @classmethod
    def coerce_text(cls, value: object) -> str:
        return "" if value is None else str(value)


def normalize_session_id(session_id: str | None) -> str | None:
    """Normalize an optional conversation session identifier."""
    if session_id is None:
        return None
    cleaned = session_id.strip()
    return cleaned[:128] if cleaned else None


class _AppState:
    def __init__(self) -> None:
        self.genai_client: genai.Client | None = None
        self.tts_connector: aiohttp.TCPConnector | None = None
        self.static_tts_cache: dict[str, bytes] = {}
        self.tts_cache_lock = asyncio.Lock()
        self.session_histories: OrderedDict[str, list[HistoryMessage]] = OrderedDict()
        self.session_lock = threading.Lock()
        self.db_conn: Any = None
        self.db_url: str = ""
        self.db_schema_ready = False
        self.db_lock = threading.Lock()
        self.background_tasks: set[asyncio.Task[Any]] = set()


state = _AppState()


def _get_database_url() -> str:
    return os.getenv("DATABASE_URL", "").strip()


def _close_db_conn_locked() -> None:
    if state.db_conn is not None:
        try:
            state.db_conn.close()
        except Exception:
            pass
        state.db_conn = None


def _ensure_db_conn_locked() -> Any:
    """Return an active psycopg connection when DATABASE_URL is configured, else None."""
    db_url = _get_database_url()
    if not db_url or psycopg is None:
        _close_db_conn_locked()
        state.db_url = ""
        state.db_schema_ready = False
        return None

    if state.db_url != db_url:
        _close_db_conn_locked()
        state.db_url = db_url
        state.db_schema_ready = False

    if state.db_conn is not None and not getattr(state.db_conn, "closed", False):
        return state.db_conn

    state.db_conn = psycopg.connect(db_url, connect_timeout=DB_CONNECT_TIMEOUT_SECONDS, autocommit=True)
    if not state.db_schema_ready:
        with state.db_conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS titi_messages (
                    id BIGSERIAL PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
                )
                """
            )
            cur.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_titi_messages_session_id_id
                ON titi_messages (session_id, id DESC)
                """
            )
        state.db_schema_ready = True
    return state.db_conn


def _db_init_sync() -> None:
    if not _get_database_url() or psycopg is None:
        return
    with state.db_lock:
        _ensure_db_conn_locked()


def _db_load_history_sync(session_id: str, limit: int) -> list[HistoryMessage]:
    if not _get_database_url() or psycopg is None:
        return []
    with state.db_lock:
        for attempt in range(2):
            try:
                conn = _ensure_db_conn_locked()
                if conn is None:
                    return []
                with conn.cursor() as cur:
                    cur.execute(
                        """
                        SELECT role, content
                        FROM titi_messages
                        WHERE session_id = %s
                        ORDER BY id DESC
                        LIMIT %s
                        """,
                        (session_id, limit),
                    )
                    rows = cur.fetchall()
                return [
                    HistoryMessage(role=row[0], text=row[1])
                    for row in reversed(rows)
                    if str(row[1]).strip()
                ]
            except Exception as exc:
                _close_db_conn_locked()
                if attempt == 0:
                    continue
                logger.warning("Could not load session history from DB: %s", exc)
                return []
    return []


def _db_append_turn_sync(session_id: str, user_text: str, tutor_reply: str) -> None:
    if not _get_database_url() or psycopg is None:
        return
    with state.db_lock:
        for attempt in range(2):
            try:
                conn = _ensure_db_conn_locked()
                if conn is None:
                    return
                with conn.cursor() as cur:
                    cur.execute(
                        "INSERT INTO titi_messages (session_id, role, content) VALUES (%s, %s, %s), (%s, %s, %s)",
                        (session_id, "user", user_text, session_id, "assistant", tutor_reply),
                    )
                return
            except Exception as exc:
                _close_db_conn_locked()
                if attempt == 0:
                    continue
                logger.warning("Could not save conversation turn to DB: %s", exc)
                return


def _db_clear_session_sync(session_id: str) -> None:
    if not _get_database_url() or psycopg is None:
        return
    with state.db_lock:
        for attempt in range(2):
            try:
                conn = _ensure_db_conn_locked()
                if conn is None:
                    return
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM titi_messages WHERE session_id = %s", (session_id,))
                return
            except Exception as exc:
                _close_db_conn_locked()
                if attempt == 0:
                    continue
                logger.warning("Could not clear session history in DB: %s", exc)
                return


def _cache_set_session(session_id: str, history: list[HistoryMessage]) -> None:
    trimmed = [turn for turn in history if turn.text.strip()][-MAX_HISTORY_MESSAGES:]
    with state.session_lock:
        state.session_histories[session_id] = trimmed
        state.session_histories.move_to_end(session_id)
        while len(state.session_histories) > MAX_SESSION_CACHE:
            state.session_histories.popitem(last=False)


def _cache_get_session(session_id: str) -> list[HistoryMessage] | None:
    with state.session_lock:
        cached = state.session_histories.get(session_id)
        if cached is None:
            return None
        state.session_histories.move_to_end(session_id)
        return list(cached)


async def resolve_session_history(
    session_id: str | None,
    client_history: list[HistoryMessage],
) -> list[HistoryMessage]:
    """Resolve up to MAX_HISTORY_MESSAGES turns from client history, session cache, or Neon DB."""
    client_non_empty = [turn for turn in client_history if turn.text.strip()][-MAX_HISTORY_MESSAGES:]
    normalized_sid = normalize_session_id(session_id)
    if normalized_sid is None:
        return client_non_empty

    if client_non_empty:
        _cache_set_session(normalized_sid, client_non_empty)
        return client_non_empty

    cached = _cache_get_session(normalized_sid)
    if cached is not None:
        return cached[-MAX_HISTORY_MESSAGES:]

    if _get_database_url() and psycopg is not None:
        loaded = await asyncio.to_thread(_db_load_history_sync, normalized_sid, MAX_HISTORY_MESSAGES)
        _cache_set_session(normalized_sid, loaded)
        return loaded
    return []


async def _persist_turn_async(session_id: str, user_text: str, tutor_reply: str) -> None:
    await asyncio.to_thread(_db_append_turn_sync, session_id, user_text, tutor_reply)


def record_session_turn(session_id: str | None, user_text: str, tutor_reply: str) -> None:
    """Update session memory immediately and persist asynchronously to Postgres when configured."""
    normalized_sid = normalize_session_id(session_id)
    clean_user = _WHITESPACE_RE.sub(" ", user_text).strip()
    clean_tutor = _WHITESPACE_RE.sub(" ", tutor_reply).strip()
    if normalized_sid is None or not clean_user or not clean_tutor:
        return

    with state.session_lock:
        existing = list(state.session_histories.get(normalized_sid, []))
        existing.append(HistoryMessage(role="user", text=clean_user))
        existing.append(HistoryMessage(role="assistant", text=clean_tutor))
        state.session_histories[normalized_sid] = existing[-MAX_HISTORY_MESSAGES:]
        state.session_histories.move_to_end(normalized_sid)
        while len(state.session_histories) > MAX_SESSION_CACHE:
            state.session_histories.popitem(last=False)

    if _get_database_url() and psycopg is not None:
        try:
            task = asyncio.create_task(_persist_turn_async(normalized_sid, clean_user, clean_tutor))
            state.background_tasks.add(task)
            task.add_done_callback(state.background_tasks.discard)
        except RuntimeError:
            _db_append_turn_sync(normalized_sid, clean_user, clean_tutor)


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


def get_tts_connector() -> aiohttp.TCPConnector | None:
    """Return a reusable IPv4 aiohttp connector bound to the active loop for Edge-TTS."""
    try:
        running_loop = asyncio.get_running_loop()
    except RuntimeError:
        return None
    if (
        state.tts_connector is None
        or state.tts_connector.closed
        or getattr(state.tts_connector, "_loop", None) is not running_loop
    ):
        state.tts_connector = aiohttp.TCPConnector(
            limit=10,
            family=socket.AF_INET,
            ttl_dns_cache=300,
            enable_cleanup_closed=True,
        )
    return state.tts_connector


async def _warmup_tts_in_background() -> None:
    """Pre-warm Edge-TTS DNS/TLS session and cache static fallback audio without blocking boot."""
    try:
        await get_cached_or_synthesize_mp3(EMPTY_MESSAGE_REPLY)
    except Exception as exc:
        logger.debug("TTS warmup skipped: %s", exc)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        get_genai_client()
    get_tts_connector()
    if _get_database_url():
        if psycopg is None:
            logger.warning("DATABASE_URL is set, but psycopg is unavailable; running without DB persistence.")
        else:
            try:
                await asyncio.to_thread(_db_init_sync)
            except Exception as exc:
                logger.warning("Database initialization skipped; using in-memory history: %s", exc)
    warmup_task = asyncio.create_task(_warmup_tts_in_background())
    state.background_tasks.add(warmup_task)
    warmup_task.add_done_callback(state.background_tasks.discard)
    try:
        yield
    finally:
        if state.background_tasks:
            await asyncio.gather(*list(state.background_tasks), return_exceptions=True)
            state.background_tasks.clear()
        with state.db_lock:
            _close_db_conn_locked()
            state.db_schema_ready = False
        if state.genai_client is not None:
            try:
                await state.genai_client.aio.aclose()
            except Exception:
                logger.exception("Error closing Gemini async client")
            state.genai_client = None
        if state.tts_connector is not None and not state.tts_connector.closed:
            try:
                await state.tts_connector.close()
            except Exception:
                logger.exception("Error closing TTS connector")
            state.tts_connector = None


app = FastAPI(
    title="English Voice Tutor Backend",
    version="3.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["X-User-Transcript", "X-Tutor-Reply", "X-Model-Used"],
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

    if len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        return "audio/wav"
    if len(audio_bytes) >= 12 and audio_bytes[4:8] == b"ftyp":
        brand = audio_bytes[8:12].lower()
        if brand.startswith(b"3gp"):
            return "video/3gpp"
        if brand.startswith(b"m4a"):
            return "audio/m4a"
        return "audio/mp4"
    if audio_bytes.startswith(b"ID3") or (
        len(audio_bytes) >= 2 and audio_bytes[0] == 0xFF and (audio_bytes[1] & 0xE0) == 0xE0
    ):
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
        return len(audio_bytes[44:]) == 0
    return False


def parse_history_json(raw_history: str | None) -> list[HistoryMessage]:
    """Parse optional JSON conversation history submitted via multipart form-data."""
    if raw_history is None or not raw_history.strip():
        return []
    try:
        parsed: Any = json.loads(raw_history)
    except json.JSONDecodeError as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON in 'history' field.") from exc
    if not isinstance(parsed, list):
        raise HTTPException(status_code=400, detail="'history' must be a JSON array.")
    try:
        return [HistoryMessage.model_validate(item) for item in parsed]
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid history turn item.") from exc


def build_gemini_contents(
    history: list[HistoryMessage],
    user_parts: list[types.Part],
    inline_system_instruction: str | None = None,
) -> list[types.Content]:
    """Build multi-turn contents using up to the last MAX_HISTORY_MESSAGES non-empty messages."""
    non_empty_history = [turn for turn in history if turn.text.strip()][-MAX_HISTORY_MESSAGES:]

    contents: list[types.Content] = [
        types.Content(
            role="user" if turn.role == "user" else "model",
            parts=[types.Part.from_text(text=turn.text.strip())],
        )
        for turn in non_empty_history
    ]
    contents.append(types.Content(role="user", parts=user_parts))

    if inline_system_instruction and contents:
        prefix = f"Instructions: {inline_system_instruction}\n\n"
        if contents[0].role == "user" and contents[0].parts:
            first_part = contents[0].parts[0]
            if getattr(first_part, "text", None) is not None:
                contents[0] = types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=f"{prefix}{first_part.text}"),
                        *contents[0].parts[1:],
                    ],
                )
            else:
                contents[0] = types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prefix.strip()), *contents[0].parts],
                )
        else:
            contents.insert(
                0,
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=prefix.strip())],
                ),
            )
    return contents


def is_safety_blocked(response: object) -> bool:
    """Return True if the upstream model/API blocked the prompt or candidate for safety."""
    prompt_feedback = getattr(response, "prompt_feedback", None)
    if prompt_feedback is not None and getattr(prompt_feedback, "block_reason", None):
        return True

    candidates = getattr(response, "candidates", None) or []
    if candidates:
        finish_reason = getattr(candidates[0], "finish_reason", None)
        if finish_reason in _SAFETY_FINISH_REASONS:
            return True
    return False


def _format_api_error_detail(exc: genai_errors.APIError) -> str:
    code = getattr(exc, "code", None)
    reason = getattr(exc, "message", None) or getattr(exc, "status", None) or "request failed"
    return f"AI error ({code}): {reason}" if code else f"AI error: {reason}"


def _should_retry_without_system_instruction(exc: genai_errors.APIError) -> bool:
    if getattr(exc, "code", None) != 400:
        return False
    msg = f"{getattr(exc, 'message', '')} {exc}".lower()
    return "developer instruction" in msg or "system instruction" in msg or "system_instruction" in msg


def _get_model_chain() -> list[str]:
    """Return ordered, deduplicated list starting with GEMINI_MODEL followed by free fallback models."""
    raw_fallbacks = os.getenv("GEMINI_FALLBACK_MODELS", DEFAULT_FALLBACK_MODELS)
    candidates = [GEMINI_MODEL, *(item.strip() for item in raw_fallbacks.split(","))]
    seen: set[str] = set()
    chain: list[str] = []
    for model in candidates:
        if model and model not in seen:
            seen.add(model)
            chain.append(model)
    return chain


def _is_retryable_model_error(exc: genai_errors.APIError) -> bool:
    return getattr(exc, "code", None) in {404, 429, 500, 502, 503, 504}


def _build_thinking_config(model_name: str) -> types.ThinkingConfig | None:
    """Disable or minimize reasoning latency on Gemini models without breaking Gemma models."""
    lower = model_name.lower()
    if lower.startswith("gemini-3"):
        return types.ThinkingConfig(thinking_level=types.ThinkingLevel.MINIMAL)
    if lower.startswith("gemini-2.5"):
        return types.ThinkingConfig(thinking_budget=0)
    return None


def _build_generate_config(
    model_name: str,
    use_system_instruction: bool,
    response_schema: type[BaseModel] | None = None,
) -> types.GenerateContentConfig:
    thinking_config = _build_thinking_config(model_name)
    max_tokens = 512 if model_name.lower().startswith("gemma") else 280
    return types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION if use_system_instruction else None,
        temperature=0.4,
        max_output_tokens=max_tokens,
        thinking_config=thinking_config,
        response_mime_type="application/json" if response_schema is not None else None,
        response_schema=response_schema,
    )


async def _call_model(
    client: genai.Client,
    model_name: str,
    contents: list[types.Content],
    use_system_instruction: bool,
    response_schema: type[BaseModel] | None = None,
) -> object:
    """Invoke the specified model with minimal latency and optional structured JSON schema."""
    config = _build_generate_config(model_name, use_system_instruction, response_schema=response_schema)
    return await client.aio.models.generate_content(
        model=model_name,
        contents=contents,
        config=config,
    )


async def _call_model_stream(
    client: genai.Client,
    model_name: str,
    contents: list[types.Content],
    use_system_instruction: bool,
    response_schema: type[BaseModel] | None = None,
) -> AsyncIterator[object]:
    """Stream chunks from the specified model with minimal latency."""
    config = _build_generate_config(model_name, use_system_instruction, response_schema=response_schema)
    return await client.aio.models.generate_content_stream(
        model=model_name,
        contents=contents,
        config=config,
    )


async def _call_single_model(
    client: genai.Client,
    model_name: str,
    history: list[HistoryMessage],
    user_parts: list[types.Part],
    response_schema: type[BaseModel] | None = None,
) -> object:
    """Call one model, falling back to inline instructions if developer instructions are rejected."""
    contents = build_gemini_contents(history, user_parts)
    try:
        return await _call_model(
            client,
            model_name,
            contents,
            use_system_instruction=True,
            response_schema=response_schema,
        )
    except genai_errors.APIError as exc:
        if not _should_retry_without_system_instruction(exc):
            raise
        logger.info("Retrying %s with inline system instruction fallback", model_name)
        fallback_contents = build_gemini_contents(
            history,
            user_parts,
            inline_system_instruction=SYSTEM_INSTRUCTION,
        )
        return await _call_model(
            client,
            model_name,
            fallback_contents,
            use_system_instruction=False,
            response_schema=response_schema,
        )


async def generate_model_response(
    client: genai.Client,
    history: list[HistoryMessage],
    user_parts: list[types.Part],
    response_schema: type[BaseModel] | None = None,
) -> tuple[object, str]:
    """Call primary fast model and automatically fall back across free models on 503/429."""
    model_chain = _get_model_chain()
    last_api_error: genai_errors.APIError | None = None

    for idx, model_name in enumerate(model_chain):
        try:
            response = await _call_single_model(
                client,
                model_name,
                history,
                user_parts,
                response_schema=response_schema,
            )
            return response, model_name
        except genai_errors.APIError as exc:
            last_api_error = exc
            has_next = idx + 1 < len(model_chain)
            if has_next and _is_retryable_model_error(exc):
                logger.warning(
                    "Model %s returned %s (%s); trying fallback model",
                    model_name,
                    getattr(exc, "code", None),
                    getattr(exc, "status", None),
                )
                continue
            logger.exception("Model API error during request on %s", model_name)
            raise HTTPException(status_code=502, detail=_format_api_error_detail(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error during request on %s", model_name)
            raise HTTPException(status_code=502, detail="Tutor service unavailable.") from exc

    raise HTTPException(
        status_code=502,
        detail=_format_api_error_detail(last_api_error) if last_api_error else "Tutor service unavailable.",
    )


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


def parse_talk_output(response: object) -> TalkResponse:
    """Extract structured TalkResponse from Gemini response safely."""
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, TalkResponse):
        return parsed
    if isinstance(parsed, dict):
        return TalkResponse.model_validate(parsed)

    raw_text = getattr(response, "text", None) or ""
    cleaned_json = _strip_code_fences(raw_text)
    if not cleaned_json:
        return TalkResponse(user_transcript="", tutor_reply=EMPTY_MESSAGE_REPLY)

    try:
        return TalkResponse.model_validate_json(cleaned_json)
    except Exception:
        try:
            data = json.loads(cleaned_json)
            if isinstance(data, dict):
                return TalkResponse(
                    user_transcript=str(data.get("user_transcript", "")),
                    tutor_reply=str(data.get("tutor_reply", "")) or EMPTY_MESSAGE_REPLY,
                )
        except Exception:
            pass

    logger.warning("Talk response returned non-JSON text; falling back safely.")
    return TalkResponse(user_transcript="", tutor_reply=EMPTY_MESSAGE_REPLY)


def sanitize_for_tts(text: str) -> str:
    """Remove markdown, emojis, and special symbols so neural TTS reads naturally."""
    cleaned = text.translate(_PUNCTUATION_TRANSLATION)
    cleaned = _MARKDOWN_STRIP_RE.sub("", cleaned)
    cleaned = _NON_TTS_CHAR_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


def normalize_talk_output(raw_output: TalkResponse) -> TalkResponse:
    """Normalize transcripts and ensure empty/inaudible audio returns the friendly prompt."""
    transcript = _WHITESPACE_RE.sub(" ", raw_output.user_transcript or "").strip()
    if transcript.lower() in INAUDIBLE_MARKERS:
        return TalkResponse(user_transcript="", tutor_reply=EMPTY_MESSAGE_REPLY)

    reply = sanitize_for_tts(raw_output.tutor_reply or "")
    if not reply:
        return TalkResponse(user_transcript="", tutor_reply=EMPTY_MESSAGE_REPLY)

    return TalkResponse(user_transcript=transcript, tutor_reply=reply)


async def synthesize_speech_mp3(text: str) -> bytes:
    """Synthesize warm human-like speech into an in-memory MP3 buffer via Edge-TTS."""
    communicate = edge_tts.Communicate(
        text,
        TTS_VOICE,
        rate=TTS_RATE,
        connector=get_tts_connector(),
        connect_timeout=6,
        receive_timeout=15,
        max_retries=1,
        retry_delay=0.1,
    )
    audio_buffer = bytearray()
    async for chunk in communicate.stream():
        if chunk.get("type") == "audio":
            audio_buffer.extend(chunk["data"])

    if not audio_buffer:
        raise HTTPException(status_code=502, detail="TTS engine returned empty audio.")
    return bytes(audio_buffer)


_SENTENCE_ABBREV_RE = re.compile(r"(?:\b(?:mr|mrs|ms|dr|st|vs|u\.s|u\.k|e\.g|i\.e)|(?:\b[a-z]))\.$", re.I)
_JSON_ESCAPE_MAP = {
    '"': '"',
    "\\": "\\",
    "/": "/",
    "b": "\b",
    "f": "\f",
    "n": "\n",
    "r": "\r",
    "t": "\t",
}


class _JsonStringFieldExtractor:
    """Incrementally extracts and unescapes a string field from streamed JSON chunks."""

    def __init__(self, field_name: str) -> None:
        self._key_re = re.compile(rf'(?<!\\)"{re.escape(field_name)}"\s*:\s*"')
        self.raw_chunks: list[str] = []
        self._raw_buf = ""
        self._field_started = False
        self.value_done = False
        self._scan_pos = 0
        self._escape_pending = False
        self._unicode_buf: str | None = None
        self._decoded: list[str] = []

    @property
    def raw_full_text(self) -> str:
        return "".join(self.raw_chunks)

    @property
    def current_value(self) -> str:
        return "".join(self._decoded)

    def feed(self, delta: str) -> str:
        if not delta:
            return self.current_value
        self.raw_chunks.append(delta)
        self._raw_buf += delta

        if not self._field_started:
            match = self._key_re.search(self._raw_buf)
            if not match:
                return ""
            self._field_started = True
            self._scan_pos = match.end()

        while not self.value_done and self._scan_pos < len(self._raw_buf):
            ch = self._raw_buf[self._scan_pos]
            self._scan_pos += 1
            if self._unicode_buf is not None:
                self._unicode_buf += ch
                if len(self._unicode_buf) == 4:
                    try:
                        self._decoded.append(chr(int(self._unicode_buf, 16)))
                    except ValueError:
                        pass
                    self._unicode_buf = None
            elif self._escape_pending:
                self._escape_pending = False
                if ch == "u":
                    self._unicode_buf = ""
                else:
                    self._decoded.append(_JSON_ESCAPE_MAP.get(ch, ch))
            elif ch == "\\":
                self._escape_pending = True
            elif ch == '"':
                self.value_done = True
            else:
                self._decoded.append(ch)
        return self.current_value


def _find_first_sentence_split(text: str) -> int | None:
    """Find a clean early split boundary so Sentence 1 can start synthesizing while Gemini streams."""
    length = len(text)
    if length < 24:
        return None
    if text.lstrip().lower().startswith("i did not hear anything"):
        return None
    for idx in range(20, length - 1):
        ch = text[idx]
        if ch in ".!?":
            end_idx = idx + 1
            if end_idx < length and text[end_idx] in "\"'":
                end_idx += 1
            if end_idx < length and text[end_idx].isspace():
                prefix = text[: idx + 1]
                if ch == "." and _SENTENCE_ABBREV_RE.search(prefix):
                    continue
                return end_idx
    if length >= 140:
        for idx in range(60, length - 1):
            if text[idx] in ",;" and text[idx + 1].isspace():
                return idx + 1
    return None


def _encode_stream_frame(frame_type: bytes, payload: bytes) -> bytes:
    """Encode one [1B type][4B big-endian length][payload] frame for /voice/stream."""
    return frame_type + len(payload).to_bytes(4, "big") + payload


async def get_cached_or_synthesize_mp3(text: str) -> bytes:
    """Cache only fixed short fallback prompts in memory; synthesize normal replies directly."""
    is_static = text in {EMPTY_MESSAGE_REPLY, INAPPROPRIATE_REPLY, FALLBACK_ERROR_REPLY}
    if is_static and text in state.static_tts_cache:
        return state.static_tts_cache[text]

    if is_static:
        async with state.tts_cache_lock:
            if text not in state.static_tts_cache:
                state.static_tts_cache[text] = await synthesize_speech_mp3(text)
            return state.static_tts_cache[text]

    return await synthesize_speech_mp3(text)


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/health", methods=["GET", "HEAD"])
async def health() -> dict[str, str]:
    """Health check endpoint for Render and uptime monitors."""
    return {"status": "ok"}


@app.get("/history/{session_id}")
async def get_session_history(session_id: str) -> dict[str, Any]:
    """Return recent saved conversation turns for a session."""
    normalized_sid = normalize_session_id(session_id)
    if normalized_sid is None:
        raise HTTPException(status_code=400, detail="session_id is required.")
    turns = await resolve_session_history(normalized_sid, [])
    return {
        "session_id": normalized_sid,
        "history": [{"role": turn.role, "text": turn.text} for turn in turns],
    }


@app.delete("/history/{session_id}")
async def clear_session_history(session_id: str) -> dict[str, str]:
    """Clear stored conversation history for a session."""
    normalized_sid = normalize_session_id(session_id)
    if normalized_sid is None:
        raise HTTPException(status_code=400, detail="session_id is required.")
    with state.session_lock:
        state.session_histories.pop(normalized_sid, None)
    if _get_database_url() and psycopg is not None:
        await asyncio.to_thread(_db_clear_session_sync, normalized_sid)
    return {"status": "cleared", "session_id": normalized_sid}


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    """Generate a warm, on-topic English tutor reply from text input."""
    user_message = _WHITESPACE_RE.sub(" ", payload.message).strip()
    if not user_message:
        return ChatResponse(reply=EMPTY_MESSAGE_REPLY)

    effective_history = await resolve_session_history(payload.session_id, payload.history)
    client = get_genai_client()
    response, _ = await generate_model_response(
        client,
        effective_history,
        [types.Part.from_text(text=user_message)],
    )

    if is_safety_blocked(response):
        return ChatResponse(reply=INAPPROPRIATE_REPLY)

    reply = sanitize_for_tts(getattr(response, "text", None) or "")
    if not reply:
        reply = FALLBACK_ERROR_REPLY
    else:
        record_session_turn(payload.session_id, user_message, reply)

    return ChatResponse(reply=reply)


async def _read_validated_audio(audio: UploadFile) -> tuple[bytes, str]:
    """Read uploaded audio up to MAX_AUDIO_BYTES and return (bytes, mime_type)."""
    try:
        audio_bytes = await audio.read(MAX_AUDIO_BYTES + 1)
    finally:
        await audio.close()

    if len(audio_bytes) > MAX_AUDIO_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"Audio file exceeds maximum size of {MAX_AUDIO_BYTES // (1024 * 1024)} MB.",
        )

    mime_type = resolve_audio_mime_type(audio.filename, audio.content_type, audio_bytes)
    return audio_bytes, mime_type


async def _process_audio_turn(
    audio: UploadFile,
    history: str | None,
    session_id: str | None = None,
) -> tuple[TalkResponse, str]:
    """Read uploaded audio safely and run single-call STT + Titi tutor reply."""
    parsed_history = parse_history_json(history)
    audio_bytes, mime_type = await _read_validated_audio(audio)
    if is_empty_audio(audio_bytes, mime_type):
        return TalkResponse(user_transcript="", tutor_reply=EMPTY_MESSAGE_REPLY), "none"

    effective_history = await resolve_session_history(session_id, parsed_history)
    client = get_genai_client()
    response, model_used = await generate_model_response(
        client,
        effective_history,
        [
            types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
            types.Part.from_text(text=TALK_PROMPT),
        ],
        response_schema=TalkResponse,
    )

    if is_safety_blocked(response):
        return TalkResponse(user_transcript="", tutor_reply=INAPPROPRIATE_REPLY), model_used

    normalized = normalize_talk_output(parse_talk_output(response))
    if normalized.user_transcript and normalized.tutor_reply != EMPTY_MESSAGE_REPLY:
        record_session_turn(session_id, normalized.user_transcript, normalized.tutor_reply)
    return normalized, model_used


async def _open_model_stream(
    client: genai.Client,
    model_name: str,
    history: list[HistoryMessage],
    user_parts: list[types.Part],
) -> AsyncIterator[object]:
    contents = build_gemini_contents(history, user_parts)
    try:
        return await _call_model_stream(
            client,
            model_name,
            contents,
            use_system_instruction=True,
            response_schema=TalkResponse,
        )
    except genai_errors.APIError as exc:
        if not _should_retry_without_system_instruction(exc):
            raise
        logger.info("Retrying %s stream with inline system instruction fallback", model_name)
        fallback_contents = build_gemini_contents(
            history,
            user_parts,
            inline_system_instruction=SYSTEM_INSTRUCTION,
        )
        return await _call_model_stream(
            client,
            model_name,
            fallback_contents,
            use_system_instruction=False,
            response_schema=TalkResponse,
        )


async def _stream_voice_frames(
    audio_bytes: bytes,
    mime_type: str,
    effective_history: list[HistoryMessage],
    session_id: str | None,
) -> AsyncIterator[bytes]:
    """Stream framed MP3 segments + metadata as soon as Titi's first sentence is ready."""
    if is_empty_audio(audio_bytes, mime_type):
        mp3_empty = await get_cached_or_synthesize_mp3(EMPTY_MESSAGE_REPLY)
        yield _encode_stream_frame(b"A", mp3_empty)
        meta = json.dumps(
            {
                "user_transcript": "",
                "tutor_reply": EMPTY_MESSAGE_REPLY,
                "model": "none",
            }
        ).encode("utf-8")
        yield _encode_stream_frame(b"M", meta)
        return

    client = get_genai_client()
    user_parts = [
        types.Part.from_bytes(data=audio_bytes, mime_type=mime_type),
        types.Part.from_text(text=TALK_PROMPT),
    ]
    model_chain = _get_model_chain()
    last_api_error: genai_errors.APIError | None = None

    for idx, model_name in enumerate(model_chain):
        extractor = _JsonStringFieldExtractor("tutor_reply")
        seg0_task: asyncio.Task[bytes] | None = None
        seg0_emitted = False
        sent_char_offset = 0
        safety_blocked = False
        chunk_task: asyncio.Task[object] | None = None

        try:
            stream = await _open_model_stream(client, model_name, effective_history, user_parts)
            stream_iter = stream.__aiter__()

            while True:
                if chunk_task is None:
                    chunk_task = asyncio.create_task(stream_iter.__anext__())

                wait_set: set[asyncio.Task[Any]] = {chunk_task}
                if seg0_task is not None and not seg0_emitted:
                    wait_set.add(seg0_task)

                done, _ = await asyncio.wait(wait_set, return_when=asyncio.FIRST_COMPLETED)

                if seg0_task is not None and seg0_task in done and not seg0_emitted:
                    seg0_bytes = await seg0_task
                    seg0_emitted = True
                    yield _encode_stream_frame(b"A", seg0_bytes)

                if chunk_task in done:
                    try:
                        chunk = chunk_task.result()
                    except StopAsyncIteration:
                        chunk_task = None
                        break
                    chunk_task = None

                    if is_safety_blocked(chunk):
                        safety_blocked = True
                        break

                    delta = getattr(chunk, "text", None) or ""
                    if delta:
                        current_reply = extractor.feed(delta)
                        if seg0_task is None:
                            split_idx = _find_first_sentence_split(current_reply)
                            if split_idx is not None:
                                seg0_clean = sanitize_for_tts(current_reply[:split_idx])
                                if seg0_clean:
                                    sent_char_offset = split_idx
                                    seg0_task = asyncio.create_task(get_cached_or_synthesize_mp3(seg0_clean))

            if chunk_task is not None and not chunk_task.done():
                chunk_task.cancel()

            if safety_blocked and not seg0_emitted:
                if seg0_task is not None and not seg0_task.done():
                    seg0_task.cancel()
                blocked_mp3 = await get_cached_or_synthesize_mp3(INAPPROPRIATE_REPLY)
                yield _encode_stream_frame(b"A", blocked_mp3)
                meta = json.dumps(
                    {
                        "user_transcript": "",
                        "tutor_reply": INAPPROPRIATE_REPLY,
                        "model": model_name,
                    }
                ).encode("utf-8")
                yield _encode_stream_frame(b"M", meta)
                return

            normalized = normalize_talk_output(
                parse_talk_output(SimpleNamespace(text=extractor.raw_full_text, parsed=None))
            )

            if seg0_task is not None:
                if not seg0_emitted:
                    seg0_bytes = await seg0_task
                    seg0_emitted = True
                    yield _encode_stream_frame(b"A", seg0_bytes)
                raw_rest = extractor.current_value[sent_char_offset:]
                rest_clean = sanitize_for_tts(raw_rest)
                if rest_clean:
                    rest_bytes = await get_cached_or_synthesize_mp3(rest_clean)
                    yield _encode_stream_frame(b"A", rest_bytes)
            else:
                full_bytes = await get_cached_or_synthesize_mp3(normalized.tutor_reply)
                yield _encode_stream_frame(b"A", full_bytes)

            if normalized.user_transcript and normalized.tutor_reply != EMPTY_MESSAGE_REPLY:
                record_session_turn(session_id, normalized.user_transcript, normalized.tutor_reply)

            meta = json.dumps(
                {
                    "user_transcript": normalized.user_transcript,
                    "tutor_reply": normalized.tutor_reply,
                    "model": model_name,
                }
            ).encode("utf-8")
            yield _encode_stream_frame(b"M", meta)
            return

        except genai_errors.APIError as exc:
            last_api_error = exc
            if chunk_task is not None and not chunk_task.done():
                chunk_task.cancel()
            if seg0_task is not None and not seg0_task.done():
                seg0_task.cancel()
            has_next = idx + 1 < len(model_chain)
            if not seg0_emitted and has_next and _is_retryable_model_error(exc):
                logger.warning(
                    "Model stream %s returned %s (%s); trying fallback model",
                    model_name,
                    getattr(exc, "code", None),
                    getattr(exc, "status", None),
                )
                continue
            logger.exception("Model API error during /voice/stream on %s", model_name)
            err_msg = _format_api_error_detail(exc)
            yield _encode_stream_frame(b"E", err_msg.encode("utf-8"))
            return
        except Exception as exc:
            if chunk_task is not None and not chunk_task.done():
                chunk_task.cancel()
            if seg0_task is not None and not seg0_task.done():
                seg0_task.cancel()
            logger.exception("Unexpected error during /voice/stream on %s", model_name)
            yield _encode_stream_frame(b"E", str(exc or "Tutor service unavailable.").encode("utf-8"))
            return

    err_detail = _format_api_error_detail(last_api_error) if last_api_error else "Tutor service unavailable."
    yield _encode_stream_frame(b"E", err_detail.encode("utf-8"))


@app.post("/talk", response_model=TalkResponse)
async def talk(
    audio: UploadFile = File(...),
    history: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
) -> TalkResponse:
    """Transcribe learner audio and return a friendly tutor reply JSON in one AI call."""
    result, _ = await _process_audio_turn(audio, history, session_id=session_id)
    return result


@app.post("/voice/stream")
async def voice_stream(
    audio: UploadFile = File(...),
    history: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
) -> StreamingResponse:
    """Low-latency streaming voice endpoint emitting sentence MP3 frames as soon as ready."""
    parsed_history = parse_history_json(history)
    audio_bytes, mime_type = await _read_validated_audio(audio)
    effective_history = await resolve_session_history(session_id, parsed_history)
    return StreamingResponse(
        _stream_voice_frames(audio_bytes, mime_type, effective_history, session_id),
        media_type="application/octet-stream",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/voice")
async def voice(
    audio: UploadFile = File(...),
    history: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
) -> Response:
    """Single-round-trip voice endpoint: audio in -> Titi AI + Edge-TTS MP3 out."""
    result, model_used = await _process_audio_turn(audio, history, session_id=session_id)

    try:
        mp3_bytes = await get_cached_or_synthesize_mp3(result.tutor_reply)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Edge-TTS synthesis failed during /voice")
        raise HTTPException(status_code=502, detail="Voice synthesis failed.") from exc

    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={
            "X-User-Transcript": quote(result.user_transcript, safe=""),
            "X-Tutor-Reply": quote(result.tutor_reply, safe=""),
            "X-Model-Used": model_used,
            "Cache-Control": "no-store",
        },
    )


@app.post("/tts")
async def tts(payload: TtsRequest) -> Response:
    """Synthesize plain text into human-sounding MP3 audio via Edge-TTS."""
    clean_text = sanitize_for_tts(payload.text) or EMPTY_MESSAGE_REPLY
    try:
        mp3_bytes = await get_cached_or_synthesize_mp3(clean_text)
    except HTTPException:
        raise
    except Exception as exc:
        logger.exception("Edge-TTS synthesis failed")
        raise HTTPException(status_code=502, detail="Voice synthesis failed.") from exc

    return Response(
        content=mp3_bytes,
        media_type="audio/mpeg",
        headers={"Cache-Control": "no-store"},
    )
