import logging
import os
import re
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, Field, field_validator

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
MAX_HISTORY_MESSAGES = 6

EMPTY_MESSAGE_REPLY = "I did not hear anything. Please try speaking again."
FALLBACK_ERROR_REPLY = "Sorry, could you say that again?"

SYSTEM_INSTRUCTION = (
    "You are a friendly, patient English tutor for a beginner. "
    "First, gently correct any major grammar mistake in 1 short sentence if needed, "
    "then respond naturally to keep the conversation going. "
    "Keep your entire reply under 35 words, use simple everyday vocabulary, "
    "and do not use emojis, markdown, asterisks, or special symbols "
    "because your text will be read aloud by a phone TTS engine."
)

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
# Strip emojis and non-ASCII symbols outside basic Latin + common Latin letters for clean phone TTS.
_NON_TTS_CHAR_RE = re.compile(r"[^\x20-\x7E\u00C0-\u024F]")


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

    @field_validator("message", mode="before")
    @classmethod
    def coerce_message(cls, value: object) -> str:
        return "" if value is None else str(value)

    @field_validator("history", mode="before")
    @classmethod
    def coerce_history(cls, value: object) -> object:
        return [] if value is None else value


class ChatResponse(BaseModel):
    reply: str


class _AppState:
    def __init__(self) -> None:
        self.genai_client: genai.Client | None = None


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
    version="2.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def build_gemini_contents(
    history: list[HistoryMessage],
    message: str,
) -> list[types.Content]:
    """Build multi-turn Gemini contents using up to the last 6 non-empty history messages."""
    non_empty_history = [turn for turn in history if turn.text.strip()][-MAX_HISTORY_MESSAGES:]

    contents: list[types.Content] = [
        types.Content(
            role="user" if turn.role == "user" else "model",
            parts=[types.Part.from_text(text=turn.text.strip())],
        )
        for turn in non_empty_history
    ]
    contents.append(
        types.Content(
            role="user",
            parts=[types.Part.from_text(text=message)],
        )
    )
    return contents


def sanitize_for_tts(text: str) -> str:
    """Remove markdown, emojis, and special symbols so phone TTS reads naturally."""
    cleaned = text.translate(_PUNCTUATION_TRANSLATION)
    cleaned = _MARKDOWN_STRIP_RE.sub("", cleaned)
    cleaned = _NON_TTS_CHAR_RE.sub("", cleaned)
    cleaned = _WHITESPACE_RE.sub(" ", cleaned).strip()
    return cleaned


@app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
@app.api_route("/health", methods=["GET", "HEAD"])
async def health() -> dict[str, str]:
    """Health check endpoint for Render and uptime monitors."""
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
async def chat(payload: ChatRequest) -> ChatResponse:
    """Generate a short beginner-friendly English tutor reply from transcribed speech."""
    user_message = _WHITESPACE_RE.sub(" ", payload.message).strip()
    if not user_message:
        return ChatResponse(reply=EMPTY_MESSAGE_REPLY)

    client = get_genai_client()
    contents = build_gemini_contents(payload.history, user_message)

    try:
        gemini_response = await client.aio.models.generate_content(
            model=GEMINI_MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.4,
                max_output_tokens=120,
            ),
        )
    except genai_errors.APIError as exc:
        logger.exception("Gemini API error during /chat")
        raise HTTPException(status_code=502, detail="Tutor service request failed.") from exc
    except Exception as exc:
        logger.exception("Unexpected error during /chat")
        raise HTTPException(status_code=502, detail="Tutor service unavailable.") from exc

    reply = sanitize_for_tts(getattr(gemini_response, "text", None) or "")
    if not reply:
        reply = FALLBACK_ERROR_REPLY

    return ChatResponse(reply=reply)
