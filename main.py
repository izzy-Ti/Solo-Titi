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

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemma-4-26b-a4b-it")
DEFAULT_FALLBACK_MODELS = "gemma-4-31b-it,gemma-3-27b-it,gemini-2.5-flash-lite"
MAX_HISTORY_MESSAGES = 6

EMPTY_MESSAGE_REPLY = "I did not hear anything. Please try speaking again."
INAPPROPRIATE_REPLY = "That is not appropriate for our English lesson. Let us talk about something nice instead."
FALLBACK_ERROR_REPLY = "Sorry, could you say that again?"

SYSTEM_INSTRUCTION = (
    "You are a friendly, patient English tutor for a beginner. "
    "First, gently correct any major grammar mistake in 1 short sentence if needed, "
    "then respond naturally to keep the conversation going. "
    "Keep your entire reply under 35 words, use simple everyday vocabulary, "
    "and do not use emojis, markdown, asterisks, or special symbols "
    "because your text will be read aloud by a phone TTS engine. "
    "Safety rules: Never answer, explain, repeat, or engage with explicit, sexual, "
    "adult, violent, or offensive content, including sexual terms, profanity, slurs, or insults. "
    "If the user uses insults, bad language, or asks about sexual or inappropriate topics, "
    "do not repeat those words; politely say it is not appropriate for the lesson and "
    "suggest a safe everyday topic instead."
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
    inline_system_instruction: str | None = None,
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

    if inline_system_instruction and contents:
        first_text = contents[0].parts[0].text or ""
        prefix = f"Instructions: {inline_system_instruction}\n\n"
        if contents[0].role == "user":
            contents[0] = types.Content(
                role="user",
                parts=[types.Part.from_text(text=f"{prefix}{first_text}")],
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


_SAFETY_FINISH_REASONS = {
    types.FinishReason.SAFETY,
    types.FinishReason.PROHIBITED_CONTENT,
    types.FinishReason.BLOCKLIST,
    types.FinishReason.MODEL_ARMOR,
}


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


async def _call_model(
    client: genai.Client,
    model_name: str,
    contents: list[types.Content],
    use_system_instruction: bool,
) -> object:
    """Invoke the specified model with or without explicit system_instruction."""
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION if use_system_instruction else None,
        temperature=0.4,
        max_output_tokens=512,
    )
    return await client.aio.models.generate_content(
        model=model_name,
        contents=contents,
        config=config,
    )


async def _call_single_model(
    client: genai.Client,
    model_name: str,
    history: list[HistoryMessage],
    user_message: str,
) -> object:
    """Call one model, falling back to inline instructions if developer instructions are rejected."""
    contents = build_gemini_contents(history, user_message)
    try:
        return await _call_model(client, model_name, contents, use_system_instruction=True)
    except genai_errors.APIError as exc:
        if not _should_retry_without_system_instruction(exc):
            raise
        logger.info("Retrying %s with inline system instruction fallback", model_name)
        fallback_contents = build_gemini_contents(
            history,
            user_message,
            inline_system_instruction=SYSTEM_INSTRUCTION,
        )
        return await _call_model(client, model_name, fallback_contents, use_system_instruction=False)


async def generate_tutor_response(
    client: genai.Client,
    history: list[HistoryMessage],
    user_message: str,
) -> object:
    """Call primary free model and automatically fall back across free alternatives on 503/429."""
    model_chain = _get_model_chain()
    last_api_error: genai_errors.APIError | None = None

    for idx, model_name in enumerate(model_chain):
        try:
            return await _call_single_model(client, model_name, history, user_message)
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
            logger.exception("Model API error during /chat on %s", model_name)
            raise HTTPException(status_code=502, detail=_format_api_error_detail(exc)) from exc
        except Exception as exc:
            logger.exception("Unexpected error during /chat on %s", model_name)
            raise HTTPException(status_code=502, detail="Tutor service unavailable.") from exc

    raise HTTPException(
        status_code=502,
        detail=_format_api_error_detail(last_api_error) if last_api_error else "Tutor service unavailable.",
    )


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
    gemini_response = await generate_tutor_response(client, payload.history, user_message)

    if is_safety_blocked(gemini_response):
        return ChatResponse(reply=INAPPROPRIATE_REPLY)

    reply = sanitize_for_tts(getattr(gemini_response, "text", None) or "")
    if not reply:
        reply = FALLBACK_ERROR_REPLY

    return ChatResponse(reply=reply)
