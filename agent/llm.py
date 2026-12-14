import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

load_dotenv()

FAST_MODEL = os.getenv("GROQ_FAST_MODEL", "openai/gpt-oss-20b")
ALT_MODEL = os.getenv("GROQ_ALT_MODEL", "qwen/qwen3.8-27b")
STRONG_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")


def _groq(model: str, temperature: float):
    return ChatGroq(model=model, temperature=temperature, max_retries=1, timeout=25)


def _gemini(temperature: float):
    return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=temperature, max_retries=0, timeout=20)


def get_resilient_llm(temperature: float = 0.1, strong: bool = False):
    """Routes across separate Groq TPM buckets with Gemini as final fallback."""
    if os.getenv("GROQ_API_KEY"):
        order = [STRONG_MODEL, ALT_MODEL, FAST_MODEL] if strong else [FAST_MODEL, ALT_MODEL, STRONG_MODEL]
        primary = _groq(order[0], temperature)
        fallbacks = [_groq(m, temperature) for m in order[1:]]
        if os.getenv("GOOGLE_API_KEY"):
            fallbacks.append(_gemini(temperature))
        return primary.with_fallbacks(fallbacks)
    return _gemini(temperature)


def get_structured_llm(schema, temperature: float = 0.1, strong: bool = False):
    """Pydantic-structured LLM routed across separate Groq TPM buckets."""
    if os.getenv("GROQ_API_KEY"):
        order = [STRONG_MODEL, ALT_MODEL, FAST_MODEL] if strong else [FAST_MODEL, ALT_MODEL, STRONG_MODEL]
        primary = _groq(order[0], temperature).with_structured_output(schema)
        fallbacks = [_groq(m, temperature).with_structured_output(schema) for m in order[1:]]
        if os.getenv("GOOGLE_API_KEY"):
            fallbacks.append(_gemini(temperature).with_structured_output(schema))
        return primary.with_fallbacks(fallbacks)
    return _gemini(temperature).with_structured_output(schema)