"""Thin wrapper around the Gemini API: embeddings and text generation.

Both the ingestion pipeline and the question answering pipeline go through
this module, so quota handling and retries live in one place.
"""
import os
import time

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

EMBED_BATCH_SIZE = 50      # texts per embedding request (the API allows up to 100)
API_RETRIES = 3            # extra attempts when the API is busy or rate limited
API_RETRY_WAIT = 20        # seconds; multiplied by the attempt number


class DailyQuotaExceeded(RuntimeError):
    """The free-tier daily request limit has been reached."""


class LLMConfigError(RuntimeError):
    """A required setting is missing from the environment."""


def _client():
    key = os.getenv("GEMINI_API_KEY")

    if not key:
        raise LLMConfigError("GEMINI_API_KEY is not set (see .env.example).")

    return genai.Client(api_key=key)


def generation_model():
    model = os.getenv("GEMINI_MODEL")

    if not model:
        raise LLMConfigError("GEMINI_MODEL is not set (run python list_models.py).")

    return model


def embedding_model():
    model = os.getenv("GEMINI_EMBEDDING_MODEL")

    if not model:
        raise LLMConfigError(
            "GEMINI_EMBEDDING_MODEL is not set (run python list_models.py)."
        )

    return model


def _is_daily_quota(exc):
    return "PERDAY" in str(exc).replace(" ", "").upper()


def _is_transient(exc):
    text = str(exc).upper()

    return any(
        code in text
        for code in ("429", "503", "RESOURCE_EXHAUSTED", "UNAVAILABLE", "OVERLOADED")
    )


def _call_with_retries(call, label):
    """Run an API call, waiting and retrying on rate limits and overload."""

    for retry in range(API_RETRIES + 1):

        try:
            return call()

        except Exception as exc:

            if _is_daily_quota(exc):
                raise DailyQuotaExceeded(
                    f"Daily free-tier quota reached while calling {label}. "
                    "Try again tomorrow or choose another model in .env."
                ) from exc

            if retry < API_RETRIES and _is_transient(exc):
                time.sleep(API_RETRY_WAIT * (retry + 1))
                continue

            raise


def embed_texts(texts, task="RETRIEVAL_DOCUMENT"):
    """Embed a list of strings. Returns one vector per text, in order."""

    texts = list(texts)

    if not texts:
        return []

    client = _client()
    model = embedding_model()
    vectors = []

    for start in range(0, len(texts), EMBED_BATCH_SIZE):

        batch = texts[start:start + EMBED_BATCH_SIZE]

        response = _call_with_retries(
            lambda: client.models.embed_content(
                model=model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task),
            ),
            "the embedding model",
        )

        vectors.extend(list(item.values) for item in response.embeddings)

    if len(vectors) != len(texts):
        raise ValueError("The API returned a different number of embeddings than texts.")

    return vectors


def embed_query(text):
    """Embed a search query (uses the retrieval-query task type)."""
    return embed_texts([text], task="RETRIEVAL_QUERY")[0]


def generate_text(prompt, system=None, json_output=False, max_output_tokens=8192):
    """Generate text with the configured Gemini model."""

    client = _client()
    model = generation_model()

    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0.0,
        max_output_tokens=max_output_tokens,
        response_mime_type="application/json" if json_output else "text/plain",
    )

    response = _call_with_retries(
        lambda: client.models.generate_content(
            model=model,
            contents=prompt,
            config=config,
        ),
        "the generation model",
    )

    return (response.text or "").strip()