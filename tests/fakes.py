"""Offline stand-ins for the Gemini API, used by the tests."""
import hashlib
import math
import re

DIM = 256


def _vector(text):
    """Deterministic bag-of-words vector (no network, no model)."""
    vec = [0.0] * DIM

    for word in re.findall(r"\w+", text.lower()):
        index = int(hashlib.md5(word.encode()).hexdigest(), 16) % DIM
        vec[index] += 1.0

    norm = math.sqrt(sum(v * v for v in vec)) or 1.0

    return [v / norm for v in vec]


def fake_embed_texts(texts, task="RETRIEVAL_DOCUMENT"):
    return [_vector(t) for t in texts]


def fake_embed_query(text):
    return _vector(text)
