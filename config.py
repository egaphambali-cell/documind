"""Shared settings for DocuMind."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent

# Vector store and uploaded files
CHROMA_PATH = os.getenv("CHROMA_PATH", str(BASE_DIR / "chroma_db"))
UPLOAD_DIR = os.getenv("UPLOAD_DIR", str(BASE_DIR / "uploads"))

# The collection name includes the embedding model family on purpose:
# vectors from different models are not comparable and have different sizes.
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "documind_gemini")

MAX_FILE_SIZE = 20 * 1024 * 1024  # 20 MB

# Retrieval
TOP_K = 6              # contexts sent to the model
CANDIDATES = 30        # candidates taken from each retriever before fusion
RRF_K = 60             # reciprocal rank fusion constant
MAX_CHARS_PER_CONTEXT = 1500
