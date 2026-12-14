"""Hybrid retrieval and grounded answer generation for DocuMind.

Pipeline
    question -> BM25 + vector search -> reciprocal rank fusion -> top contexts
             -> Gemini (JSON answer with evidence quotes)
             -> verification of numbers and quotes against the contexts
             -> one automatic repair attempt if values cannot be verified
"""
import json
import logging
import re
import unicodedata

import chromadb
from rank_bm25 import BM25Okapi

import config
import llm

log = logging.getLogger("documind")

NOT_FOUND = "The requested information was not found in the document."


# ==========================================
# 1. TEXT UTILITIES
# ==========================================

STOPWORDS = {
    # Indonesian
    "apa", "apakah", "yang", "dan", "di", "ke", "dari", "dalam", "pada",
    "untuk", "adalah", "ini", "itu", "dengan", "atau", "saja", "bagaimana",
    "oleh", "para", "sebuah", "suatu", "dapat", "akan", "serta", "juga",
    "tersebut", "berapa", "masing-masing", "masing", "berdasarkan", "jelaskan",
    "sebutkan", "tentang", "mengenai", "menurut", "digunakan", "dilakukan",
    "tolong", "mohon",
    # English
    "what", "which", "who", "when", "where", "how", "is", "are", "was",
    "were", "the", "a", "an", "of", "in", "on", "for", "and", "or", "to",
    "by", "with", "from", "at", "as", "that", "this", "these", "those",
    "does", "do", "did", "according", "based", "each", "please", "explain",
}

SYNONYMS = {
    "akurasi": ["accuracy"],
    "accuracy": ["akurasi"],
    "presisi": ["precision"],
    "precision": ["presisi"],
    "kinerja": ["performance", "performa"],
    "performa": ["performance", "kinerja"],
    "performance": ["kinerja", "performa"],
    "tujuan": ["objective", "aim", "bertujuan"],
    "objective": ["tujuan", "bertujuan"],
    "metode": ["method", "methodology"],
    "method": ["metode"],
    "kesimpulan": ["conclusion"],
    "conclusion": ["kesimpulan"],
    "ulasan": ["review", "reviews"],
    "review": ["ulasan"],
    "hasil": ["result", "results"],
    "results": ["hasil"],
    "data": ["dataset"],
    # common English <-> Indonesian pairs, so that questions in one language
    # can find passages written in the other
    "english": ["inggris"],
    "inggris": ["english"],
    "percentage": ["persentase", "persen"],
    "percent": ["persen"],
    "persen": ["percent", "percentage"],
    "persentase": ["percentage"],
    "application": ["aplikasi", "app"],
    "aplikasi": ["application", "app"],
    "number": ["jumlah"],
    "jumlah": ["number", "total"],
    "feature": ["fitur"],
    "features": ["fitur"],
    "fitur": ["feature", "features"],
    "difference": ["selisih", "perbedaan"],
    "selisih": ["difference"],
    "written": ["berbahasa", "ditulis"],
    "language": ["bahasa", "berbahasa"],
}


def fold(text):
    """Lowercase and strip accents so that 'Naive' matches 'Naïve'."""
    text = unicodedata.normalize("NFKD", text or "")
    text = "".join(c for c in text if not unicodedata.combining(c))
    return text.lower()


def tokenize(text):
    """Word tokens; hyphenated terms also yield their parts (f1-score -> f1, score)."""
    tokens = []

    for token in re.findall(r"\w[\w-]*", fold(text)):

        token = token.strip("-")

        if not token:
            continue

        tokens.append(token)

        if "-" in token:
            tokens.extend(part for part in token.split("-") if part)

    return tokens


def query_tokens(question):
    base = [t for t in tokenize(question) if t not in STOPWORDS and len(t) > 1]
    base = base or tokenize(question)
    extra = [s for t in base for s in SYNONYMS.get(t, [])]

    return base + extra


# ==========================================
# 2. RETRIEVAL
# ==========================================

_bm25_cache = {"key": None, "bm25": None, "token_sets": None}


class NoDocumentsError(RuntimeError):
    """Nothing has been indexed yet."""


def get_collection():

    client = chromadb.PersistentClient(path=config.CHROMA_PATH)

    try:
        return client.get_collection(name=config.COLLECTION_NAME)

    except Exception as error:
        raise NoDocumentsError(
            "No documents have been indexed yet. Upload a PDF first."
        ) from error


def _bm25_for(ids, documents, document_filter):
    """Build (or reuse) the BM25 index for the current corpus."""

    key = (document_filter, hash((tuple(ids), tuple(documents))))

    if _bm25_cache["key"] != key:
        tokenized = [tokenize(d) for d in documents]
        _bm25_cache["bm25"] = BM25Okapi(tokenized)
        _bm25_cache["token_sets"] = [set(tokens) for tokens in tokenized]
        _bm25_cache["key"] = key

    return _bm25_cache["bm25"], _bm25_cache["token_sets"]


def retrieve_documents(question, n_results=None, document_filter=None):
    """
    Return the most relevant chunks for a question.

    Each item: {id, text, source, page, chunk, score}. BM25 and vector
    search are combined with reciprocal rank fusion and equal weight.
    """

    question = (question or "").strip()
    n_results = n_results or config.TOP_K

    if not question:
        return []

    collection = get_collection()
    where = {"source": document_filter} if document_filter else None

    data = collection.get(where=where, include=["documents", "metadatas"])

    ids = data.get("ids") or []
    documents = data.get("documents") or []
    metadatas = data.get("metadatas") or []

    if not ids:
        return []

    scores = {}

    # --- keyword search ---
    bm25, token_sets = _bm25_for(ids, documents, document_filter)
    tokens = query_tokens(question)
    bm25_scores = bm25.get_scores(tokens)

    # BM25 scores can be zero or negative on very small corpora, so a chunk
    # qualifies when it shares at least one word with the question; the
    # score only decides the order.
    wanted = set(tokens)
    matching = [i for i in range(len(ids)) if wanted & token_sets[i]]
    matching.sort(key=lambda i: bm25_scores[i], reverse=True)

    for rank, index in enumerate(matching[:config.CANDIDATES], start=1):
        scores[ids[index]] = scores.get(ids[index], 0) + 1 / (config.RRF_K + rank)

    # --- vector search ---
    try:
        query_args = {
            "query_embeddings": [llm.embed_query(question)],
            "n_results": min(config.CANDIDATES, len(ids)),
        }

        if where:
            query_args["where"] = where

        result = collection.query(**query_args)

        for rank, chunk_id in enumerate(result["ids"][0], start=1):
            scores[chunk_id] = scores.get(chunk_id, 0) + 1 / (config.RRF_K + rank)

    except llm.DailyQuotaExceeded:
        raise

    except Exception as error:
        log.warning("Vector search skipped, using keyword search only: %s", error)

    position = {chunk_id: i for i, chunk_id in enumerate(ids)}
    best = sorted(scores.items(), key=lambda item: item[1], reverse=True)[:n_results]

    contexts = []

    for chunk_id, score in best:

        index = position[chunk_id]
        metadata = metadatas[index] or {}

        contexts.append({
            "id": chunk_id,
            "text": documents[index],
            "source": metadata.get("source", "unknown"),
            "page": metadata.get("page", 0),
            "chunk": metadata.get("chunk", 0),
            "score": score,
        })

    return contexts


# ==========================================
# 3. PROMPT
# ==========================================

SYSTEM_PROMPT = (
    "You are DocuMind, an assistant that answers questions about documents. "
    "You answer ONLY from the numbered context excerpts you are given. "
    "You never use outside knowledge and you never invent names or numbers."
)

RULES = """Respond with one JSON object and nothing else:
{"found": true or false, "answer": "...", "evidence": [{"source": "S1", "quote": "..."}]}

Rules:
1. Use only the context. If the context does not contain the answer, set "found" to false and say so in "answer".
2. Write the answer in the same language as the question.
3. Copy every number exactly as it is written in the context. Keep the decimal separator. Do not round, convert, or calculate new values.
4. Table rows in the context are self-contained: each line names the table, the row label and the column name of every value. Take a value only from the line whose row label matches the item you are describing.
5. If the question asks about several items (for example several algorithms or metrics), give one line per item with every requested value. If a value is not in the context, say it is not reported.
6. Mention the page as (page N) where useful. Be concise.
7. "evidence" holds up to 4 short quotes (a table row or one sentence) copied word for word from the context, each with the id of its excerpt."""


_ID_WORDS = {
    "apa", "apakah", "berapa", "bagaimana", "mengapa", "kenapa", "siapa", "kapan", "dimana", "mana",
    "yang", "dan", "di", "dari", "dengan", "untuk", "pada", "adalah", "dalam", "oleh", "atau", "tidak",
    "ini", "itu", "bisa", "dapat", "jelaskan", "sebutkan", "tolong", "nilai", "hasil", "perbedaan",
    "berdasarkan", "menurut", "tentang", "mengenai", "saja", "ada",
}

_EN_WORDS = {
    "what", "which", "who", "whom", "why", "when", "where", "how", "is", "are", "was", "were", "the",
    "of", "and", "or", "in", "on", "for", "to", "with", "by", "about", "from", "this", "that", "does",
    "do", "did", "can", "could", "between", "explain", "list", "give", "tell", "describe", "summarize",
}


def detect_language(question):
    """'Indonesian', 'English', or None when it is not clear."""

    words = re.findall(r"[a-zA-Z']+", (question or "").lower())

    if not words:
        return None

    id_share = sum(word in _ID_WORDS for word in words) / len(words)
    en_share = sum(word in _EN_WORDS for word in words) / len(words)

    if id_share >= 0.2 and id_share > en_share:
        return "Indonesian"

    if en_share >= 0.2 and en_share > id_share:
        return "English"

    return None


def build_prompt(question, contexts):

    blocks = []

    for number, item in enumerate(contexts, start=1):

        text = item["text"][:config.MAX_CHARS_PER_CONTEXT]

        blocks.append(
            f"[S{number}] (file: {item['source']}, page {item['page']})\n{text}"
        )

    language = detect_language(question)

    if language:
        language_rule = (
            f"ANSWER LANGUAGE: {language}. Write the whole answer in {language}, even though the "
            "context excerpts may be in another language. The evidence quotes stay exactly as written."
        )
    else:
        language_rule = (
            "ANSWER LANGUAGE: the language of the QUESTION, even though the context excerpts "
            "may be in another language. The evidence quotes stay exactly as written."
        )

    return (
        "CONTEXT:\n\n" + "\n\n".join(blocks)
        + f"\n\nQUESTION: {question}\n\n{RULES}\n\n{language_rule}"
    )


def build_repair_prompt(prompt, previous_answer, problems):

    return (
        f"{prompt}\n\nYOUR PREVIOUS ANSWER:\n{previous_answer}\n\n"
        "It contains values that do not appear in the context: "
        + ", ".join(problems)
        + ".\nRewrite the answer using only values that are written in the "
        "context, and return the same JSON format."
    )


# ==========================================
# 4. VERIFICATION
# ==========================================

_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def _normalize_number(raw):
    return raw.replace(",", ".").rstrip(".")


def numbers_in(text, significant_only=False):
    """
    Numbers found in a text, with ',' and '.' treated alike (93,61 == 93.61).

    significant_only skips small whole numbers (list numbers, page numbers),
    keeping decimals, numbers of 3+ digits and percentages.
    """

    found = set()
    text = text or ""

    for match in _NUMBER.finditer(text):

        number = _normalize_number(match.group(0))

        if significant_only:

            digits = re.sub(r"\D", "", number)
            is_percent = text[match.end():match.end() + 1] == "%"

            if "." not in number and len(digits) < 3 and not is_percent:
                continue

        found.add(number)

    return found


def _normalize_text(text):
    return re.sub(r"\W+", " ", fold(text)).strip()


def unverified_numbers(answer, contexts):
    """Significant numbers in the answer that appear nowhere in the contexts."""

    allowed = set()

    for item in contexts:
        allowed |= numbers_in(item["text"])

    return sorted(numbers_in(answer, significant_only=True) - allowed)


def supported_evidence(evidence, contexts):
    """Keep only evidence quotes that really occur in the retrieved contexts."""

    normalized = [_normalize_text(item["text"]) for item in contexts]
    kept = []

    for entry in evidence or []:

        if not isinstance(entry, dict):
            continue

        quote = _normalize_text(str(entry.get("quote", "")))

        if len(quote) < 8 or not any(quote in text for text in normalized):
            continue

        match = re.fullmatch(r"S(\d+)", str(entry.get("source", "")).strip(), re.I)
        index = int(match.group(1)) - 1 if match else None

        if index is None or not 0 <= index < len(contexts):
            index = next(i for i, text in enumerate(normalized) if quote in text)

        kept.append({
            "source": contexts[index]["source"],
            "page": contexts[index]["page"],
            "quote": str(entry["quote"]).strip(),
        })

    return kept


# ==========================================
# 5. ANSWER GENERATION
# ==========================================

def _parse_json(text):

    text = (text or "").strip()

    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I)

    start, end = text.find("{"), text.rfind("}")

    if start == -1 or end <= start:
        return None

    try:
        data = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None

    return data if isinstance(data, dict) else None


def _salvage_answer(text):
    """Pull the "answer" string out of a JSON reply that was cut off or is malformed."""

    match = re.search(r'"answer"\s*:\s*("(?:[^"\\]|\\.)*")', text or "", re.S)

    if not match:
        return None

    try:
        return json.loads(match.group(1)).strip() or None
    except json.JSONDecodeError:
        return None


def _ask(prompt):
    """One model call. Returns the parsed JSON dict (or a plain-text fallback)."""

    raw = llm.generate_text(prompt, system=SYSTEM_PROMPT, json_output=True)
    data = _parse_json(raw)

    if data is None:

        # Cut-off or malformed JSON: recover the answer text instead of showing raw JSON.
        answer = _salvage_answer(raw)

        if answer:
            return {"found": True, "answer": answer, "evidence": []}

        if raw.lstrip().startswith("{"):
            return {"found": False, "answer": NOT_FOUND, "evidence": []}

        return {"found": True, "answer": raw, "evidence": []}

    return data


def answer_question(question, contexts):
    """
    Answer a question from the retrieved contexts.

    Returns a dict:
        answer, found, evidence [{source, page, quote}], verified,
        unverified_values, attempts
    """

    result = {
        "answer": NOT_FOUND,
        "found": False,
        "evidence": [],
        "verified": True,
        "unverified_values": [],
        "attempts": 0,
    }

    if not contexts:
        return result

    prompt = build_prompt(question, contexts)

    data = _ask(prompt)
    result["attempts"] = 1

    answer = str(data.get("answer") or "").strip()

    if not data.get("found", True):
        result["answer"] = answer or NOT_FOUND
        return result

    problems = unverified_numbers(answer, contexts)

    if problems:
        # One repair attempt with the problem values named.
        data = _ask(build_repair_prompt(prompt, answer, problems))
        result["attempts"] = 2

        repaired = str(data.get("answer") or "").strip()

        if repaired and data.get("found", True):
            answer = repaired
            problems = unverified_numbers(answer, contexts)

    result["found"] = bool(answer)
    result["answer"] = answer or NOT_FOUND
    result["unverified_values"] = problems
    result["verified"] = not problems
    result["evidence"] = supported_evidence(data.get("evidence"), contexts)

    return result


def generate_answer(question, contexts):
    """Answer as plain text (adds a warning when some values could not be verified)."""

    result = answer_question(question, contexts)
    answer = result["answer"]

    if result["unverified_values"]:
        answer += (
            "\n\nNote: these values could not be verified in the document: "
            + ", ".join(result["unverified_values"])
        )

    return answer