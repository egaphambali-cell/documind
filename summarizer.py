"""Document summarisation with a single long-context call.

A 15 page paper is about 40k characters, which fits easily in one Gemini
request. Only very long documents are split, summarised in parts and merged.
"""
import llm

MAX_SINGLE_CALL_CHARS = 250_000
PART_SIZE_CHARS = 150_000

SYSTEM_PROMPT = (
    "You summarise documents faithfully. You only use information that is "
    "written in the document and you never invent facts or numbers."
)

SUMMARY_RULES = """Write the summary in the same language as the document.
Use short markdown headings that fit the document. For a research paper use:
Overview, Background and problem, Objective, Method, Key results, Conclusion.
Leave out a heading when the document has nothing on it.
Copy every figure exactly as written in the document (keep the decimal separator).
Mention page numbers as (page N) for the key results. Keep it under 350 words."""


def _join_pages(pages):
    return "\n\n".join(
        f"[Page {page['page']}]\n{page['text'].strip()}"
        for page in pages
        if page.get("text", "").strip()
    )


def _split_parts(text):
    """Split a very long document at paragraph boundaries."""

    parts, current = [], ""

    for paragraph in text.split("\n\n"):

        if current and len(current) + len(paragraph) > PART_SIZE_CHARS:
            parts.append(current)
            current = ""

        current += paragraph + "\n\n"

    if current.strip():
        parts.append(current)

    return parts


def summarize_pages(pages):
    """Summarise extracted pages ([{page, text}, ...]). Returns markdown text."""

    text = _join_pages(pages)

    if not text:
        raise ValueError("The document has no text to summarise.")

    if len(text) <= MAX_SINGLE_CALL_CHARS:

        return llm.generate_text(
            f"DOCUMENT:\n\n{text}\n\n{SUMMARY_RULES}",
            system=SYSTEM_PROMPT,
            max_output_tokens=2048,
        )

    partial = [
        llm.generate_text(
            f"PART {number} OF A LONG DOCUMENT:\n\n{part}\n\n"
            "Summarise the main points of this part, keeping exact figures "
            "and page numbers.",
            system=SYSTEM_PROMPT,
            max_output_tokens=1500,
        )
        for number, part in enumerate(_split_parts(text), start=1)
    ]

    return llm.generate_text(
        "These are summaries of consecutive parts of one document:\n\n"
        + "\n\n".join(partial)
        + f"\n\nCombine them into one summary.\n{SUMMARY_RULES}",
        system=SYSTEM_PROMPT,
        max_output_tokens=2048,
    )
