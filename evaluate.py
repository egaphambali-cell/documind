"""Evaluate DocuMind on a PDF using a list of questions with expected values.

Usage
    python evaluate.py                       full run (retrieval + answers)
    python evaluate.py --retrieval-only      only check that the right text is retrieved
                                              (embedding calls only, no answer generation)
    python evaluate.py --pdf my.pdf --questions my_questions.json

Metrics
    retrieval hit   every expected value appears in the retrieved contexts
    answer correct  every expected value appears in the answer
    refusal         for questions that are NOT in the document, the answer must say so
    verified        every number in the answer was found in the retrieved contexts

Results are saved after each question, so a run that stops because the free
daily quota ran out can be continued later (delete the results file to restart).
"""
import argparse
import json
import os
import re
import time

import chromadb

import config
import llm
import rag_chat
from document_processor import ingest_pdf

RESULTS_FILE = "evaluation_results.json"


# ==========================================
# 1. MATCHING
# ==========================================

def normalize(text):
    """Lowercase, strip accents, treat ',' and '.' alike between digits."""
    text = rag_chat.fold(text)
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)

    return re.sub(r"\s+", " ", text)


def contains(haystack, needle):
    """Does the text contain the expected value? Numbers must match whole."""

    haystack, needle = normalize(haystack), normalize(needle)

    if re.search(r"\d", needle):
        pattern = r"(?<![\d.])" + re.escape(needle) + r"(?!\d)"
        return re.search(pattern, haystack) is not None

    return needle in haystack


def contains_all(text, expected):
    return all(contains(text, value) for value in expected)


# ==========================================
# 2. INDEXING
# ==========================================

def is_indexed(name):

    try:
        client = chromadb.PersistentClient(path=config.CHROMA_PATH)
        collection = client.get_collection(name=config.COLLECTION_NAME)
        return bool(collection.get(where={"source": name}, limit=1)["ids"])

    except Exception:
        return False


def ensure_indexed(pdf_path, reindex):

    name = os.path.basename(pdf_path)

    if reindex or not is_indexed(name):
        print(f"Indexing {name} ...")
        print(ingest_pdf(pdf_path, name))

    return name


# ==========================================
# 3. RUN
# ==========================================

def evaluate_question(item, source, retrieval_only):

    started = time.time()
    contexts = rag_chat.retrieve_documents(item["question"], document_filter=source)
    joined = "\n".join(context["text"] for context in contexts)

    row = {
        "id": item["id"],
        "type": item.get("type", "fact"),
        "question": item["question"],
        "retrieved_pages": [context["page"] for context in contexts],
        "retrieval_hit": (
            contains_all(joined, item["expected"]) if item["expected"] else None
        ),
        "done": True,
    }

    if not retrieval_only:

        result = rag_chat.answer_question(item["question"], contexts)

        row["answer"] = result["answer"]
        row["attempts"] = result["attempts"]
        row["verified"] = result["verified"]

        if item.get("type") == "unanswerable":
            row["correct"] = not result["found"]
        else:
            row["correct"] = contains_all(result["answer"], item["expected"])

    row["seconds"] = round(time.time() - started, 1)

    return row


def load_results():

    if not os.path.exists(RESULTS_FILE):
        return {}

    try:
        with open(RESULTS_FILE, encoding="utf-8") as handle:
            return {row["id"]: row for row in json.load(handle)}

    except (OSError, json.JSONDecodeError, KeyError):
        return {}


def save_results(results, order):

    rows = [results[key] for key in order if key in results]

    with open(RESULTS_FILE, "w", encoding="utf-8") as handle:
        json.dump(rows, handle, ensure_ascii=False, indent=2)


def summarize(rows, retrieval_only):

    answerable = [r for r in rows if r["retrieval_hit"] is not None]
    hits = sum(1 for r in answerable if r["retrieval_hit"])

    print("\n=== Summary ===")
    print(f"Questions evaluated: {len(rows)}")

    if answerable:
        print(f"Retrieval hit: {hits}/{len(answerable)} ({hits / len(answerable):.0%})")

    if retrieval_only:
        return

    full = [r for r in rows if "correct" in r]

    if not full:
        return

    on_doc = [r for r in full if r["type"] != "unanswerable"]
    off_doc = [r for r in full if r["type"] == "unanswerable"]

    if on_doc:
        right = sum(1 for r in on_doc if r["correct"])
        print(f"Answers correct: {right}/{len(on_doc)} ({right / len(on_doc):.0%})")

    if off_doc:
        right = sum(1 for r in off_doc if r["correct"])
        print(f"Correctly refused (not in document): {right}/{len(off_doc)}")

    verified = sum(1 for r in full if r["verified"])
    print(f"Numbers verified against the document: {verified}/{len(full)}")
    print(f"Average time per question: {sum(r['seconds'] for r in full) / len(full):.1f}s")


def main():

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pdf", default="samples/contoh.pdf")
    parser.add_argument("--questions", default="eval_questions.json")
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--reindex", action="store_true")
    parser.add_argument("--sleep", type=float, default=6.0, help="seconds between questions")
    args = parser.parse_args()

    with open(args.questions, encoding="utf-8") as handle:
        questions = json.load(handle)

    source = ensure_indexed(args.pdf, args.reindex)

    results = load_results()
    order = [item["id"] for item in questions]

    for number, item in enumerate(questions, start=1):

        previous = results.get(item["id"])

        needs_answer = not args.retrieval_only and previous and "correct" not in previous

        if previous and previous.get("done") and not needs_answer:
            print(f"[{number}/{len(questions)}] {item['id']}: skipped (already evaluated)")
            continue

        try:
            row = evaluate_question(item, source, args.retrieval_only)

        except llm.DailyQuotaExceeded as error:
            print(f"\nSTOPPED: {error}")
            print("Progress is saved. Run the same command again later to continue.")
            break

        except Exception as error:
            print(f"[{number}/{len(questions)}] {item['id']}: ERROR {error}")
            continue

        results[item["id"]] = row
        save_results(results, order)

        status = row.get("correct", row["retrieval_hit"])
        print(f"[{number}/{len(questions)}] {item['id']}: {'ok' if status else 'MISS'} ({row['seconds']}s)")

        time.sleep(args.sleep)

    summarize([results[key] for key in order if key in results], args.retrieval_only)
    print(f"Details saved to {RESULTS_FILE}")


if __name__ == "__main__":
    main()
