"""Offline tests: no API key, no network. Gemini is replaced by fakes."""
import json

import pymupdf
import pytest

import config
import document_processor as dp
import fakes
import llm
import rag_chat as rc


# ---------------------------------------------------------------- fixtures

@pytest.fixture()
def sample_pdf(tmp_path):
    """A one-page PDF with a borderless table, like many journal papers."""
    doc = pymupdf.open()
    page = doc.new_page()

    page.insert_text((72, 90), "Table 1. Model comparison (%)", fontsize=10)

    columns = [72, 200, 300, 400]
    rows = [
        ["Model", "Accuracy", "Precision", "Recall"],
        ["Alpha", "81,50", "80,10", "79,25"],
        ["Beta", "90,25", "91,40", "88,75"],
        ["Gamma", "94,10", "93,65", "92,30"],
    ]

    for r, row in enumerate(rows):
        for c, cell in enumerate(row):
            page.insert_text((columns[c], 120 + r * 16), cell, fontsize=10)

    page.insert_text(
        (72, 220),
        "Gamma gave the best accuracy of the three models in this experiment.",
        fontsize=10,
    )

    path = tmp_path / "sample.pdf"
    doc.save(path)

    return str(path)


@pytest.fixture()
def indexed(tmp_path, monkeypatch, sample_pdf):
    """The sample PDF indexed in a temporary ChromaDB with fake embeddings."""
    monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(llm, "embed_texts", fakes.fake_embed_texts)
    monkeypatch.setattr(llm, "embed_query", fakes.fake_embed_query)

    dp.ingest_pdf(sample_pdf, "sample.pdf")

    return "sample.pdf"


# ------------------------------------------------------------ table parsing

def test_table_rows_are_self_contained(sample_pdf):
    text = dp.extract_text_from_pdf(sample_pdf)[0]["text"]

    beta = next(line for line in text.splitlines() if "Beta" in line)

    # row label, column name and value must be on the same line
    assert "Accuracy 90,25" in beta
    assert "Recall 88,75" in beta
    assert "Table 1" in beta


def test_rows_do_not_leak_into_each_other(sample_pdf):
    text = dp.extract_text_from_pdf(sample_pdf)[0]["text"]

    alpha = next(line for line in text.splitlines() if "Alpha" in line)

    assert "90,25" not in alpha and "94,10" not in alpha


# ------------------------------------------------------------ verification

def test_numbers_treat_comma_and_dot_alike():
    assert rc.numbers_in("93,61% and 93.61") == {"93.61"}


def test_small_whole_numbers_are_not_significant():
    found = rc.numbers_in("Table 5, page 9, accuracy 93,61%, TP = 445", significant_only=True)

    assert found == {"93.61", "445"}


def test_unverified_numbers_flags_values_missing_from_context():
    contexts = [{"text": "XGBoost accuracy 93,61; precision 95,70", "source": "a.pdf", "page": 1}]

    assert rc.unverified_numbers("XGBoost: 93,61% and 0,957", contexts) == ["0.957"]
    assert rc.unverified_numbers("XGBoost: 93,61%", contexts) == []


def test_supported_evidence_drops_invented_quotes():
    contexts = [{"text": "Gamma gave the best accuracy of all models.", "source": "a.pdf", "page": 3}]

    kept = rc.supported_evidence(
        [
            {"source": "S1", "quote": "Gamma gave the best accuracy"},
            {"source": "S1", "quote": "Delta was clearly the worst model"},
        ],
        contexts,
    )

    assert len(kept) == 1
    assert kept[0]["page"] == 3


# --------------------------------------------------------------- retrieval

def test_retrieval_finds_the_table_row(indexed):
    contexts = rc.retrieve_documents("What is the accuracy of Gamma?", n_results=3)

    assert contexts
    assert any("Gamma" in c["text"] and "94,10" in c["text"] for c in contexts)


def test_retrieval_works_when_embeddings_fail(indexed, monkeypatch):
    def broken(_):
        raise RuntimeError("embedding service down")

    monkeypatch.setattr(llm, "embed_query", broken)

    contexts = rc.retrieve_documents("accuracy of Gamma", n_results=3)

    assert any("Gamma" in c["text"] for c in contexts)


def test_retrieval_with_empty_question_returns_nothing(indexed):
    assert rc.retrieve_documents("   ") == []


# ------------------------------------------------------------ answer flow

def _reply(answer, found=True, evidence=None):
    return json.dumps({"found": found, "answer": answer, "evidence": evidence or []})


def test_clean_answer_is_verified_in_one_call(indexed, monkeypatch):
    calls = []

    def model(prompt, system=None, json_output=False, **kwargs):
        calls.append(prompt)
        return _reply(
            "Gamma: accuracy 94,10% (page 1).",
            evidence=[{"source": "S1", "quote": "Accuracy 94,10"}],
        )

    monkeypatch.setattr(llm, "generate_text", model)

    contexts = rc.retrieve_documents("accuracy of Gamma", n_results=3)
    result = rc.answer_question("What is the accuracy of Gamma?", contexts)

    assert result["verified"] and result["attempts"] == 1
    assert len(calls) == 1
    assert result["evidence"]


def test_invented_number_triggers_one_repair(indexed, monkeypatch):
    replies = iter([
        _reply("Gamma: accuracy 99,99%."),          # not in the document
        _reply("Gamma: accuracy 94,10%."),          # corrected
    ])
    monkeypatch.setattr(llm, "generate_text", lambda *a, **k: next(replies))

    contexts = rc.retrieve_documents("accuracy of Gamma", n_results=3)
    result = rc.answer_question("What is the accuracy of Gamma?", contexts)

    assert result["attempts"] == 2
    assert result["verified"]
    assert "94,10" in result["answer"]


def test_unrepairable_answer_is_flagged_not_hidden(indexed, monkeypatch):
    monkeypatch.setattr(llm, "generate_text", lambda *a, **k: _reply("Gamma: accuracy 99,99%."))

    contexts = rc.retrieve_documents("accuracy of Gamma", n_results=3)
    result = rc.answer_question("What is the accuracy of Gamma?", contexts)
    text = rc.generate_answer("What is the accuracy of Gamma?", contexts)

    assert not result["verified"]
    assert result["unverified_values"] == ["99.99"]
    assert "could not be verified" in text


def test_not_found_is_returned_as_is(indexed, monkeypatch):
    monkeypatch.setattr(
        llm, "generate_text",
        lambda *a, **k: _reply("The document does not mention this.", found=False),
    )

    contexts = rc.retrieve_documents("accuracy of Gamma", n_results=3)
    result = rc.answer_question("Who is the CEO?", contexts)

    assert result["found"] is False
    assert result["attempts"] == 1


def test_plain_text_reply_is_tolerated(indexed, monkeypatch):
    monkeypatch.setattr(llm, "generate_text", lambda *a, **k: "Gamma has accuracy 94,10.")

    contexts = rc.retrieve_documents("accuracy of Gamma", n_results=3)

    assert "94,10" in rc.generate_answer("accuracy of Gamma?", contexts)


def test_no_contexts_gives_not_found():
    assert rc.answer_question("anything", [])["answer"] == rc.NOT_FOUND


def test_questions_in_english_expand_to_indonesian_terms():
    tokens = rc.query_tokens("What percentage of reviews were written in English?")

    assert "persentase" in tokens and "inggris" in tokens
