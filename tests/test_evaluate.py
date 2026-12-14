import json

import pymupdf
import pytest

import config
import evaluate
import fakes
import llm


def test_numbers_match_regardless_of_decimal_separator():
    assert evaluate.contains("accuracy was 93.61%", "93,61")
    assert evaluate.contains("jumlahnya 2,423 ulasan", "2.423")


def test_numbers_must_match_whole():
    assert not evaluate.contains("the value 10,41", "0,41")
    assert not evaluate.contains("15.000 features", "5.000")


def test_text_matching_ignores_accents_and_case():
    assert evaluate.contains("The Naive Bayes model", "Naïve Bayes")


def test_full_run_with_fakes_and_resume(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(evaluate, "RESULTS_FILE", str(tmp_path / "results.json"))
    monkeypatch.setattr(llm, "embed_texts", fakes.fake_embed_texts)
    monkeypatch.setattr(llm, "embed_query", fakes.fake_embed_query)
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 90), "Gamma reached an accuracy of 94,10 percent.", fontsize=10)
    pdf = tmp_path / "paper.pdf"
    doc.save(pdf)

    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([
        {"id": "acc", "type": "fact", "question": "What accuracy did Gamma reach?", "expected": ["94,10"]},
        {"id": "ceo", "type": "unanswerable", "question": "Who is the CEO?", "expected": []},
    ]))

    calls = {"n": 0}

    def model(prompt, **kwargs):
        calls["n"] += 1
        if "Who is the CEO" in prompt:
            return json.dumps({"found": False, "answer": "Not in the document.", "evidence": []})
        return json.dumps({"found": True, "answer": "Gamma: 94,10%", "evidence": []})

    monkeypatch.setattr(llm, "generate_text", model)
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pdf", str(pdf), "--questions", str(questions)])

    evaluate.main()

    rows = json.loads((tmp_path / "results.json").read_text())
    assert [r["correct"] for r in rows] == [True, True]
    assert rows[0]["retrieval_hit"] is True and rows[1]["retrieval_hit"] is None
    assert calls["n"] == 2

    evaluate.main()                      # second run: everything is skipped
    assert calls["n"] == 2


def test_run_stops_cleanly_when_daily_quota_is_reached(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(evaluate, "RESULTS_FILE", str(tmp_path / "results.json"))
    monkeypatch.setattr(llm, "embed_texts", fakes.fake_embed_texts)
    monkeypatch.setattr(llm, "embed_query", fakes.fake_embed_query)
    monkeypatch.setattr(evaluate.time, "sleep", lambda s: None)

    doc = pymupdf.open()
    doc.new_page().insert_text((72, 90), "Gamma reached an accuracy of 94,10 percent.", fontsize=10)
    pdf = tmp_path / "paper.pdf"
    doc.save(pdf)

    questions = tmp_path / "q.json"
    questions.write_text(json.dumps([
        {"id": "a", "question": "accuracy of Gamma?", "expected": ["94,10"]},
        {"id": "b", "question": "accuracy of Gamma again?", "expected": ["94,10"]},
    ]))

    def out_of_quota(*args, **kwargs):
        raise llm.DailyQuotaExceeded("Daily free-tier quota reached.")

    monkeypatch.setattr(llm, "generate_text", out_of_quota)
    monkeypatch.setattr("sys.argv", ["evaluate.py", "--pdf", str(pdf), "--questions", str(questions)])

    evaluate.main()                      # must not raise

    assert not (tmp_path / "results.json").exists()
