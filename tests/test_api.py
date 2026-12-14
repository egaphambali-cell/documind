"""API tests with FastAPI's TestClient and fake Gemini calls."""
import io
import json

import pymupdf
import pytest
from fastapi.testclient import TestClient

import config
import fakes
import llm


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CHROMA_PATH", str(tmp_path / "chroma"))
    monkeypatch.setattr(config, "UPLOAD_DIR", str(tmp_path / "uploads"))
    monkeypatch.setattr(llm, "embed_texts", fakes.fake_embed_texts)
    monkeypatch.setattr(llm, "embed_query", fakes.fake_embed_query)

    import api

    return TestClient(api.app)


def make_pdf():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 90), "Gamma gave the best accuracy of 94,10 percent in the experiment.", fontsize=10)
    return doc.tobytes()


def upload(client):
    return client.post("/upload", files={"file": ("paper.pdf", io.BytesIO(make_pdf()), "application/pdf")})


def test_ask_before_any_upload_returns_404(client):
    response = client.post("/ask", json={"question": "anything?"})

    assert response.status_code == 404
    assert "No documents" in response.json()["detail"]


def test_upload_list_ask_delete(client, monkeypatch):
    uploaded = upload(client)
    assert uploaded.status_code == 200, uploaded.text

    stored = uploaded.json()["stored_filename"]
    assert client.get("/documents").json()["total_documents"] == 1

    monkeypatch.setattr(
        llm, "generate_text",
        lambda *a, **k: json.dumps({
            "found": True,
            "answer": "Gamma reached 94,10 (page 1).",
            "evidence": [{"source": "S1", "quote": "best accuracy of 94,10 percent"}],
        }),
    )

    answer = client.post("/ask", json={"question": "What accuracy did Gamma reach?"}).json()

    assert "94,10" in answer["answer"]
    assert answer["verified"] is True
    assert answer["sources"][0]["page"] == 1
    assert answer["evidence"][0]["page"] == 1

    deleted = client.delete(f"/documents/{stored}")
    assert deleted.status_code == 200
    assert client.get("/documents").json()["total_documents"] == 0


def test_upload_rejects_non_pdf(client):
    response = client.post("/upload", files={"file": ("notes.txt", io.BytesIO(b"hello"), "text/plain")})

    assert response.status_code == 400


def test_quota_error_is_reported_as_429(client, monkeypatch):
    upload(client)

    def out_of_quota(*args, **kwargs):
        raise llm.DailyQuotaExceeded("Daily free-tier quota reached.")

    monkeypatch.setattr(llm, "generate_text", out_of_quota)

    response = client.post("/ask", json={"question": "What accuracy did Gamma reach?"})

    assert response.status_code == 429


def test_summarize_uses_one_model_call(client, monkeypatch):
    stored = upload(client).json()["stored_filename"]
    calls = []

    def model(prompt, **kwargs):
        calls.append(prompt)
        return "## Overview\nGamma was best (page 1)."

    monkeypatch.setattr(llm, "generate_text", model)

    response = client.post("/summarize", json={"filename": stored})

    assert response.status_code == 200
    assert "Overview" in response.json()["summary"]
    assert len(calls) == 1


def test_health_reports_configuration(client, monkeypatch):
    for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_EMBEDDING_MODEL"):
        monkeypatch.delenv(name, raising=False)

    assert client.get("/health").json()["gemini_configured"] is False


def make_second_pdf():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 90), "Delta reached an accuracy of 71,20 percent on the other dataset.", fontsize=10)
    return doc.tobytes()


def upload_second(client):
    return client.post("/upload", files={"file": ("other.pdf", io.BytesIO(make_second_pdf()), "application/pdf")})


def fake_model(monkeypatch):
    monkeypatch.setattr(
        llm, "generate_text",
        lambda *a, **k: json.dumps({"found": True, "answer": "Answer (page 1).", "evidence": []}),
    )


def test_ask_can_be_limited_to_one_document(client, monkeypatch):
    first = upload(client).json()["stored_filename"]
    second = upload_second(client).json()["stored_filename"]
    fake_model(monkeypatch)

    question = "What accuracy was reached?"

    everything = client.post("/ask", json={"question": question}).json()
    only_first = client.post("/ask", json={"question": question, "document": first}).json()
    only_second = client.post("/ask", json={"question": question, "document": second}).json()

    assert {s["document"] for s in everything["sources"]} == {first, second}
    assert {s["document"] for s in only_first["sources"]} == {first}
    assert {s["document"] for s in only_second["sources"]} == {second}


def test_empty_document_means_all_documents(client, monkeypatch):
    first = upload(client).json()["stored_filename"]
    second = upload_second(client).json()["stored_filename"]
    fake_model(monkeypatch)

    result = client.post("/ask", json={"question": "What accuracy was reached?", "document": "  "}).json()

    assert {s["document"] for s in result["sources"]} == {first, second}


def test_ask_unknown_document_returns_404(client, monkeypatch):
    upload(client)
    fake_model(monkeypatch)

    response = client.post("/ask", json={"question": "What accuracy was reached?", "document": "missing.pdf"})

    assert response.status_code == 404
    assert "not found" in response.json()["detail"].lower()