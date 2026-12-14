# DocuMind

Ask questions about your PDF documents and get answers that point back to the exact page and quote.

DocuMind is a retrieval-augmented generation (RAG) app built with Python, FastAPI, Streamlit, ChromaDB and the Google Gemini API. It reads PDFs (including two-column papers and borderless tables), finds the relevant passages with hybrid keyword + vector search, asks Gemini to answer from those passages only, and then **checks the answer against the document** before showing it.

![DocuMind chat](docs/chat-pdf.png)

## Features

- **Hybrid retrieval**: BM25 keyword search and Gemini embeddings, combined with reciprocal rank fusion.
- **Table-aware parsing**: tables are turned into one self-contained line per row (table caption, row label, column name and value), so a number can never be separated from the item it belongs to.
- **Reading-order aware**: two-column pages are read column by column.
- **Ask about**: search all documents or limit a question to one document from the chat page.
- **Grounded answers**: the model must answer only from the retrieved text and return evidence quotes.
- **Verification layer**: every number in an answer must occur in the retrieved text and every quote must exist verbatim. If a value cannot be verified, the model gets one automatic repair attempt; if it still fails the answer is shown with a warning instead of being silently trusted.
- **Honest refusals**: questions that are not covered by the document are answered with "not found".
- **Cross-language questions**: ask in English about an Indonesian document (and the reverse).
- **One-call summaries**: a whole paper is summarised in a single long-context request.
- **REST API** (FastAPI) and a **Streamlit** interface that uses it.
- **Offline test suite** (no API key needed) and an **evaluation script** with expected values.

## How it works

```
PDF -> text + tables (PyMuPDF) -> chunks -> Gemini embeddings -> ChromaDB
                                                  |
question -> BM25 + vector search -> rank fusion -> top contexts
         -> Gemini (JSON answer + evidence quotes)
         -> check numbers and quotes against the contexts
              |-- unverified values -> one repair attempt -> warning if still unverified
              '-- verified -> answer with sources and evidence
```

## Why this version exists: a bug story

The first version ran a tiny local model (Ollama, 0.5B parameters). For the question *"What are the accuracy and macro F1-score of Naive Bayes, SVM and XGBoost?"* it answered with numbers that were all wrong: it gave 93.61 for Naive Bayes (that is XGBoost's accuracy) and 0.957 / 0.9759 as macro F1 (those are XGBoost's precision and recall from a worked example). The correct values are in the paper's tables:

| Algorithm | Accuracy | Macro F1 |
|---|---|---|
| Naive Bayes | 85.77 | 63.15 |
| SVM | 93.20 | 63.11 |
| XGBoost | 93.61 | 66.68 |

Digging into it showed that the retrieval was fine (the right pages came back) and that the failure had three causes:

1. **Tables lost their structure.** The tables were stored as one value per line, so "93,61" was no longer linked to "XGBoost" or "Accuracy". PyMuPDF's borderless-table detection (`strategy="text"`) reads them correctly, but the old code only tried the ruled-table mode.
2. **The old safety filter was too weak.** It only checked that a number exists *somewhere* in the context, so a number attached to the wrong algorithm passed.
3. **The model was too small** to combine several items and metrics reliably.

While fixing this, tests uncovered more problems that are now fixed: a caption sitting just below a table was assigned to the wrong table, the two-column detection failed with newer PyMuPDF versions (which return one block per line), and BM25 returned nothing for documents with a single chunk.

## Setup

Requires Python 3.10+ and a Gemini API key from [Google AI Studio](https://aistudio.google.com/).

```bash
git clone https://github.com/egaphambali-cell/documind.git
cd documind
python -m venv .venv
.venv\Scripts\activate            # macOS / Linux: source .venv/bin/activate
pip install -r requirements.txt
copy .env.example .env            # macOS / Linux: cp .env.example .env
```

Edit `.env`, then list the models your key can use and fill in `GEMINI_MODEL` (a Flash model) and `GEMINI_EMBEDDING_MODEL`:

```bash
python list_models.py
```

Start the API and the app (two terminals, or `run.bat` / `run.sh`):

```bash
python -m uvicorn api:app --port 8000
python -m streamlit run app.py
```

Open the Streamlit address, upload a PDF in the Document Library and ask questions in AI Chat.

> **Privacy:** the text of uploaded PDFs and your questions are sent to the Gemini API. Depending on your plan, Google may use data sent through the free tier to improve its products, so check the current terms before uploading confidential documents.

> **Re-indexing:** vectors from different embedding models cannot be mixed. If you change `GEMINI_EMBEDDING_MODEL`, delete the `chroma_db` folder and upload your documents again.

## API

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/upload` | Upload and index a PDF |
| POST | `/ask` | `{"question": "...", "document": "<stored filename, optional>"}` returns answer, sources, evidence, `verified`. Without `document`, every document is searched |
| POST | `/summarize` | `{"filename": "..."}` returns a summary |
| GET | `/documents` | List indexed documents |
| DELETE | `/documents/{filename}` | Remove a document |
| GET | `/health` | Service and configuration status |

Interactive docs are available at `http://127.0.0.1:8000/docs`.

## Tests

```bash
python -m pytest tests -q
```

The 30 tests run offline: Gemini is replaced by deterministic fakes. They cover table extraction, number and quote verification, retrieval (including when embeddings fail), the repair flow, the API endpoints (including searching a single document) and the evaluation script.

## Evaluation

`eval_questions.json` holds 14 questions about a sample paper with the values that must appear in a correct answer (13 answerable questions in Indonesian and English, and 1 question that is not in the document and must be refused). The sample paper is not included in this repository, so the table below comes from my own run; to repeat the evaluation on your own document, adapt the questions file.

```bash
python evaluate.py --retrieval-only   # does the retrieved text contain the answer? (embeddings only)
python evaluate.py                    # full run including answers
```

Place your own PDF in `samples/` and adjust `--pdf` and `--questions` to evaluate on other documents. Results are saved after each question, so a run that stops on the free-tier quota can simply be repeated later.

| Metric | Result |
|---|---|
| Model / embedding model | `gemini-3.5-flash-lite` / `gemini-embedding-001` |
| Retrieval hit (13 questions) | 12 / 13 |
| Answers correct (13 questions) | 12 / 13 |
| Correctly refused (1 question) | 1 / 1 |
| Numbers verified against the document | 14 / 14 |
| Average time per question | 21.4 s (range 3 to 65 s) |

This is a single run on one paper with 14 questions, so treat it as a smoke test, not a benchmark. The one miss is the question about the train/test split: the passage that answers it was not retrieved.

Offline development check (keyword search plus a deterministic stand-in for embeddings, top 6 contexts): the old pipeline retrieved the full answer for 8 of 13 questions, the new one for 13 of 13. This measures chunking and retrieval only; it says nothing about answer quality, which the full run above measures. With real Gemini embeddings the retrieval hit is 12 of 13, as in the table.

## Limitations

- The verification checks that values *exist* in the retrieved text. It cannot prove that a correct number is attached to the right entity; the self-contained table rows make such mix-ups unlikely, not impossible.
- Scanned PDFs (images) are not supported; there is no OCR.
- Table detection works on common layouts. Unusual tables (merged cells, rotated text) can come out imperfectly.
- Retrieval uses the 6 best passages, so questions that need information spread over many pages may be answered partially.
- "Ask about" limits a question to one document or all of them, not to a custom set. The selection and the chat history live in the browser session and reset when the page is reloaded.
- The evaluation is small (14 questions, one paper), and in it one question about the train/test split was not retrieved.
- The free Gemini tier has small daily limits, and Gemini can return temporary overload errors (HTTP 503) that make a request slow or fail.

## Project structure

```
app.py                 Streamlit interface
api.py                 FastAPI service
rag_chat.py            hybrid retrieval, answer generation, verification
document_processor.py  PDF text/table extraction, chunking, embedding, storage
summarizer.py          single-call document summary
llm.py                 Gemini wrapper (embeddings, generation, retries, quota)
config.py              shared settings
evaluate.py            evaluation script
eval_questions.json    evaluation questions with expected values
list_models.py         lists the Gemini models available to your key
run.bat / run.sh       start the API and the app together
requirements.txt       Python dependencies
.env.example           template for your settings and API key
tests/                 offline test suite
samples/               folder for the PDF used by the evaluation
assets/                logo images used by the interface
docs/                  screenshots
.streamlit/            Streamlit theme and settings
```

## Author

Built by Ega Hambali. [GitHub](https://github.com/egaphambali-cell)