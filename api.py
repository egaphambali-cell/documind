"""REST API for DocuMind: upload PDFs, ask questions, summarise, manage documents."""
import os
import uuid

import chromadb
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

import config
import llm
from document_processor import build_chunks, extract_text_from_pdf, store_chunks_in_chromadb
from rag_chat import NoDocumentsError, answer_question, retrieve_documents
from summarizer import summarize_pages

app = FastAPI(
    title="DocuMind API",
    description="Ask questions about your PDF documents (RAG with Gemini).",
    version="2.0.0",
)


# ==========================================
# 1. REQUEST MODELS AND HELPERS
# ==========================================

class QuestionRequest(BaseModel):
    question: str = Field(
        min_length=1,
        description="Question about the uploaded documents",
    )
    document: str | None = Field(
        default=None,
        max_length=300,
        description="Stored filename of one document to search. Leave empty to search all documents.",
    )


class SummarizeRequest(BaseModel):
    filename: str = Field(
        min_length=1,
        description="Uploaded PDF filename",
    )


def _http_error(error, action):
    """Translate model/configuration errors into HTTP errors."""

    if isinstance(error, llm.DailyQuotaExceeded):
        return HTTPException(status_code=429, detail=str(error))

    if isinstance(error, llm.LLMConfigError):
        return HTTPException(status_code=500, detail=str(error))

    return HTTPException(status_code=500, detail=f"Failed to {action}: {error}")


def _document_exists(filename):
    """True when at least one chunk of this stored filename is indexed."""

    client = chromadb.PersistentClient(path=config.CHROMA_PATH)
    collection = client.get_collection(name=config.COLLECTION_NAME)
    found = collection.get(where={"source": filename}, limit=1)

    return bool(found.get("ids"))


def _find_pdf(filename):
    """Locate an uploaded PDF by its stored name or by its original name."""

    os.makedirs(config.UPLOAD_DIR, exist_ok=True)

    path = os.path.join(config.UPLOAD_DIR, filename)

    if os.path.isfile(path):
        return path

    for stored in os.listdir(config.UPLOAD_DIR):
        if stored.endswith("_" + filename):
            return os.path.join(config.UPLOAD_DIR, stored)

    raise HTTPException(status_code=404, detail="PDF document not found.")


# ==========================================
# 2. ROOT AND HEALTH
# ==========================================

@app.get("/")
def home():

    return {
        "application": "DocuMind",
        "message": "Welcome to the DocuMind API",
        "status": "running",
        "version": "2.0.0",
    }


@app.get("/health")
def health_check():

    configured = all(
        os.getenv(name)
        for name in ("GEMINI_API_KEY", "GEMINI_MODEL", "GEMINI_EMBEDDING_MODEL")
    )

    return {
        "status": "healthy",
        "application": "DocuMind",
        "version": "2.0.0",
        "gemini_configured": bool(configured),
    }


# ==========================================
# 3. ASK
# ==========================================

@app.post("/ask")
def ask_document(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=422, detail="Question cannot be empty.")

    document = (request.document or "").strip() or None

    try:

        contexts = retrieve_documents(question, document_filter=document)

        if not contexts:

            if document and not _document_exists(document):
                raise HTTPException(
                    status_code=404,
                    detail="Document not found. It may have been deleted.",
                )

            return {
                "question": question,
                "answer": "No relevant information was found in the uploaded documents.",
                "sources": [],
                "total_contexts": 0,
                "evidence": [],
                "verified": True,
                "unverified_values": [],
            }

        result = answer_question(question, contexts)

        answer = result["answer"]

        if result["unverified_values"]:
            answer += (
                "\n\nNote: these values could not be verified in the document: "
                + ", ".join(result["unverified_values"])
            )

        # Pages the answer actually cites come first.
        cited = [(item["source"], item["page"]) for item in result["evidence"]]
        ordered = sorted(
            contexts,
            key=lambda item: (item["source"], item["page"]) not in cited,
        )

        sources = []

        for item in ordered:

            info = {"document": item["source"], "page": item["page"]}

            if info not in sources:
                sources.append(info)

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "total_contexts": len(contexts),
            "evidence": result["evidence"],
            "verified": result["verified"],
            "unverified_values": result["unverified_values"],
        }

    except NoDocumentsError as error:
        raise HTTPException(status_code=404, detail=str(error))

    except HTTPException:
        raise

    except Exception as error:
        raise _http_error(error, "process the question")


# ==========================================
# 4. SUMMARIZE
# ==========================================

@app.post("/summarize")
def summarize_document(request: SummarizeRequest):

    filename = request.filename.strip()

    if not filename or os.path.basename(filename) != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    file_path = _find_pdf(filename)

    if not file_path.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files can be summarized.")

    try:

        pages = extract_text_from_pdf(file_path)

        if not pages:
            raise HTTPException(status_code=400, detail="No extractable text found in PDF.")

        summary = summarize_pages(pages)

        return {
            "status": "success",
            "filename": filename,
            "total_pages": len(pages),
            "summary": summary,
            "sources": [
                {"page": page["page"]}
                for page in pages
                if page.get("text", "").strip()
            ],
        }

    except HTTPException:
        raise

    except Exception as error:
        raise _http_error(error, "summarize the document")


# ==========================================
# 5. UPLOAD
# ==========================================

@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):

    os.makedirs(config.UPLOAD_DIR, exist_ok=True)

    original_filename = os.path.basename(file.filename or "")

    if not original_filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    file_content = await file.read()

    if not file_content:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    if len(file_content) > config.MAX_FILE_SIZE:
        raise HTTPException(status_code=413, detail="File size exceeds 20 MB.")

    if not file_content.startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="Invalid PDF file.")

    stored_filename = f"{uuid.uuid4().hex}_{original_filename}"
    file_path = os.path.join(config.UPLOAD_DIR, stored_filename)

    upload_success = False

    try:

        with open(file_path, "wb") as pdf_file:
            pdf_file.write(file_content)

        pages = extract_text_from_pdf(file_path)

        if not pages:
            raise HTTPException(status_code=400, detail="No extractable text found in PDF.")

        all_chunks = build_chunks(pages)

        if not all_chunks:
            raise HTTPException(status_code=400, detail="No text chunks found in PDF.")

        store_chunks_in_chromadb(all_chunks, stored_filename)

        client = chromadb.PersistentClient(path=config.CHROMA_PATH)
        collection = client.get_collection(name=config.COLLECTION_NAME)

        upload_success = True

        return {
            "status": "success",
            "message": "PDF uploaded successfully.",
            "filename": original_filename,
            "stored_filename": stored_filename,
            "total_pages": len(pages),
            "total_chunks": len(all_chunks),
            "database_total_chunks": collection.count(),
        }

    except HTTPException:
        raise

    except Exception as error:
        raise _http_error(error, "upload the document")

    finally:

        if not upload_success and os.path.exists(file_path):
            os.remove(file_path)


# ==========================================
# 6. LIST AND DELETE DOCUMENTS
# ==========================================

@app.get("/documents")
def get_documents():

    try:

        client = chromadb.PersistentClient(path=config.CHROMA_PATH)

        try:
            collection = client.get_collection(name=config.COLLECTION_NAME)
        except Exception:
            return {"total_documents": 0, "documents": []}

        result = collection.get(include=["metadatas"])

        document_counts = {}

        for metadata in result["metadatas"]:

            source = (metadata or {}).get("source")

            if source:
                document_counts[source] = document_counts.get(source, 0) + 1

        documents = [
            {"filename": filename, "total_chunks": total}
            for filename, total in document_counts.items()
        ]

        return {"total_documents": len(documents), "documents": documents}

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to retrieve documents: {error}",
        )


@app.delete("/documents/{filename}")
def delete_document(filename: str):

    if not filename or os.path.basename(filename) != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    try:

        client = chromadb.PersistentClient(path=config.CHROMA_PATH)
        collection = client.get_collection(name=config.COLLECTION_NAME)

        result = collection.get(where={"source": filename}, include=["metadatas"])
        ids = result["ids"]

        if not ids:
            raise HTTPException(status_code=404, detail="Document not found in database.")

        collection.delete(ids=ids)

        file_path = os.path.join(config.UPLOAD_DIR, filename)

        if os.path.isfile(file_path):
            os.remove(file_path)

        return {
            "status": "success",
            "message": "Document deleted successfully.",
            "filename": filename,
            "deleted_chunks": len(ids),
        }

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Failed to delete document: {error}",
        )