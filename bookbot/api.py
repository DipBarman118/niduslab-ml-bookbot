"""FastAPI server exposing POST /ask for the Machine Learning Essentials chatbot."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from bookbot.qa_engine import BookQAEngine, QAEngineError
from bookbot.retriever import HybridRetriever

load_dotenv()

INDEX_DIR = os.getenv("INDEX_DIR", "storage/index")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

_engine: BookQAEngine | None = None
_startup_error: str | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)

    @field_validator("question")
    @classmethod
    def validate_non_whitespace(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Question must not be empty or whitespace only.")
        return cleaned


class SourceItem(BaseModel):
    section: str
    page: int = Field(..., ge=1, le=48)
    type: Literal["text", "table", "figure", "formula"]
    label: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    global _engine, _startup_error
    try:
        retriever = HybridRetriever(
            index_dir=INDEX_DIR,
            embedding_model_name=EMBEDDING_MODEL,
        )
        retriever.load()
        _engine = BookQAEngine(retriever=retriever)
        _startup_error = None
    except FileNotFoundError as exc:
        _engine = None
        _startup_error = str(exc)
    except Exception as exc:
        _engine = None
        _startup_error = f"Failed to initialize BookBot index: {exc}"
    yield


app = FastAPI(
    title="BookBot — Machine Learning Essentials QA API",
    version="1.0.0",
    description="Grounded PDF Q&A API for NidusLab's Machine Learning Essentials.",
    lifespan=lifespan,
)


@app.exception_handler(ValueError)
async def value_error_handler(_request: Request, exc: ValueError):
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.get("/health")
async def health_check() -> dict:
    return {
        "status": "ok" if _engine is not None else "not_ready",
        "index_loaded": _engine is not None,
        "chunks_indexed": _engine.retriever.chunk_count if _engine is not None else 0,
        "gemini_key_configured": bool(os.getenv("GEMINI_API_KEY", "").strip()),
        "error": _startup_error,
    }


@app.post("/ask", response_model=AskResponse)
async def ask_question(payload: AskRequest) -> AskResponse:
    if _engine is None:
        raise HTTPException(
            status_code=503,
            detail=_startup_error
            or "Search index is not loaded. Run 'python tools/ingest_book.py' first.",
        )

    try:
        result = _engine.ask(payload.question)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except QAEngineError as exc:
        msg = str(exc)
        status_code = 503 if "GEMINI_API_KEY" in msg else 502
        raise HTTPException(status_code=status_code, detail=msg) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Unexpected internal error while answering question: {exc}",
        ) from exc

    return AskResponse(
        answer=result.answer,
        sources=[SourceItem(**src.to_dict()) for src in result.sources],
    )
