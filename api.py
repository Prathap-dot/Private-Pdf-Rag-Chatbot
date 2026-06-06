from __future__ import annotations

import re
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import HTMLResponse

from . import __version__
from .models import (
    CorpusStats,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from .service import RAGService, get_rag_service
from .ui import INDEX_HTML

app = FastAPI(
    title="Private PDF RAG",
    version=__version__,
    description="Traceable question answering over a private PDF corpus.",
)


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index() -> str:
    return INDEX_HTML


@app.get("/api/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "version": __version__}


@app.get("/api/stats", response_model=CorpusStats)
async def stats(
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> CorpusStats:
    return await run_in_threadpool(service.stats)


@app.post("/api/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> QueryResponse:
    try:
        return await run_in_threadpool(
            service.query,
            request.question.strip(),
            request.top_k,
            request.use_reranker,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Query failed: {exc}") from exc


@app.post("/api/ingest", response_model=IngestResponse)
async def ingest(
    request: IngestRequest,
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> IngestResponse:
    return await run_in_threadpool(service.ingestion.ingest, request.paths, request.force)


def _safe_filename(filename: str | None) -> str:
    name = Path(filename or "upload.pdf").name
    name = re.sub(r"[^A-Za-z0-9._ -]", "_", name).strip(". ")
    if not name.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are accepted")
    return name or "upload.pdf"


@app.post("/api/upload")
async def upload(
    files: Annotated[list[UploadFile], File()],
    service: Annotated[RAGService, Depends(get_rag_service)],
) -> dict[str, list[str]]:
    saved: list[str] = []
    max_bytes = service.settings.max_upload_mb * 1024 * 1024
    for upload_file in files:
        filename = _safe_filename(upload_file.filename)
        destination = service.settings.pdf_dir / filename
        size = 0
        with destination.open("wb") as output:
            while block := await upload_file.read(1024 * 1024):
                size += len(block)
                if size > max_bytes:
                    output.close()
                    destination.unlink(missing_ok=True)
                    raise HTTPException(
                        status_code=413,
                        detail=f"{filename} exceeds {service.settings.max_upload_mb} MB",
                    )
                output.write(block)
        await upload_file.close()
        saved.append(str(destination.resolve()))
    return {"saved": saved}
