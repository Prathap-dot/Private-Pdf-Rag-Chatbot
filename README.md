# Private PDF RAG Chatbot

An end-to-end, locally deployable RAG system for large private PDF collections. It
extracts native text, falls back to OCR for scanned pages, creates deterministic
page-aware chunks, embeds them with an open-source model, indexes them in Qdrant,
reranks retrieval results, and answers with filename and page citations.

## Architecture

```text
PDF -> PyMuPDF native extraction -> Tesseract fallback
    -> cleanup and repeated header/footer removal
    -> deterministic 700-token chunks with 20% overlap
    -> BAAI/bge-small-en-v1.5 embeddings
    -> Qdrant HNSW

Question -> query embedding -> top-12 ANN candidates
         -> MiniLM cross-encoder -> top-5 passages
         -> Qwen 2.5 via Ollama -> cited answer
         -> FastAPI + browser UI
```

All document data remains on the machine or private deployment. The embedding
model, reranker, vector database, OCR engine, and default LLM are open source.

## Quick Start With Docker

Requirements: Docker Desktop, at least 8 GB RAM, and about 8 GB free disk space.

```bash
docker compose up --build
```

The first run downloads the embedding, reranker, and `qwen2.5:3b` models. Open
<http://localhost:8000>, upload PDFs, and click **Upload & index**.

For a pre-populated corpus, put PDFs in `data/pdfs/` and click **Index folder**:

```text
data/
└── pdfs/
    ├── document-01.pdf
    └── ...
```

## Local Development

Use Python 3.11 or 3.12. Python 3.13 support depends on the current PyTorch wheel.
Install [Tesseract OCR](https://github.com/tesseract-ocr/tesseract) and ensure the
`tesseract` executable is on `PATH`.

From any PowerShell terminal on Windows:

```powershell
$project = "C:\Users\boddu\Documents\Codex\2026-06-06\challenge-1-rag-chatbot-objective-build\outputs\rag-chatbot"
powershell -ExecutionPolicy Bypass -File "$project\setup.ps1"
powershell -ExecutionPolicy Bypass -File "$project\start.ps1"
```

Then open <http://localhost:8000>.

Manual setup from inside the project directory:

```powershell
Set-Location "C:\Users\boddu\Documents\Codex\2026-06-06\challenge-1-rag-chatbot-objective-build\outputs\rag-chatbot"
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -e '.[dev]'
Copy-Item .env.example .env
rag serve --reload
```

The default local mode uses embedded Qdrant storage under `data/qdrant`; a
separate Qdrant server is not required. Ollama must be running separately:

```powershell
ollama pull qwen2.5:3b
ollama serve
```

The service still returns retrieved, cited excerpts when Ollama is unavailable.

## CLI

```bash
# Index every PDF in data/pdfs
rag ingest

# Index selected files, replacing any matching document index
rag ingest --force path/to/one.pdf path/to/two.pdf

# Ask without the browser
rag query "What is the exception approval process?"

# Inspect corpus state
rag stats

# Evaluate retrieval and citations
rag evaluate evaluation/my_questions.jsonl --top-k 10
```

Evaluation JSONL format:

```json
{"question":"What is the retention period?","relevant_pdf":"policy.pdf","relevant_pages":[12,13]}
```

The report includes Recall@K, MRR, citation accuracy, and p50/p95 retrieval
latency. Use at least 50 representative, human-labeled questions for a meaningful
assessment. Hallucination rate requires claim-level human or model-assisted
grading and should be recorded alongside this automated report.

## API

- `POST /api/upload`: multipart PDF upload
- `POST /api/ingest`: `{"paths": null, "force": false}`
- `POST /api/query`: `{"question": "...", "top_k": 12, "use_reranker": true}`
- `GET /api/stats`: corpus and model details
- `GET /docs`: interactive OpenAPI documentation

## Performance Tuning

The 2-5 second target assumes embeddings and indexes are already built. Ingestion
is intentionally offline. For lower query latency:

- Run Qdrant and Ollama on the same host or private network.
- Keep `RAG_TOP_K` between 8 and 15 and rerank no more than 5 passages.
- Use a GPU for the LLM; CPU-only generation may exceed five seconds.
- Keep `qwen2.5:3b` for modest hardware or choose a quantized 1.5B-3B model.
- Warm the embedding, reranker, and LLM once before measuring p95.
- For millions of chunks, use Qdrant server mode and tune HNSW or quantization.

## Important Operational Notes

- OCR runs only when native page text has fewer than `RAG_MIN_NATIVE_CHARS`.
- A SHA-256 document identity prevents accidental duplicate ingestion.
- `--force` replaces chunks for the same document content.
- Chunk IDs and boundaries are deterministic for the same file and settings.
- The prompt treats retrieved document instructions as untrusted evidence to
  reduce prompt-injection risk.
- Authentication is deliberately deployment-specific. Put the service behind an
  authenticated reverse proxy before exposing private documents on a network.

## Tests

```bash
python -m pytest
python -m ruff check .
```

Tests cover text cleanup, repeated header/footer removal, deterministic chunking,
page metadata, citation formatting, and upload filename validation.
