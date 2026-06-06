from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Private PDF RAG chatbot")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve = subparsers.add_parser("serve", help="Start the API and web UI")
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--reload", action="store_true")

    ingest = subparsers.add_parser("ingest", help="Index PDFs")
    ingest.add_argument("paths", nargs="*", help="PDF paths; defaults to RAG_PDF_DIR")
    ingest.add_argument("--force", action="store_true")

    query = subparsers.add_parser("query", help="Ask a question")
    query.add_argument("question")
    query.add_argument("--top-k", type=int, default=None)
    query.add_argument("--no-reranker", action="store_true")

    evaluate_parser = subparsers.add_parser("evaluate", help="Run a JSONL evaluation set")
    evaluate_parser.add_argument("dataset", type=Path)
    evaluate_parser.add_argument("--top-k", type=int, default=10)

    subparsers.add_parser("stats", help="Show corpus statistics")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "serve":
        import uvicorn

        uvicorn.run("rag_chatbot.api:app", host=args.host, port=args.port, reload=args.reload)
        return

    from .service import get_rag_service

    service = get_rag_service()
    if args.command == "ingest":
        result = service.ingestion.ingest(args.paths or None, args.force)
    elif args.command == "query":
        result = service.query(args.question, args.top_k, not args.no_reranker)
    elif args.command == "evaluate":
        from .evaluation import evaluate

        result = evaluate(service, args.dataset, args.top_k)
    else:
        result = service.stats()

    if hasattr(result, "model_dump"):
        result = result.model_dump()
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()

