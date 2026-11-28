"""Ask a question from the command line (needs Ollama running and documents indexed).

Usage (from the backend folder):
    python -m app.rag.ask "Which wells had lost circulation?"
    python -m app.rag.ask "What happened in NW-001?" --well NW-001 --top-k 4
"""
import argparse
import sys

from app.core.exceptions import LLMUnavailableError
from app.database.connection import SessionLocal
from app.services import chat_service


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Ask the RAG assistant a question.")
    parser.add_argument("question")
    parser.add_argument("--well", default=None, help="only search this well, e.g. NW-001")
    parser.add_argument("--incident", default=None, help="only search this incident type")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args()

    with SessionLocal() as db:
        try:
            result = chat_service.answer_question(
                db, args.question, top_k=args.top_k,
                well_code=args.well.upper() if args.well else None, incident_type=args.incident)
        except LLMUnavailableError as exc:
            print(f"LLM problem: {exc}")
            return

    print(f"\nANSWER ({result['answer_type']}):\n{result['answer']}\n")
    for warning in result["warnings"]:
        print(f"WARNING: {warning}")
    print("\nSOURCES:")
    for s in result["sources"]:
        mark = "cited " if s["cited"] else "unused"
        page = f"p.{s['page_number']}" if s["page_number"] is not None else (s["section_label"] or "-")
        print(f"  [{s['number']}] {mark} score={s['score']:.3f}  {s['document_name']} {page}  "
              f"well={s['well_code']} incident={s['incident_type']}")
    latency = result["latency"]
    print(f"\nretrieval {latency['retrieval_ms']} ms | generation {latency['generation_ms']} ms | "
          f"total {latency['total_ms']} ms | model {result['model']}")


if __name__ == "__main__":
    main()