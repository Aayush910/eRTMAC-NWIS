"""Run many questions through the system WITHOUT the server or a frontend, and save the results to a CSV.

Usage (backend folder, venv active, Ollama running unless --retrieve-only):
    python -m app.rag.batch_ask data/eval/sample_questions.txt
    python -m app.rag.batch_ask my_questions.txt --out data/exports/run1.csv --top-k 5
    python -m app.rag.batch_ask my_questions.txt --retrieve-only          # evidence only, no LLM
    python -m app.rag.batch_ask my_questions.txt --lat 25.0 --lon 71.0 --radius 10

Questions file: one question per line; empty lines and lines starting with # are ignored.
"""
import argparse
import csv
from pathlib import Path

from app.database.connection import SessionLocal
from app.ingestion import embedding
from app.intelligence.nearby_wells import Location
from app.services import chat_service

COLUMNS = ["question", "answer_type", "refusal_reason", "answer", "sources", "warnings", "latency_ms"]


def read_questions(path: Path) -> list:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.strip().startswith("#")]


def _sources_text(sources: list) -> str:
    return " | ".join(f"[{s['number']}] {s['document_name']} p.{s.get('page_number')} {s.get('well_code') or ''}".strip()
                      for s in sources)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask many questions and save the results.")
    parser.add_argument("questions_file")
    parser.add_argument("--out", default="data/exports/batch_results.csv")
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--retrieve-only", action="store_true", help="evidence only, no LLM call")
    parser.add_argument("--lat", type=float)
    parser.add_argument("--lon", type=float)
    parser.add_argument("--radius", type=float)
    args = parser.parse_args()

    questions = read_questions(Path(args.questions_file))
    if not questions:
        print("No questions found in the file.")
        return
    location = Location(args.lat, args.lon, args.radius) if args.lat is not None and args.lon is not None else None

    embedding.get_embedder().embed_query("warm up")   # model loading must not count as query latency
    rows = []
    with SessionLocal() as db:
        for number, question in enumerate(questions, start=1):
            if args.retrieve_only:
                sources, ms = chat_service.retrieve_sources(db, question, top_k=args.top_k, location=location)
                row = {"question": question, "answer_type": "retrieve_only", "refusal_reason": "", "answer": "",
                       "sources": _sources_text(sources), "warnings": "", "latency_ms": ms}
            else:
                r = chat_service.answer_question(db, question, top_k=args.top_k, location=location)
                row = {"question": question, "answer_type": r["answer_type"], "refusal_reason": r["refusal_reason"] or "",
                       "answer": r["answer"], "sources": _sources_text(r["sources"]),
                       "warnings": " | ".join(r["warnings"]), "latency_ms": r["latency"]["total_ms"]}
            rows.append(row)
            print(f"[{number}/{len(questions)}] {row['answer_type']:<22} {row['latency_ms']:>8} ms  {question[:70]}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as handle:   # utf-8-sig so Excel reads it correctly
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    kinds = {}
    for row in rows:
        kinds[row["answer_type"]] = kinds.get(row["answer_type"], 0) + 1
    average = sum(float(r["latency_ms"]) for r in rows) / len(rows)
    print(f"\n{len(rows)} questions: {kinds}   average latency {average:.0f} ms")
    print(f"Saved to {out}. Read the answers yourself: automatic checks cannot tell whether an answer is correct.")


if __name__ == "__main__":
    main()
