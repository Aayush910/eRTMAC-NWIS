"""Run the retrieval evaluation (uses the real embedding model; documents must be indexed).

Usage (from the backend folder):
    python -m app.rag.evaluate            # K = 5
    python -m app.rag.evaluate --k 3
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

from app.database.connection import SessionLocal
from app.rag.evaluation import build_eval_questions, corpus_document_ids, evaluate

HEADER = f"{'configuration':<30}{'Hit@K':>7}{'P@K':>7}{'R@K':>7}{'MRR':>7}{'ms':>8}{'n':>5}"


def _row(name: str, s: dict) -> str:
    return (f"{name:<30}{s['hit_at_k']:>7.2f}{s['precision_at_k']:>7.2f}{s['recall_at_k']:>7.2f}"
            f"{s['mrr']:>7.2f}{s['avg_latency_ms']:>8.1f}{s['questions']:>5}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval on the synthetic corpus.")
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()

    with SessionLocal() as db:
        corpus = corpus_document_ids(db)
        if not corpus:
            print("No indexed synthetic reports named NW-###_report.pdf were found. "
                  "Ingest and index them first (see the Stage 4A and Stage 5 steps).")
            return
        questions = build_eval_questions(db, corpus)
        print(f"{len(corpus)} documents, {len(questions)} questions, K = {args.k}\n")
        report = evaluate(db, questions, corpus, k=args.k)

    kinds = sorted({k for c in report["configs"].values() for k in c["by_kind"]})
    for title, getter in [("OVERALL", lambda c: c["overall"])] + [
        (f"QUESTION TYPE: {kind}", lambda c, kind=kind: c["by_kind"].get(kind)) for kind in kinds
    ]:
        print(title)
        print(HEADER)
        for name, config in report["configs"].items():
            summary = getter(config)
            if summary:
                print(_row(name, summary))
        print()
    print(report["note"])

    report["generated_at"] = datetime.now(timezone.utc).isoformat()
    out = Path("data/exports")
    out.mkdir(parents=True, exist_ok=True)
    (out / "retrieval_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("Saved to data/exports/retrieval_eval.json")


if __name__ == "__main__":
    main()