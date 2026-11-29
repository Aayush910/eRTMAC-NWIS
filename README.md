# eRTMAC-NWIS: Nearby Wells Intelligence System

An offset-well knowledge and decision-support system for drilling operations. It finds wells near a proposed location, searches their reports for what went wrong, and answers questions **with citations to the source document and page**. It runs entirely on your own machine: local LLM, local vector database, no API keys.

> **Status: academic project.** Decision support only. Answers must be verified against the source documents by a qualified engineer. The bundled sample data is **synthetic (fictional)**, so the scores below it say little about real-world performance.

## The problem

Before drilling, engineers study nearby (offset) wells to learn about lost circulation, stuck pipe, kicks and unstable formations. That knowledge sits in hundreds of unstructured PDF reports, daily drilling reports and spreadsheets. Finding it by hand takes days, keyword search misses different wordings ("lost circulation" vs "total losses"), and lessons are lost when people move on.

## What it does

| Feature | How |
|---|---|
| **Nearby wells** | Haversine radius search over recorded surface coordinates, with bearing, formations and incident counts. |
| **Cited answers (RAG)** | Hybrid search (embeddings + BM25) with well, depth and incident filters; a local LLM answers using only the retrieved passages. Citations are built from stored metadata, not from the LLM's text. |
| **Evidence gate** | Refuses *before* the LLM runs when nothing relevant was retrieved or when the question asks for a parameter (e.g. mud weight) that no retrieved passage mentions. |
| **Query planning** | Comparisons such as "NW-001 and NW-002" are searched one well at a time so every well is represented. |
| **Incident classifier** | TF-IDF + Logistic Regression, grouped-by-well evaluation, returns "Uncertain" at low confidence. |
| **Well comparison** | Geological similarity (formations, lithology, depth), reported separately from distance: nearby is not the same as similar. |
| **Dashboard and PDF reports** | Summary counts, map markers, and PDF reports for wells, offset searches and answers with evidence. |
| **Optional login** | JWT authentication, off by default (`AUTH_REQUIRED=false`) so the model can be evaluated freely. |

## Architecture

```
Question -> query analysis (wells, depths, incident types)
         -> nearby-well filter (optional proposed location)
         -> hybrid retrieval (ChromaDB vectors + BM25) -> duplicate collapse -> optional reranker
         -> evidence gate (refuse here if unsupported)
         -> local LLM (Ollama) -> answer validation
         -> answer + citations (document, page) + notes + latency
```

| Layer | Technology |
|---|---|
| Backend | FastAPI, SQLAlchemy, SQLite (PostgreSQL-ready through `DATABASE_URL`) |
| Vectors and keywords | ChromaDB, Sentence Transformers, rank_bm25 |
| LLM | Ollama with `qwen2.5:3b` (configurable in `.env`) |
| ML | scikit-learn |
| Reports | ReportLab |
| Document reading | PDF, DOCX, CSV, XLSX, OCR for scanned pages (Tesseract) |

## Requirements

- Python 3.12 (newer versions may lack prebuilt packages)
- [Ollama](https://ollama.com) with the model pulled: `ollama pull qwen2.5:3b`
- About 10-12 GB of disk space. A GPU with 6 GB VRAM makes answers fast; the system also runs on CPU, more slowly.
- Tesseract OCR (only for scanned PDFs)

## Setup (Windows PowerShell)

```powershell
git clone <your-repo-url>
cd eRTMAC-NWIS\backend

py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

Copy-Item .env.example .env        # then edit .env if needed
```

Load the synthetic sample data and index the documents (see `backend/app/database/seed.py` and the ingestion and indexing services), then start the server:

```powershell
uvicorn app.main:app --reload
```

Open <http://localhost:8000/docs> for the interactive API.

## Using it without a frontend

```powershell
# One question, with sources
python -m app.rag.ask "What lost circulation occurred in NW-001?"

# Many questions, saved to data/exports/batch_results.csv
python -m app.rag.batch_ask data/eval/sample_questions.txt

# Retrieval and evidence-gate evaluation
python -m app.rag.evaluate

# Nearby wells
python -m app.intelligence.nearby_wells --lat 25.0 --lon 71.0 --radius 10

# Incident classifier
python -m app.intelligence.incident_classifier train
python -m app.intelligence.incident_classifier predict "Total losses at 1650 m, pumped LCM pill"

# Well similarity
python -m app.intelligence.similarity --similar-to 1
```

Or send a request to the API:

```json
POST /chat/ask
{
  "question": "Which nearby wells had lost circulation?",
  "proposed_location": { "latitude": 25.0, "longitude": 71.0, "radius_km": 10 }
}
```

## Main API endpoints

| Endpoint | Purpose |
|---|---|
| `POST /chat/ask`, `POST /chat/retrieve` | Cited answer, or evidence only without the LLM |
| `GET /wells/nearby`, `GET /wells/{id}/nearby` | Offset wells within a radius |
| `GET /wells/compare`, `GET /wells/{id}/similar` | Well comparison and similarity |
| `POST /intelligence/classify-incident` | Incident type with confidence |
| `GET /dashboard/summary`, `GET /dashboard/map` | Overview data |
| `GET /reports/well/{id}`, `/reports/nearby`, `/reports/query/{id}` | PDF reports |
| `POST /auth/login`, `GET /auth/me` | Authentication (optional) |

## Tests

```powershell
cd backend
pytest -v
```

## Evaluation

Fill this in with your own measured results.

| Data | Method | Result |
|---|---|---|
| Synthetic | Retrieval Hit@5 / MRR (`app.rag.evaluate`) | _fill in_ |
| Synthetic | Evidence gate: unanswerable refused / answerable wrongly refused | _fill in_ |
| Synthetic | Incident classifier, macro-F1 by well (cross-validation) | _fill in_ |
| Real (Volve) | Hand-labelled questions: correct page cited / correct refusal | _fill in_ |

Scores on the synthetic reports are optimistic because the text is template-generated. They show that the pipeline works, not how it performs on real reports.

## Limitations

- Decision support only; not a replacement for engineering judgement.
- A 3B local model is weaker than large cloud models. Strong retrieval, the evidence gate and answer validation reduce, but do not remove, that limit.
- The evidence gate only knows the parameters listed in `app/rag/domain.py`.
- Distance uses a spherical Earth model (about 0.5 % error) between surface coordinates, which can mislead for deviated wells.
- Incident counts come from structured records. Incidents that appear only inside documents are searchable but not counted.
- The incident classifier is trained on few examples; report grouped cross-validation scores, not a single test split.

## Data

- `backend/data/synthetic/` contains fictional wells and reports generated for development.
- Real data, if used: the **Equinor Volve dataset**, used under the [Equinor Open Data Licence](https://www.equinor.com/energy/volve-data-sharing). Do not redistribute the data in this repository. Credit Equinor and the former Volve licence partners.

## Project structure

```
backend/
  app/
    api/            endpoints (chat, wells, documents, auth, dashboard, reports...)
    core/           security, errors
    database/       models, schemas, seed data
    ingestion/      readers, OCR, chunking, embeddings
    rag/            retrieval, evidence gate, planning, generation, evaluation
    intelligence/   nearby wells, classifier, similarity
    services/       business logic
  data/             raw, processed, synthetic, exports, eval
  tests/
docs/               report and diagrams
```

## Licence

Add your own licence file (for example MIT) and your name here.
