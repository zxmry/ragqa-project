# RAG Document Q&A with Analytics and Evaluation

Upload documents, ask questions in plain English, and get answers from Claude that
**quote the exact passages they used**. Every query is logged with latency,
retrieval relevance, tokens and cost, and a built-in **retrieval evaluation**
measures how well the search step finds the right text.

![CI](https://github.com/zxmry/ragqa-project/actions/workflows/tests.yml/badge.svg)

## Why this project

Most "chat with your PDF" demos stop at "it answered once". This one adds what you
need to run and improve a RAG system:

- **Citations:** answers come back with the exact quote and chunk they rely on.
- **Observability:** every query is logged (latency, relevance, tokens, cost,
  failures, prompt-injection flags) and charted on a dashboard.
- **Evaluation:** a 22-question test set scores retrieval, and was used to pick
  the chunking strategy (see [Evaluation](#evaluation)).

## Demo in 2 minutes

```bash
uv venv -p 3.12 && source .venv/bin/activate   # or: python3.12 -m venv .venv
uv pip install -r requirements.txt              # or: pip install -r requirements.txt
cp .env.example .env                            # add ANTHROPIC_API_KEY for answers
uvicorn app.main:app                            # terminal 1: API on :8000
streamlit run dashboard/dashboard.py            # terminal 2: UI on :8501
```

Open http://localhost:8501, click **Load sample documents** (policies of a
fictional outdoor retailer), and ask:

- *How long do I have to return a tent I already used?*
- *Can store employees work remotely?*
- *Can I use text message codes for two-factor login?*

Each answer shows its **citations** (quoted text and source chunk) and the
**retrieved passages** with relevance scores. The **Analytics** tab shows latency,
relevance, token cost, flagged and failed queries.

No API key? Search still works, and the UI shows the retrieved passages; only
the written answer needs a key.

> First run downloads the local embedding model (`all-MiniLM-L6-v2`, ~90 MB) once.

## Architecture

```
┌─────────────┐      HTTP       ┌──────────────┐
│  Streamlit  │ ──────────────▶ │   FastAPI    │
│  dashboard  │ ◀────────────── │   backend    │
└─────────────┘                 └──────┬───────┘
                    ┌──────────────────┼──────────────────┐
                    ▼                  ▼                  ▼
             ┌─────────────┐   ┌──────────────┐   ┌──────────────┐
             │  ChromaDB   │   │ SQLite or    │   │ Claude API   │
             │ (vectors,   │   │ Postgres     │   │ (Haiku 5.5)  │
             │  cosine)    │   │ (docs + logs)│   └──────────────┘
             └─────────────┘   └──────────────┘
```

**Query flow:** question → sanitised and checked for injection patterns
(`security.py`) → embedded and matched against stored chunks (`vectorstore.py`) →
top chunks sent to Claude as `search_result` blocks with citations enabled
(`rag.py`) → answer + citations returned and the query logged (`models.py`) →
dashboard reads the logs.

## Tech stack

| Layer | Choice | Why |
|---|---|---|
| API | FastAPI | async, typed, auto-generated docs at `/docs` |
| Vector store | ChromaDB, cosine distance | zero setup, local embeddings, no API key needed for search |
| Database | SQLite (default) / Postgres | SQLAlchemy: switching is one env var |
| LLM | Claude Haiku 5.5 | fast and cheap for grounded Q&A; native citations |
| UI | Streamlit | chat, uploads, charts in pure Python |
| Packaging | Docker Compose, GitHub Actions | one command to run; tests and eval on every push |

## API

| Method | Path | What it does |
|---|---|---|
| POST | `/documents/upload` | Upload and index a .txt, .md or .pdf |
| GET | `/documents` | List documents |
| DELETE | `/documents/{id}` | Remove a document and its chunks |
| POST | `/query` | Ask a question; returns answer, citations, passages |
| GET | `/analytics/summary` | Totals: queries, latency, relevance, tokens, cost, failures |
| GET | `/analytics/logs` | Recent query log rows |
| GET | `/health` | Liveness check |

## Evaluation

`eval/run_eval.py` indexes `sample_docs/` with several chunking setups, asks the
22 questions in `eval/questions.json`, and checks whether the retrieved chunks
contain the expected fact. It runs locally with no API cost, and in CI on every push.

```bash
python eval/run_eval.py
```

| Setup | Chunks | hit@1 | hit@3 | MRR |
|---|---|---|---|---|
| fixed window, 800 chars (original) | 6 | 73% | 95% | 0.84 |
| fixed window, 400 chars | 13 | 86% | 100% | 0.93 |
| paragraph-aware, 800 chars | 7 | 82% | 100% | 0.90 |
| **paragraph-aware, 400 chars (default)** | 15 | **95%** | **100%** | **0.98** |

Fixed windows cut sentences in half (one chunk ended in "...all other customers
pay", the next began "unded."). Packing whole paragraphs keeps each fact in one
chunk, and smaller chunks make the right one rank first.

Caveat: 22 questions over 3 short documents is a small test set. It's good for
comparing setups, not for claiming production accuracy.

## Configuration

All settings come from environment variables (see `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `ANTHROPIC_API_KEY` | empty | Needed for written answers |
| `LLM_MODEL` | `claude-haiku-5-5` | Claude model |
| `PRICE_INPUT_PER_MTOK` / `PRICE_OUTPUT_PER_MTOK` | `0.10` / `0.50` | USD per million tokens, for the cost metric |
| `DATA_DIR` | `./data` | Where the database, vectors and uploads are stored |
| `DATABASE_URL` | SQLite in `DATA_DIR` | Set a Postgres URL to use Postgres |
| `CHUNK_STRATEGY` | `paragraph` | `paragraph` or `fixed` |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | `400` / `50` | Chunk size in characters |
| `TOP_K` | `4` | Chunks retrieved per question |
| `MAX_QUERY_LENGTH` / `MAX_UPLOAD_MB` | `1000` / `10` | Input limits |

## Docker

```bash
cp .env.example .env    # add your ANTHROPIC_API_KEY
docker compose up --build
```

API on `localhost:8000`, dashboard on `localhost:8501`.

## Tests

```bash
pytest -v
```

23 tests: chunking, input checks, upload safety, deletion, relevance scoring, and
the full query path with a fake Claude client (citations, token logging, API
failures, refusals, injection flagging). Tests use a temporary data folder and
never call the real API.

## Security notes

- **No hardcoded secrets:** the API key is read from the environment only.
- **Upload safety:** file names are stripped of directory parts, files are stored
  by id (no overwrites), and size is checked before anything is written.
- **Input checks:** questions are length-limited and stripped of control characters.
- **Prompt injection, mitigated rather than solved:** retrieved text goes to Claude
  as `search_result` blocks, separate from the question, and the system prompt says
  to treat it as data. Questions matching known injection phrases are flagged and
  counted on the dashboard. No current system fully prevents prompt injection,
  and this one doesn't claim to.
- **Not built in:** authentication. Don't expose the API publicly as is: anyone
  could upload files or spend your API credit.

## Upgrading from the first version

The database schema and vector distance metric changed. Delete or rename the old
`data/` folder once and re-upload your documents.

## Project structure

```
app/
  main.py         FastAPI routes
  config.py       settings from environment variables
  database.py     SQLAlchemy engine and session
  models.py       tables: Document, QueryLog
  schemas.py      request and response models
  ingestion.py    text extraction and chunking
  vectorstore.py  ChromaDB wrapper (cosine)
  security.py     input checks and injection flagging
  rag.py          retrieval + Claude call with citations
dashboard/dashboard.py   Streamlit UI
eval/                    retrieval test set and runner
sample_docs/             demo documents (fictional company)
tests/                   pytest suite
```

## Possible next steps

- Add an answer-quality eval: grade Claude's answers against the expected facts
  (needs an API key).
- Hybrid search: combine keyword (BM25) matching with embeddings.
- API keys per user, so it can be deployed safely.

## License

MIT
