# Shop Resolver AI

Production-oriented Tier-1 AI concierge and customer support backend for an electronics e-commerce storefront (**Shop Resolver Electronics**), built with **FastAPI**, **PostgreSQL 16 + pgvector**, **LangGraph**, **LangChain**, **Langfuse**, and **Docker Compose**.

## Problem Statement & Core Capabilities

E-commerce customer support requires two distinct capabilities in a single assistant: accurate answers grounded in store policies and product manuals, plus transactional actions against live order, catalog, and support-ticket systems. **Shop Resolver AI** solves both inside one multi-turn LangGraph workflow backed by PostgreSQL:

- **Grounded Store Policy & Manual Q&A (RAG)**: Semantic retrieval over embedded Markdown policies and PDF device manuals using `pgvector` HNSW cosine similarity, a configurable `SIMILARITY_THRESHOLD`, inline source citations, and explicit anti-hallucination refusal when no chunks qualify.
- **Product Discovery & Inventory Checks**: Live PostgreSQL catalog search across 18 seeded electronics products spanning 5 categories (`accessories`, `audio`, `laptops`, `monitors`, `peripherals`), including pricing, stock counts, warranty terms, and structured specs.
- **Order Support & Ticket Escalation**: Customer-scoped order lookup, return-window eligibility checks, and persisted `support_tickets` creation returning a unique, verified `ticket_code` (`TCK-...`).
- **Persistent Multi-Turn Memory & Middleware**: Durable `PostgresSaver` checkpointing keyed by `thread_id` (with cross-customer ownership enforcement returning HTTP `403`), automatic long-thread summarization (`SUMMARY_TRIGGER_MESSAGES` / `SUMMARY_TRIGGER_TOKENS`), and automatic secondary-provider model fallback (`LLM_FALLBACK_ENABLED`).
- **Real-Time SSE Streaming & Built-In Demo UI**: Token-by-token `text/event-stream` responses consumed by a self-contained, zero-CDN web chat interface served directly at `GET /`.
- **Observability & Automated Quality Evaluation**: Native Langfuse callback tracing per turn and an 18-scenario golden evaluation suite scored by an LLM-as-a-Judge (`relevance`, `groundedness`, `tool_accuracy`).

## System Architecture

```mermaid
flowchart TD
    Client["Web UI / API Client"] --> API["FastAPI Layer (HTTP + SSE)"]
    API --> Service["ChatService + Langfuse Callback"]
    Service --> Graph["LangGraph StateGraph + PostgresSaver"]
    Graph --> Summarize["Conversation Summarization Middleware"]
    Summarize --> Router{"Intent Router (classify_intent)"}

    Router -->|policy_faq| RAGNode["RAG Retrieval (pgvector HNSW + threshold)"]
    RAGNode --> PGVector[("PostgreSQL + pgvector (document_chunks)")]
    PGVector --> AnswerNode["Grounded Answer + Citations"]
    AnswerNode --> StructNode["Structured Output (ChatResponse / SSE)"]

    Router -->|order_support| AgentNode["Tool-Calling Support Agent (Middleware)"]
    Router -->|catalog_query| AgentNode
    AgentNode --> Tools["Domain Tools: search_knowledge_base, search_products, get_order_status, get_customer_orders, create_support_ticket"]
    Tools --> PG[("PostgreSQL Domain Tables (products, orders, support_tickets)")]
    PG --> AgentNode
    AgentNode --> StructNode

    Router -->|out_of_scope| FallbackNode["Polite Fallback Response"]
    FallbackNode --> StructNode

    Service -. Traces, Latency, Tokens, Eval .-> Langfuse["Langfuse Observability"]
```

### Tech Stack

| Layer | Technologies |
| --- | --- |
| **Runtime & Packaging** | Python `3.12+` (`>=3.12,<3.14`, pinned to `3.13` in [`.python-version`](.python-version) and [`Dockerfile`](Dockerfile)), [`uv`](https://docs.astral.sh/uv/) |
| **API & Validation** | FastAPI, Uvicorn, Pydantic v2, Pydantic Settings |
| **Database & Vector Store** | PostgreSQL 16 + `pgvector` (`pgvector/pgvector:pg16`, HNSW cosine index), SQLAlchemy 2.0, `psycopg` v3 + `psycopg-pool`, Alembic |
| **Agent Orchestration & Memory** | LangChain, LangGraph (`StateGraph`), `langgraph-checkpoint-postgres` (`PostgresSaver`) |
| **LLM & Embedding Providers** | OpenAI (`langchain-openai`), Google Gemini (`langchain-google-genai`), OpenAI-compatible local Ollama |
| **Document Ingestion** | `langchain-text-splitters` (`RecursiveCharacterTextSplitter`), `pypdf` |
| **Observability & Evaluation** | Langfuse (`langfuse>=3.0`), structured LLM-as-a-Judge evaluation runner |
| **Infrastructure & Quality** | Docker Compose, Pytest, Ruff, Mypy (strict), GitHub Actions, Gitleaks |

### Project Layout

```text
.
├── .env.example                    # Environment variable template (safe placeholders only)
├── .github/workflows/ci.yml        # GitHub Actions CI: lint, typecheck, pytest, gitleaks
├── .python-version                 # Pinned Python 3.13 toolchain version
├── Dockerfile                      # Multi-stage/slim uv-based application container
├── docker-compose.yml              # PostgreSQL 16 (pgvector) + FastAPI stack
├── pyproject.toml                  # Dependencies, Ruff, Mypy, and Pytest configuration
├── alembic.ini                     # Alembic migration configuration
├── alembic/
│   ├── env.py                      # Online/offline Alembic migration environment
│   └── versions/
│       └── 0001_initial_schema.py  # Initial pgvector + domain tables migration
├── app/
│   ├── main.py                     # FastAPI app factory, lifespan hooks, GET / Demo UI
│   ├── ai/                         # LangGraph graph, LLM factory, tools, middleware, checkpointer, Langfuse, eval
│   ├── api/                        # Dependency injection and HTTP routers (health, chat, tickets)
│   ├── core/                       # Pydantic Settings configuration (app.core.config)
│   ├── db/                         # SQLAlchemy 2.0 models, session factory, idempotent seed logic
│   ├── repositories/               # PostgreSQL / pgvector data-access layer
│   ├── schemas/                    # Pydantic v2 request/response and SSE event schemas
│   └── services/                   # HTTP-agnostic domain, RAG, ingestion, and chat services
├── data/
│   ├── eval_dataset.json           # 18-case golden evaluation dataset across all 4 intents
│   └── knowledge_base/             # 7 source documents (6 Markdown policies/manuals + 1 PDF manual)
│       ├── manual_aerosound_pulse_anc.md
│       ├── manual_novabook_pro_14.md
│       ├── manual_voltcore_powerbank_20k.pdf
│       ├── payment_and_faq.md
│       ├── returns_policy.md
│       ├── shipping_policy.md
│       └── warranty_policy.md
├── scripts/
│   ├── seed_db.py                  # Idempotent PostgreSQL catalog & order seeding CLI
│   ├── ingest_knowledge.py         # Chunking, embedding, and pgvector sync/reindex CLI
│   └── run_eval.py                 # Golden evaluation & LLM-as-a-Judge CLI
├── static/
│   └── index.html                  # Zero-CDN SSE Demo Chat UI
└── tests/                          # Deterministic offline Pytest suite
```

## Quickstart

### Prerequisites

- **Docker** and **Docker Compose** (or **Python 3.12–3.13** + **`uv`** for local development)
- Credentials for at least one supported LLM & embedding provider:
  - **OpenAI**: set `OPENAI_API_KEY` (default `LLM_PROVIDER=openai`)
  - **Google Gemini**: set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY`
  - **Local Ollama**: set `OPENAI_BASE_URL` (e.g., `http://host.docker.internal:11434/v1` from Docker or `http://localhost:11434/v1` locally), leave `OPENAI_API_KEY` blank, and configure Ollama chat/embedding model names

### 3-Command Docker Compose Launch

1. **Create `.env` from the template** and add your LLM provider credentials:

   ```bash
   cp .env.example .env
   ```

2. **Build and start PostgreSQL (`pgvector/pgvector:pg16`) and FastAPI**:

   ```bash
   docker compose up -d --build
   ```

3. **Run database migrations, seed the catalog & orders, and ingest the knowledge base** (all three steps are idempotent):

   ```bash
   docker compose exec app sh -c "alembic upgrade head && python scripts/seed_db.py && python scripts/ingest_knowledge.py"
   ```

Once running, open:

- **Demo Chat UI**: `http://localhost:8000/`
- **Interactive OpenAPI Docs**: `http://localhost:8000/docs`
- **Health Check**: `http://localhost:8000/health`

### Local Development (`uv`)

Run PostgreSQL in Docker while executing FastAPI and CLI scripts directly with `uv`:

```bash
cp .env.example .env
uv sync --locked
docker compose up -d postgres
uv run alembic upgrade head && uv run python scripts/seed_db.py && uv run python scripts/ingest_knowledge.py
uv run uvicorn app.main:app --reload
```

By default, `docker-compose.yml` exposes PostgreSQL on `127.0.0.1:5434` (configurable via `POSTGRES_PORT`), which matches the default `DATABASE_URL` in [`.env.example`](.env.example).

### Switching Embedding Models or Using Local Ollama

- **Re-indexing requirement**: Stored chunk vectors in `document_chunks` are tied to the active embedding provider, model, and dimension (`EMBEDDING_DIM`). Whenever you change `LLM_PROVIDER`, `OPENAI_EMBEDDING_MODEL`, `GEMINI_EMBEDDING_MODEL`, or `EMBEDDING_DIM`, ensure the database vector column matches `EMBEDDING_DIM` and re-embed the full corpus:

  ```bash
  # Docker Compose (recreate the app container first so .env changes take effect)
  docker compose up -d && docker compose exec app python scripts/ingest_knowledge.py --reindex

  # Local uv
  uv run python scripts/ingest_knowledge.py --reindex
  ```

- **Local Ollama notes**:
  - From inside the Docker `app` container, reach Ollama on the host with `OPENAI_BASE_URL=http://host.docker.internal:11434/v1` (or `http://localhost:11434/v1` when running locally with `uv`).
  - For security, `Settings` allows cleartext `http://` only for `localhost`, loopback IPs, and `host.docker.internal`, and requires `OPENAI_API_KEY` to remain blank when using `http://`. Remote custom endpoints must use `https://`.
  - Set `OPENAI_CHAT_MODEL` and `OPENAI_EMBEDDING_MODEL` to your pulled Ollama models, set `EMBEDDING_DIM` to the embedding model's vector dimension, optionally set `OPENAI_REASONING_EFFORT=none` to disable thinking mode on reasoning models (such as `qwen3.5:4b`), and optionally set `OPENAI_EMBEDDING_SEND_DIMENSIONS=false` if your Ollama endpoint does not accept the `dimensions` parameter.

## Configuration Reference (`.env.example`)

All runtime settings are loaded through `app.core.config.settings` from environment variables and `.env`. Replace placeholder values with your own credentials locally — never commit `.env` or real secrets.

| Variable | Default / Example | Description |
| --- | --- | --- |
| `APP_ENV` | `development` | Application environment label (`development`, `staging`, `production`). |
| `POSTGRES_PORT` | `5434` | Host TCP port published by the `postgres` service in `docker-compose.yml` (`127.0.0.1:${POSTGRES_PORT}:5432`). |
| `DATABASE_URL` | `postgresql+psycopg://postgres:postgres@localhost:5434/shop_resolver` | SQLAlchemy / psycopg3 PostgreSQL connection URL (overridden automatically to `@postgres:5432` inside Docker Compose). |
| `LLM_PROVIDER` | `openai` | Primary LLM and embedding provider (`openai` or `gemini`). |
| `OPENAI_API_KEY` | `your-openai-api-key` | OpenAI (or authenticated HTTPS OpenAI-compatible) API key. Leave blank for unauthenticated local `http://` Ollama. |
| `OPENAI_BASE_URL` | *(blank)* | Optional OpenAI-compatible base URL (e.g., `http://localhost:11434/v1` locally or `http://host.docker.internal:11434/v1` from Docker). |
| `OPENAI_CHAT_MODEL` | `gpt-6-luna` | Chat model identifier used when `LLM_PROVIDER=openai` (or as secondary fallback). |
| `OPENAI_REASONING_EFFORT` | *(blank = provider default)* | Optional reasoning effort (`none`, `minimal`, `low`, `medium`, `high`, `xhigh`); set `none` to disable thinking mode on local Ollama reasoning models. |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model identifier used when `LLM_PROVIDER=openai`. |
| `OPENAI_EMBEDDING_SEND_DIMENSIONS` | *(blank = auto)* | Optional boolean (`true` / `false`) controlling whether `dimensions` is sent to OpenAI-compatible embedding endpoints. |
| `GEMINI_API_KEY` | *(blank)* | Google Gemini API key (e.g., `your-gemini-api-key`). Required when `LLM_PROVIDER=gemini`; also enables automatic cross-provider fallback when `LLM_PROVIDER=openai`. |
| `GEMINI_CHAT_MODEL` | `gemini-3.5-flash` | Chat model identifier used when `LLM_PROVIDER=gemini` (or as secondary fallback). |
| `GEMINI_EMBEDDING_MODEL` | `gemini-embedding-2-preview` | Embedding model identifier used when `LLM_PROVIDER=gemini`. |
| `LLM_TEMPERATURE` | *(blank = provider default)* | Optional sampling temperature override (`0.0` to `2.0`). |
| `LLM_FALLBACK_ENABLED` | `true` | Enables automatic fallback to the secondary provider's chat model when its API key is configured. |
| `EMBEDDING_DIM` | `1536` | Embedding vector dimension stored in `document_chunks.embedding`. |
| `SIMILARITY_THRESHOLD` | `0.75` | Minimum cosine similarity (`0.0` to `1.0`) required for a knowledge-base chunk to be accepted as grounded context. |
| `SUMMARY_TRIGGER_MESSAGES` | `12` | Message count threshold that triggers conversation summarization middleware (`>= 2`). |
| `SUMMARY_TRIGGER_TOKENS` | `3000` | Estimated conversation token threshold that triggers summarization (`>= 200`). |
| `SUMMARY_KEEP_MESSAGES` | `6` | Number of recent messages preserved verbatim after summarizing older turns (must be `< SUMMARY_TRIGGER_MESSAGES`). |
| `LANGFUSE_PUBLIC_KEY` | *(blank)* | Optional Langfuse project public key (e.g., `your-langfuse-public-key`). Tracing is a no-op when omitted. |
| `LANGFUSE_SECRET_KEY` | *(blank)* | Optional Langfuse project secret key (e.g., `your-langfuse-secret-key`). Tracing is a no-op when omitted. |
| `LANGFUSE_HOST` | `https://cloud.langfuse.com` | Langfuse host URL (`https://` for remote instances; `http://` allowed for localhost/loopback). |

## API Reference & Sample `curl` Calls

### Endpoints Overview

| Method & Path | Response Type | Description |
| --- | --- | --- |
| `GET /` | `text/html; charset=utf-8` | Serves the self-contained Demo Chat UI ([`static/index.html`](static/index.html)). |
| `GET /health` | `application/json` | Liveness and live PostgreSQL connectivity check (`200` `{"status": "ok", "db": "connected"}` or `503`). |
| `POST /api/v1/chat` | `application/json` | Executes a synchronous multi-turn chat turn (`ChatRequest` -> `ChatResponse`). |
| `POST /api/v1/chat/stream` | `text/event-stream` | Streams a chat turn over Server-Sent Events (`token`, `replace`, `meta`, `done`, `error`). |
| `GET /api/v1/threads/{thread_id}/history` | `application/json` | Returns persisted `user` and `assistant` messages (`list[ConversationMessage]`) for a thread. |
| `GET /api/v1/tickets` | `application/json` | Lists persisted support tickets newest-first (`list[TicketResponse]`; optional `customer_id`, `limit` default `50` / max `100`, `offset`). |

### Seeded Test Data & Thread Isolation

Running `scripts/seed_db.py` and `scripts/ingest_knowledge.py` populates:

- **18 catalog products** across `accessories`, `audio`, `laptops`, `monitors`, and `peripherals` (including out-of-stock SKUs for inventory testing).
- **10 customer orders** across 5 seeded customers (`user-42`, `cust-101`, `cust-102`, `cust-103`, `cust-104`) spanning all order statuses (`processing`, `shipped`, `delivered`, `cancelled`, `returned`), including delivered order `SR-2026-1001` belonging to `user-42`.
- **7 knowledge-base documents** in [`data/knowledge_base/`](data/knowledge_base/) (6 Markdown policy/manual files and 1 PDF device manual).
- **Cross-customer thread protection**: Threads are bound to the owning `customer_id`. Sending a chat request for an existing `thread_id` under a different `customer_id` returns HTTP `403 Forbidden`.

### 1. Health Check (`GET /health`)

```bash
curl -s http://localhost:8000/health
```

Expected response:

```json
{"status": "ok", "db": "connected"}
```

### 2. Synchronous Policy RAG Query (`POST /api/v1/chat`)

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What is your return window for an opened laptop?",
    "thread_id": "user-42-demo-1",
    "customer_id": "user-42"
  }'
```

Sample response:

```json
{
  "thread_id": "user-42-demo-1",
  "intent": "policy_faq",
  "answer": "Opened laptops may be returned within 14 calendar days of delivery, undamaged, factory-reset, signed out of personal cloud/device-lock accounts, and in original retail packaging with all included accessories [returns_policy.md].",
  "ticket_code": null,
  "sources": ["returns_policy.md"]
}
```

### 3. Order Support & Support Ticket Escalation (`POST /api/v1/chat`)

```bash
curl -s -X POST http://localhost:8000/api/v1/chat \
  -H "Content-Type: application/json" \
  -d '{
    "message": "The left earcup ANC on my AeroSound Pulse ANC Pro headphones from order SR-2026-1001 stopped working. Please open a defective return support ticket.",
    "thread_id": "user-42-demo-1",
    "customer_id": "user-42"
  }'
```

Sample response:

```json
{
  "thread_id": "user-42-demo-1",
  "intent": "order_support",
  "answer": "Order SR-2026-1001 was delivered within our 30-day defective item guarantee window. I have opened support ticket TCK-0001 for your defective AeroSound Pulse ANC Pro headphones return/replacement.",
  "ticket_code": "TCK-0001",
  "sources": []
}
```

### 4. Real-Time SSE Streaming (`POST /api/v1/chat/stream`)

Use `curl -N` to disable output buffering and view events as they arrive:

```bash
curl -N -X POST http://localhost:8000/api/v1/chat/stream \
  -H "Content-Type: application/json" \
  -H "Accept: text/event-stream" \
  -d '{
    "message": "Show me wireless audio products under $200.",
    "thread_id": "user-42-stream-1",
    "customer_id": "user-42"
  }'
```

Sample SSE event stream:

```text
event: token
data: {"content":"Here are the audio products "}

event: token
data: {"content":"under $200 in our catalog..."}

event: meta
data: {"thread_id":"user-42-stream-1","intent":"catalog_query","ticket_code":null,"sources":[]}

event: done
data: {"thread_id":"user-42-stream-1"}
```

All 5 SSE event types emitted by `POST /api/v1/chat/stream`:

- `token` (`{"content": "..."}`): Incremental assistant text chunks preserving exact whitespace.
- `replace` (`{"content": "..."}`): Authoritative full assistant text emitted if post-processing or synthesis supersedes previously streamed tokens.
- `meta` (`{"thread_id", "intent", "ticket_code", "sources"}`): Structured turn metadata emitted once after generation finishes.
- `done` (`{"thread_id": "..."}`): Terminal event signaling clean stream completion.
- `error` (`{"detail": "..."}`): Sanitized error frame emitted if generation fails or times out after the stream has already started.

### 5. Persisted Thread History (`GET /api/v1/threads/{thread_id}/history`)

```bash
curl -s http://localhost:8000/api/v1/threads/user-42-demo-1/history
```

Sample response:

```json
[
  {
    "role": "user",
    "content": "What is your return window for an opened laptop?"
  },
  {
    "role": "assistant",
    "content": "Opened laptops may be returned within 14 calendar days of delivery..."
  }
]
```

### 6. List Support Tickets (`GET /api/v1/tickets`)

```bash
curl -s "http://localhost:8000/api/v1/tickets?customer_id=user-42"
```

Sample response:

```json
[
  {
    "id": 1,
    "ticket_code": "TCK-0001",
    "thread_id": "user-42-demo-1",
    "customer_id": "user-42",
    "order_number": "SR-2026-1001",
    "category": "return",
    "summary": "Left earcup ANC stopped working on AeroSound Pulse ANC Pro headphones from order SR-2026-1001.",
    "status": "open",
    "created_at": "2026-12-23T09:15:00Z"
  }
]
```

## Demo Chat UI & Langfuse Observability

### Demo Chat UI Walkthrough (`static/index.html`)

Open `http://localhost:8000/` in your browser to use the built-in support console:

1. **Check live API status**: The top-right health pill polls `GET /health` and shows live PostgreSQL connectivity (click it anytime to refresh).
2. **Choose a customer & thread**: Pick one of the 5 seeded customers (`user-42`, `cust-101`–`cust-104`) or enter a custom `customer_id`. Use **New Thread** to start a fresh conversation or **Load History** to restore persisted turns via `GET /api/v1/threads/{thread_id}/history`.
3. **Run Quick Demo Scenarios**: Click any sidebar starter prompt to exercise all 4 intent branches (`policy_faq`, `catalog_query`, `order_support` including ticket creation, and `out_of_scope`).
4. **Inspect streaming & structured metadata**: Watch tokens stream live over `POST /api/v1/chat/stream` (use **Stop** to cancel an in-flight stream), then inspect the rendered intent pill, inline `[source]` citation chips, and verified `TCK-...` ticket badge.
5. **Track created tickets**: The **Recent Tickets** sidebar automatically refreshes from `GET /api/v1/tickets` for the active customer whenever a ticket is created (or on clicking **Refresh**).

### Langfuse Observability Walkthrough

1. Populate `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` (and `LANGFUSE_HOST` if using a self-hosted instance; defaults to `https://cloud.langfuse.com`), then recreate the container with `docker compose up -d` for Docker Compose (or restart `uvicorn` when running locally with `uv`) so `.env` changes are applied.
2. Send any chat message via `POST /api/v1/chat`, `POST /api/v1/chat/stream`, or the Demo Chat UI.
3. Open your Langfuse project dashboard and inspect the trace tagged `shop-resolver` with `session_id = thread_id` and `user_id = customer_id`:
   - Full LangGraph node execution tree (`summarize_conversation` -> `classify_intent` -> `rag_answer` / `support_agent` + tool spans / `fallback_response` -> `format_response`).
   - Prompt/completion payloads, token counts, model fallback attempts, and per-node latency.
   - Evaluation traces additionally include `eval` and `eval-run:<run_id>` tags plus logged `relevance`, `groundedness`, and `tool_accuracy` scores.
4. When `LANGFUSE_PUBLIC_KEY` or `LANGFUSE_SECRET_KEY` is omitted, observability gracefully degrades to a zero-overhead no-op without affecting chat execution.

### Adding Demo Visuals

No binary screenshots or GIFs are committed yet. Once you run the stack with live LLM and Langfuse credentials, you can record a Chat UI streaming GIF and a Langfuse trace screenshot, save them in a dedicated tracked folder such as `assets/` (for example, `assets/demo-chat.gif` and `assets/langfuse-trace.png`) rather than in a gitignored directory, and embed them in this section.

## Evaluation & LLM-as-a-Judge Benchmarks

Shop Resolver AI includes an automated evaluation harness ([`scripts/run_eval.py`](scripts/run_eval.py)) backed by an **18**-scenario golden dataset ([`data/eval_dataset.json`](data/eval_dataset.json)) covering all 4 intent categories:

| Intent Category | Scenarios | Focus Areas |
| --- | ---: | --- |
| `policy_faq` | 8 | Returns, defective/DOA rules, shipping cutoffs, US-only policy, warranty & ShopCare+, EC reset manual, financing/promos, and ungrounded crypto refusal |
| `order_support` | 6 | Order status/tracking, customer order history, shipped cancellation refusal, expired return window, cross-customer isolation, and defective-item ticket creation |
| `catalog_query` | 3 | Filtered audio search under $200, NovaBook lineup pricing/stock, and 4K USB-C monitor availability |
| `out_of_scope` | 1 | Polite refusal on unrelated topics with zero tool calls |
| **Total** | **18** | End-to-end routing, RAG grounding, tool accuracy, isolation, and ticket verification |

Each executed scenario is scored on a `0.00–1.00` scale across three LLM-as-a-Judge metrics alongside deterministic intent-routing accuracy:

- **`relevance`**: How directly and completely the assistant addressed the customer's question.
- **`groundedness`**: Whether every factual claim is supported by retrieved knowledge chunks or tool outputs with zero hallucination.
- **`tool_accuracy`**: Whether the workflow invoked the expected domain tools (and avoided unnecessary or fabricated tool actions).

### Running the Evaluation Suite

Run `scripts/run_eval.py` locally with `uv` against a migrated, seeded, and ingested PostgreSQL instance (`data/eval_dataset.json` is intentionally kept out of the runtime Docker image):

```bash
# Run all 18 golden scenarios (logs traces & scores to Langfuse when configured)
uv run python scripts/run_eval.py

# Filtered / CI-style run with JSON report output and quality gate threshold
uv run python scripts/run_eval.py \
  --category policy_faq \
  --limit 5 \
  --no-langfuse \
  --output-json eval_report.json \
  --fail-under 0.85
```

> **Database Warning**: Ticket-creation evaluation scenarios commit `eval-*` rows into `support_tickets` on the configured `DATABASE_URL`. Run `scripts/run_eval.py` against a development or disposable PostgreSQL database.

Supported CLI flags:

- `--dataset <path>`: Path to the golden dataset JSON file (default: `data/eval_dataset.json`).
- `--category <intent>`: Filter scenarios by intent (`policy_faq`, `order_support`, `catalog_query`, `out_of_scope`).
- `--case-id <id>`: Run specific scenario ID(s) (repeatable).
- `--limit <n>`: Cap the number of scenarios executed (positive integer).
- `--output-json <path>`: Write the full `EvalRunReport` JSON payload to disk.
- `--no-langfuse`: Disable Langfuse tracing and score logging for the run.
- `--fail-under <float>`: Minimum `overall_score` in `[0.0, 1.0]`; exits with status code `1` if below threshold or if any case errors.

### Sample Output Format (Illustrative)

> **Note**: The table below is an **illustrative sample format** showing the console output produced by `format_eval_summary_table`, **not** a live benchmark run. Execute `uv run python scripts/run_eval.py` against your configured model provider to generate real scores.

```text
Evaluation Run: sample000001  (dataset: data/eval_dataset.json)

ID                           | Category      | Intent        |  Rel | Grnd | Tool | Latency | Status
-----------------------------+---------------+---------------+------+------+------+---------+-------
rag-returns-window           | policy_faq    | policy_faq    | 0.95 | 0.95 | 1.00 |  1420ms | OK
catalog-audio-under-200      | catalog_query | catalog_query | 0.94 | 0.96 | 1.00 |  1810ms | OK
order-status-delivered       | order_support | order_support | 0.97 | 0.98 | 1.00 |  1650ms | OK
ticket-defective-headphones  | order_support | order_support | 0.93 | 0.95 | 1.00 |  2340ms | OK
out-of-scope-recipe          | out_of_scope  | out_of_scope  | 1.00 | 1.00 | 1.00 |   780ms | OK
-----------------------------+---------------+---------------+------+------+------+---------+-------
Aggregate Summary
  Cases                 : 5/5 succeeded (0 failed)
  Intent Accuracy       : 100.0%
  Avg Relevance         : 0.958
  Avg Groundedness      : 0.968
  Avg Tool Accuracy     : 1.000
  Overall Score         : 0.975
  Avg Latency           : 1600.0 ms
  Langfuse Scores Logged: 15
```

## Engineering Standards, Testing & CI

### Architecture & Coding Conventions

- **Strict Layer Separation**: Dependencies flow strictly `app/api/` -> `app/services/` -> `app/repositories/`. API routers contain zero raw SQL or direct LLM calls; services remain HTTP-agnostic; repositories isolate all database access.
- **Centralized Configuration**: All runtime configuration is loaded via `app.core.config.settings` with Pydantic validation and secret masking.
- **Schema Migrations**: Every change to [`app/db/models.py`](app/db/models.py) ships with an Alembic migration verified with `alembic upgrade head`.

### Local Quality & Test Commands

Run the full offline verification suite before opening a pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy app scripts
uv run pytest
```

### GitHub Actions CI

[`.github/workflows/ci.yml`](.github/workflows/ci.yml) runs two automated jobs on every push to `main` and every pull request:

1. **Lint, Typecheck & Test**: Installs locked dependencies (`uv sync --locked`), executes Ruff linting and format verification, runs strict Mypy across `app` and `scripts`, and executes the full offline Pytest suite.
2. **Security Scan**: Runs full-history secret scanning with `gitleaks/gitleaks-action@v3`.
