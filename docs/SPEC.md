Shop Resolver — AI Concierge & Customer Support for an Electronics E-Commerce Store

1. Product Overview & Goals
Shop Resolver AI is a backend service powering an intelligent customer assistant for an online electronics and gadgets store. The assistant offloads Tier-1 customer support and helps shoppers across two core domains: answering store policy and product questions via RAG, and executing personalized actions on orders and support requests via a tool-calling AI agent.

 

Key User Flows:

 

Store Policy & Knowledge Base Q&A (RAG): shipping terms, warranty repairs, return policies for defective and non-defective items, payment methods, and FAQs. Answers are strictly grounded in indexed documents with source citations and hallucination guardrails (similarity threshold).

Product Discovery & Inventory Checks: searching the PostgreSQL product catalog by category, budget, stock availability, and technical specs.

Order Management: checking order status, tracking numbers, delivery dates, and customer purchase history.

Escalation & Returns: creating support tickets (returns, defects, complex cases) persisted in PostgreSQL and returning a structured ticket_code to the customer.

Multi-Turn Persistent Memory: persisting conversation history by thread_id in PostgreSQL across service restarts, with automatic summarization for long threads.

Real-Time Streaming (SSE): streaming generated responses token by token over Server-Sent Events for a responsive web chat UX.


2. Tech Stack & Architecture
Layer / Responsibility

Technology

Role in Project

Language & Packaging

Python 3.12+, uv

Virtual environment management and reproducible builds (pyproject.toml + uv.lock)

Web API

FastAPI, Pydantic v2, Pydantic Settings

REST endpoints, request/response validation, DI (Depends), SSE streaming

Database & ORM

PostgreSQL 16 + pgvector, SQLAlchemy 2.0, psycopg (v3), Alembic

Storing products, orders, tickets, vector chunks (HNSW index), and schema migrations

AI Orchestration

LangChain, LangGraph

Provider-agnostic LLM invocation, tool calling, Structured Output, StateGraph routing

Memory & Middleware

langgraph-checkpoint-postgres (PostgresSaver), LangChain Middleware

Persistent conversation state by thread_id, long-thread summarization, model fallback

LLM Providers

OpenAI (primary) + Google Gemini (optional/fallback)

Response generation, intent classification, and embeddings (configurable via .env)

Document Pipeline (RAG)

RecursiveCharacterTextSplitter, pypdf

Chunking .md and .pdf files, storing metadata (source, page, category), content hashing to prevent duplicates

Observability & Eval

Langfuse

Graph/agent step tracing, token and latency tracking, automated quality evaluation (LLM-as-a-Judge)

Infrastructure & QA

Docker, Docker Compose, pytest, ruff, mypy, GitHub Actions

One-command local startup, unit tests with mocks, automated CI checks


Layered Project Structure


Plaintext


shop-resolver/
├── app/
│   ├── main.py                  # FastAPI entrypoint, lifespan (PostgresSaver & Langfuse init)
│   ├── core/
│   │   ├── config.py            # Pydantic Settings (.env)
│   │   └── logging.py           # Structured logging setup
│   ├── api/
│   │   ├── dependencies.py      # FastAPI Depends (DB session, LLM, Graph, Services)
│   │   └── v1/
│   │       ├── health.py        # GET /health
│   │       ├── chat.py          # POST /chat, POST /chat/stream (SSE), GET /threads/{id}/history
│   │       └── tickets.py       # GET /tickets (list agent-created support tickets)
│   ├── schemas/                 # Pydantic DTOs (API requests/responses, Structured Output schemas)
│   ├── db/
│   │   ├── session.py           # SQLAlchemy Engine, SessionLocal, Base
│   │   └── models.py            # ORM models: DocumentChunk, Product, Order, SupportTicket
│   ├── repositories/            # Data access layer (SQLAlchemy + pgvector cosine distance)
│   ├── services/                # Business logic (RAGService, OrderService, TicketService, ChatService)
│   └── ai/
│       ├── llm.py               # Chat model & embeddings factory (OpenAI / Gemini + fallback)
│       ├── prompts.py           # System prompts & templates (router, RAG, support agent, judge)
│       ├── tools.py             # LangChain tools (product search, order lookup, ticket creation)
│       ├── checkpointer.py      # PostgresSaver configuration
│       └── graph.py             # LangGraph StateGraph (nodes, edges, conditional routing)
├── data/
│   ├── knowledge_base/          # Store documents (.md & .pdf: shipping, returns, warranty, FAQ)
│   └── eval_dataset.json        # Golden evaluation dataset (15–20 test cases) for LLM-as-a-Judge
├── scripts/
│   ├── seed_db.py               # Idempotent DB seeding with sample products and orders
│   ├── ingest_knowledge.py      # Chunking, embedding, and deduplicated upsert into pgvector
│   └── run_eval.py              # Automated quality evaluation runner integrated with Langfuse
├── static/
│   └── index.html               # Lightweight demo chat UI with SSE streaming & thread switching
├── alembic/                     # Database migrations (including vector extension & HNSW index)
├── tests/                       # Unit tests for services, repositories (mocked), and API endpoints
├── .github/workflows/ci.yml     # Linter (ruff), type checker (mypy), test suite (pytest)
├── docker-compose.yml           # Services: app, postgres (pgvector/pgvector:pg16)
├── Dockerfile
├── pyproject.toml
├── .env.example
└── README.md

System Architecture Diagram (Mermaid)


Mermaid


flowchart TD
    Client[Web UI / API Client] -->|POST /chat or /chat/stream| API[FastAPI Layer]
    API --> Service[ChatService + Langfuse Callback]
    Service --> Graph[LangGraph StateGraph + PostgresSaver]
    Graph --> Router{Intent Router Node}
    Router -->|policy_faq| RAGNode[RAG Retrieval Node]
    Router -->|order_support| AgentNode[Tool-Calling Support Agent]
    Router -->|catalog_query| AgentNode
    Router -->|out_of_scope| FallbackNode[Polite Fallback Node]
    RAGNode -->|HNSW cosine search + threshold| PGVector[(PostgreSQL + pgvector)]
    RAGNode --> AnswerNode[Grounded Answer Node]
    AgentNode -->|Tools: search_products / get_order / create_ticket| PG[(PostgreSQL Domain Tables)]
    AgentNode --> StructNode[Structured Output Formatter]
    AnswerNode --> Client
    StructNode --> Client
    FallbackNode --> Client
    Service -.->|Traces, Latency, Tokens, Eval| Langfuse[Langfuse Observability]

3. Database Schema (PostgreSQL + pgvector)
document_chunks — vector knowledge base for RAG:

id (UUID / SERIAL, PK)

content_hash (VARCHAR(64), UNIQUE, NOT NULL) — SHA-256 hash derived from source + chunk index + text to guarantee idempotent re-ingestion without duplicates.

content (TEXT, NOT NULL) — raw chunk text.

metadata (JSONB, NOT NULL) — e.g., {"source": "returns_policy.md", "page": 2, "category": "returns"}.

embedding (VECTOR(dim), NOT NULL) — vector dimension configured via settings (e.g., 1536 for OpenAI text-embedding-3-small).

Index: HNSW index on embedding using vector_cosine_ops (managed via an Alembic migration).

products — store product catalog:

id (SERIAL, PK), sku (VARCHAR, UNIQUE), name (VARCHAR), category (VARCHAR), price (NUMERIC(10, 2)), stock_qty (INT), warranty_months (INT), specs (JSONB).

orders — customer orders:

id (SERIAL, PK), order_number (VARCHAR, UNIQUE, e.g., SR-2026-1001), customer_id (VARCHAR), status (ENUM: processing, shipped, delivered, cancelled, returned), tracking_number (VARCHAR, nullable), total_amount (NUMERIC(10, 2)), items (JSONB), created_at, delivered_at.

support_tickets — customer escalations and return requests created by the agent:

id (SERIAL, PK), ticket_code (VARCHAR, UNIQUE, e.g., TCK-0001), thread_id (VARCHAR), customer_id (VARCHAR), order_number (VARCHAR, nullable), category (VARCHAR: return, warranty, delivery, other), summary (TEXT), status (VARCHAR, default open), created_at.

LangGraph Checkpoint Tables (checkpoints, checkpoint_blobs, checkpoint_writes) — provisioned automatically via PostgresSaver.setup() on application startup or via a dedicated init script.


4. AI Layer Design (RAG, Tools, LangGraph, Memory)

4.1. Document Ingestion & Retrieval (RAG)
scripts/ingest_knowledge.py reads .md and .pdf files from data/knowledge_base/, extracts metadata (source, page, category), splits content using RecursiveCharacterTextSplitter (target: chunk_size=700, chunk_overlap=100), computes a deterministic content_hash, and upserts only new or modified chunks.

KnowledgeRepository performs vector search using pgvector cosine distance (cosine_distance) filtered by a configurable similarity threshold (SIMILARITY_THRESHOLD). If no chunks pass the threshold, an empty context is returned and the assistant explicitly informs the user that the store's knowledge base does not contain information to answer the question (preventing hallucinations).


4.2. Agent Tools (LangChain Tools)
All tools delegate to the service layer and PostgreSQL (no hardcoded mock dictionaries):

 

search_knowledge_base(query: str) — semantic search across store policies and device manuals.

search_products(query: str, category: str | None, max_price: float | None) — searches products by keywords, category, budget, and stock availability.

get_order_status(order_number: str, customer_id: str) — retrieves order status, line items, tracking number, and return eligibility based on delivery date.

get_customer_orders(customer_id: str) — lists recent orders for a customer.

create_support_ticket(customer_id: str, category: str, summary: str, order_number: str | None) — persists a new ticket in support_tickets and returns its ticket_code.


4.3. State Graph (LangGraph StateGraph)
State (AgentState): messages, customer_id, thread_id, intent, retrieved_docs, final_response, ticket_code, sources.

Nodes:

classify_intent — classifies the user message via Structured Output into policy_faq, order_support, catalog_query, or out_of_scope.

rag_answer — queries pgvector with the similarity threshold and generates a grounded answer citing retrieved sources.

support_agent — tool-calling agent (search_products, get_order_status, get_customer_orders, create_support_ticket, search_knowledge_base) enhanced with middleware (long-conversation summarization + model fallback).

fallback_response — polite refusal for out-of-scope requests (e.g., "how to cook pasta").

Memory: the compiled graph uses PostgresSaver keyed by thread_id.

Structured API Response (ChatResponse):



JSON


{
  "thread_id": "user-42-session-1",
  "intent": "order_support",
  "answer": "Order SR-2026-1001 was delivered 3 days ago. I have created a return request for you.",
  "ticket_code": "TCK-0007",
  "sources": ["returns_policy.md (Section 2)"]
}

5. API Contracts
Method & Endpoint

Description

Request / Response

GET /health

Liveness and PostgreSQL connectivity check

{"status": "ok", "db": "connected"}

POST /api/v1/chat

Synchronous chat completion

In: {message, thread_id, customer_id} → Out: ChatResponse (structured JSON)

POST /api/v1/chat/stream

Streaming response via Server-Sent Events (SSE)

In: {message, thread_id, customer_id} → Out: text/event-stream (token, meta, done events)

GET /api/v1/threads/{thread_id}/history

Retrieve persisted conversation history from PostgresSaver

Out: list of {role, content} messages

GET /api/v1/tickets

List created support tickets (optional customer_id filter)

Out: array of ticket records from PostgreSQL


6. Observability, Evaluation & Code Quality
Langfuse Tracing: every graph/agent invocation attaches a Langfuse CallbackHandler tagged with session_id=thread_id and user_id=customer_id. Traces capture node transitions, tool calls, retrieved chunks, latency, and token costs.

Automated Evaluation (scripts/run_eval.py): runs data/eval_dataset.json (15–20 test cases covering RAG facts, order lookups, ticket creation, and out-of-scope prompts) and scores outputs via LLM-as-a-Judge on relevance, groundedness, and tool_accuracy, logging scores to Langfuse.

Testing: pytest unit tests covering the service layer (with mocked repositories and LLMs), similarity threshold filtering, and integration smoke tests for /health and /chat.


7. CLI Agent Guidelines (Antigravity / AGENTS.md)
Mirror this section in the repository root as AGENTS.md (or CLAUDE.md) so Antigravity follows consistent engineering conventions across all tickets.

Strict Layer Separation: API routers (api/) must not contain raw SQL or direct LLM calls; services (services/) must remain HTTP-agnostic; repositories (repositories/) handle database access only.

Configuration Management: never hardcode API keys, database URLs, or model names — always load values via app.core.config.settings.

Typing & Code Style: annotate all functions with Python 3.12+ type hints; all changes must pass uv run ruff check ., uv run ruff format --check ., and uv run mypy app.

Database Migrations: any change to app/db/models.py must include an Alembic migration verified with alembic upgrade head.

Ticket Isolation: implement one ticket per logical commit/PR with a green test suite (uv run pytest). Avoid modifying unrelated modules unless explicitly required.


8. Roadmap & Ticket Backlog 

Epic 1. Project Scaffold & Infrastructure
SR-01: Repository Initialization & Tooling

Task: configure pyproject.toml (uv), layered folder structure, ruff, mypy, pytest, .env.example, AGENTS.md, and .gitignore.

Acceptance Criteria: uv sync succeeds cleanly; ruff, mypy, and baseline pytest run locally with zero errors.

SR-02: Docker Compose with PostgreSQL (pgvector) & FastAPI Skeleton

Task: configure pgvector/pgvector:pg16 and the app service in docker-compose.yml; implement config.py, SQLAlchemy session setup (session.py), and GET /health.

Acceptance Criteria: docker compose up -d starts both database and API; GET /health returns 200 OK verifying live DB connectivity.

SR-03: Alembic Setup & Core Database Models

Task: define ORM models DocumentChunk (with VECTOR(dim) and HNSW index using vector_cosine_ops), Product, Order, and SupportTicket; create the initial migration including CREATE EXTENSION IF NOT EXISTS vector.

Acceptance Criteria: alembic upgrade head creates all tables and the HNSW index; \d document_chunks in psql confirms the hnsw index exists.


Epic 2. Knowledge Base & RAG Pipeline
SR-04: Provider-Agnostic LLM & Embeddings Layer

Task: implement app/ai/llm.py supporting OpenAI and Google Gemini via .env settings (chat model, embeddings model, and optional fallback).

Acceptance Criteria: changing LLM_PROVIDER in .env switches providers without touching business logic; model factory is covered by unit tests.

SR-05: Sample Store Knowledge Base & Idempotent Ingestion Script

Task: author 6–8 realistic store files in data/knowledge_base/ (return policy, shipping, warranty, payment FAQ, and 2–3 product manuals, including at least 1 PDF); implement scripts/ingest_knowledge.py with chunking, metadata extraction (source, page, category), and deduplication via content_hash.

Acceptance Criteria: running ingest_knowledge.py twice produces zero duplicate rows in document_chunks.

SR-06: Similarity-Threshold Vector Search & RAGService

Task: implement KnowledgeRepository.search_similar() using pgvector cosine distance with top_k and similarity_threshold; implement RAGService to build grounded prompts with source citations and safe refusals when no relevant chunks match.

Acceptance Criteria: a return-policy question retrieves relevant chunks and returns a cited answer; an unrelated question ("how to cook pasta") retrieves 0 chunks and returns a polite refusal.


Epic 3. Domain Data & Agent Tools 
SR-07: Idempotent Catalog & Orders Seed Script

Task: implement scripts/seed_db.py to populate products (15–20 electronics items) and orders (8–10 orders across different statuses).

Acceptance Criteria: running the seed script multiple times succeeds without errors or duplicate entries.

SR-08: Domain Repositories, Services & Tickets Endpoint

Task: implement ProductRepository/Service, OrderRepository/Service, TicketRepository/Service, and GET /api/v1/tickets.

Acceptance Criteria: services are covered by pytest unit tests; ticket creation and retrieval work end-to-end against PostgreSQL.

SR-09: LangChain Tools Suite

Task: implement app/ai/tools.py (search_knowledge_base, search_products, get_order_status, get_customer_orders, create_support_ticket) with Pydantic input schemas and clear docstrings.

Acceptance Criteria: tools are reliably invoked by the agent and handle missing records (e.g., unknown order number) gracefully without unhandled exceptions.


Epic 4. LangGraph, Persistent Memory & Middleware 
SR-10: Persistent Conversation Memory (PostgresSaver)

Task: configure app/ai/checkpointer.py using langgraph-checkpoint-postgres, initialize checkpoint tables in FastAPI lifespan, and expose GET /api/v1/threads/{thread_id}/history.

Acceptance Criteria: restarting the app container preserves full conversation context for an existing thread_id.

SR-11: LangGraph StateGraph Assembly (Router + RAG + Agent + Structured Output)

Task: implement app/ai/graph.py with intent classification, conditional edges (rag_answer / support_agent / fallback_response), and ChatResponse structured output (answer, intent, ticket_code, sources); wire up POST /api/v1/chat.

Acceptance Criteria: each intent routes to the expected node; requesting a return populates ticket_code in the API response and inserts a row into support_tickets.

SR-12: Middleware (Conversation Summarization & Model Fallback)

Task: add conversation history summarization once a message/token threshold is reached, plus automatic model fallback when the primary provider fails (if a secondary API key is configured in .env).

Acceptance Criteria: threads exceeding 12 messages summarize older turns without blowing up context; a unit test simulating a primary model failure seamlessly falls back to the secondary model.


Epic 5. Streaming, Langfuse & Evaluation 
SR-13: Server-Sent Events Streaming (POST /api/v1/chat/stream)

Task: implement token-by-token streaming in FastAPI (StreamingResponse, text/event-stream) emitting token chunks followed by a final meta event (sources, ticket_code, intent) and done.

Acceptance Criteria: curl -N receives streamed tokens in real time without waiting for the complete response to buffer.

SR-14: Langfuse Observability Integration

Task: attach Langfuse callbacks to graph and agent executions with thread_id and customer_id; ensure graceful no-op behavior when Langfuse keys are omitted in local tests.

Acceptance Criteria: Langfuse UI displays complete execution traces (router → retrieval/tools → generation), token counts, and latency metrics.

SR-15: Golden Evaluation Dataset & LLM-as-a-Judge Script

Task: create data/eval_dataset.json (15–20 scenarios) and scripts/run_eval.py to evaluate responses (relevance, groundedness, tool_accuracy), log scores to Langfuse, and print a console summary table.

Acceptance Criteria: script executes across the full dataset, outputs aggregate scores, and records evaluation metrics in Langfuse.


Epic 6. Portfolio Polish & GitHub Packaging
SR-16: Lightweight Demo Chat UI (static/index.html)

Task: build a minimal single-page chat interface (HTML/CSS/JS) supporting SSE streaming, customer_id / thread_id selectors, inline source citations, and a badge displaying created ticket codes.

Acceptance Criteria: served at / and demonstrates all key scenarios cleanly (ready for recording a README demo GIF).

SR-17: Test Suite Expansion & GitHub Actions CI

Task: expand unit tests for core services and API endpoints (with mocked LLMs) and add .github/workflows/ci.yml running ruff, mypy, and pytest.

Acceptance Criteria: pushing to GitHub triggers the CI workflow and all checks pass green.

SR-18: Repository Documentation (README.md)

Task: write a comprehensive English README.md featuring the problem statement, Mermaid architecture diagram, demo GIF/screenshots (chat UI + Langfuse trace), 3-command quickstart, sample curl calls, and LLM-as-a-Judge benchmark results.

Acceptance Criteria: a new developer can clone the repository, populate .env, and run the entire stack strictly from the README instructions.
