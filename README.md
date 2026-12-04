![CI](https://github.com/srikaran-git/KubernetesRAGChatBot/actions/workflows/ci.yml/badge.svg)

# Enterprise Agentic RAG

An enterprise-document assistant for Kubernetes, Intel, and networking content. It ingests local documents, stores hybrid vectors in Qdrant, retrieves and reranks relevant chunks, and answers through a LangGraph workflow.

## What it does

- Parses PDF, HTML, text, DOCX, and PPTX documents from `DATA/` and chunks them into 1,000-character windows with 150-character overlap.
- Creates Gemini dense embeddings and FastEmbed BM25 sparse vectors.
- Searches a Qdrant hybrid collection with RRF fusion, then reranks chunks with FlashRank.
- Applies NeMo Guardrails before the LangGraph planner/retriever/responder workflow.
- Provides FastAPI, Streamlit, and an optional evaluation interface.

## Architecture

```mermaid
flowchart LR
    user([User]) --> ui[Streamlit UI]
    ui -->|POST /query| api[FastAPI API]
    api --> rails{NeMo Guardrails}
    rails -->|Blocked| safe[Safe response]
    safe --> ui
    rails -->|Allowed| workflow[LangGraph workflow]
    workflow --> planner[Planner]
    planner -->|Conversational| responder[Responder]
    planner -->|Technical| retriever[Hybrid retrieval]
    retriever --> qdrant[(Qdrant)]
    qdrant --> reranker[FlashRank reranker]
    reranker --> responder
    responder --> gateway[Portkey gateway]
    gateway --> model[LLM provider]
    model --> responder
    responder --> api
    api --> ui
    ingest[Ingestion CLI] --> parsers[Local document parsers]
    parsers --> embeddings[Dense and sparse embeddings]
    embeddings --> qdrant
```

Print the complete Mermaid source with:

```powershell
python architecture.py
```

## Repository layout

```text
app/
  agent/              LangGraph workflow and nodes
  evaluation/         Offline hybrid-retrieval metrics
  gateway/            Portkey client configuration
  guardrails/         NeMo guardrail rules and setup
  ingestion/          Parsers, chunking, and Qdrant indexing CLI
  services/retrieval/ Embeddings, Qdrant search, and reranking
  main.py             FastAPI application
ui/                    Streamlit chat interfaces
evals/                 Evaluation pipeline, metrics, and Streamlit UI
tests/                 Unit tests
DATA/                  Input documents
processed_data/        Generated ingestion checkpoints and parsed output
architecture.py        Mermaid architecture-diagram generator
```

## Prerequisites

- Python 3.11 or later
- A Qdrant Cloud cluster or compatible Qdrant endpoint
- Gemini API key for dense embeddings
- Portkey API key and a configured Portkey gateway/model
- Groq API key for NeMo Guardrails

## Setup

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Configure `.env`:

```env
# Answer generation and planning
PORTKEY_API_KEY=""
PORTKEY_CONFIG_ID="pc-your-config-id"
PORTKEY_MODEL="gemini-2.5-flash"

# Hybrid retrieval and ingestion
QDRANT_CLUSTER_ENDPOINT="https://your-cluster.cloud.qdrant.io:6333"
QDRANT_API_KEY=""
QDRANT_HYBRID_COLLECTION="Enterprise_Hybrid_RAG"
GEMINI_API_KEY=""

# NeMo Guardrails
GUARDRAIL_API_KEY=""

# Optional observability
LOGFIRE_TOKEN=""
LANGSMITH_TRACING="true"
LANGSMITH_API_KEY=""
LANGSMITH_PROJECT="enterprise-rag"

# Local UI to API connection
BACKEND_URL="http://127.0.0.1:8000"

# Optional evaluation judge-key rotation
JUDGE_GROQ_API_KEY=""
JUDGE_GROQ_API_KEY_2=""

# The evaluator also supports the application's JUDGE_GROQ_API_KEY_1,
# JUDGE_GROQ_API_KEY_2, ... convention, plus GROQ_API_KEY as a fallback.
```

Do not commit `.env`; it is ignored by Git.

## Ingest documents

```powershell
uv run --locked python -m app.ingestion.processor DATA
```

Use `--wipe` only when you intentionally want to delete and recreate the configured hybrid collection.

```powershell
uv run python -m app.ingestion.processor DATA --wipe
```

## Run the application

Start FastAPI:

```powershell
uv run python -m uvicorn app.main:app --reload --port 8000
```

Then start the local Streamlit interface in another terminal:

```powershell
uv run python -m streamlit run ui/app.py
```

Open `http://127.0.0.1:8000/docs` for the API schema while the backend is running.

## Run with Docker Compose

Configure the provider credentials and Qdrant endpoint in `.env` as described above. The endpoint must be reachable from the API container. With Docker Compose v2 installed, run this from the repository root.

```sh
docker compose up --build -d --wait
```

Open the [chat interface](http://127.0.0.1:8501) or the [API docs](http://127.0.0.1:8000/docs). To index documents into the configured collection, run the ingestion CLI in the API container. Compose mounts `DATA/` read-only and keeps ingestion checkpoints in a named volume.

```sh
docker compose exec api python -m app.ingestion.processor DATA
```

Use `docker compose logs -f api` to follow backend logs and `docker compose down` to stop both services.

## Run tests

```powershell
uv run python -m pytest tests -q
```

GitHub Actions builds the application image on pushes and pull requests, runs the unit suite with container networking disabled, and checks that the Streamlit container can reach the API. CI uses placeholder credentials for startup.

`test_judge.py` is an optional manual connectivity check. It makes a real Groq API request only when run directly:

```powershell
uv run python test_judge.py
```

## Run evaluations

Start the backend first, then run:

```powershell
uv run python -m streamlit run evals/app.py
```

Evaluation checkpoints are saved under `evals/results/`. Rerun the pipeline after changing the model, input data, or retrieval configuration.

Step 2 also sends six labeled guardrail cases to the backend. Step 3 shows each expected and observed decision, the confusion matrix counts, precision, recall, and accuracy. Request errors are excluded from scoring. Resume the live pipeline to retry missing decisions, or select **Start fresh** to evaluate a changed guardrail policy.
