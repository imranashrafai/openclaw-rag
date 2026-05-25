# OpenClaw RAG API

> Production-grade Retrieval-Augmented Generation system with hybrid search, Redis caching, and modular ingestion pipelines.

---

## Overview

OpenClaw RAG is a modular, production-oriented RAG backend that:

- Combines **semantic search (Qdrant embeddings)** + **BM25 keyword retrieval**
- Uses **hybrid ranking fusion**
- Supports **Redis caching** for fast repeated queries
- Includes **query rewriting + classification**
- Provides **LLM-based response generation** (Qwen integration)
- Supports **fallback-safe execution** when external services are unavailable
- Designed for extensibility via a multi-source ingestion pipeline

---

## Architecture

```
User Query
↓
Query Understanding (rewrite + classify)
↓
Hybrid Retrieval Engine
├── Vector Search (Qdrant)
└── BM25 Search (local index)
↓
Fusion + Reranking
↓
Context Builder
↓
Prompt Builder
↓
LLM (Qwen / fallback)
↓
Final Answer + Metadata
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Backend | FastAPI |
| Vector DB | Qdrant |
| Cache | Redis |
| Retrieval | Hybrid (BM25 + Vector Search) |
| Embeddings | SentenceTransformers / fallback hashing |
| LLM | Qwen (configurable) |
| Language | Python 3.10+ |

---

## Project Structure

```
backend/
├── api/          # FastAPI routes
├── core/         # Redis, caching, utilities
├── config/       # Qdrant + environment config
├── embeddings/   # Embedding model layer
├── ingestion/    # GitHub + Reddit ingestion
├── llm/          # LLM clients (Qwen)
├── rag/          # RAG pipeline (core logic)
├── retrieval/    # Hybrid search (BM25 + vector)
└── schemas/      # API schemas
```

---

## Installation

### 1. Clone Repository

```bash
git clone https://github.com/<your-org>/openclaw-rag.git
cd openclaw-rag
```

### 2. Create Virtual Environment

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Required Infrastructure

### Start Redis

```bash
docker run -p 6379:6379 redis:7
```

### Start Qdrant

```bash
docker run -p 6333:6333 qdrant/qdrant
```

Verify Qdrant is running:

```bash
curl http://localhost:6333/collections
```

---

## Run API Server

```bash
uvicorn backend.api.main:app --reload --port 8001
```

API available at: `http://localhost:8001`

---

## API Endpoints

### Health Check

```
GET /health
```

### Chat

```
POST /chat
```

**Request:**

```json
{
  "query": "what is openclaw?"
}
```

**Response:**

```json
{
  "answer": "...",
  "sources": ["github"],
  "rewritten_query": "...",
  "retrieved_docs_count": 5,
  "confidence": 0.9,
  "generation_status": "llm"
}
```

### Streaming Chat

```
POST /chat-stream
```

---

## Key Features

### Hybrid Retrieval

- Vector Search for semantic understanding
- BM25 for keyword matching
- Fusion scoring: `0.6 × vector + 0.4 × bm25`

### Fault Tolerance

- Redis failure safe fallback
- Qdrant offline fallback mode
- Embedding degraded mode detection

### Query Understanding

- Query rewriting
- Intent classification
- Keyword normalization

### Caching Layer

- Redis-based final response caching
- Retrieval caching support

### Confidence Scoring

Based on:
- Retrieval strength
- Document density
- Score distribution

---

## Docker (Optional)

### Full Stack (Recommended)

```bash
docker-compose up --build
```

### Individual Services

**Qdrant:**

```bash
docker run -p 6333:6333 qdrant/qdrant
```

**Redis:**

```bash
docker run -p 6379:6379 redis:7
```

---

## Environment Variables

Create a `.env` file in the project root:

```env
QDRANT_HOST=localhost
QDRANT_PORT=6333

REDIS_HOST=localhost
REDIS_PORT=6379

COLLECTION_NAME=openclaw_docs

EMBEDDING_BACKEND=sentence_transformers
```

---

## Performance Notes

- Hybrid retrieval reduces hallucination risk
- Redis caching reduces repeated LLM calls
- BM25 fallback ensures basic retrieval even without embeddings
- Qdrant optional but recommended for semantic quality

---

## Known Design Assumptions

> These should be addressed before moving to production.

- Reddit dataset ingestion must be populated for full multi-source behavior
- Default embedding fallback is non-semantic — must be configured for production use
- Large-scale performance depends on proper Qdrant indexing

---

## Example Use Case

**Query:** `"Why is OpenClaw consuming too many tokens?"`

**Pipeline:**

1. Query is rewritten for clarity
2. Relevant GitHub issues are retrieved
3. BM25 + vector scores are fused
4. Context is compressed
5. LLM generates a grounded, cited answer

---

## Status

| Component | Status |
|---|---|
| Core RAG pipeline | ✅ Complete |
| Hybrid retrieval | ✅ Complete |
| Caching layer | ✅ Complete |
| Reddit ingestion | ⚠️ Incomplete |
| Production embedding backend | ⚠️ Must be configured |
| Qdrant + Redis (full perf) | ⚠️ Required |

---

## License

MIT License

---

## Author

**OpenClaw RAG System** — Production Research Prototype for Hybrid Retrieval-Augmented Generation