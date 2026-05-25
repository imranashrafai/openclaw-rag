import logging
import os
import time

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sse_starlette.sse import EventSourceResponse

from backend.rag.rag_pipeline import ask
from backend.rag.rag_stream import stream_answer
from backend.retrieval.bm25_index import get_bm25
from backend.schemas.response import ChatResponse

logger = logging.getLogger(__name__)
app = FastAPI(title="OpenClaw RAG API")

cors_allow_all = os.getenv("CORS_ALLOW_ALL", "true").lower() in {"1", "true", "yes", "on"}
if cors_allow_all:
    allow_origins = ["*"]
    allow_origin_regex = None
else:
    allow_origins = ["http://localhost", "http://127.0.0.1", "null"]
    allow_origin_regex = r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$"

app.add_middleware(
    CORSMiddleware,
    allow_origins=allow_origins,
    allow_origin_regex=allow_origin_regex,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def warm_retrieval_index():
    start = time.time()
    try:
        get_bm25()
        logger.info("BM25 warmup complete in %sms", int((time.time() - start) * 1000))
    except Exception as exc:
        logger.warning("BM25 warmup failed: %s", exc)


class ChatRequest(BaseModel):
    query: str


# -------------------------
# NORMAL CHAT
# -------------------------
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(req: ChatRequest):
    result = ask(req.query)
    return result


# -------------------------
# STREAMING CHAT
# -------------------------
@app.post("/chat-stream")
def chat_stream(req: ChatRequest):

    def event_generator():
        for token, _ in stream_answer(req.query):
            yield {
                "event": "message",
                "data": token
            }

    return EventSourceResponse(event_generator())
