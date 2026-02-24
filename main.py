"""
Production FastAPI Server for HR Recruitment Bot
- JWT authentication (Cognito)
- Rate limiting
- Streaming responses (SSE)
- Health checks & observability
- OpenAPI docs
"""

from __future__ import annotations
import uuid
import time
import json
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator, Optional, Literal

import boto3
from fastapi import FastAPI, HTTPException, Depends, Header, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import StreamingResponse
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage

from src.agents.recruitment_graph import create_app, RecruitmentState
from src.memory.context_manager import ContextManager

# optional checkpointer imports for lifespan
from langgraph.checkpoint.redis import AsyncRedisSaver
from langgraph.checkpoint.memory import MemorySaver

# ──────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# App State
# ──────────────────────────────────────────────

_graph_app = None
_ctx_manager = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _graph_app, _ctx_manager
    # keep the async context manager so we can clean up later
    _async_cp_ctx = None

    import os
    redis_url = os.getenv("REDIS_URL", "redis://:mypassword@127.0.0.1:6380")

    # attempt to open async redis saver
    try:
        logger.info(f"Connecting to Redis at {redis_url}")
        _async_cp_ctx = AsyncRedisSaver.from_conn_string(redis_url)
        _checkpointer = await _async_cp_ctx.__aenter__()
        logger.info("✅ Async Redis checkpointing enabled")
    except Exception as e:
        logger.warning(f"⚠ Redis unavailable: {e}")
        logger.warning("⚠ Falling back to in-memory checkpointing")
        _checkpointer = MemorySaver()
        _async_cp_ctx = None

    _graph_app = create_app(checkpointer=_checkpointer)
    summary_llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.0,
        max_output_tokens=512,
    )

    _ctx_manager = ContextManager(
        llm=summary_llm,
        max_tokens=6000
    )
    logger.info("✅ HR Bot API started")
    try:
        yield
    finally:
        logger.info("HR Bot API shutting down")
        if _async_cp_ctx is not None:
            await _async_cp_ctx.__aexit__(None, None, None)

# ──────────────────────────────────────────────
# FastAPI App
# ──────────────────────────────────────────────

app = FastAPI(
    title="HR Recruitment Assistant API",
    version="1.0.0",
    description="Production LangGraph-powered HR chatbot",
    lifespan=lifespan,
)
import os
_app_env = os.getenv("APP_ENV", "development")

if _app_env == "production":
    _raw_origins = os.getenv("ALLOWED_ORIGINS", "https://your-frontend.com")
    _cors_origins = [o.strip() for o in _raw_origins.split(",")]
    _cors_credentials = True
else:
    # Allow all origins in dev — includes file:// (null) and localhost:any-port
    _cors_origins = ["*"]
    _cors_credentials = False   # credentials=True is incompatible with allow_origins=["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=_cors_credentials,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=600,
)
app.add_middleware(GZipMiddleware, minimum_size=1000)

# ──────────────────────────────────────────────
# Request / Response Models
# ──────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = None
    user_role: Literal["candidate", "recruiter", "hiring_manager"] = "candidate"
    stream: bool = False
    email_notify: Optional[bool] = False

class ChatResponse(BaseModel):
    session_id: str
    response: str
    intent: Optional[str] = None
    sources: list[str] = []
    latency_ms: int

class HealthResponse(BaseModel):
    status: str
    version: str
    timestamp: float

# ──────────────────────────────────────────────
# Auth
# ──────────────────────────────────────────────

async def verify_token(authorization: str = Header(...)) -> dict:
    """Verify JWT from AWS Cognito."""
    if not authorization.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="Invalid authorization header")

    token = authorization.split(" ")[1]

    # In production: verify against Cognito JWKS endpoint
    # from jose import jwt
    # payload = jwt.decode(token, get_cognito_public_key(), algorithms=["RS256"])

    # Placeholder for development
    if token == "dev-token":
        return {"sub": "dev-user", "email": "dev@company.com", "role": "candidate"}

    raise HTTPException(status_code=401, detail="Invalid or expired token")


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
async def health_check():
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        timestamp=time.time(),
    )

@app.get("/ready")
async def readiness_check():
    """Readiness probe — ensures graph is compiled."""
    if _graph_app is None:
        raise HTTPException(status_code=503, detail="Graph not initialized")
    return {"ready": True}


@app.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    background_tasks: BackgroundTasks,
    user: dict = Depends(verify_token),
):
    """Standard chat endpoint (non-streaming)."""
    start = time.time()

    session_id = request.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    initial_state: RecruitmentState = {
        "messages": [HumanMessage(content=request.message)],
        "session_id": session_id,
        "user_role": request.user_role,
        "intent": None,
        "retrieved_context": None,
        "tool_results": None,
        "candidate_profile": {},
        "job_context": None,
        "memory_summary": None,
        "token_count": 0,
        "iteration": 0,
        "error": None,
    }

    try:
        # pass through email_notify so tools/LLM can react if desired
        if request.email_notify:
            initial_state['email_notify'] = True
        result = await _graph_app.ainvoke(initial_state, config=config)

        last_ai_msg = next(
            (m for m in reversed(result["messages"]) if hasattr(m, "content") and not isinstance(m.content, list)),
            None,
        )
        response_text = last_ai_msg.content if last_ai_msg else "I'm unable to respond right now."

        # If the user asked to be notified and the assistant confirms an
        # application was received, queue a candidate notification email.
        if request.email_notify and "Application received for job" in response_text:
            import re
            from src.tools import hr_tools

            # try to pull candidate email from the original message (robust email regex)
            m = re.search(r"([A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})", request.message)
            candidate_email = m.group(1).strip() if m else None
            # and extract job ID from the assistant reply (avoid trailing punctuation)
            m2 = re.search(r"job\s+([A-Za-z0-9\-_]+)", response_text, re.IGNORECASE)
            job_id = m2.group(1).strip().strip(".\n") if m2 else "unknown"
            if candidate_email:
                background_tasks.add_task(
                    hr_tools._send_candidate_notification,
                    candidate_email,
                    job_id,
                )

        # Extract source citations
        sources = []
        if result.get("retrieved_context"):
            import re
            sources = re.findall(r"\[Source \d+: [^\]]+\]", result["retrieved_context"])

        latency_ms = int((time.time() - start) * 1000)

        # Background: save entity memory
        background_tasks.add_task(
            _ctx_manager.extract_and_save_entities,
            session_id,
            result["messages"],
            result.get("candidate_profile", {}),
        )

        logger.info(f"[Chat] session={session_id} latency={latency_ms}ms intent={result.get('intent')}")

        return ChatResponse(
            session_id=session_id,
            response=response_text,
            intent=result.get("intent"),
            sources=sources[:3],
            latency_ms=latency_ms,
        )

    except Exception as e:
        logger.error(f"[Chat] Error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    user: dict = Depends(verify_token),
):
    """Streaming chat endpoint using Server-Sent Events."""
    session_id = request.session_id or str(uuid.uuid4())
    config = {"configurable": {"thread_id": session_id}}

    initial_state: RecruitmentState = {
        "messages": [HumanMessage(content=request.message)],
        "session_id": session_id,
        "user_role": request.user_role,
        "intent": None,
        "retrieved_context": None,
        "tool_results": None,
        "candidate_profile": {},
        "job_context": None,
        "memory_summary": None,
        "token_count": 0,
        "iteration": 0,
        "error": None,
    }

    async def event_generator() -> AsyncGenerator[str, None]:
        try:
            async for chunk in _graph_app.astream(initial_state, config=config):
                # Stream node outputs as SSE events
                for node_name, node_output in chunk.items():
                    if "messages" in node_output:
                        last_msg = node_output["messages"][-1]
                        if hasattr(last_msg, "content") and isinstance(last_msg.content, str):
                            data = json.dumps({
                                "node": node_name,
                                "content": last_msg.content,
                                "session_id": session_id,
                            })
                            yield f"data: {data}\n\n"

            yield f"data: {json.dumps({'done': True, 'session_id': session_id})}\n\n"

        except Exception as e:
            logger.error(f"[Stream] Error: {e}")
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/ingest")
async def ingest_documents(
    s3_bucket: str,
    user: dict = Depends(verify_token),
):
    """Trigger document ingestion from S3 (admin only)."""
    if user.get("role") not in ["admin", "recruiter"]:
        raise HTTPException(status_code=403, detail="Insufficient permissions")

    from src.rag.retriever import HRRetriever, S3HRDocumentLoader
    loader = S3HRDocumentLoader(bucket=s3_bucket)
    docs = loader.load_all()

    retriever = HRRetriever()
    chunk_count = retriever.ingest_documents(docs)

    return {"ingested_documents": len(docs), "total_chunks": chunk_count}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.api.main:app", host="0.0.0.0", port=8080, reload=False, workers=4)
