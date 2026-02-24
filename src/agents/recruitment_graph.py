"""
Production HR Recruitment Assistant - LangGraph Agent
Handles: JD matching, resume screening, candidate Q&A, interview scheduling

LLM Backend: Google Gemini Flash (free tier available, fast, supports tool calling)
Switch: Change LLM_PROVIDER in config.py to swap between gemini/ollama/openai
"""

from __future__ import annotations
import operator
import os
from typing import Annotated, TypedDict, Literal, Optional
from datetime import datetime

from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, SystemMessage
from langchain_core.runnables import RunnableConfig
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.redis import RedisSaver
from langgraph.prebuilt import ToolNode
from langgraph.checkpoint.memory import MemorySaver
from src.rag.retriever import HRRetriever
from src.tools.hr_tools import (
    search_job_descriptions,
    get_candidate_pipeline,
    schedule_interview,
    fetch_company_culture,
    check_application_status,
    get_salary_benchmarks,
)
from src.memory.context_manager import ContextManager, count_tokens
from src.config import settings
import logging


logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# State Definition
# ──────────────────────────────────────────────

class RecruitmentState(TypedDict):
    messages: Annotated[list[BaseMessage], operator.add]
    intent: Optional[str]
    retrieved_context: Optional[str]
    tool_results: Optional[dict]
    candidate_profile: Optional[dict]
    job_context: Optional[dict]
    memory_summary: Optional[str]
    token_count: int
    session_id: str
    user_role: Literal["candidate", "recruiter", "hiring_manager"]
    iteration: int
    error: Optional[str]


# ──────────────────────────────────────────────
# LLM Setup — Gemini Flash (free, fast)
# ──────────────────────────────────────────────

def _build_llm(for_tools: bool = False):
    """
    Factory to build LLM based on LLM_PROVIDER setting.

    Supported providers:
      gemini   → Google Gemini 2.0 Flash  (FREE tier: 1M tokens/min)
      ollama   → Local Ollama (llama3, mistral, etc.) — fully free, no API key
      openai   → GPT-4o-mini (cheap)
    """
    provider = settings.LLM_PROVIDER.lower()

    if provider == "gemini":
        return ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0.3,
            max_output_tokens=2048,
            convert_system_message_to_human=True,
        )

    elif provider == "ollama":
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=settings.OLLAMA_MODEL,
            base_url=settings.OLLAMA_BASE_URL,
            temperature=0.3,
            num_predict=2048,
        )

    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model=settings.OPENAI_MODEL,
            api_key=settings.OPENAI_API_KEY,
            temperature=0.3,
            max_tokens=2048,
        )

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: {provider}. Choose: gemini | ollama | openai")


llm = _build_llm()

TOOLS = [
    search_job_descriptions,
    get_candidate_pipeline,
    schedule_interview,
    fetch_company_culture,
    check_application_status,
    get_salary_benchmarks,
]

llm_with_tools = llm.bind_tools(TOOLS)
summary_llm = _build_llm()
tool_node = ToolNode(TOOLS)

retriever = HRRetriever()
ctx_manager = ContextManager(max_tokens=6000, llm=summary_llm)

# ──────────────────────────────────────────────
# System Prompts
# ──────────────────────────────────────────────

SYSTEM_PROMPTS = {
    "candidate": """You are an intelligent HR recruitment assistant helping candidates.
You assist with: job applications, resume tips, interview preparation, application status, salary expectations, and company culture.
Candidates may ask to apply for a position by providing their resume text or a job ID; when they do, call the `apply_for_job` tool with their email, the job ID, and the resume text. You can look up job IDs in the documentation or via `search_job_descriptions`.
You can also tell candidates how to check their application status using the `check_application_status` tool.
Always be encouraging, professional, and factual. Use retrieved documents to ground your answers.
If you don't know something specific, say so and offer to connect them with a recruiter.""",

    "recruiter": """You are an intelligent HR operations assistant for recruiters.
You help with: candidate screening, pipeline management, interview scheduling, job description matching, and compliance.
You have tools available:
- `get_candidate_pipeline` to fetch live pipeline data via job ID
- `view_applications` to list applications submitted through the bot
- `shortlist_candidate` to mark an applicant as shortlisted
- `schedule_interview` to arrange interviews
When interacting with recruiters, suggest the appropriate tool call rather than guessing.
Be precise, data-driven, and efficient. Surface relevant candidate comparisons when asked.""",

    "hiring_manager": """You are a strategic HR assistant for hiring managers.
You help with: role definition, candidate evaluation, team fit assessment, compensation benchmarking, offer decisions, and coordinating interviews.
You can use tools such as `view_applications` to inspect candidate lists and scores, and `schedule_interview` to book interviews. Provide high‑level summaries and recommend concrete next steps.
Be strategic and concise. Focus on actionable insights.""",
}

# ──────────────────────────────────────────────
# Graph Nodes
# ──────────────────────────────────────────────

def intent_classifier(state: RecruitmentState, config: RunnableConfig) -> dict:
    """Classify user intent to route the graph correctly."""
    last_msg = state["messages"][-1].content

    classification_prompt = f"""Classify this HR assistant query into ONE category:
- rag_lookup: needs document search (job descriptions, policies, benefits, resume tips)
- live_data: needs real-time data (application status, pipeline, scheduling)
- hybrid: needs both document context AND live data
- general: can be answered from conversation context alone

Query: {last_msg}

Respond with ONLY the category name."""

    response = llm.invoke([HumanMessage(content=classification_prompt)])
    intent = response.content.strip().lower()

    if intent not in ["rag_lookup", "live_data", "hybrid", "general"]:
        intent = "hybrid"

    logger.info(f"[Intent] session={state['session_id']} intent={intent}")
    return {"intent": intent, "iteration": state.get("iteration", 0) + 1}


def context_manager_node(state: RecruitmentState) -> dict:
    """Manage token budget — summarize old history if approaching limit."""
    messages = state["messages"]
    token_count = count_tokens(messages)

    summary = state.get("memory_summary", "")

    if token_count > 5000:
        summary = ctx_manager.summarize(messages[:-4], existing_summary=summary)
        messages = messages[-4:]
        logger.info(f"[Memory] Compressed context. New token count ~{count_tokens(messages)}")

    return {
        "messages": messages,
        "memory_summary": summary,
        "token_count": count_tokens(messages),
    }


def rag_retrieval_node(state: RecruitmentState) -> dict:
    """Retrieve relevant HR documents from vector store."""
    query = state["messages"][-1].content

    if state.get("candidate_profile"):
        role = state["candidate_profile"].get("target_role", "")
        query = f"{query} {role}".strip()

    docs = retriever.retrieve(
        query=query,
        filters={"user_role": state["user_role"]},
        top_k=5,
        rerank=True,
    )

    context = retriever.format_context(docs)
    logger.info(f"[RAG] Retrieved {len(docs)} docs for query")
    return {"retrieved_context": context}


def response_generator(state: RecruitmentState) -> dict:
    """
    Generate LLM response with full context.

    FIX: response.content can be an empty string or a list when the LLM
    decides to make tool calls instead of replying with text. We must NOT
    pass it to _extract_candidate_info as-is — guard with isinstance check.

    This node runs twice in the tool-call loop:
      Pass 1: last msg = HumanMessage  → LLM may emit tool_calls
      Pass 2: last msg = ToolMessage   → LLM synthesizes final answer
    """
    user_role = state["user_role"]
    system_prompt = SYSTEM_PROMPTS[user_role]

    context_parts = []

    if state.get("memory_summary"):
        context_parts.append(f"<conversation_summary>\n{state['memory_summary']}\n</conversation_summary>")

    if state.get("retrieved_context"):
        context_parts.append(f"<hr_documents>\n{state['retrieved_context']}\n</hr_documents>")

    if state.get("job_context"):
        context_parts.append(f"<current_job>\n{state['job_context']}\n</current_job>")

    if context_parts:
        system_prompt += "\n\n" + "\n\n".join(context_parts)

    messages_to_send = [SystemMessage(content=system_prompt)] + state["messages"]

    response = llm_with_tools.invoke(messages_to_send)

    # FIX 3: content is "" or a list when tool_calls are present — guard before passing
    content_text = response.content if isinstance(response.content, str) else ""
    profile_update = _extract_candidate_info(content_text, state.get("candidate_profile", {}))

    return {
        "messages": [response],
        "candidate_profile": profile_update,
    }


def _extract_candidate_info(response_text: str, existing: dict) -> dict:
    """Lightweight extraction of candidate info from conversation."""
    return existing


# ──────────────────────────────────────────────
# FIX 1 & 2: safety_check — never route directly to tools
# ──────────────────────────────────────────────

def safety_check(state: RecruitmentState) -> Literal["respond", "end"]:
    """
    Route after intent classification.

    BUG THAT WAS HERE:
      intent=live_data/hybrid routed straight to the `tools` node.
      LangGraph ToolNode requires the LAST MESSAGE to be an AIMessage
      containing tool_calls. At this point the last message is still the
      user's HumanMessage — ToolNode crashes with:
        ValueError: Last message is not an AIMessage

    FIX:
      Always route to response_generator first.
      The LLM (llm_with_tools) will naturally emit tool_calls in its
      AIMessage when it needs live data. after_response_check then
      routes to tools AFTER the LLM has run.

      RAG context is pre-fetched for rag_lookup/hybrid intents before
      the LLM runs, so the LLM gets document grounding AND can still
      call tools if needed.
    """
    if state.get("iteration", 0) > 10:
        logger.warning("[Safety] Max iterations reached")
        return "end"
    # Always go through LLM first — tools are triggered by LLM output, not intent
    return "respond"


def after_response_check(state: RecruitmentState) -> Literal["tools", "end"]:
    """
    Check if the LLM's AIMessage contains tool_calls.
    Only routes to tools AFTER the LLM has produced an AIMessage.
    This is the ONLY correct place to trigger the tools node.
    """
    last_msg = state["messages"][-1]
    if hasattr(last_msg, "tool_calls") and last_msg.tool_calls:
        return "tools"
    return "end"


# ──────────────────────────────────────────────
# Build Graph
# ──────────────────────────────────────────────

def build_recruitment_graph() -> StateGraph:
    graph = StateGraph(RecruitmentState)

    graph.add_node("context_manager", context_manager_node)
    graph.add_node("intent_classifier", intent_classifier)
    graph.add_node("rag_retrieval", rag_retrieval_node)
    graph.add_node("response_generator", response_generator)
    graph.add_node("tools", tool_node)

    graph.add_edge(START, "context_manager")
    graph.add_edge("context_manager", "intent_classifier")

    # FIX 2: Removed "tools" from this routing map entirely.
    # safety_check only returns "respond" or "end" now.
    # For live_data/hybrid: LLM gets context → emits tool_calls → tools run
    # For rag_lookup/hybrid: RAG pre-fetched → LLM gets docs + may call tools
    # For general: goes straight to response_generator
    graph.add_conditional_edges(
        "intent_classifier",
        safety_check,
        {
            "respond": "rag_retrieval",  # always pre-fetch RAG; harmless if no docs found
            "end": END,
        },
    )

    # RAG pre-fetch → LLM
    graph.add_edge("rag_retrieval", "response_generator")

    # LLM ran → did it request tools?
    graph.add_conditional_edges(
        "response_generator",
        after_response_check,
        {
            "tools": "tools",   # safe: last msg IS AIMessage with tool_calls
            "end": END,
        },
    )

    # Tools executed → back to LLM to synthesize final answer with tool results
    graph.add_edge("tools", "response_generator")

    return graph


# ──────────────────────────────────────────────
# create_app — refactored to support async checkpointer lifecycle
#
# The original version instantiated an AsyncRedisSaver directly via
# `.from_conn_string()`, inadvertently returning the async context
# manager instead of the saver itself.  When the graph later tried to
# use this object it failed with
# ``'_AsyncGeneratorContextManager' object has no attribute
# 'get_next_version'``.
#
# To fix this we now allow callers (e.g. FastAPI lifespan) to open the
# async context themselves and pass in a live saver instance.  Legacy
# callers without an existing context still work by falling back to the
# synchronous ``RedisSaver`` or ``MemorySaver``.
# ──────────────────────────────────────────────

_redis_saver = None

from langgraph.checkpoint.redis import AsyncRedisSaver
from langgraph.checkpoint.memory import MemorySaver

def create_app(redis_url: str | None = None, checkpointer=None):
    """Build and compile the recruitment graph.

    Args:
        redis_url: Optional URL for Redis.  If provided and no explicit
            `checkpointer` is passed in, we will attempt to create an
            AsyncRedisSaver.
        checkpointer: An already-initialized saver object (sync or async).
            Used by the FastAPI lifespan manager so that we can open the
            async context in the calling async function and close it at
            shutdown.  If not provided, the function will try to create one
            itself (legacy behaviour).
    """
    builder = build_recruitment_graph()

    if checkpointer is None:
        # Legacy path invoked directly; create a saver here.  Note that this
        # will *not* keep the Redis client open beyond the lifetime of this
        # function if we use the async context manager, so we prefer the
        # synchronous RedisSaver in that case.
        if redis_url:
            try:
                logger.info(f"Connecting to Redis at {redis_url}")
                # Use the simpler synchronous saver when we're not in an
                # async context.  It still implements the required interface.
                with RedisSaver.from_conn_string(redis_url) as cp:
                    checkpointer = cp
                logger.info("✅ Redis checkpointing enabled (sync)")
            except Exception as e:
                logger.warning(f"⚠ Redis unavailable: {e}")
                logger.warning("⚠ Falling back to in-memory checkpointing")
                checkpointer = MemorySaver()
        else:
            checkpointer = MemorySaver()

    graph = builder.compile(checkpointer=checkpointer)
    return graph
# ──────────────────────────────────────────────
# Entrypoint
# ──────────────────────────────────────────────

if __name__ == "__main__":
    import uuid
    app = create_app(redis_url="redis://:mypassword@127.0.0.1:6380")

    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    initial_state = {
        "messages": [HumanMessage(content="What roles are open in the engineering team?")],
        "session_id": "test-session",
        "user_role": "candidate",
        "token_count": 0,
        "iteration": 0,
    }

    for chunk in app.stream(initial_state, config=config):
        print(chunk)
