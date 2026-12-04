"""FastAPI Application for Agentic RAG."""
from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agentic_rag.config import get_settings
from agentic_rag.graph import get_workflow, run_query
from agentic_rag.utils.logging import get_logger, setup_logging

logger = get_logger(__name__)

# Global workflow instance
_workflow = None


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """Application lifespan manager."""
    global _workflow

    # Setup logging
    setup_logging()

    # Initialize workflow
    settings = get_settings()
    _workflow = await get_workflow({
        "max_reflection_iterations": settings.reflection.max_iterations,
    })

    logger.info("Application started")

    yield

    # Cleanup
    logger.info("Application shutting down")


app = FastAPI(
    title="Agentic RAG API",
    description="Production-grade Agentic RAG with LangGraph & LangChain",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# Request/Response Models
class QueryRequest(BaseModel):
    """Query request model."""
    query: str = Field(..., min_length=1, max_length=10000, description="User query")
    session_id: Optional[str] = Field(None, description="Session ID for conversation")
    user_id: Optional[str] = Field(None, description="User ID")
    conversation_id: Optional[str] = Field(None, description="Conversation ID")
    stream: bool = Field(False, description="Stream the response")
    config: Optional[dict[str, Any]] = Field(None, description="Additional config")


class QueryResponse(BaseModel):
    """Query response model."""
    answer: str
    session_id: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    confidence: float = Field(default=0.0)
    metadata: dict[str, Any] = Field(default_factory=dict)
    processing_time_ms: float = Field(default=0.0)


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    version: str
    components: dict[str, str]


# Routes
@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(
        status="healthy",
        version="0.1.0",
        components={
            "api": "ok",
            "workflow": "initialized" if _workflow else "not_initialized",
        }
    )


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Process a query through the agentic RAG pipeline."""
    import time

    start_time = time.perf_counter()
    session_id = request.session_id or str(uuid.uuid4())

    try:
        result = await run_query(
            query=request.query,
            session_id=session_id,
            user_id=request.user_id,
            conversation_id=request.conversation_id,
            config=request.config,
        )

        processing_time = (time.perf_counter() - start_time) * 1000

        # Handle guardrail failure
        if not result.guardrail_passed:
            logger.warning("Guardrail failed", issues=result.guardrail_issues)

        return QueryResponse(
            answer=result.generated_answer or "No answer generated",
            session_id=session_id,
            citations=result.generation_metadata.get("citations", []),
            confidence=result.generation_metadata.get("confidence", 0.0),
            metadata={
                "route": result.route_decision,
                "retrieval_strategy": result.retrieval_strategy,
                "documents_retrieved": len(result.fused_documents),
                "documents_graded": len(result.graded_documents),
                "reflection_iterations": result.reflection_iteration,
                "guardrail_passed": result.guardrail_passed,
                "errors": result.errors,
            },
            processing_time_ms=round(processing_time, 2),
        )

    except Exception as e:
        logger.error("Query failed", error=str(e), session_id=session_id)
        raise HTTPException(status_code=500, detail=f"Query processing failed: {e}")


@app.post("/query/stream")
async def query_stream(request: QueryRequest) -> StreamingResponse:
    """Stream query processing through the agentic RAG pipeline."""
    session_id = request.session_id or str(uuid.uuid4())

    async def generate() -> AsyncGenerator[str, None]:
        import json
        import time

        start_time = time.perf_counter()

        try:
            if _workflow is None:
                yield json.dumps({"type": "error", "message": "Workflow not initialized"}) + "\n"
                return

            initial_state = {
                "query": request.query,
                "session_id": session_id,
                "user_id": request.user_id,
                "conversation_id": request.conversation_id,
                "max_reflection_iterations": get_settings().reflection.max_iterations,
                "metadata": request.config or {},
            }

            # Stream events from workflow
            async for event in _workflow.stream(initial_state, session_id=session_id):
                # Extract node name and state
                for node_name, state in event.items():
                    if node_name == "__end__":
                        continue

                    # Send node update
                    yield json.dumps({
                        "type": "node",
                        "node": node_name,
                        "timestamp": time.time(),
                    }) + "\n"

                    # Send partial results for certain nodes
                    if node_name == "router" and state.get("route_decision"):
                        yield json.dumps({
                            "type": "routing",
                            "route": state["route_decision"],
                            "confidence": state.get("routing_confidence", 0),
                            "reasoning": state.get("routing_reasoning", ""),
                        }) + "\n"

                    elif node_name == "planner" and state.get("sub_queries"):
                        yield json.dumps({
                            "type": "planning",
                            "sub_queries": state["sub_queries"],
                            "plan": state.get("plan", ""),
                        }) + "\n"

                    elif node_name == "retriever" and state.get("fused_documents"):
                        yield json.dumps({
                            "type": "retrieval",
                            "document_count": len(state["fused_documents"]),
                            "strategy": state.get("retrieval_strategy", ""),
                        }) + "\n"

                    elif node_name == "grader" and state.get("graded_documents"):
                        yield json.dumps({
                            "type": "grading",
                            "relevant_count": len(state["graded_documents"]),
                        }) + "\n"

                    elif node_name == "generator" and state.get("generated_answer"):
                        yield json.dumps({
                            "type": "answer",
                            "answer": state["generated_answer"],
                            "confidence": state.get("generation_metadata", {}).get("confidence", 0),
                            "citations": state.get("generation_metadata", {}).get("citations", []),
                        }) + "\n"

                    elif node_name == "critic" and state.get("critic_feedback"):
                        yield json.dumps({
                            "type": "reflection",
                            "iteration": state.get("reflection_iteration", 0),
                            "score": state.get("critic_score", 0),
                            "feedback": state.get("critic_feedback", ""),
                            "needs_improvement": state.get("needs_reflection", False),
                        }) + "\n"

                    elif node_name == "guardrail":
                        yield json.dumps({
                            "type": "guardrail",
                            "passed": state.get("guardrail_passed", True),
                            "issues": state.get("guardrail_issues", []),
                        }) + "\n"

            # Final completion
            processing_time = (time.perf_counter() - start_time) * 1000
            yield json.dumps({
                "type": "complete",
                "processing_time_ms": round(processing_time, 2),
                "session_id": session_id,
            }) + "\n"

        except Exception as e:
            logger.error("Stream query failed", error=str(e), session_id=session_id)
            yield json.dumps({"type": "error", "message": str(e)}) + "\n"

    return StreamingResponse(
        generate(),
        media_type="application/x-ndjson",
        headers={
            "X-Session-ID": session_id,
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )


@app.get("/sessions/{session_id}/history")
async def get_session_history(session_id: str) -> dict[str, Any]:
    """Get conversation history for a session."""
    # This would integrate with a conversation store
    return {
        "session_id": session_id,
        "messages": [],
        "message": "Conversation history not yet implemented",
    }


@app.delete("/sessions/{session_id}")
async def delete_session(session_id: str) -> dict[str, str]:
    """Delete a session."""
    # This would clear checkpoints and conversation history
    return {"message": f"Session {session_id} deleted"}


# Error handlers
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> dict[str, Any]:
    """Global exception handler."""
    logger.error("Unhandled exception", error=str(exc), path=request.url.path)
    return {
        "error": "Internal server error",
        "detail": str(exc) if get_settings().api.host == "0.0.0.0" else "An error occurred",
    }


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "agentic_rag.api.main:app",
        host=settings.api.host,
        port=settings.api.port,
        workers=settings.api.workers,
        reload=True,
    )