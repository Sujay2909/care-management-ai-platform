"""
Chat / Conversational AI endpoint.
Provides the LLM-powered assistant integrated with the RAG pipeline —
care managers can ask natural-language questions about members, policies,
and clinical guidelines and receive context-grounded answers.
"""
from __future__ import annotations

from typing import AsyncGenerator, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from app.config import settings
from app.core.security import TokenData, require_role

# Lazy import — avoids loading heavy ML deps on cold start if RAG is disabled
if settings.ENABLE_RAG:
    from ml.llm.assistant import CareAssistant
    from ml.rag.pipeline import RAGPipeline

router = APIRouter(prefix="/chat", tags=["Chat / AI Assistant"])


class ChatMessage(BaseModel):
    role: str = Field(..., pattern="^(user|assistant|system)$")
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    member_context_id: Optional[str] = None   # optionally scope to a specific member
    stream: bool = False
    max_tokens: int = Field(default=1024, le=4096)


class ChatResponse(BaseModel):
    response: str
    sources: List[dict] = Field(default_factory=list)
    tokens_used: int = 0


@router.post("/", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    current_user: TokenData = Depends(require_role("care_manager", "admin", "analyst")),
):
    """
    Submit a conversation to the care assistant.

    The assistant uses RAG over clinical guidelines, policy documents,
    and member history to generate grounded responses. Supports optional
    streaming via the `stream` flag.
    """
    if not settings.ENABLE_RAG:
        raise HTTPException(status_code=503, detail="RAG assistant is disabled in this environment")

    assistant = CareAssistant(user_id=current_user.user_id)
    rag = RAGPipeline()

    # Build message history for the LLM
    messages = [{"role": m.role, "content": m.content} for m in request.messages]

    # Retrieve relevant context chunks
    query = request.messages[-1].content
    context_docs = await rag.retrieve(
        query=query,
        member_id=request.member_context_id,
        top_k=5,
    )

    if request.stream:
        async def event_stream() -> AsyncGenerator[str, None]:
            async for chunk in assistant.stream(
                messages=messages,
                context_docs=context_docs,
                max_tokens=request.max_tokens,
            ):
                yield f"data: {chunk}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    result = await assistant.invoke(
        messages=messages,
        context_docs=context_docs,
        max_tokens=request.max_tokens,
    )

    return ChatResponse(
        response=result["answer"],
        sources=result.get("sources", []),
        tokens_used=result.get("tokens_used", 0),
    )


@router.post("/summarize-member/{member_id}")
async def summarize_member(
    member_id: str,
    current_user: TokenData = Depends(require_role("care_manager", "admin")),
):
    """
    Generate a concise clinical summary for a member using the LLM.
    Combines claims history, care alerts, and risk factors into a structured brief.
    """
    if not settings.ENABLE_RAG:
        raise HTTPException(status_code=503, detail="RAG assistant is disabled")

    assistant = CareAssistant(user_id=current_user.user_id)
    summary = await assistant.summarize_member(member_id=member_id)
    return {"member_id": member_id, "summary": summary}
