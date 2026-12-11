"""Q&A API endpoints (`POST /ask` and `POST /ask/stream`)."""

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse

from app.core.config import Settings, get_settings
from app.core.deps import get_rag_service
from app.generation.rag import RAGService
from app.schemas.qa import AskRequest, AskResponse

router = APIRouter(tags=["qa"])


@router.post("/conversations/{conversation_id}/reset", summary="Reset conversation memory")
async def reset_conversation(
    conversation_id: str,
    settings: Settings = Depends(get_settings),
    rag_service: RAGService = Depends(get_rag_service),
) -> dict[str, str]:
    """Clear stored conversation turns for conversation_id."""
    if settings.demo_mode:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail=(
                "Conversation resets are disabled in public demo mode; "
                "start a new session ID instead."
            ),
        )
    rag_service.memory.clear(conversation_id)
    return {"status": "reset", "conversation_id": conversation_id}


@router.post("/ask", response_model=AskResponse, summary="Ask a grounded question")
async def ask_question(
    payload: AskRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> AskResponse:
    """Retrieve context, check abstention threshold, and generate a cited answer."""
    return await rag_service.ask(payload)


@router.post("/ask/stream", summary="Ask a grounded question with SSE streaming")
async def ask_question_stream(
    payload: AskRequest,
    rag_service: RAGService = Depends(get_rag_service),
) -> StreamingResponse:
    """Stream retrieval metadata, answer tokens, and final validated citations over SSE."""
    rag_service.validate_request(payload)
    return StreamingResponse(
        rag_service.stream_ask(payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
