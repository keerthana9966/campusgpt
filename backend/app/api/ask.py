"""Q&A API endpoints (`POST /ask` and `POST /ask/stream`)."""

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.core.deps import get_rag_service
from app.generation.rag import RAGService
from app.schemas.qa import AskRequest, AskResponse

router = APIRouter(tags=["qa"])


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
