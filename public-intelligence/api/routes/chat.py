"""Chat endpoint — the main conversational interface."""

from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from db.database import get_db
from api.schemas import ChatRequest, ChatResponse
from agents.orchestrator import route_query

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post("", response_model=ChatResponse)
async def chat(req: ChatRequest, db: Session = Depends(get_db)):
    """
    Accept a natural-language query in any of 22 Indian languages,
    route it to the appropriate domain agent, and return a response
    in the same language.

    Example:
        POST /chat
        {"query": "महाराष्ट्र में बारिश का पूर्वानुमान क्या है?",
         "region": "maharashtra", "language": "hi"}
    """
    result = await route_query(req.query, req.region, db, req.language)
    return ChatResponse(**result)
