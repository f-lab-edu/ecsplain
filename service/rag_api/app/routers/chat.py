from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlmodel import Session
from sse_starlette.sse import EventSourceResponse

from ..db import get_session
from ..models.chat import ChatRequest
from ..repositories.client_session import read_client_session_with_id
from ..services import stream_chat

chat = APIRouter(prefix="/chat", tags=["chat"])

DBSession = Annotated[Session, Depends(get_session)]


@chat.post("/get_stream/{client_session_id}")
def get_stream(  # DB 작업은 동기이므로 def (스레드풀). 스트리밍은 이벤트 루프에서 진행
    client_session_id: int,
    body: ChatRequest,  # 요청 본문(JSON)의 내용
    request: Request,  # HTTP 연결 자체 (연결 끊김 확인용)
    db_session: DBSession,
) -> EventSourceResponse:
    if read_client_session_with_id(db_session, client_session_id) is None:
        raise HTTPException(status_code=404, detail="session not found")

    ctx = stream_chat.prepare_chat(db_session, client_session_id, body.query, body.config)

    return EventSourceResponse(stream_chat.stream_answer(request, ctx))
