from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException
from sqlmodel import Session

from ..db import get_session
from ..services import client_connect

client_session = APIRouter(prefix="/client_session", tags=["client_session"])

DBSession = Annotated[Session, Depends(get_session)]


@client_session.post("/connect")  # 세션을 새로 만드는 요청이라 POST
def connect(db_session: DBSession) -> dict:
    session_id = client_connect.connect(db_session)
    return {"session_id": session_id}


@client_session.delete("/disconnect/{session_id}")
def disconnect(session_id: int, db_session: DBSession) -> dict:
    if not client_connect.disconnect(db_session, session_id):
        raise HTTPException(status_code=404, detail="session not found")
    return {"disconnected": True}
