from datetime import datetime, timezone
from typing import Any, Dict, Optional

from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel


class ChatMessageBase(SQLModel):
    content: Optional[str] = Field(default=None) 
    role: Optional[str] = Field(default=None) 
    retrieval_json: Optional[Dict[str, Any]] = Field(default=None, sa_column=Column(JSONB)) 
    model: Optional[str] = Field(default=None) 


class ChatMessageCreate(ChatMessageBase):
    session_id: int 
    article_id: Optional[int] = Field(default=None)


class ChatMessage(ChatMessageBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: int = Field(foreign_key="clientsession.id")
    article_id: Optional[int] = Field(foreign_key="article.id")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ChatMessagePublic(ChatMessageBase):
    id: Optional[int] = Field(default=None)
    session_id: Optional[int] = Field(default=None)


class ChatMessageUpdate(ChatMessageBase):
    session_id: Optional[int] = Field(default=None)
    article_id: Optional[int] = Field(default=None)
    content: Optional[str] = Field(default=None)
    role: Optional[str] = Field(default=None)
    retrieval_json: Optional[Dict[str, Any]] = Field(default=None, sa_column=Column(JSONB))
    model: Optional[str] = None 
    created_at: Optional[datetime] = Field(default=None)
