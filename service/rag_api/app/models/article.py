from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Field, SQLModel


class ArticleBase(SQLModel):
    contents: Optional[str] = Field(default=None)


class ArticleCreate(ArticleBase):
    session_id: Optional[int] = Field(default=None)


class Article(ArticleBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: Optional[int] = Field(default=None, foreign_key="clientsession.id") 
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    hash: Optional[str] = Field(default=None)


class ArticlePublic(ArticleBase):
    id: Optional[int] = Field(default=None)
    session_id: Optional[int] = Field(default=None)
    hash: Optional[str] = Field(default=None)


class ArticleUpdate(ArticleBase):
    session_id: Optional[int] = Field(default=None)
    contents: Optional[str] = Field(default=None)
    created_at: Optional[datetime] = Field(default=None)
    hash: Optional[str] = None 

    