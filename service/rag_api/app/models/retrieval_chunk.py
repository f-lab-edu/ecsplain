from typing import List, Optional

from pgvector.sqlalchemy import Vector
from sqlmodel import Column, Field, SQLModel

from core.expl.config import get_config

settings = get_config('base_config')

class RetrievalChunkBase(SQLModel):
    chunk_index: int 
    content: str 

    embedding: List[float] = Field(
        sa_column=Column(
            Vector(settings.embedding_dimension),
            nullable=False
        )
    )


class RetrievalChunkCreate(RetrievalChunkBase):
    article_id: int


class RetrievalChunk(RetrievalChunkBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    article_id: int = Field(foreign_key="article.id")


class RetrievalChunkPublic(RetrievalChunkBase):
    id: int 


# 바꿀 필드만 보내므로 모두 선택 (Base 의 필수 필드를 물려받지 않음)
class RetrievalChunkUpdate(SQLModel):
    article_id: Optional[int] = Field(default=None)
    chunk_index: Optional[int] = Field(default=None)
    content: Optional[str] = Field(default=None)

    embedding: Optional[List[float]] = Field(default=None)