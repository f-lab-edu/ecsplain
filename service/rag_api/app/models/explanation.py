from datetime import datetime, timezone
from enum import StrEnum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, field_validator
from sqlalchemy import Column
from sqlalchemy.dialects.postgresql import JSONB
from sqlmodel import Field, SQLModel

from ..settings import get_settings


class ExplanationStatus(StrEnum):
    COMPLETED = "completed"
    FAILED = "failed"


# ---------------------------------------------------------------------------
# DB 모델
# ---------------------------------------------------------------------------
class ExplanationBase(SQLModel):
    content: Optional[str] = Field(default=None)
    model: Optional[str] = Field(default=None)
    prompt_version: Optional[str] = Field(default=None)
    params_json: Optional[Dict[str, Any]] = Field(default=None, sa_column=Column(JSONB))
    retrieval_json: Optional[Dict[str, Any]] = Field(default=None, sa_column=Column(JSONB))


class ExplanationCreate(ExplanationBase):
    session_id: int
    article_id: int
    status: ExplanationStatus = Field(default=ExplanationStatus.COMPLETED)
    error_message: str = Field(default="")


class Explanation(ExplanationBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    session_id: Optional[int] = Field(foreign_key="clientsession.id")
    article_id: int = Field(foreign_key="article.id")
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    status: ExplanationStatus = Field(default=ExplanationStatus.COMPLETED)
    error_message: str = Field(default="")


class ExplanationPublic(ExplanationBase):
    id: Optional[int] = Field(default=None)
    session_id: Optional[int] = Field(default=None)


class ExplanationUpdate(ExplanationBase):
    # Base 필드는 이미 Optional + None이라 다시 적지 않음
    # 생성 후 바뀔 수 있는 값만 추가. id·session_id·article_id·created_at은 수정 대상이 아님
    status: Optional[ExplanationStatus] = Field(default=None)
    error_message: Optional[str] = Field(default=None)


# ---------------------------------------------------------------------------
# API 요청 모델
# ---------------------------------------------------------------------------
class ExplanationOptions(BaseModel):
    model_config = {"extra": "forbid"}  # 정의하지 않은 키(embedding_model 등)가 오면 422
    generation_model: Optional[str] = None  # None이면 서버 기본 모델(APP_GENERATION_MODEL)

    @field_validator("generation_model")
    @classmethod
    def check_allowed(cls, v: Optional[str]) -> Optional[str]:
        if (v is not None) and (v not in get_settings().allowed_generation_models):
            raise ValueError(f"허용되지 않은 모델입니다: {v}")
        return v


class ExplanationRequest(BaseModel):
    # 길이 규칙(비었음·최소·최대)은 services/article.py 의 validate_article_text 한 곳에서 검사
    text: str
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    options: ExplanationOptions = Field(default_factory=ExplanationOptions)
    # 평가(eval)·개발(dev) 환경에서만 반영되는 자유 설정. 운영에서는 무시됨
    config: Dict[str, Any] = Field(default_factory=dict)
