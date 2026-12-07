from datetime import datetime, timezone
from enum import Enum
from typing import Optional

from sqlmodel import Field, SQLModel


class ClientSessionState(Enum):
    ACTIVE = "active"
    COMPLETED = "completed" # 정상 종료 
    ERROR = "error"
    DELETED = "deleted"


class ClientSessionBase(SQLModel):
    user_id: Optional[int] = Field(default=None)
    status: ClientSessionState


class ClientSessionCreate(ClientSessionBase):
    pass

class ClientSession(ClientSessionBase, table=True):
    id: Optional[int] = Field(default=None, primary_key=True)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    last_accessed_at: Optional[datetime] = Field(default=None)
    deleted_at: Optional[datetime] = Field(default=None)

class ClientSessionPublic(ClientSessionBase):
    id: int 

class ClientSessionUpdate(SQLModel):  # 바꿀 필드만 선택으로. 만든 시각(created_at)은 바꾸지 않음
    user_id: Optional[int] = Field(default=None)
    status: Optional[ClientSessionState] = Field(default=None)
    last_accessed_at: Optional[datetime] = Field(default=None)
    deleted_at: Optional[datetime] = Field(default=None)


