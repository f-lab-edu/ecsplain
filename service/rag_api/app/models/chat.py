from typing import Any, Dict

from pydantic import BaseModel, ConfigDict, Field


class ChatRequest(BaseModel):
    """POST /chat/get_stream/{client_session_id} 요청 본문."""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=4000)
    # 평가·개발 환경(is_experiment)에서만 반영, 운영에서는 무시
    config: Dict[str, Any] = Field(default_factory=dict)
