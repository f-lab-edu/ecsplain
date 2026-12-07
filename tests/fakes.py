"""OpenAI 대신 쓰는 가짜 모델들 (네트워크 호출 없음)."""

import hashlib
from typing import Any, List, Optional

import httpx
import openai
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult


class FakeLLM(BaseChatModel):
    """받은 프롬프트를 calls 에 기록하고 정해진 답을 돌려줌. error='rate' 면 RateLimitError."""

    reply: str = "설명 본문"
    error: Optional[str] = None
    calls: List[List[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "fake"

    def _raise_if_needed(self):
        if self.error == "rate":
            request = httpx.Request("POST", "https://api.openai.com/v1/chat/completions")
            raise openai.RateLimitError(
                "rate limited", response=httpx.Response(429, request=request), body=None
            )
        if self.error == "boom":
            raise RuntimeError("boom")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        self.calls.append(messages)
        self._raise_if_needed()
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self.reply))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any):
        self.calls.append(messages)
        self._raise_if_needed()
        for piece in self.reply.split(" "):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece + " "))


class FakeEmbeddings:
    """텍스트마다 항상 같은 벡터 (dimension 차원)."""

    def __init__(self, dimension: int = 3):
        self.dimension = dimension
        self.count = 0

    def embed_query(self, text: str) -> List[float]:
        self.count += 1
        digest = hashlib.sha256(text.encode()).digest()
        return [digest[i] / 255 + 0.01 for i in range(self.dimension)]

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        # 실제 OpenAIEmbeddings 처럼 여러 텍스트를 한 번의 호출로
        self.batch_calls = getattr(self, "batch_calls", 0) + 1
        return [self.embed_query(text) for text in texts]
