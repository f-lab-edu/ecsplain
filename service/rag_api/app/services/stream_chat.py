import json
import logging
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

import anyio
from fastapi import Request
from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import Runnable
from sqlmodel import Session

from core.expl.config import get_config
from core.expl.utils import _ensure_chain

from ..db import engine
from ..models.article import Article, ArticlePublic
from ..models.chat_message import ChatMessageCreate, ChatMessagePublic
from ..repositories.article import read_article_with_id, read_article_with_session_id
from ..repositories.chat_message import create_chat_message, read_top_chat_messages_with_session_id
from ..repositories.explanation import read_latest_explanation_with_session_id
from ..settings import get_settings
from .prompt import build_prompt_for_chat

logger = logging.getLogger(__name__)


@dataclass
class ChatContext:
    """스트리밍 전에 준비해 두는 것들. 스트리밍 중에는 DB 를 건드리지 않음."""

    client_session_id: int
    article_id: Optional[int]
    model: str
    chain: Runnable
    prompt: PromptValue


def _build_chat_overrides(client_config: Dict[str, Any]) -> Dict[str, Any]:
    settings = get_settings()
    overrides: Dict[str, Any] = {"reasoning_effort": settings.chat_reasoning_effort}
    if settings.chat_model:
        overrides["openai_model"] = settings.chat_model
    # 평가·개발 환경에서만 요청의 config 반영 (운영에서는 무시)
    if settings.is_experiment:
        overrides.update(client_config)
    return overrides


def prepare_chat(
    db_session: Session, client_session_id: int, query: str, client_config: Dict[str, Any]
) -> ChatContext:
    """동기 작업(DB 조회·질문 저장·프롬프트 구성)을 모두 여기서. 라우터가 스레드풀에서 호출."""
    config = get_config("runtime_config", _build_chat_overrides(client_config))

    # 채팅이 참고할 설명: 이 세션에서 가장 최근에 성공한 설명. 기사는 그 설명이 만들어진 기사
    explanation = read_latest_explanation_with_session_id(db_session, client_session_id)
    article: Optional[Article] = None
    if explanation is not None:
        article = read_article_with_id(db_session, explanation.article_id)
    if article is None:
        article = read_article_with_session_id(
            db_session, ArticlePublic(session_id=client_session_id)
        )

    # 지금 질문을 저장하기 전에 이전 대화를 읽음 (질문이 두 번 들어가지 않게)
    history = read_top_chat_messages_with_session_id(
        db_session,
        ChatMessagePublic(session_id=client_session_id),
        get_settings().chat_history_size,
    )

    article_id = article.id if article is not None else None
    create_chat_message(
        db_session,
        ChatMessageCreate(
            content=query,
            role="human",
            model=config.openai_model,
            session_id=client_session_id,
            article_id=article_id,
        ),
    )

    prompt = build_prompt_for_chat(
        _ensure_chain(config, "prompt"), query, article, explanation, history
    )

    return ChatContext(
        client_session_id=client_session_id,
        article_id=article_id,
        model=config.openai_model,
        chain=_ensure_chain(config, "generate"),
        prompt=prompt,
    )


def _token_text(token: Any) -> str:
    """체인 출력(문자열 또는 메시지 조각)에서 텍스트만."""
    if isinstance(token, str):
        return token
    content = getattr(token, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # 일부 모델은 [{"type": "text", "text": ...}] 형태
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


def _save_ai_message(ctx: ChatContext, content: str) -> None:
    # 요청용 DB 세션은 스트리밍 시작 전에 닫히므로 새 세션으로 저장
    with Session(engine) as db_session:
        create_chat_message(
            db_session,
            ChatMessageCreate(
                content=content,
                role="ai",
                model=ctx.model,
                session_id=ctx.client_session_id,
                article_id=ctx.article_id,
            ),
        )


def _event(event: str, payload: Dict[str, Any]) -> Dict[str, str]:
    # JSON 으로 보내야 토큰 안의 줄바꿈이 SSE 에서 깨지지 않음
    return {"event": event, "data": json.dumps(payload, ensure_ascii=False)}


async def stream_answer(request: Request, ctx: ChatContext) -> AsyncIterator[Dict[str, str]]:
    tokens: List[str] = []
    try:
        async for token in ctx.chain.astream(ctx.prompt):
            if await request.is_disconnected():
                break
            text = _token_text(token)
            if text:
                tokens.append(text)
                yield _event("message", {"token": text})
        yield _event("end", {})
    except Exception:
        logger.exception("채팅 답변 생성 실패")
        yield _event("error", {"detail": "답변 생성 중 문제가 생겼어요."})
    finally:
        # 정상 종료든 중간에 끊겼든 받은 만큼 저장 (연결이 끊겨 취소돼도 저장은 끝까지)
        if tokens:
            with anyio.CancelScope(shield=True):
                try:
                    await anyio.to_thread.run_sync(_save_ai_message, ctx, "".join(tokens))
                except Exception:
                    logger.exception("AI 메시지 저장 실패")
