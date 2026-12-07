import logging
from typing import Annotated

import openai
from fastapi import APIRouter, Depends, HTTPException, Response
from sqlmodel import Session

from ..db import get_session
from ..models.explanation import ExplanationRequest
from ..repositories.client_session import read_client_session_with_id
from ..services.explanation import generate_explanation_from_article
from ..settings import get_settings

logger = logging.getLogger(__name__)

explanation = APIRouter(prefix="/explanation", tags=["explanation"])

DBSession = Annotated[Session, Depends(get_session)]


@explanation.get("/options")
def get_options() -> dict:
    """화면에서 고를 수 있는 생성 모델 목록과 기본값."""
    settings = get_settings()
    return {
        "generation_models": settings.allowed_generation_models,
        "default": settings.generation_model,
    }


@explanation.post("/generate/{client_session_id}")
def generate_explanation_pdf(  # 동기 DB·LLM 호출이므로 def (스레드풀에서 실행)
    client_session_id: int,
    body: ExplanationRequest,  # 요청 본문(JSON)의 내용
    db_session: DBSession,
) -> Response:
    # 없거나 소프트 삭제된 세션이면 LLM 호출 전에 차단
    if read_client_session_with_id(db_session, client_session_id) is None:
        raise HTTPException(status_code=404, detail="session not found")

    try:
        pdf = generate_explanation_from_article(
            db_session,
            client_session_id,
            text=body.text,
            messages=body.messages,
            options=body.options,
            client_config=body.config,
        )
    # 잘못된 입력(BadRequestError)은 main.py 의 예외 처리기가 400 으로 바꿈
    # LLM 쪽 실패를 원인별 상태 코드로 구분 (APITimeoutError가 APIError보다 먼저)
    except openai.RateLimitError:
        raise HTTPException(status_code=429, detail="요청이 많아요. 잠시 후 다시 시도해 주세요.")
    except openai.APITimeoutError:
        raise HTTPException(status_code=504, detail="설명 생성 시간이 초과됐어요.")
    except openai.APIError:
        logger.exception("OpenAI 호출 실패")
        raise HTTPException(status_code=502, detail="AI 서버 응답에 문제가 있어요.")

    return Response(content=pdf, media_type="application/pdf")
