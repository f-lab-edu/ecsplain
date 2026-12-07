from typing import Any, Dict, List

from langchain_core.prompt_values import PromptValue
from langchain_core.runnables import RunnableSequence
from sqlmodel import Session

from core.expl.config import Config, get_config
from core.expl.utils import _ensure_chain, resolve_prompt_path

from ..errors import PromptNotFoundError
from ..models.explanation import ExplanationCreate, ExplanationOptions, ExplanationStatus
from ..models.retrieval_chunk import RetrievalChunk
from ..repositories.explanation import create_explanation, read_completed_explanation
from ..services.article import ensure_article_indexed
from ..services.pdf_render import convert_text_to_pdf
from ..services.retrieval import retrieve_top_chunks
from ..settings import get_settings
from .prompt import build_prompt_for_explanation


def _build_overrides(options: ExplanationOptions, client_config: Dict[str, Any]) -> Dict[str, Any]:
    settings = get_settings()
    overrides: Dict[str, Any] = {
        # 사용자가 골랐으면 그 모델(이미 허용 목록으로 검증됨), 아니면 env의 기본 모델
        "openai_model": options.generation_model or settings.generation_model,
        # 프롬프트 버전은 APP_PROMPT_VERSION 하나로 (RAG_API_PROMPT_VERSION 은 설명에 쓰지 않음)
        "prompt_version": settings.prompt_version,
    }

    # 평가·개발 환경에서만 요청의 config 반영 (운영에서는 무시). 버전을 바꿔 A/B 비교 가능
    if settings.is_experiment:
        overrides.update(client_config)

    # 프롬프트 파일은 항상 버전에서 정함: 버전과 파일이 어긋날 수 없음
    version = str(overrides["prompt_version"])
    prompt_path = settings.prompt_path_for(version)
    if not resolve_prompt_path(prompt_path).is_file():
        raise PromptNotFoundError(f"프롬프트 버전 {version} 에 맞는 파일이 없습니다: {prompt_path}")
    overrides["prompt_path"] = prompt_path

    return overrides


def generate_explanation(
    config: Config,
    db_session: Session,
    article_id: int,
    client_session_id: int,
    chain: RunnableSequence,
    prompt: PromptValue,
    chunks: List[RetrievalChunk],
) -> str:
    base: Dict[str, Any] = dict(
        article_id=article_id,
        session_id=client_session_id,
        model=config.openai_model,
        prompt_version=config.prompt_version,
        params_json={"generation_model": config.openai_model},
        retrieval_json={
            "embedding_model": config.embedding_model,
            "embedding_dimension": config.embedding_dimension,
            "chunk_size": config.chunk_size,
            "chunk_overlap": config.chunk_overlap,
            "top_k": config.retrieval_k,
            "dist_threshold": config.dist_threshold,
            "chunk_ids": [chunk.id for chunk in chunks],  # 실제로 검색된 근거
        },
    )

    try:
        result = chain.invoke(prompt)
        # 출력 파서를 끈 설정(RAG_API_OUTPUT_PARSER=false)이면 메시지 객체가 옴
        explanation_text = (
            result if isinstance(result, str) else str(getattr(result, "content", ""))
        )
    except Exception as e:
        # 실패도 기록해 두어야 원인을 추적할 수 있음
        create_explanation(
            db_session,
            ExplanationCreate(
                **base,
                status=ExplanationStatus.FAILED,
                error_message=f"{type(e).__name__}: {e}"[:1000],
            ),
        )
        raise

    explanation = create_explanation(
        db_session,
        ExplanationCreate(**base, content=explanation_text, status=ExplanationStatus.COMPLETED),
    )
    return explanation.content or ""


def generate_explanation_from_article(
    db_session: Session,
    client_session_id: int,
    text: str,
    messages: List[Dict[str, Any]],
    options: ExplanationOptions,
    client_config: Dict[str, Any],
) -> bytes:
    config = get_config("runtime_config", _build_overrides(options, client_config))
    chain = _ensure_chain(config)

    # 1. 기사 저장·청킹 (이미 있는 기사면 재사용)
    article = ensure_article_indexed(config, db_session, client_session_id, text)
    assert article.id is not None  # 저장된 기사이므로 항상 id 가 있음
    article_text = article.contents or ""

    # 1-1. 같은 기사·모델·프롬프트로 이미 만든 설명이 있으면 LLM을 다시 부르지 않음
    #      평가 환경에서는 매번 새로 생성해야 하므로 건너뜀
    if not get_settings().is_experiment:
        cached = read_completed_explanation(
            db_session, article.id, config.openai_model, config.prompt_version
        )
        if (cached is not None) and cached.content:
            return convert_text_to_pdf(cached.content)

    # 2. 관련 청크 검색 (가까운 순, 입력 기사 자신은 제외)
    chunks = retrieve_top_chunks(config, db_session, article)

    # 3. 프롬프트 구성: 설정된 프롬프트 파일에 검색 결과({{context}})와 기사({{input}})를 채움
    prompt = build_prompt_for_explanation(
        config.prompt_path, article_text, [chunk.content for chunk in chunks], messages
    )

    # 4. 생성·저장
    explanation_text = generate_explanation(
        config, db_session, article.id, client_session_id, chain, prompt, chunks
    )

    # 5. PDF 변환
    return convert_text_to_pdf(explanation_text)
