from typing import Optional

from sqlmodel import Session

from core.expl.config import Config

from ..errors import ArticleValidationError
from ..models.article import Article, ArticleCreate, ArticlePublic
from ..models.retrieval_chunk import RetrievalChunkCreate
from ..repositories.article import _hash_body, create_article, read_article_with_hash
from ..repositories.retrieval_chunk import create_retrieval_chunk
from ..services.ingest import chunk_text, embed_chunks

# 기사 길이 규칙: 이 파일에서만 정의하고 검사함 (요청 모델에는 길이 제한을 두지 않음)
MIN_ARTICLE_CHARS = 100
MAX_ARTICLE_CHARS = 20000


def validate_article_text(article_text: Optional[str]) -> str:
    if article_text is None or not article_text.strip():
        raise ArticleValidationError("기사 본문이 비어 있어요.")
    text = article_text.strip()
    if len(text) < MIN_ARTICLE_CHARS:
        raise ArticleValidationError(
            f"기사 본문이 너무 짧아요. {MIN_ARTICLE_CHARS}자 이상 입력해 주세요."
        )
    if len(text) > MAX_ARTICLE_CHARS:
        raise ArticleValidationError(
            f"기사 본문이 너무 길어요. {MAX_ARTICLE_CHARS}자 이하로 입력해 주세요."
        )
    return text


def ensure_article_indexed(
    settings: Config,
    db_session: Session,
    client_session_id: int,
    article_text: Optional[str],
) -> Article:
    text = validate_article_text(article_text)

    # 같은 본문이 이미 저장돼 있으면 재사용 (다른 세션이 올린 기사여도 청크는 같음)
    article = read_article_with_hash(db_session, ArticlePublic(hash=_hash_body(text)))
    if article is not None:
        return article

    # 임베딩(외부 API)을 먼저 끝낸 뒤 기사와 청크를 한 번에 커밋:
    # 중간에 실패해도 '청크 없는 기사'가 남아 다음 요청에서 재사용되는 일이 없음
    chunks = chunk_text(settings, text)
    embeddings = embed_chunks(settings, chunks)

    try:
        article = create_article(
            db_session, ArticleCreate(session_id=client_session_id, contents=text), commit=False
        )
        assert article.id is not None  # flush() 뒤라 id 가 채워져 있음
        for chunk_index, (chunk, embedding) in enumerate(zip(chunks, embeddings)):
            create_retrieval_chunk(
                db_session,
                RetrievalChunkCreate(
                    chunk_index=chunk_index,
                    article_id=article.id,
                    content=chunk,
                    embedding=embedding,
                ),
                commit=False,
            )
        db_session.commit()
    except Exception:
        db_session.rollback()
        raise

    db_session.refresh(article)
    return article
