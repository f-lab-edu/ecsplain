from typing import List

from sqlmodel import Session

from core.expl.config import Config

from ..models.article import Article
from ..models.retrieval_chunk import RetrievalChunk
from ..repositories.retrieval_chunk import (
    read_retrieval_chunks_with_article_id,
    read_retrieval_chunks_with_similarity,
)
from .ingest import get_embedding

# 기사 전체를 임베딩 API 에 보내면 토큰 한도를 넘을 수 있어 앞부분만 사용 (청크가 없을 때만)
_FALLBACK_QUERY_CHARS = 4000


def _article_query_embedding(
    settings: Config, db_session: Session, article: Article
) -> List[float]:
    """기사의 검색 질의 벡터: 이미 저장된 청크 임베딩의 평균 (추가 API 호출 없음)."""
    own_chunks = (
        read_retrieval_chunks_with_article_id(db_session, article.id)
        if article.id is not None
        else []
    )
    vectors = [list(chunk.embedding) for chunk in own_chunks if chunk.embedding is not None]
    if vectors:
        dim = len(vectors[0])
        return [sum(vec[i] for vec in vectors) / len(vectors) for i in range(dim)]

    return get_embedding(settings).embed_query((article.contents or "")[:_FALLBACK_QUERY_CHARS])


def retrieve_top_chunks(
    settings: Config, db_session: Session, article: Article
) -> List[RetrievalChunk]:
    """입력 기사와 가까운 다른 기사의 청크 (가까운 순). 내용은 .content, 근거 기록용 id 는 .id."""
    query_emb = _article_query_embedding(settings, db_session, article)

    return read_retrieval_chunks_with_similarity(
        settings, db_session, query_emb, exclude_article_id=article.id
    )
