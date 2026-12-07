from typing import Any, List, Optional

from sqlmodel import Session, col, select

from core.expl.config import Config

from ..models.retrieval_chunk import RetrievalChunk, RetrievalChunkCreate, RetrievalChunkUpdate


def create_retrieval_chunk(
    db_session: Session, info: RetrievalChunkCreate, commit: bool = True
) -> RetrievalChunk:
    retrieval_chunk = RetrievalChunk.model_validate(info)

    db_session.add(retrieval_chunk)
    if commit:
        db_session.commit()
        db_session.refresh(retrieval_chunk)

    return retrieval_chunk


def read_retrieval_chunk_with_id(db_session: Session, chunk_id: int) -> Optional[RetrievalChunk]:
    return db_session.get(RetrievalChunk, chunk_id)


def read_retrieval_chunks_with_article_id(
    db_session: Session, article_id: int
) -> List[RetrievalChunk]:
    statement = (
        select(RetrievalChunk)
        .where(RetrievalChunk.article_id == article_id)
        .order_by(col(RetrievalChunk.chunk_index))
    )
    return list(db_session.exec(statement).all())


def read_retrieval_chunks_with_similarity(
    settings: Config,
    db_session: Session,
    query_emb: List[float],
    exclude_article_id: Optional[int] = None,
) -> List[RetrievalChunk]:
    """가까운 순서로 top-k. 입력 기사 자신의 청크는 제외."""
    # pgvector 비교 연산자(cosine_distance)는 타입 정보에 없어서 Any 로
    embedding_col: Any = RetrievalChunk.embedding
    distance = embedding_col.cosine_distance(query_emb)

    statement = select(RetrievalChunk).where(distance <= settings.dist_threshold)
    if exclude_article_id is not None:
        statement = statement.where(RetrievalChunk.article_id != exclude_article_id)
    statement = statement.order_by(distance).limit(settings.retrieval_k)

    return list(db_session.exec(statement).all())


def update_retrieval_chunk(
    db_session: Session, chunk_id: int, update: RetrievalChunkUpdate
) -> Optional[RetrievalChunk]:
    retrieval_chunk = db_session.get(RetrievalChunk, chunk_id)
    if retrieval_chunk is None:
        return None

    retrieval_chunk.sqlmodel_update(update.model_dump(exclude_unset=True))
    db_session.add(retrieval_chunk)
    db_session.commit()
    db_session.refresh(retrieval_chunk)

    return retrieval_chunk


def delete_retrieval_chunk(db_session: Session, chunk_id: int) -> bool:
    retrieval_chunk = db_session.get(RetrievalChunk, chunk_id)
    if retrieval_chunk is None:
        return False

    db_session.delete(retrieval_chunk)
    db_session.commit()

    return True
