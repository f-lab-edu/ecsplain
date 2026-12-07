import hashlib
from typing import Optional

from sqlmodel import Session, col, select

from ..models.article import Article, ArticleCreate, ArticlePublic, ArticleUpdate


def _hash_body(data: str) -> str:
    return hashlib.sha256(data.strip().encode()).hexdigest()


def create_article(db_session: Session, info: ArticleCreate, commit: bool = True) -> Article:
    article = Article.model_validate(info)
    article.hash = _hash_body(article.contents or "")

    db_session.add(article)
    if commit:
        db_session.commit()
        db_session.refresh(article)
    else:
        db_session.flush()  # id 만 먼저 받음 (청크와 한 번에 커밋)

    return article


def read_article_with_id(db_session: Session, article_id: int) -> Optional[Article]:
    return db_session.get(Article, article_id)


def read_article_with_hash(db_session: Session, info: ArticlePublic) -> Optional[Article]:
    statement = select(Article).where(Article.hash == info.hash)
    return db_session.exec(statement).first()


def read_article_with_session_id(db_session: Session, info: ArticlePublic) -> Optional[Article]:
    """이 세션에서 가장 최근에 등록한 기사."""
    statement = (
        select(Article)
        .where(Article.session_id == info.session_id)
        .order_by(col(Article.created_at).desc(), col(Article.id).desc())
    )
    return db_session.exec(statement).first()


def update_article(
    db_session: Session, article_id: int, update: ArticleUpdate
) -> Optional[Article]:
    article = db_session.get(Article, article_id)
    if article is None:
        return None

    article.sqlmodel_update(update.model_dump(exclude_unset=True))
    db_session.add(article)
    db_session.commit()
    db_session.refresh(article)

    return article


def delete_article(db_session: Session, article_id: int) -> bool:
    article = db_session.get(Article, article_id)
    if article is None:
        return False

    db_session.delete(article)
    db_session.commit()

    return True
