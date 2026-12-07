from typing import List, Optional

from sqlmodel import Session, col, select

from ..models.explanation import (
    Explanation,
    ExplanationCreate,
    ExplanationStatus,
    ExplanationUpdate,
)


def create_explanation(db_session: Session, info: ExplanationCreate) -> Explanation:
    explanation = Explanation.model_validate(info)

    db_session.add(explanation)
    db_session.commit()
    db_session.refresh(explanation)

    return explanation


def read_explanation_with_id(db_session: Session, explanation_id: int) -> Optional[Explanation]:
    return db_session.get(Explanation, explanation_id)


def read_explanations_with_session_id(db_session: Session, session_id: int) -> List[Explanation]:
    """한 세션의 설명 전부 (생성 순서대로)."""
    statement = (
        select(Explanation)
        .where(Explanation.session_id == session_id)
        .order_by(col(Explanation.created_at))
    )
    return list(db_session.exec(statement).all())


def read_latest_explanation_with_session_id(
    db_session: Session, session_id: int
) -> Optional[Explanation]:
    """세션에서 가장 최근에 성공한 설명 하나. 채팅이 참고할 설명을 찾을 때 사용."""
    statement = (
        select(Explanation)
        .where(
            Explanation.session_id == session_id,
            Explanation.status == ExplanationStatus.COMPLETED,
        )
        .order_by(col(Explanation.created_at).desc())
    )
    return db_session.exec(statement).first()


def read_completed_explanation(
    db_session: Session, article_id: int, model: str, prompt_version: str
) -> Optional[Explanation]:
    """같은 기사·모델·프롬프트 버전으로 이미 성공한 설명 중 가장 최근 것 (재사용용)."""
    statement = (
        select(Explanation)
        .where(
            Explanation.article_id == article_id,
            Explanation.model == model,
            Explanation.prompt_version == prompt_version,
            Explanation.status == ExplanationStatus.COMPLETED,
        )
        .order_by(col(Explanation.created_at).desc())
    )
    return db_session.exec(statement).first()


def update_explanation(
    db_session: Session, explanation_id: int, update: ExplanationUpdate
) -> Optional[Explanation]:
    explanation = db_session.get(Explanation, explanation_id)
    if explanation is None:
        return None

    explanation.sqlmodel_update(update.model_dump(exclude_unset=True))
    db_session.add(explanation)
    db_session.commit()
    db_session.refresh(explanation)

    return explanation


def delete_explanation(db_session: Session, explanation_id: int) -> bool:
    explanation = db_session.get(Explanation, explanation_id)
    if explanation is None:
        return False

    db_session.delete(explanation)
    db_session.commit()

    return True
