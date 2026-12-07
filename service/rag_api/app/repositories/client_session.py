from datetime import datetime, timezone
from typing import Optional

from sqlmodel import Session

from ..models.client_session import ClientSession, ClientSessionCreate, ClientSessionUpdate


def _get_active(db_session: Session, session_id: int) -> Optional[ClientSession]:
    """삭제되지 않은 세션만 반환. 없거나 소프트 삭제됐으면 None."""
    client_session = db_session.get(ClientSession, session_id)
    if (client_session is None) or (client_session.deleted_at is not None):
        return None

    return client_session


def create_client_session(db_session: Session, info: ClientSessionCreate) -> ClientSession:
    client_session = ClientSession.model_validate(info)

    db_session.add(client_session)
    db_session.commit()
    db_session.refresh(client_session)

    return client_session


def read_client_session_with_id(db_session: Session, session_id: int) -> Optional[ClientSession]:
    return _get_active(db_session, session_id)


def update_client_session(
    db_session: Session, session_id: int, update: ClientSessionUpdate
) -> Optional[ClientSession]:
    client_session = _get_active(db_session, session_id)
    if client_session is None:
        return None

    client_session.sqlmodel_update(update.model_dump(exclude_unset=True))
    db_session.add(client_session)
    db_session.commit()
    db_session.refresh(client_session)

    return client_session


def soft_delete_client_session(db_session: Session, session_id: int) -> bool:
    client_session = _get_active(db_session, session_id)
    if client_session is None:
        return False

    client_session.deleted_at = datetime.now(timezone.utc)
    db_session.add(client_session)
    db_session.commit()

    return True


def delete_client_session(db_session: Session, session_id: int) -> bool:
    """하드 삭제. 소프트 삭제된 세션도 대상에 포함.
    연결된 Article·ChatMessage·Explanation이 있으면 외래 키 때문에 실패할 수 있음."""
    client_session = db_session.get(ClientSession, session_id)
    if client_session is None:
        return False

    db_session.delete(client_session)
    db_session.commit()

    return True
