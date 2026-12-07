
from sqlmodel import Session

from ..models.client_session import ClientSessionCreate, ClientSessionState
from ..repositories.client_session import create_client_session, soft_delete_client_session


def connect(db_session: Session) -> int:
    session_info = ClientSessionCreate(
        status = ClientSessionState.ACTIVE
    )
    client_session = create_client_session(db_session, session_info)
    assert client_session.id is not None  # 커밋 후 refresh 했으므로 id 가 있음

    return client_session.id


def disconnect(db_session: Session, session_id: int) -> bool:
    return soft_delete_client_session(db_session, session_id)
