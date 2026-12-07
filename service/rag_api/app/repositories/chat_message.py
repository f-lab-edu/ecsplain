from typing import List, Optional

from sqlmodel import Session, col, select

from ..models.chat_message import (
    ChatMessage,
    ChatMessageCreate,
    ChatMessagePublic,
    ChatMessageUpdate,
)


def create_chat_message(db_session: Session, info: ChatMessageCreate) -> ChatMessage:
    chat_message = ChatMessage.model_validate(info)

    db_session.add(chat_message)
    db_session.commit()
    db_session.refresh(chat_message)

    return chat_message


def read_chat_message_with_id(db_session: Session, message_id: int) -> Optional[ChatMessage]:
    return db_session.get(ChatMessage, message_id)


def read_top_chat_messages_with_session_id(
    db_session: Session, info: ChatMessagePublic, top_k: int
) -> List[ChatMessage]:
    """가장 최근 top_k 개를 시간 순(오래된 것 → 최근)으로."""
    statement = (
        select(ChatMessage)
        .where(ChatMessage.session_id == info.session_id)
        .order_by(col(ChatMessage.created_at).desc(), col(ChatMessage.id).desc())
        .limit(top_k)
    )
    return list(reversed(db_session.exec(statement).all()))


def update_chat_message(
    db_session: Session, message_id: int, update: ChatMessageUpdate
) -> Optional[ChatMessage]:
    chat_message = db_session.get(ChatMessage, message_id)
    if chat_message is None:
        return None

    chat_message.sqlmodel_update(update.model_dump(exclude_unset=True))
    db_session.add(chat_message)
    db_session.commit()
    db_session.refresh(chat_message)

    return chat_message


def delete_chat_message(db_session: Session, message_id: int) -> bool:
    chat_message = db_session.get(ChatMessage, message_id)
    if chat_message is None:
        return False

    db_session.delete(chat_message)
    db_session.commit()

    return True
