"""DB 준비: vector 확장과 테이블을 만듦. 이미 있으면 건드리지 않음 (여러 번 실행해도 안전).

운영에서는 API 서버를 띄우기 전에 한 번 실행:  python -m app.init_db
(uvicorn 워커 여러 개가 동시에 만들다 충돌하지 않도록 서버 시작과 분리)
"""

import logging

from sqlalchemy import text
from sqlmodel import SQLModel

from .db import engine

# 테이블 정의를 SQLModel.metadata 에 등록하려고 모델을 모두 import
from .models import (  # noqa: F401
    article,
    chat_message,
    client_session,
    explanation,
    retrieval_chunk,
)

logger = logging.getLogger(__name__)


def init_db() -> None:
    with engine.begin() as conn:
        # initdb/01_vector.sql 은 데이터 볼륨이 비어 있을 때만 돌기 때문에, 기존 DB 를 위해 한 번 더
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    # 없는 테이블만 만듦. 이미 있는 테이블의 컬럼은 바꾸지 않음
    SQLModel.metadata.create_all(engine)
    logger.info("DB 준비 완료: %s", ", ".join(sorted(SQLModel.metadata.tables)))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    init_db()
