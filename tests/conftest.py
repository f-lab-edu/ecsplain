"""테스트 공통 설정.

- 외부 서비스(OpenAI·PostgreSQL) 없이 돌도록 고정 값을 넣음 (CI secrets 가 있어도 덮어씀).
- E2E(ECSPLAIN_E2E=1)일 때만 이미 설정된 실제 값을 쓰고, 빠진 것만 채움.
- API 테스트는 SQLite 파일 DB 를 씀. JSONB 는 SQLite 에서 JSON 으로 만들어지게 함.
"""

import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "service" / "rag_api"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

_DB_PATH = Path(tempfile.mkdtemp(prefix="ecsplain_test_")) / "test.db"

_DEFAULTS = {
    "APP_OPENAI_API_KEY": "sk-test",
    "APP_EMBEDDING_MODEL": "text-embedding-3-large",
    "APP_EMBEDDING_DIMENSION": "3",
    "APP_GENERATION_MODEL": "gpt-4.1-2025-04-14",
    "APP_ALLOWED_GENERATION_MODELS": '["gpt-5", "gpt-5-mini"]',
    "APP_TOP_K": "5",
    "APP_CHUNK_SIZE": "200",
    "APP_CHUNK_OVERLAP": "20",
    "APP_DIST_THRESHOLD": "0.5",
    "APP_PROMPT_VERSION": "v1.1",
    "APP_DATABASE_URL": f"sqlite:///{_DB_PATH}",
    "RAG_API_OPENAI_API_KEY": "sk-test",
    "RAG_API_OPENAI_BASE_URL": "https://api.openai.com/v1",
    "RAG_API_OPENAI_MODEL": "gpt-5-mini",
    "RAG_API_EMBEDDING_MODEL": "text-embedding-3-large",
    "RAG_API_EMBEDDING_DIMENSION": "3",
    "RAG_API_RETRIEVAL_K": "5",
    "RAG_API_TEMPERATURE": "0",
    "RAG_API_REASONING_EFFORT": "high",
    "RAG_API_CHROMA_DIR": "tests/data/chroma_db",
    "RAG_API_DATA_DIR": "tests/data",
    "RAG_API_PROMPT_VERSION": "v1.1",
    "RAG_API_OUTPUT_PARSER": "true",
    "RAG_API_CHUNK_SIZE": "200",
    "RAG_API_CHUNK_OVERLAP": "20",
    "RAG_API_DIST_THRESHOLD": "0.5",
}
_E2E = os.environ.get("ECSPLAIN_E2E") == "1"
for key, value in _DEFAULTS.items():
    if not _E2E or not os.environ.get(key):
        os.environ[key] = value
# API 테스트는 항상 운영(prod) 동작 기준. 실험 환경은 테스트 안에서 바꿈
os.environ["RAG_API_ENV"] = "prod"

from sqlalchemy.dialects.postgresql import JSONB  # noqa: E402
from sqlalchemy.ext.compiler import compiles  # noqa: E402


@compiles(JSONB, "sqlite")
def _jsonb_on_sqlite(type_, compiler, **kw):
    return "JSON"
