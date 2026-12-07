"""실제 OpenAI·Chroma 를 쓰는 E2E 테스트.

비용이 드는 테스트라 ECSPLAIN_E2E=1 이고 테스트 데이터(S3 에서 받은 tests/data)가 있을 때만 실행.
CI 에서는 데이터 다운로드 뒤 이 변수를 켜고 실행함.
"""

import os
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[0]
TEST_DATA_PATH = PROJECT_ROOT / Path(
    "data/retrieval_augmented_newses/20251209-043118/36f808d5eb334206b61ac60e3bbc7e68.jsonl"
)
TEST_POOL_PATH = PROJECT_ROOT / Path(
    "data/retrieval_pool/20251209-043118/36f808d5eb334206b61ac60e3bbc7e68/retrieval_pool.jsonl"
)
TEST_VECTOR_PATH = PROJECT_ROOT / Path("data/chroma_db")

pytestmark = pytest.mark.skipif(
    os.environ.get("ECSPLAIN_E2E") != "1" or not TEST_DATA_PATH.exists(),
    reason="E2E 는 ECSPLAIN_E2E=1 과 tests/data 가 있을 때만 실행 (OpenAI 비용 발생)",
)

MAX_DOCS = 3


@pytest.fixture(scope="module")
def rag():
    from core.expl.config import get_config
    from core.expl.utils import get_llm, get_retriever
    from tests.utils import prepare_test

    config = get_config("base_config").model_copy(update={"chroma_dir": str(TEST_VECTOR_PATH)})
    docs = prepare_test(config, TEST_DATA_PATH, TEST_POOL_PATH, TEST_VECTOR_PATH)[:MAX_DOCS]
    return config, docs, get_retriever(config), get_llm(config)


def test_rag_e2e_basic(rag):
    from core.expl.utils import get_answer

    config, docs, retriever, llm = rag
    assert docs, "테스트 기사가 없음"

    for doc in docs:
        answer, sources = get_answer(config, doc.page_content, retriever=retriever, llm=llm)

        assert isinstance(answer, str), f"answer 의 타입 {type(answer)} 가 지원되지 않습니다."
        assert answer.strip(), "답변이 비어 있음"
        assert isinstance(sources, list)
