"""Chroma 검색기가 테스트 기사마다 근거 문서를 하나 이상 찾는지 확인.

임베딩에 OpenAI 를 쓰므로 ECSPLAIN_E2E=1 이고 tests/data 가 있을 때만 실행.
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
    reason="ECSPLAIN_E2E=1 과 tests/data 가 있을 때만 실행 (OpenAI 임베딩 비용 발생)",
)


@pytest.fixture(scope="module")
def retrieval_setup():
    from core.expl.config import get_config
    from core.expl.utils import get_retriever
    from tests.utils import prepare_test

    config = get_config("base_config").model_copy(update={"chroma_dir": str(TEST_VECTOR_PATH)})
    docs = prepare_test(config, TEST_DATA_PATH, TEST_POOL_PATH, TEST_VECTOR_PATH)
    return docs, get_retriever(config)


def test_at_least_one_retrieval(retrieval_setup):
    from core.expl.utils import get_retrieval

    docs, retriever = retrieval_setup
    assert docs, "테스트 기사가 없음"

    for doc in docs:
        retrievals = get_retrieval(retriever, doc.page_content)

        assert retrievals is not None
        assert len(retrievals) > 0, "검색 결과가 하나도 존재하지 않음"

        first_retrieval = retrievals[0]
        content = getattr(first_retrieval, "page_content", None) or str(first_retrieval)

        assert isinstance(content, str)
        assert len(content.strip()) > 10, "첫 문서 내용이 너무 짧거나 비어 있음"
