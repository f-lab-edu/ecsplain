"""평가 파이프라인(eval/)으로 생성·채점까지 돌려 보는 테스트.

실제 OpenAI 를 부르므로 ECSPLAIN_E2E=1 일 때만 실행.
(원래는 pytest 가 테스트를 모으는 순간 생성이 시작돼서, 끄고 싶어도 비용이 발생했음)
"""
import os

import pytest

ENABLED = os.environ.get("ECSPLAIN_E2E") == "1"


def rag_generate():
    from eval.config.eval import get_eval_config
    from eval.runner.runner import build_task_runner

    rag_config = get_eval_config("rag")
    rag_runner = build_task_runner(rag_config)
    return rag_runner.run()


@pytest.mark.skipif(not ENABLED, reason="ECSPLAIN_E2E=1 일 때만 실행 (OpenAI 비용 발생)")
@pytest.mark.parametrize("run_output", rag_generate() if ENABLED else [])
def test_llm_eval(run_output):
    from eval.config.eval import get_eval_config
    from eval.evaluator.engine import build_eval_engine

    eval_config = get_eval_config("eval_engine")
    eval_engine = build_eval_engine(eval_config)

    eval_input = run_output.to_eval()
    report = eval_engine.run(eval_input)

    assert all(
        isinstance(score, (int, float)) for score in report.scores.values() if score is not None
    )
