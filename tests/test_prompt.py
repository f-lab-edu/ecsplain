from pathlib import Path

from app.services.prompt import build_prompt_for_explanation, to_lc_messages

PROMPT = str(Path(__file__).resolve().parents[1] / "core/expl/prompts/explanation_v1.1.txt")


def test_prompt_file_is_filled():
    prompt = build_prompt_for_explanation(PROMPT, "입력 기사 본문", ["참고 기사 1", "참고 기사 2"])
    text = prompt.to_messages()[-1].content
    assert "입력 기사 본문" in text
    assert "[참고 1] 참고 기사 1" in text and "[참고 2] 참고 기사 2" in text
    assert "{{" not in text


def test_prompt_without_context():
    text = build_prompt_for_explanation(PROMPT, "기사", []).to_messages()[-1].content
    assert "(관련 문서 없음)" in text


def test_previous_messages_keep_roles():
    msgs = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    assert to_lc_messages(msgs) == [("human", "q"), ("ai", "a")]
    prompt = build_prompt_for_explanation(PROMPT, "기사", [], msgs)
    assert [m.type for m in prompt.to_messages()] == ["human", "ai", "human"]


def test_prompt_files_are_filled():
    # 설명 프롬프트는 {{context}}, {{input}} 형식(jinja2) 으로 통일
    root = Path(__file__).resolve().parents[1] / "core/expl/prompts"
    for name in ["explanation_v1.1.txt", "explanation_detailed.txt"]:
        text = (
            build_prompt_for_explanation(str(root / name), "입력 기사", ["참고"])
            .to_messages()[-1]
            .content
        )
        assert "입력 기사" in text and "[참고 1] 참고" in text, name
        assert "{context}" not in text and "{input}" not in text, name


def test_get_answer_uses_same_context_format_as_api():
    # Chroma 경로(get_answer)도 Document 를 본문 문자열로 바꿔 운영과 같은 형식으로 넣음
    from argparse import Namespace

    from langchain_core.documents import Document

    from core.expl.utils import get_answer
    from tests.fakes import FakeLLM

    class FakeRetriever:
        def invoke(self, query):
            return [
                Document(page_content="참고 기사 1", metadata={"source": "a.com"}),
                Document(page_content="참고 기사 2", metadata={}),
            ]

    llm = FakeLLM(reply="답변")
    answer, sources = get_answer(
        Namespace(prompt_path=PROMPT), "입력 기사", retriever=FakeRetriever(), llm=llm
    )
    text = llm.calls[-1][-1].content

    assert answer == "답변"
    assert "[참고 1] 참고 기사 1\n[참고 2] 참고 기사 2" in text
    assert "page_content" not in text and "metadata" not in text
    assert sources == [{"source": "a.com", "page": None}, {"source": None, "page": None}]


def test_single_brace_prompt_file_is_rejected():
    # {context} 형식 파일은 {{ }} 로 읽으면 채워지지 않으므로, 빈 프롬프트 대신 바로 에러
    import pytest

    from core.expl.utils import get_prompt_template

    path = str(Path(__file__).resolve().parents[1] / "core/expl/prompts/expl_detailed.txt")
    with pytest.raises(ValueError, match="형식이어야 함"):
        get_prompt_template(path)


def test_core_default_prompt_is_jinja2_file():
    # E2E·비용 스크립트가 쓰는 core 기본 프롬프트도 {{ }} 형식 파일
    from core.expl.config import Config
    from core.expl.utils import get_prompt_template

    assert Config.model_fields["prompt_path"].default.endswith("explanation_v1.1.txt")
    get_prompt_template(Config.model_fields["prompt_path"].default)


def test_special_characters_are_not_escaped():
    # 기사·검색 결과의 따옴표·&·<> 가 &quot; 같은 HTML 문자로 바뀌지 않고 그대로 들어감
    article = '삼성전자는 "반도체 업황이 개선됐다"고 밝혔다. AT&T 지분 <5%> 매각.'
    chunk = '원·달러 환율이 "1400원"을 넘었다. S&P 500 하락.'
    text = build_prompt_for_explanation(PROMPT, article, [chunk]).to_messages()[-1].content
    assert article in text
    assert f"[참고 1] {chunk}" in text
    assert "&quot;" not in text and "&amp;" not in text and "&lt;" not in text


def test_same_rendering_as_eval_builder():
    # eval/prompts/builder.py 는 같은 파일을 PromptTemplate(jinja2) 로 읽음 → 서비스와 같은 결과
    from langchain_core.prompts import PromptTemplate

    raw = Path(PROMPT).read_text(encoding="utf-8")
    eval_text = PromptTemplate(
        template=raw, input_variables=["input", "context"], template_format="jinja2"
    ).format(input='기사 "인용"', context="[참고 1] 조각 & 내용")
    api_text = (
        build_prompt_for_explanation(PROMPT, '기사 "인용"', ["조각 & 내용"])
        .to_messages()[-1]
        .content
    )
    assert api_text == eval_text
