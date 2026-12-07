from functools import lru_cache
from operator import itemgetter
from pathlib import Path
from typing import List, Optional

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

BASE_DIR = Path(__file__).resolve().parents[2]

NO_CONTEXT = "(관련 문서 없음)"

# 설명 프롬프트 파일이 반드시 가져야 하는 자리표시자 ({{context}}, {{input}})
REQUIRED_PROMPT_VARIABLES = {"context", "input"}


def format_context(contents: List[str]) -> str:
    """검색된 조각(본문 문자열)을 프롬프트의 {{context}} 에 넣을 텍스트로."""
    if not contents:
        return NO_CONTEXT

    return "\n".join(f"[참고 {idx}] {content}" for idx, content in enumerate(contents, start=1))


def resolve_prompt_path(prompt_path: str) -> Path:
    """절대 경로는 그대로, 상대 경로는 프로젝트 루트 기준."""
    path = Path(prompt_path)
    return path if path.is_absolute() else BASE_DIR / path


@lru_cache(maxsize=16)
def get_prompt_template(prompt_path: str) -> ChatPromptTemplate:
    """프롬프트 파일을 읽어 템플릿으로. 경로별로 한 번만 읽음.

    jinja2 형식({{context}}, {{input}})으로 읽음:
    - mustache 는 값의 " & < > 를 &quot; 등으로 바꿔 넣어 기사·검색 결과가 달라짐
      jinja2 는 값을 그대로 넣음
    - eval(eval/prompts/builder.py)도 같은 파일을 jinja2 로 읽으므로 서비스와 평가의 프롬프트가 같음
    자리표시자가 없으면(예: {context} 형식 파일) 조용히 빈 프롬프트가 나가지 않게 바로 에러.
    """
    with open(resolve_prompt_path(prompt_path), "r", encoding="utf-8") as read_fp:
        raw_template = read_fp.read()

    template = ChatPromptTemplate.from_messages(
        [
            MessagesPlaceholder(variable_name="messages", optional=True),
            ("human", raw_template),
        ],
        template_format="jinja2",
    )

    missing = REQUIRED_PROMPT_VARIABLES - set(template.input_variables)
    if missing:
        names = ", ".join("{{" + name + "}}" for name in sorted(missing))
        raise ValueError(
            f"프롬프트 파일에 {names} 가 없습니다 ({{변수}} 형식이어야 함): {prompt_path}"
        )

    return template


def get_llm(config) -> ChatOpenAI:
    api_key = config.openai_api_key
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY 미설정")

    kwargs = dict(model=config.openai_model, api_key=api_key)
    if "gpt-5" in config.openai_model:
        return ChatOpenAI(**kwargs, reasoning={"effort": config.reasoning_effort})
    return ChatOpenAI(**kwargs, temperature=config.temperature)


def get_retriever(config):
    """Chroma 기반 검색기 (평가·E2E 테스트용). API 서비스는 pgvector 를 쓰므로 여기를 쓰지 않음."""
    from langchain_chroma import Chroma

    emb_model = OpenAIEmbeddings(model=config.embedding_model, api_key=config.openai_api_key)
    vector_store = Chroma(
        embedding_function=emb_model,
        persist_directory=str(BASE_DIR / Path(config.chroma_dir)),
    )
    return vector_store.as_retriever(
        search_type="similarity", search_kwargs={"k": config.retrieval_k}
    )


def get_models(config):
    return get_llm(config), get_retriever(config)


def construct_chain(config, llm):
    """프롬프트는 서비스에서 따로 만들어 넘기므로 체인은 LLM (+ 문자열 파서)."""
    chain = llm
    if config.output_parser:
        chain = chain | StrOutputParser()

    return chain


def construct_prompt_chain(config):
    variables = {
        "messages": itemgetter("messages"),
        "query": itemgetter("query"),
        "article": itemgetter("article"),
        "explanation": itemgetter("explanation"),
    }
    template = ChatPromptTemplate.from_messages(
        [
            ("human", "신문 기사: {article} \n\n 설명: {explanation}"),
            MessagesPlaceholder(variable_name="messages"),
            ("human", "주어진 질문에 답하세요: {query}"),
        ]
    )

    return variables | template


def _ensure_chain(config, chain_type="generate"):
    if chain_type == "prompt":
        return construct_prompt_chain(config)
    if chain_type == "generate":
        # 검색기(Chroma)는 생성에 쓰지 않으므로 만들지 않음 (요청마다 열던 것 제거)
        return construct_chain(config, get_llm(config))

    raise NotImplementedError(f"{chain_type} is not supported")


# ---------------------------------------------------------------------------
# Chroma 기반 RAG (평가·E2E 테스트용)
# ---------------------------------------------------------------------------
def construct_rag_chain(config, llm, parse: bool = True):
    """parse=False 면 문자열 대신 메시지 객체(토큰 사용량 포함)를 돌려줌."""
    variables = {
        "messages": lambda x: x.get("messages", []),
        "input": itemgetter("input"),
        "context": RunnableLambda(lambda x: format_context(x["context"])),
    }
    chain = variables | get_prompt_template(str(config.prompt_path)) | llm
    return chain | StrOutputParser() if parse else chain


def get_retrieval(retriever, query: str):
    return retriever.invoke(query)


def get_answer(
    config,
    query: str,
    messages: Optional[List] = None,
    retriever=None,
    llm=None,
    parse: bool = True,
):
    retriever = retriever or get_retriever(config)
    llm = llm or get_llm(config)

    docs = get_retrieval(retriever, query)
    # Chroma 는 Document 를 돌려주므로 운영(API)과 같은 형태(본문 문자열)로 바꿔서 넘김
    contents = [doc.page_content for doc in docs]
    answer = construct_rag_chain(config, llm, parse=parse).invoke(
        {"messages": messages or [], "input": query, "context": contents}
    )
    sources = [{"source": d.metadata.get("source"), "page": d.metadata.get("page")} for d in docs]

    return answer, sources
