from typing import Any, Dict, List, Optional, Sequence

from langchain_core.prompt_values import PromptValue
from langchain_core.runnables.base import RunnableSequence

from core.expl.utils import format_context, get_prompt_template

from ..models.article import Article
from ..models.chat_message import ChatMessage
from ..models.explanation import Explanation

# DB 에 저장된 role → LangChain 메시지 타입
_ROLE_MAP = {"human": "human", "user": "human", "ai": "ai", "assistant": "ai"}


def to_lc_messages(messages: Sequence[Any]) -> List[tuple]:
    """ChatMessage 객체나 {"role","content"} dict 를 (role, content) 튜플로. 역할이 유지됨."""
    result = []
    for msg in messages:
        role = msg.get("role") if isinstance(msg, dict) else msg.role
        content = msg.get("content") if isinstance(msg, dict) else msg.content
        if not content:
            continue
        result.append((_ROLE_MAP.get(role or "human", "human"), content))
    return result


def build_prompt_for_explanation(
    prompt_path: str,
    article_text: str,
    retrieval_contents: List[str],
    messages: Optional[List[Dict[str, Any]]] = None,
) -> PromptValue:
    """설정된 프롬프트 파일({{context}}, {{input}})에 검색 결과와 기사를 채워 넣음."""
    template = get_prompt_template(prompt_path)

    return template.invoke(
        {
            "input": article_text,
            "context": format_context(retrieval_contents),
            "messages": to_lc_messages(messages or []),
        }
    )


def build_prompt_for_chat(
    prompt_builder: RunnableSequence,
    query: str,
    article: Optional[Article],
    explanation: Optional[Explanation],
    messages: List[ChatMessage],
) -> PromptValue:
    return prompt_builder.invoke(
        {
            "query": query,
            "article": article.contents if article is not None else "",
            "explanation": explanation.content if explanation is not None else "",
            "messages": to_lc_messages(messages),
        }
    )
