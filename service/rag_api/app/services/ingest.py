from functools import lru_cache
from typing import List

from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from core.expl.config import Config


def chunk_text(settings: Config, text: str) -> List[str]:
    chunker = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size, chunk_overlap=settings.chunk_overlap
    )

    return chunker.split_text(text)


def embed_chunks(settings: Config, chunks: List[str]) -> List[List[float]]:
    # 조각마다 요청하지 않고 한 번에 묶어서 보냄 (조각 수만큼 왕복하던 것을 줄임)
    return get_embedding(settings).embed_documents(chunks)


@lru_cache(maxsize=8)
def _embedding_client(model: str, api_key: str) -> OpenAIEmbeddings:
    """(모델, 키) 조합별로 한 번만 만들어 재사용 (HTTP 연결도 재사용)."""
    return OpenAIEmbeddings(model=model, openai_api_key=api_key)


def get_embedding(settings: Config) -> OpenAIEmbeddings:
    return _embedding_client(settings.embedding_model, settings.openai_api_key)
