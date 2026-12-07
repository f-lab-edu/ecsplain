from functools import lru_cache
from typing import List, Optional

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from core.expl.utils import resolve_prompt_path


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="APP_", extra="ignore")

    openai_api_key: str
    embedding_model: str
    generation_model: str  # 기본 생성 모델
    allowed_generation_models: List[str] = list()  # 사용자가 추가로 고를 수 있는 모델 (JSON 배열)
    embedding_dimension: int

    chunk_size: int
    chunk_overlap: int
    top_k: int
    dist_threshold: float
    # 설명 프롬프트 버전. 파일은 {prompt_dir}/explanation_{prompt_version}.txt
    # 재사용(같은 기사·모델·버전) 판단과 DB 기록에도 이 값을 씀
    prompt_version: str
    database_url: str

    # 실행 환경: 접두사 없이 RAG_API_ENV 그대로 읽음 (compose 파일들과 호환)
    env: str = Field(default="prod", validation_alias="RAG_API_ENV")
    # 프롬프트 폴더: 상대 경로는 프로젝트 루트 기준 (Docker 에서는 /app, 로컬에서는 저장소 루트)
    prompt_dir: str = "core/expl/prompts"

    # 채팅: 모델을 비워 두면 RAG_API_OPENAI_MODEL 그대로, 추론 강도는 서버에서 고정 (빠른 답변용)
    chat_model: Optional[str] = None
    chat_reasoning_effort: str = "minimal"
    chat_history_size: int = 10  # 프롬프트에 넣을 최근 대화 수

    @property
    def is_experiment(self) -> bool:
        """요청의 config를 반영하고 설명 재사용을 끄는 환경 (A/B 테스트용)."""
        return self.env in {"eval", "dev"}

    def prompt_path_for(self, version: str) -> str:
        return f"{self.prompt_dir}/explanation_{version}.txt"

    @property
    def explanation_prompt_path(self) -> str:
        return self.prompt_path_for(self.prompt_version)

    @model_validator(mode="after")
    def check_prompt_file(self):
        # 버전에 맞는 프롬프트 파일이 없으면 첫 요청이 아니라 서버 시작 시점에 실패
        path = resolve_prompt_path(self.explanation_prompt_path)
        if not path.is_file():
            raise ValueError(
                f"APP_PROMPT_VERSION={self.prompt_version} 에 맞는 프롬프트 파일이 없습니다: {path}"
            )
        return self

    @model_validator(mode="after")
    def include_default_model(self):
        # 기본 모델은 항상 고를 수 있도록 목록 맨 앞에 추가
        if self.generation_model not in self.allowed_generation_models:
            self.allowed_generation_models = [
                self.generation_model,
                *self.allowed_generation_models,
            ]
        return self


@lru_cache(maxsize=1)
def get_settings():
    return Settings()
