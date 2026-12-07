from typing import Annotated, List, Literal, Union

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class LangSmithReporterConfig(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="LANGSMITH_",
        extra="ignore",
    )

    type: Literal["langsmith"]

    enabled: bool = False
    strict: bool = False  # True면 업로드 실패 시 eval 실패 처리

    api_key: str = ""
    endpoint: str = "https://api.smith.langchain.com"  
    project_prefix: str = "rag-eval"  
    project_name: str = ""                
    tags: List[str] = Field(default_factory=list)

    # 운영 옵션
    timeout_s: int = 20
    max_retries: int = 3
    batch_size: int = 50

ReporterConfigUnion = Annotated[
    Union[LangSmithReporterConfig],
    Field(discriminator="type")
]    