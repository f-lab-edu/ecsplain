from typing import Optional

from pydantic import BaseModel, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict

base_config = None 
class Config(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RAG_API_",
        extra="ignore",
    )

    openai_api_key: str
    openai_base_url: str

    # Model Setting
    openai_model: str
    embedding_model: str
    embedding_dimension: int

    # Inference Setting
    retrieval_k: int
    temperature: float
    reasoning_effort: Optional[str]

    # Data Setting
    chroma_dir: str
    data_dir: str

    # 설명 프롬프트는 {{context}}, {{input}} 형식(jinja2) 파일만 사용
    prompt_path: str = "core/expl/prompts/explanation_v1.1.txt"
    prompt_version: str

    output_parser: bool

    chunk_size: int
    chunk_overlap: int
    dist_threshold: float


class ConfigPatch(BaseModel):
    model_config = ConfigDict(
        extra='ignore'
    )
    openai_api_key: Optional[str] = None
    openai_base_url: Optional[str] = None

    # Model Setting
    openai_model: Optional[str] = None
    embedding_model: Optional[str] = None
    embedding_dimension: Optional[int] = None 

    # Inference Setting
    retrieval_k: Optional[int] = None 
    temperature: Optional[float] = None 
    reasoning_effort: Optional[str] = None

    # Data Setting
    chroma_dir: Optional[str] = None 
    data_dir: Optional[str] = None

    prompt_path: Optional[str] = None
    prompt_version: Optional[str] = None

    output_parser: Optional[bool] = None 

    chunk_size: Optional[int] = None
    chunk_overlap: Optional[int] = None
    dist_threshold: Optional[float] = None

def get_config(config_type='base_config', info=None):
    global base_config
    if base_config is None:
        base_config = Config()

    if config_type == 'base_config':
        return base_config
    elif config_type == 'runtime_config':
        patch = ConfigPatch.model_validate(info)
        return base_config.model_copy(
            update = patch.model_dump(exclude_unset=True)
        )
    
    raise ValueError(f'Configuration type {config_type}은 지원되지 않습니다.')