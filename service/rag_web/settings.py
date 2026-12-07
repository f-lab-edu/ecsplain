from pydantic_settings import BaseSettings, SettingsConfigDict
from functools import lru_cache 


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="WEB_",
        extra="ignore"
    )

    public_ip: str

@lru_cache(maxsize=1)
def get_settings():
    return Settings()

