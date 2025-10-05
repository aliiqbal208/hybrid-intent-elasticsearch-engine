import os
from functools import lru_cache
from pydantic import Field
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Server
    app_name: str = Field("Intent Search API", env="APP_NAME")
    environment: str = Field("local", env="ENVIRONMENT")
    debug: bool = Field(True, env="DEBUG")

    # Elasticsearch
    es_url: str = Field("http://localhost:9200", env="ES_URL")
    es_api_key: str | None = Field(None, env="ES_API_KEY")
    es_index_alias: str = Field("products_alias", env="ES_INDEX_ALIAS")

    # OpenAI
    openai_api_key: str | None = Field(None, env="OPENAI_API_KEY")
    openai_embeddings_model: str = Field("text-embedding-3-small", env="OPENAI_EMBEDDINGS_MODEL")
    openai_chat_model: str = Field("gpt-4o-mini", env="OPENAI_CHAT_MODEL")

    # Redis
    redis_host: str = Field("localhost", env="REDIS_HOST")
    redis_port: int = Field(6379, env="REDIS_PORT")
    redis_db: int = Field(0, env="REDIS_DB")
    redis_password: str | None = Field(None, env="REDIS_PASSWORD")

    class Config:
        env_file = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
        env_file_encoding = "utf-8"


@lru_cache()
def get_settings() -> Settings:
    return Settings()  # type: ignore[call-arg]


