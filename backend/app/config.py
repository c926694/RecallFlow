from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    server_port: int = 38080
    database_url: str = "postgresql+asyncpg://recallflow:recallflow@127.0.0.1:38432/recallflow"
    redis_url: str = "redis://127.0.0.1:38379/0"
    minio_endpoint: str = "127.0.0.1:38900"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "recallflow-docs"
    minio_secure: bool = False

    jwt_secret: str = "recallflow-local-development-secret"
    jwt_expire_hours: int = 72
    snowflake_node_id: int = 1
    embedding_dim: int = 384
    embedded_worker: bool = True
    sandbox_base_dir: str = ".scratch/sandboxes"

    openai_api_key: str = ""
    openai_base_url: str = ""
    openai_chat_model: str = ""
    embedding_api_url: str = ""
    embedding_api_key: str = ""
    embedding_model: str = ""
    rerank_api_url: str = ""
    rerank_api_key: str = ""
    rerank_model: str = ""
    rerank_api_format: str = "compatible"
    vlm_api_url: str = ""
    vlm_api_key: str = ""
    vlm_model: str = ""
    web_search_api_key: str = ""
    web_search_api_url: str = ""
    web_search_provider: str = ""


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
