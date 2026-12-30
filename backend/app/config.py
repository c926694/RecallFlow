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

    agent_max_tool_concurrency: int = 4
    agent_max_total_tokens: int = 65536
    agent_max_wall_seconds: float = 180.0

    memory_decay_half_life_days: float = 30.0
    memory_recall_top_k: int = 4
    memory_inject_max_tokens: int = 320
    memory_inject_max_chars: int = 900

    sandbox_base_dir: str = ".scratch/sandboxes"
    sandbox_mode: str = "local"
    sandbox_default_timeout_seconds: float = 30.0
    sandbox_max_timeout_seconds: float = 120.0
    sandbox_max_stdout_bytes: int = 16384
    sandbox_max_stderr_bytes: int = 8192
    sandbox_cpu_time_seconds: int = 30
    sandbox_memory_limit_mb: int = 256
    sandbox_max_file_size_mb: int = 16
    sandbox_max_open_files: int = 128
    sandbox_max_processes: int = 64
    sandbox_docker_image: str = "alpine:3.20"
    sandbox_docker_cpus: float = 1.0
    sandbox_docker_network: str = "none"
    sandbox_docker_read_only_root: bool = True

    mcp_client_enabled: bool = False
    mcp_client_servers_json: str = "[]"
    mcp_client_allowed_hosts: str = ""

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
