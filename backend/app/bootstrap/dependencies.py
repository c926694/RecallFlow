from dataclasses import dataclass

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.common.jwt import JWTManager
from app.common.snowflake import configure_default_node
from app.config import Settings
from app.core.agent.mcp.manager import MCPClientManager
from app.core.agent.memory.manager import MemoryRecallConfig
from app.core.agent.sandbox.policy import SandboxConfig
from app.core.rag.retrieval.wiki import WikiIndexCache
from app.infra.llm.resolver import ProviderResolver
from app.infra.mq.producer import MQProducer
from app.infra.storage.minio import ObjectStorage
from app.modules.chat.memory_service import MemoryService
from app.modules.chat.repository import SQLRepository as ChatSQLRepository
from app.modules.chat.service import ChatService
from app.modules.eval.repository import SQLRepository as EvalSQLRepository
from app.modules.eval.service import EvalService
from app.modules.knowledge.repository import SQLRepository as KnowledgeSQLRepository
from app.modules.knowledge.service import ChunkPartitionManager, KnowledgeService
from app.modules.knowledge.wiki_service import WikiService
from app.modules.user.repository import SQLRepository as UserSQLRepository
from app.modules.user.service import UserService
from app.transport.http.response import CODE_UNAUTHORIZED, BizError

_bearer = HTTPBearer(auto_error=False)


@dataclass(slots=True)
class CurrentAuth:
    user_id: int
    tenant_id: int
    username: str
    role: str


@dataclass(slots=True)
class AppContainer:
    settings: Settings
    engine: AsyncEngine
    session_factory: async_sessionmaker[AsyncSession]
    redis: Redis
    storage: ObjectStorage
    mq: MQProducer
    jwt_mgr: JWTManager
    user_service: UserService
    knowledge_service: KnowledgeService
    wiki_service: WikiService
    memory_service: MemoryService
    chat_service: ChatService
    eval_service: EvalService


def build_container(
    settings: Settings,
    engine: AsyncEngine,
    session_factory: async_sessionmaker[AsyncSession],
    redis: Redis,
    storage: ObjectStorage,
) -> AppContainer:
    configure_default_node(settings.snowflake_node_id)
    mq = MQProducer(redis)
    jwt_mgr = JWTManager(settings.jwt_secret, expire_hours=settings.jwt_expire_hours)
    resolver = ProviderResolver(settings)

    user_repo = UserSQLRepository()
    kb_repo = KnowledgeSQLRepository()
    chat_repo = ChatSQLRepository()
    eval_repo = EvalSQLRepository()

    user_service = UserService(
        session_factory,
        user_repo,
        jwt_mgr,
        resolver,
        mcp_client_enabled=settings.mcp_client_enabled,
        mcp_client_servers_json=settings.mcp_client_servers_json,
        mcp_client_allowed_hosts=settings.mcp_client_allowed_hosts,
        chunk_partitions=ChunkPartitionManager(kb_repo),
    )
    wiki_cache = WikiIndexCache(max_entries=128, max_total_pages=8000, ttl_seconds=300.0)
    knowledge_service = KnowledgeService(session_factory, kb_repo, storage, mq, user_service, wiki_cache=wiki_cache)
    wiki_service = WikiService(session_factory, kb_repo, user_service, wiki_cache=wiki_cache)
    memory_recall_cfg = MemoryRecallConfig(
        half_life_days=settings.memory_decay_half_life_days,
        max_items=settings.memory_recall_top_k,
        max_budget_tokens=settings.memory_inject_max_tokens,
        max_budget_chars=settings.memory_inject_max_chars,
    )
    memory_service = MemoryService(session_factory, chat_repo, user_service, recall_config=memory_recall_cfg)
    sandbox_cfg = SandboxConfig(
        mode=settings.sandbox_mode,
        default_timeout_seconds=settings.sandbox_default_timeout_seconds,
        max_timeout_seconds=settings.sandbox_max_timeout_seconds,
        max_stdout_bytes=settings.sandbox_max_stdout_bytes,
        max_stderr_bytes=settings.sandbox_max_stderr_bytes,
        cpu_time_seconds=settings.sandbox_cpu_time_seconds,
        memory_limit_mb=settings.sandbox_memory_limit_mb,
        max_file_size_mb=settings.sandbox_max_file_size_mb,
        max_open_files=settings.sandbox_max_open_files,
        max_processes=settings.sandbox_max_processes,
        docker_image=settings.sandbox_docker_image,
        docker_cpus=settings.sandbox_docker_cpus,
        docker_network=settings.sandbox_docker_network,
        docker_read_only_root=settings.sandbox_docker_read_only_root,
    )
    chat_service = ChatService(
        session_factory=session_factory,
        repo=chat_repo,
        knowledge=knowledge_service,
        wiki=wiki_service,
        memories=memory_service,
        providers=user_service,
        mq=mq,
        sandbox_base_dir=settings.sandbox_base_dir,
        sandbox_config=sandbox_cfg,
        max_tool_concurrency=settings.agent_max_tool_concurrency,
        max_total_tokens=settings.agent_max_total_tokens,
        max_wall_seconds=settings.agent_max_wall_seconds,
        mcp_clients=user_service,
        mcp_manager=MCPClientManager(),
        memory_budget_tokens=settings.memory_inject_max_tokens,
        memory_budget_chars=settings.memory_inject_max_chars,
    )
    eval_service = EvalService(
        session_factory,
        eval_repo,
        knowledge_service,
        chat_service,
        user_service,
        wiki=wiki_service,
        users=user_service,
    )

    return AppContainer(
        settings=settings,
        engine=engine,
        session_factory=session_factory,
        redis=redis,
        storage=storage,
        mq=mq,
        jwt_mgr=jwt_mgr,
        user_service=user_service,
        knowledge_service=knowledge_service,
        wiki_service=wiki_service,
        memory_service=memory_service,
        chat_service=chat_service,
        eval_service=eval_service,
    )


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


def get_user_service(container: AppContainer = Depends(get_container)) -> UserService:
    return container.user_service


def get_knowledge_service(container: AppContainer = Depends(get_container)) -> KnowledgeService:
    return container.knowledge_service


def get_wiki_service(container: AppContainer = Depends(get_container)) -> WikiService:
    return container.wiki_service


def get_memory_service(container: AppContainer = Depends(get_container)) -> MemoryService:
    return container.memory_service


def get_chat_service(container: AppContainer = Depends(get_container)) -> ChatService:
    return container.chat_service


def get_eval_service(container: AppContainer = Depends(get_container)) -> EvalService:
    return container.eval_service


async def get_current_auth(
    credentials: HTTPAuthorizationCredentials | None = Depends(_bearer),
    container: AppContainer = Depends(get_container),
) -> CurrentAuth:
    if credentials is None or not credentials.credentials:
        raise BizError(CODE_UNAUTHORIZED)
    try:
        claims = container.jwt_mgr.parse_token(credentials.credentials)
    except Exception as exc:
        raise BizError(CODE_UNAUTHORIZED) from exc
    return CurrentAuth(
        user_id=claims.user_id,
        tenant_id=claims.tenant_id,
        username=claims.username,
        role=claims.role,
    )
