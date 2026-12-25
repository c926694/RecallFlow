from dataclasses import dataclass

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from redis.asyncio import Redis
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from app.common.jwt import JWTManager
from app.config import Settings
from app.infra.llm.resolver import ProviderResolver
from app.infra.mq.producer import MQProducer
from app.infra.storage.minio import ObjectStorage
from app.modules.chat.memory_service import MemoryService
from app.modules.chat.repository import SQLRepository as ChatSQLRepository
from app.modules.chat.service import ChatService
from app.modules.eval.repository import SQLRepository as EvalSQLRepository
from app.modules.eval.service import EvalService
from app.modules.knowledge.repository import SQLRepository as KnowledgeSQLRepository
from app.modules.knowledge.service import KnowledgeService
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
    mq = MQProducer(redis)
    jwt_mgr = JWTManager(settings.jwt_secret, expire_hours=settings.jwt_expire_hours)
    resolver = ProviderResolver(settings)

    user_repo = UserSQLRepository()
    kb_repo = KnowledgeSQLRepository()
    chat_repo = ChatSQLRepository()
    eval_repo = EvalSQLRepository()

    user_service = UserService(session_factory, user_repo, jwt_mgr, resolver)
    knowledge_service = KnowledgeService(session_factory, kb_repo, storage, mq, user_service)
    wiki_service = WikiService(session_factory, kb_repo, user_service)
    memory_service = MemoryService(session_factory, chat_repo, user_service)
    chat_service = ChatService(
        session_factory=session_factory,
        repo=chat_repo,
        knowledge=knowledge_service,
        wiki=wiki_service,
        memories=memory_service,
        providers=user_service,
        mq=mq,
        sandbox_base_dir=settings.sandbox_base_dir,
    )
    eval_service = EvalService(session_factory, eval_repo, knowledge_service, chat_service, user_service)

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
