import hashlib
import secrets
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.common.jwt import JWTManager, TokenClaims
from app.common.password import hash_password, verify_password
from app.common.snowflake import next_id
from app.common.tx import within_transaction
from app.infra.llm.resolver import ProviderResolver, ResolvedProviders
from app.modules.user.models import MCPEndpoint, Tenant, User
from app.modules.user.repository import Repository
from app.modules.user.schemas import (
    AuthResultSchema,
    LoginReq,
    MCPEndpointCreatedSchema,
    MCPEndpointReq,
    MCPEndpointSchema,
    MeSchema,
    RegisterReq,
    RuntimeStatusSchema,
    to_mcp_endpoint_schema,
    to_tenant_schema,
    to_user_schema,
)
from app.transport.http.response import (
    CODE_NOT_FOUND,
    CODE_USER_ALREADY_EXISTS,
    CODE_USER_INVALID_CREDENTIALS,
    BizError,
)

DEFAULT_TENANT_ID = 1
DEFAULT_TENANT_SLUG = "default"
_SECRET_KEYS = {"openai_api_key", "embedding_api_key", "rerank_api_key", "vlm_api_key", "web_search_api_key"}
_ALLOWED_CONFIG_KEYS = {
    "openai_api_key",
    "openai_base_url",
    "openai_chat_model",
    "embedding_api_url",
    "embedding_api_key",
    "embedding_model",
    "rerank_api_url",
    "rerank_api_key",
    "rerank_model",
    "vlm_api_url",
    "vlm_api_key",
    "vlm_model",
    "web_search_api_key",
    "web_search_api_url",
    "web_search_provider",
}


class UserService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        jwt_mgr: JWTManager,
        provider_resolver: ProviderResolver,
    ) -> None:
        self._session_factory = session_factory
        self._repo = repo
        self._jwt = jwt_mgr
        self._resolver = provider_resolver

    async def ensure_default_admin(self) -> None:
        # 1. 确保默认工作空间 default 与管理员账号 admin（密码 admin）存在
        async with within_transaction(self._session_factory) as session:
            tenant = await self._repo.find_tenant_by_slug(session, DEFAULT_TENANT_SLUG)
            if tenant is None:
                tenant = await self._repo.create_tenant(
                    session,
                    Tenant(id=DEFAULT_TENANT_ID, slug=DEFAULT_TENANT_SLUG, name="默认工作空间", model_config={}),
                )
            admin = await self._repo.find_user_by_username(session, tenant.id, "admin")
            if admin is None:
                await self._repo.create_user(
                    session,
                    User(
                        id=next_id(),
                        tenant_id=tenant.id,
                        username="admin",
                        password_hash=hash_password("admin"),
                        role="admin",
                    ),
                )

    async def register(self, req: RegisterReq) -> AuthResultSchema:
        # 1. 解析目标工作空间（若指定新名称则创建独立租户，否则加入指定或默认空间）
        async with within_transaction(self._session_factory) as session:
            tenant, is_new_tenant = await self._resolve_or_create_tenant(session, req.tenant_id, req.tenant_name)
            existing = await self._repo.find_user_by_username(session, tenant.id, req.username)
            if existing is not None:
                raise BizError(CODE_USER_ALREADY_EXISTS)

            # 2. 创建用户记录并签发 JWT
            role = "admin" if is_new_tenant else "member"
            user = await self._repo.create_user(
                session,
                User(
                    id=next_id(),
                    tenant_id=tenant.id,
                    username=req.username,
                    password_hash=hash_password(req.password),
                    role=role,
                ),
            )
            token = self._jwt.create_token(
                TokenClaims(user_id=user.id, tenant_id=tenant.id, username=user.username, role=user.role)
            )
            return AuthResultSchema(token=token, user=to_user_schema(user), tenant=to_tenant_schema(tenant))

    async def login(self, req: LoginReq) -> AuthResultSchema:
        # 1. 按工作空间标识定位租户并查询用户
        async with self._session_factory() as session:
            tenant = await self._find_tenant_by_identifier(session, req.tenant_id)
            if tenant is None:
                raise BizError(CODE_USER_INVALID_CREDENTIALS)
            user = await self._repo.find_user_by_username(session, tenant.id, req.username)
            if user is None or not verify_password(req.password, user.password_hash):
                raise BizError(CODE_USER_INVALID_CREDENTIALS)

        # 2. 签发 JWT 并返回用户与工作空间信息
        token = self._jwt.create_token(
            TokenClaims(user_id=user.id, tenant_id=tenant.id, username=user.username, role=user.role)
        )
        return AuthResultSchema(token=token, user=to_user_schema(user), tenant=to_tenant_schema(tenant))

    async def get_me(self, tenant_id: int, user_id: int) -> MeSchema:
        async with self._session_factory() as session:
            user = await self._repo.find_user_by_id(session, tenant_id, user_id)
            tenant = await self._repo.find_tenant_by_id(session, tenant_id)
            if user is None or tenant is None:
                raise BizError(CODE_NOT_FOUND)
        return MeSchema(user=to_user_schema(user), tenant=to_tenant_schema(tenant))

    async def find_user(self, tenant_id: int, user_id: int) -> User | None:
        async with self._session_factory() as session:
            return await self._repo.find_user_by_id(session, tenant_id, user_id)

    async def get_tenant_settings(self, tenant_id: int) -> dict[str, str]:
        # 1. 读取租户配置并对全部密钥字段做脱敏处理
        async with self._session_factory() as session:
            tenant = await self._repo.find_tenant_by_id(session, tenant_id)
            if tenant is None:
                raise BizError(CODE_NOT_FOUND)
        return _mask_model_config(tenant.model_config or {})

    async def update_tenant_settings(self, tenant_id: int, updates: dict[str, str]) -> dict[str, str]:
        # 1. 合并允许的配置字段，留空的密钥字段保持原值不覆盖
        async with within_transaction(self._session_factory) as session:
            tenant = await self._repo.find_tenant_by_id(session, tenant_id)
            if tenant is None:
                raise BizError(CODE_NOT_FOUND)
            merged = dict(tenant.model_config or {})
            for key, value in updates.items():
                if key not in _ALLOWED_CONFIG_KEYS:
                    continue
                clean = str(value).strip()
                if key in _SECRET_KEYS and not clean:
                    continue
                merged[key] = clean
            await self._repo.update_tenant_model_config(session, tenant_id, merged)
        return _mask_model_config(merged)

    async def resolve_providers(self, tenant_id: int, override_embedding_model: str = "") -> ResolvedProviders:
        async with self._session_factory() as session:
            tenant = await self._repo.find_tenant_by_id(session, tenant_id)
        cfg = dict(tenant.model_config or {}) if tenant is not None else {}
        return self._resolver.resolve_from_config(cfg, override_embedding_model=override_embedding_model)

    async def get_runtime_status(self, tenant_id: int) -> RuntimeStatusSchema:
        providers = await self.resolve_providers(tenant_id)
        return RuntimeStatusSchema(**providers.to_runtime_status())

    async def create_mcp_endpoint(self, tenant_id: int, user_id: int, req: MCPEndpointReq) -> MCPEndpointCreatedSchema:
        # 1. 生成一次性明文 API Key 并仅将 SHA256 哈希写入数据库
        raw_key = f"rf_mcp_{secrets.token_hex(20)}"
        key_hash = hashlib.sha256(raw_key.encode("utf-8")).hexdigest()
        prefix = raw_key[:14]
        async with within_transaction(self._session_factory) as session:
            ep = await self._repo.create_mcp_endpoint(
                session,
                MCPEndpoint(
                    id=next_id(),
                    tenant_id=tenant_id,
                    owner_user_id=user_id,
                    name=req.name.strip(),
                    api_key_hash=key_hash,
                    api_key_prefix=prefix,
                    allowed_kb_ids=[str(x) for x in req.allowed_kb_ids],
                    allowed_tools=list(req.allowed_tools),
                    rate_limit_per_minute=req.rate_limit_per_minute,
                    enabled=req.enabled,
                ),
            )
        base = to_mcp_endpoint_schema(ep)
        return MCPEndpointCreatedSchema(**base.model_dump(), api_key=raw_key)

    async def list_mcp_endpoints(self, tenant_id: int) -> list[MCPEndpointSchema]:
        async with self._session_factory() as session:
            items = await self._repo.list_mcp_endpoints(session, tenant_id)
        return [to_mcp_endpoint_schema(ep) for ep in items]

    async def update_mcp_endpoint(self, tenant_id: int, endpoint_id: int, req: MCPEndpointReq) -> MCPEndpointSchema:
        async with within_transaction(self._session_factory) as session:
            updated = await self._repo.update_mcp_endpoint(
                session,
                tenant_id=tenant_id,
                endpoint_id=endpoint_id,
                name=req.name.strip(),
                allowed_kb_ids=[str(x) for x in req.allowed_kb_ids],
                allowed_tools=list(req.allowed_tools),
                rate_limit_per_minute=req.rate_limit_per_minute,
                enabled=req.enabled,
            )
            if updated == 0:
                raise BizError(CODE_NOT_FOUND)
            ep = await self._repo.find_mcp_endpoint_by_id(session, endpoint_id)
        if ep is None:
            raise BizError(CODE_NOT_FOUND)
        return to_mcp_endpoint_schema(ep)

    async def delete_mcp_endpoint(self, tenant_id: int, endpoint_id: int) -> None:
        async with within_transaction(self._session_factory) as session:
            deleted = await self._repo.delete_mcp_endpoint(session, tenant_id, endpoint_id)
            if deleted == 0:
                raise BizError(CODE_NOT_FOUND)

    async def verify_mcp_endpoint(self, endpoint_id: int, raw_api_key: str) -> MCPEndpoint | None:
        async with self._session_factory() as session:
            ep = await self._repo.find_mcp_endpoint_by_id(session, endpoint_id)
        if ep is None or not ep.enabled:
            return None
        candidate_hash = hashlib.sha256(raw_api_key.encode("utf-8")).hexdigest()
        if not secrets.compare_digest(candidate_hash, ep.api_key_hash):
            return None
        async with within_transaction(self._session_factory) as session:
            await self._repo.touch_mcp_endpoint_last_used(session, ep.id)
        return ep

    async def _find_tenant_by_identifier(self, session: AsyncSession, identifier: str) -> Tenant | None:
        clean = identifier.strip()
        if not clean:
            return await self._repo.find_tenant_by_slug(session, DEFAULT_TENANT_SLUG)
        if clean.isdigit():
            by_id = await self._repo.find_tenant_by_id(session, int(clean))
            if by_id is not None:
                return by_id
        return await self._repo.find_tenant_by_slug(session, clean)

    async def _resolve_or_create_tenant(
        self, session: AsyncSession, tenant_id: str, tenant_name: str
    ) -> tuple[Tenant, bool]:
        if tenant_name.strip():
            new_id = next_id()
            slug = f"ws-{new_id}"
            tenant = await self._repo.create_tenant(
                session,
                Tenant(id=new_id, slug=slug, name=tenant_name.strip(), model_config={}),
            )
            return tenant, True
        existing = await self._find_tenant_by_identifier(session, tenant_id)
        if existing is not None:
            return existing, False
        new_id = next_id()
        slug = tenant_id.strip() or f"ws-{new_id}"
        tenant = await self._repo.create_tenant(
            session,
            Tenant(id=new_id, slug=slug, name=slug, model_config={}),
        )
        return tenant, True


def _mask_model_config(cfg: dict[str, Any]) -> dict[str, str]:
    masked: dict[str, str] = {}
    for key in _ALLOWED_CONFIG_KEYS:
        val = str(cfg.get(key) or "").strip()
        if key in _SECRET_KEYS and val:
            masked[key] = f"{val[:4]}****{val[-4:]}" if len(val) > 8 else "****"
        else:
            masked[key] = val
    return masked
