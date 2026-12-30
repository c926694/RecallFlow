import hashlib
import json
import secrets
from typing import Any, Protocol

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.common.jwt import JWTManager, TokenClaims
from app.common.password import hash_password, verify_password
from app.common.snowflake import next_id
from app.common.tenant import DEFAULT_TENANT_ID
from app.common.tx import within_transaction
from app.core.agent.mcp.client import (
    MCPServerConfig,
    validate_mcp_server_name,
    validate_mcp_server_url,
)
from app.core.agent.mcp.manager import MCPClientPolicy
from app.infra.llm.resolver import ProviderResolver, ResolvedProviders
from app.modules.user.models import MCPEndpoint, Tenant, User
from app.modules.user.repository import Repository
from app.modules.user.schemas import (
    AuthResultSchema,
    LoginReq,
    MCPClientConfigReq,
    MCPClientConfigSchema,
    MCPClientServerSchema,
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
    CODE_FORBIDDEN,
    CODE_INVALID_PARAMS,
    CODE_NOT_FOUND,
    CODE_USER_ALREADY_EXISTS,
    CODE_USER_INVALID_CREDENTIALS,
    BizError,
)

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


class TenantChunkPartitionManager(Protocol):
    # 在租户创建事务中建立文档分片分区
    async def ensure_tenant_chunk_partition(self, session: AsyncSession, tenant_id: int) -> None: ...

    # 在租户清理事务中删除文档分片分区
    async def drop_tenant_chunk_partition(self, session: AsyncSession, tenant_id: int) -> None: ...


class UserService:
    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repo: Repository,
        jwt_mgr: JWTManager,
        provider_resolver: ProviderResolver,
        mcp_client_enabled: bool = False,
        mcp_client_servers_json: str = "[]",
        mcp_client_allowed_hosts: str = "",
        chunk_partitions: TenantChunkPartitionManager | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._repo = repo
        self._jwt = jwt_mgr
        self._resolver = provider_resolver
        self._chunk_partitions = chunk_partitions
        self._default_mcp_enabled = bool(mcp_client_enabled)
        self._mcp_allowed_hosts = [h.strip().lower() for h in mcp_client_allowed_hosts.split(",") if h.strip()]
        self._default_mcp_servers = _parse_static_mcp_servers(mcp_client_servers_json)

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
            if self._chunk_partitions is not None:
                await self._chunk_partitions.ensure_tenant_chunk_partition(session, tenant.id)

    async def register(self, req: RegisterReq) -> AuthResultSchema:
        # 1. 解析目标工作空间（若指定新名称则创建独立租户，否则加入指定或默认空间）
        async with within_transaction(self._session_factory) as session:
            tenant, is_new_tenant = await self._resolve_or_create_tenant(session, req.tenant_id, req.tenant_name)
            existing = await self._repo.find_user_by_username(session, tenant.id, req.username)
            if existing is not None:
                raise BizError(CODE_USER_ALREADY_EXISTS)

            # 2. 创建用户记录，为新工作空间建立分片分区后签发 JWT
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
            if is_new_tenant and self._chunk_partitions is not None:
                await self._chunk_partitions.ensure_tenant_chunk_partition(session, tenant.id)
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

    async def delete_ephemeral_tenant(self, tenant_id: int) -> None:
        # 清理离线基准测试创建的临时隔离租户及下属用户（保护默认工作空间不可误删）
        if tenant_id <= 0 or tenant_id == DEFAULT_TENANT_ID:
            return
        async with within_transaction(self._session_factory) as session:
            await self._repo.delete_users_by_tenant(session, tenant_id)
            await self._repo.delete_tenant_by_id(session, tenant_id)
            if self._chunk_partitions is not None:
                await self._chunk_partitions.drop_tenant_chunk_partition(session, tenant_id)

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

    async def get_mcp_client_config(self, tenant_id: int, user_role: str) -> MCPClientConfigSchema:
        # 1. 仅租户管理员允许查看外部 MCP 客户端配置（密钥脱敏返回，显式透出部署总开关状态）
        if user_role != "admin":
            raise BizError(CODE_FORBIDDEN, "仅管理员可管理外部 MCP 客户端配置")
        policy = await self.resolve_mcp_client_policy(tenant_id)
        return _to_mcp_client_config_schema(policy, deployment_enabled=self._default_mcp_enabled)

    async def update_mcp_client_config(
        self, tenant_id: int, user_role: str, req: MCPClientConfigReq
    ) -> MCPClientConfigSchema:
        # 1. 仅租户管理员允许配置外部 MCP 客户端，且受部署级总开关与主机白名单硬约束
        if user_role != "admin":
            raise BizError(CODE_FORBIDDEN, "仅管理员可修改外部 MCP 客户端配置")
        if not self._default_mcp_enabled and (req.enabled or any(srv.enabled for srv in req.servers)):
            raise BizError(CODE_FORBIDDEN, "部署级外部 MCP 总开关（MCP_CLIENT_ENABLED）已关闭，禁止启用外部 MCP 客户端")

        # 2. 校验服务名称唯一性、URL 与部署级主机白名单；更换 URL 时禁止复用旧密钥
        async with within_transaction(self._session_factory) as session:
            tenant = await self._repo.find_tenant_by_id(session, tenant_id)
            if tenant is None:
                raise BizError(CODE_NOT_FOUND)
            merged_cfg = dict(tenant.model_config or {})
            prev_raw = merged_cfg.get("mcp_client_config")
            prev_servers: dict[str, tuple[str, str]] = {}
            if isinstance(prev_raw, dict):
                for item in prev_raw.get("servers") or []:
                    if isinstance(item, dict) and item.get("name"):
                        prev_servers[str(item["name"])] = (
                            str(item.get("url") or "").strip(),
                            str(item.get("api_key") or ""),
                        )

            seen_names: set[str] = set()
            serialized_servers: list[dict[str, Any]] = []
            for srv in req.servers:
                try:
                    clean_name = validate_mcp_server_name(srv.name)
                    clean_url = validate_mcp_server_url(srv.url, allowed_hosts=self._mcp_allowed_hosts)
                except ValueError as exc:
                    raise BizError(CODE_INVALID_PARAMS, str(exc)) from exc
                if clean_name in seen_names:
                    raise BizError(CODE_INVALID_PARAMS, f"重复的 MCP 服务名称：{clean_name}")
                seen_names.add(clean_name)

                prev_url, prev_key = prev_servers.get(clean_name, ("", ""))
                # 仅在服务 URL 未变化且留空 api_key 时沿用原密钥，更换 URL 时强制清空旧密钥防凭据外泄
                if srv.api_key.strip():
                    effective_key = srv.api_key.strip()
                elif prev_url and clean_url == prev_url:
                    effective_key = prev_key
                else:
                    effective_key = ""

                whitelist = sorted({t.strip() for t in srv.allowed_tools if t.strip()})
                approval_tools = sorted({t.strip() for t in srv.approval_tools if t.strip()})
                serialized_servers.append(
                    {
                        "name": clean_name,
                        "url": clean_url,
                        "enabled": bool(srv.enabled),
                        "api_key": effective_key,
                        "auth_header": srv.auth_header,
                        "allowed_tools": whitelist,
                        "timeout_seconds": float(srv.timeout_seconds),
                        "requires_approval": bool(srv.requires_approval),
                        "approval_tools": approval_tools,
                        "concurrent_safe": bool(srv.concurrent_safe),
                    }
                )

            merged_cfg["mcp_client_config"] = {
                "enabled": bool(req.enabled),
                "servers": serialized_servers,
            }
            await self._repo.update_tenant_model_config(session, tenant_id, merged_cfg)

        policy = await self.resolve_mcp_client_policy(tenant_id)
        return _to_mcp_client_config_schema(policy, deployment_enabled=self._default_mcp_enabled)

    async def resolve_mcp_client_policy(self, tenant_id: int) -> MCPClientPolicy:
        # 部署级总开关为硬约束：关闭时任何租户配置均不可越权启用外部 MCP 客户端
        if not self._default_mcp_enabled:
            return MCPClientPolicy(enabled=False, servers=[], allowed_hosts=list(self._mcp_allowed_hosts))

        async with self._session_factory() as session:
            tenant = await self._repo.find_tenant_by_id(session, tenant_id)
        raw_cfg = (tenant.model_config or {}).get("mcp_client_config") if tenant is not None else None
        if isinstance(raw_cfg, dict):
            servers = [_dict_to_mcp_server(item) for item in (raw_cfg.get("servers") or []) if isinstance(item, dict)]
            return MCPClientPolicy(
                enabled=bool(raw_cfg.get("enabled", False)),
                servers=[s for s in servers if s is not None],
                allowed_hosts=list(self._mcp_allowed_hosts),
            )
        return MCPClientPolicy(
            enabled=bool(self._default_mcp_servers),
            servers=list(self._default_mcp_servers),
            allowed_hosts=list(self._mcp_allowed_hosts),
        )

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
            masked[key] = _mask_secret(val)
        else:
            masked[key] = val
    return masked


def _mask_secret(val: str) -> str:
    clean = val.strip()
    if not clean:
        return ""
    return f"{clean[:4]}****{clean[-4:]}" if len(clean) > 8 else "****"


def _dict_to_mcp_server(item: dict[str, Any]) -> MCPServerConfig | None:
    name = str(item.get("name") or "").strip()
    url = str(item.get("url") or "").strip()
    if not name or not url:
        return None
    return MCPServerConfig(
        name=name,
        url=url,
        enabled=bool(item.get("enabled", False)),
        api_key=str(item.get("api_key") or "").strip(),
        auth_header=str(item.get("auth_header") or "X-API-Key").strip() or "X-API-Key",
        allowed_tools=[str(t).strip() for t in (item.get("allowed_tools") or []) if str(t).strip()],
        timeout_seconds=float(item.get("timeout_seconds", 15.0)),
        requires_approval=bool(item.get("requires_approval", True)),
        approval_tools=[str(t).strip() for t in (item.get("approval_tools") or []) if str(t).strip()],
        concurrent_safe=bool(item.get("concurrent_safe", False)),
    )


def _parse_static_mcp_servers(raw_json: str) -> list[MCPServerConfig]:
    if not raw_json or not raw_json.strip():
        return []
    try:
        parsed = json.loads(raw_json)
    except json.JSONDecodeError:
        return []
    if not isinstance(parsed, list):
        return []
    servers = [_dict_to_mcp_server(item) for item in parsed if isinstance(item, dict)]
    return [s for s in servers if s is not None]


def _to_mcp_client_config_schema(policy: MCPClientPolicy, deployment_enabled: bool) -> MCPClientConfigSchema:
    return MCPClientConfigSchema(
        deployment_enabled=deployment_enabled,
        enabled=deployment_enabled and policy.enabled,
        allowed_hosts=list(policy.allowed_hosts),
        servers=[
            MCPClientServerSchema(
                name=s.name,
                url=s.url,
                enabled=s.enabled,
                has_api_key=bool(s.api_key),
                api_key_masked=_mask_secret(s.api_key),
                auth_header=s.auth_header,
                allowed_tools=list(s.allowed_tools),
                timeout_seconds=s.timeout_seconds,
                requires_approval=s.requires_approval,
                approval_tools=list(s.approval_tools),
                concurrent_safe=s.concurrent_safe,
            )
            for s in policy.servers
        ],
    )
