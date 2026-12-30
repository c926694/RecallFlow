from datetime import datetime, timezone
from typing import Any, Protocol

from sqlalchemy import delete, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.user.models import MCPEndpoint, Tenant, User


class Repository(Protocol):
    # 按主键查询租户记录
    async def find_tenant_by_id(self, session: AsyncSession, tenant_id: int) -> Tenant | None: ...

    # 按对外短标识查询租户记录
    async def find_tenant_by_slug(self, session: AsyncSession, slug: str) -> Tenant | None: ...

    # 插入新租户记录
    async def create_tenant(self, session: AsyncSession, tenant: Tenant) -> Tenant: ...

    # 更新租户模型配置
    async def update_tenant_model_config(self, session: AsyncSession, tenant_id: int, config: dict[str, Any]) -> None: ...

    # 按主键查询用户记录
    async def find_user_by_id(self, session: AsyncSession, tenant_id: int, user_id: int) -> User | None: ...

    # 按租户与账号名查询用户记录
    async def find_user_by_username(self, session: AsyncSession, tenant_id: int, username: str) -> User | None: ...

    # 插入新用户记录
    async def create_user(self, session: AsyncSession, user: User) -> User: ...

    # 创建 MCP 端点记录
    async def create_mcp_endpoint(self, session: AsyncSession, endpoint: MCPEndpoint) -> MCPEndpoint: ...

    # 查询租户下全部 MCP 端点列表
    async def list_mcp_endpoints(self, session: AsyncSession, tenant_id: int) -> list[MCPEndpoint]: ...

    # 按主键查询单个 MCP 端点记录
    async def find_mcp_endpoint_by_id(self, session: AsyncSession, endpoint_id: int) -> MCPEndpoint | None: ...

    # 更新 MCP 端点配置
    async def update_mcp_endpoint(
        self,
        session: AsyncSession,
        tenant_id: int,
        endpoint_id: int,
        name: str,
        allowed_kb_ids: list[str],
        allowed_tools: list[str],
        rate_limit_per_minute: int,
        enabled: bool,
    ) -> int: ...

    # 更新 MCP 端点最近访问时间
    async def touch_mcp_endpoint_last_used(self, session: AsyncSession, endpoint_id: int) -> None: ...

    # 删除 MCP 端点记录
    async def delete_mcp_endpoint(self, session: AsyncSession, tenant_id: int, endpoint_id: int) -> int: ...

    # 删除指定租户下全部用户记录
    async def delete_users_by_tenant(self, session: AsyncSession, tenant_id: int) -> int: ...

    # 按主键删除租户记录
    async def delete_tenant_by_id(self, session: AsyncSession, tenant_id: int) -> int: ...


class SQLRepository:
    # 按主键查询租户记录
    async def find_tenant_by_id(self, session: AsyncSession, tenant_id: int) -> Tenant | None:
        stmt = select(Tenant).where(Tenant.id == tenant_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 按对外短标识查询租户记录
    async def find_tenant_by_slug(self, session: AsyncSession, slug: str) -> Tenant | None:
        stmt = select(Tenant).where(Tenant.slug == slug)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 插入新租户记录
    async def create_tenant(self, session: AsyncSession, tenant: Tenant) -> Tenant:
        session.add(tenant)
        await session.flush()
        return tenant

    # 更新租户模型配置
    async def update_tenant_model_config(self, session: AsyncSession, tenant_id: int, config: dict[str, Any]) -> None:
        stmt = update(Tenant).where(Tenant.id == tenant_id).values(model_config=config, updated_at=datetime.now(timezone.utc))
        await session.execute(stmt)

    # 按主键查询用户记录
    async def find_user_by_id(self, session: AsyncSession, tenant_id: int, user_id: int) -> User | None:
        stmt = select(User).where(User.tenant_id == tenant_id, User.id == user_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 按租户与账号名查询用户记录
    async def find_user_by_username(self, session: AsyncSession, tenant_id: int, username: str) -> User | None:
        stmt = select(User).where(User.tenant_id == tenant_id, User.username == username)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 插入新用户记录
    async def create_user(self, session: AsyncSession, user: User) -> User:
        session.add(user)
        await session.flush()
        return user

    # 创建 MCP 端点记录
    async def create_mcp_endpoint(self, session: AsyncSession, endpoint: MCPEndpoint) -> MCPEndpoint:
        session.add(endpoint)
        await session.flush()
        return endpoint

    # 查询租户下全部 MCP 端点列表
    async def list_mcp_endpoints(self, session: AsyncSession, tenant_id: int) -> list[MCPEndpoint]:
        stmt = select(MCPEndpoint).where(MCPEndpoint.tenant_id == tenant_id).order_by(MCPEndpoint.created_at.desc())
        return list((await session.execute(stmt)).scalars().all())

    # 按主键查询单个 MCP 端点记录
    async def find_mcp_endpoint_by_id(self, session: AsyncSession, endpoint_id: int) -> MCPEndpoint | None:
        stmt = select(MCPEndpoint).where(MCPEndpoint.id == endpoint_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 更新 MCP 端点配置
    async def update_mcp_endpoint(
        self,
        session: AsyncSession,
        tenant_id: int,
        endpoint_id: int,
        name: str,
        allowed_kb_ids: list[str],
        allowed_tools: list[str],
        rate_limit_per_minute: int,
        enabled: bool,
    ) -> int:
        stmt = (
            update(MCPEndpoint)
            .where(MCPEndpoint.tenant_id == tenant_id, MCPEndpoint.id == endpoint_id)
            .values(
                name=name,
                allowed_kb_ids=allowed_kb_ids,
                allowed_tools=allowed_tools,
                rate_limit_per_minute=rate_limit_per_minute,
                enabled=enabled,
                updated_at=datetime.now(timezone.utc),
            )
        )
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 更新 MCP 端点最近访问时间
    async def touch_mcp_endpoint_last_used(self, session: AsyncSession, endpoint_id: int) -> None:
        stmt = update(MCPEndpoint).where(MCPEndpoint.id == endpoint_id).values(last_used_at=datetime.now(timezone.utc))
        await session.execute(stmt)

    # 删除 MCP 端点记录
    async def delete_mcp_endpoint(self, session: AsyncSession, tenant_id: int, endpoint_id: int) -> int:
        stmt = delete(MCPEndpoint).where(MCPEndpoint.tenant_id == tenant_id, MCPEndpoint.id == endpoint_id)
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 删除指定租户下全部用户记录
    async def delete_users_by_tenant(self, session: AsyncSession, tenant_id: int) -> int:
        stmt = delete(User).where(User.tenant_id == tenant_id)
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 按主键删除租户记录
    async def delete_tenant_by_id(self, session: AsyncSession, tenant_id: int) -> int:
        stmt = delete(Tenant).where(Tenant.id == tenant_id)
        res = await session.execute(stmt)
        return int(res.rowcount or 0)
