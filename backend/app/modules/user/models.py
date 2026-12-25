from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, Boolean, DateTime, Integer, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.db.session import Base


class Tenant(Base):
    __tablename__ = "tenants"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="租户唯一标识")
    slug: Mapped[str] = mapped_column(Text, nullable=False, unique=True, comment="租户对外短标识，默认工作空间使用 default")
    name: Mapped[str] = mapped_column(Text, nullable=False, comment="工作空间显示名称")
    model_config: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="租户级外部模型与搜索服务配置")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="用户唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    username: Mapped[str] = mapped_column(Text, nullable=False, comment="同租户内唯一登录账号")
    password_hash: Mapped[str] = mapped_column(Text, nullable=False, comment="bcrypt 加密密码哈希")
    role: Mapped[str] = mapped_column(Text, nullable=False, default="member", comment="租户内角色：admin 或 member")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="注册时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class MCPEndpoint(Base):
    __tablename__ = "mcp_endpoints"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="MCP 端点唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    owner_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    name: Mapped[str] = mapped_column(Text, nullable=False, comment="端点显示名称")
    api_key_hash: Mapped[str] = mapped_column(Text, nullable=False, comment="API Key 的 SHA256 哈希值")
    api_key_prefix: Mapped[str] = mapped_column(Text, nullable=False, comment="API Key 脱敏前缀")
    allowed_kb_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list, comment="授权访问的知识库标识数组")
    allowed_tools: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list, comment="允许调用的工具名称白名单")
    rate_limit_per_minute: Mapped[int] = mapped_column(Integer, nullable=False, default=60, comment="每分钟请求上限")
    enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, comment="是否启用该端点")
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, comment="最近一次调用时间")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")
