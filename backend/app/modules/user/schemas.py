from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from app.common.snowflake import StrInt
from app.modules.user.models import MCPEndpoint, Tenant, User


class RegisterReq(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)
    tenant_id: str = ""
    tenant_name: str = ""


class LoginReq(BaseModel):
    username: str = Field(min_length=1)
    password: str = Field(min_length=1)
    tenant_id: str = ""


class TenantSchema(BaseModel):
    id: StrInt
    slug: str
    name: str


class UserSchema(BaseModel):
    id: StrInt
    username: str
    tenant_id: StrInt
    role: str


class AuthResultSchema(BaseModel):
    token: str
    user: UserSchema
    tenant: TenantSchema


class MeSchema(BaseModel):
    user: UserSchema
    tenant: TenantSchema


class RuntimeStatusSchema(BaseModel):
    chat_configured: bool
    chat_source: str
    chat_model: str
    chat_base_url: str
    embedding_mode: str
    embedding_model: str
    rerank_configured: bool
    rerank_source: str
    vlm_configured: bool
    web_search_configured: bool


class MCPEndpointReq(BaseModel):
    name: str = Field(min_length=1)
    allowed_kb_ids: list[StrInt] = Field(default_factory=list)
    allowed_tools: list[str] = Field(default_factory=lambda: ["search_knowledge", "list_documents", "read_document"])
    rate_limit_per_minute: int = Field(default=60, ge=1, le=6000)
    enabled: bool = True


class MCPEndpointSchema(BaseModel):
    id: StrInt
    name: str
    api_key_prefix: str
    allowed_kb_ids: list[str]
    allowed_tools: list[str]
    rate_limit_per_minute: int
    enabled: bool
    last_used_at: datetime | None = None


class MCPEndpointCreatedSchema(MCPEndpointSchema):
    api_key: str


class MCPClientServerReq(BaseModel):
    name: str = Field(min_length=1, max_length=32)
    url: str = Field(min_length=1)
    enabled: bool = False
    api_key: str = ""
    auth_header: Literal["X-API-Key", "Authorization"] = "X-API-Key"
    allowed_tools: list[str] = Field(default_factory=list)
    timeout_seconds: float = Field(default=15.0, ge=1.0, le=60.0)
    requires_approval: bool = True
    approval_tools: list[str] = Field(default_factory=list)
    concurrent_safe: bool = False


class MCPClientConfigReq(BaseModel):
    enabled: bool = False
    servers: list[MCPClientServerReq] = Field(default_factory=list)


class MCPClientServerSchema(BaseModel):
    name: str
    url: str
    enabled: bool
    has_api_key: bool
    api_key_masked: str
    auth_header: str
    allowed_tools: list[str]
    timeout_seconds: float
    requires_approval: bool
    approval_tools: list[str]
    concurrent_safe: bool


class MCPClientConfigSchema(BaseModel):
    deployment_enabled: bool
    enabled: bool
    allowed_hosts: list[str]
    servers: list[MCPClientServerSchema]


def to_tenant_schema(tenant: Tenant) -> TenantSchema:
    return TenantSchema(id=tenant.id, slug=tenant.slug, name=tenant.name)


def to_user_schema(user: User) -> UserSchema:
    return UserSchema(id=user.id, username=user.username, tenant_id=user.tenant_id, role=user.role)


def to_mcp_endpoint_schema(ep: MCPEndpoint) -> MCPEndpointSchema:
    return MCPEndpointSchema(
        id=ep.id,
        name=ep.name,
        api_key_prefix=ep.api_key_prefix,
        allowed_kb_ids=[str(x) for x in (ep.allowed_kb_ids or [])],
        allowed_tools=list(ep.allowed_tools or []),
        rate_limit_per_minute=ep.rate_limit_per_minute,
        enabled=ep.enabled,
        last_used_at=ep.last_used_at,
    )
