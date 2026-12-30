from fastapi import APIRouter, Depends

from app.bootstrap.dependencies import CurrentAuth, get_current_auth, get_user_service
from app.modules.user.schemas import (
    AuthResultSchema,
    LoginReq,
    MCPClientConfigReq,
    MCPClientConfigSchema,
    MCPEndpointCreatedSchema,
    MCPEndpointReq,
    MCPEndpointSchema,
    MeSchema,
    RegisterReq,
    RuntimeStatusSchema,
)
from app.modules.user.service import UserService
from app.transport.http.response import Response, ok

router = APIRouter(tags=["user"])
auth_public = APIRouter(prefix="/auth")
auth_private = APIRouter(prefix="/auth", dependencies=[Depends(get_current_auth)])
tenant_router = APIRouter(prefix="/tenant", dependencies=[Depends(get_current_auth)])
mcp_router = APIRouter(prefix="/mcp/endpoints", dependencies=[Depends(get_current_auth)])
mcp_client_router = APIRouter(prefix="/mcp/clients", dependencies=[Depends(get_current_auth)])


# 用户注册接口：创建账号或独立工作空间并返回访问令牌
@auth_public.post("/register")
async def register(req: RegisterReq, svc: UserService = Depends(get_user_service)) -> Response[AuthResultSchema]:
    return ok(await svc.register(req))


# 用户登录接口：验证账号密码并签发 JWT 令牌
@auth_public.post("/login")
async def login(req: LoginReq, svc: UserService = Depends(get_user_service)) -> Response[AuthResultSchema]:
    return ok(await svc.login(req))


# 获取当前登录用户与所属工作空间信息接口
@auth_private.get("/me")
async def me(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[MeSchema]:
    return ok(await svc.get_me(auth.tenant_id, auth.user_id))


# 获取当前租户外部模型配置接口（密钥脱敏返回）
@tenant_router.get("/settings")
async def get_tenant_settings(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[dict[str, str]]:
    return ok(await svc.get_tenant_settings(auth.tenant_id))


# 更新当前租户外部模型与搜索服务配置接口
@tenant_router.put("/settings")
async def update_tenant_settings(
    req: dict[str, str],
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[dict[str, str]]:
    return ok(await svc.update_tenant_settings(auth.tenant_id, req))


# 获取当前租户实际生效的模型运行时状态接口
@tenant_router.get("/runtime-status")
async def get_runtime_status(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[RuntimeStatusSchema]:
    return ok(await svc.get_runtime_status(auth.tenant_id))


# 创建内置 MCP Server 端点接口（返回一次性明文 API Key）
@mcp_router.post("")
async def create_mcp_endpoint(
    req: MCPEndpointReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[MCPEndpointCreatedSchema]:
    return ok(await svc.create_mcp_endpoint(auth.tenant_id, auth.user_id, req))


# 列出当前租户已配置的 MCP 端点接口
@mcp_router.get("")
async def list_mcp_endpoints(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[list[MCPEndpointSchema]]:
    return ok(await svc.list_mcp_endpoints(auth.tenant_id))


# 更新 MCP 端点授权知识库、工具白名单与限流配置接口
@mcp_router.put("/{endpoint_id}")
async def update_mcp_endpoint(
    endpoint_id: int,
    req: MCPEndpointReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[MCPEndpointSchema]:
    return ok(await svc.update_mcp_endpoint(auth.tenant_id, endpoint_id, req))


# 删除指定 MCP 端点接口
@mcp_router.delete("/{endpoint_id}")
async def delete_mcp_endpoint(
    endpoint_id: int,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[None]:
    await svc.delete_mcp_endpoint(auth.tenant_id, endpoint_id)
    return ok(None)


# 获取当前租户外部 Streamable HTTP MCP 客户端配置接口（仅管理员，密钥脱敏）
@mcp_client_router.get("")
async def get_mcp_client_config(
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[MCPClientConfigSchema]:
    return ok(await svc.get_mcp_client_config(auth.tenant_id, auth.role))


# 更新当前租户外部 Streamable HTTP MCP 客户端白名单、超时与审批配置接口（仅管理员）
@mcp_client_router.put("")
async def update_mcp_client_config(
    req: MCPClientConfigReq,
    auth: CurrentAuth = Depends(get_current_auth),
    svc: UserService = Depends(get_user_service),
) -> Response[MCPClientConfigSchema]:
    return ok(await svc.update_mcp_client_config(auth.tenant_id, auth.role, req))


router.include_router(auth_public)
router.include_router(auth_private)
router.include_router(tenant_router)
router.include_router(mcp_router)
router.include_router(mcp_client_router)
