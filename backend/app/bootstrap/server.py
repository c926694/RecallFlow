from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response as RawResponse
from sqlalchemy import text

from app.bootstrap.dependencies import AppContainer
from app.bootstrap.lifespan import make_lifespan
from app.config import Settings
from app.core.agent.mcp.server import MCPToolSpec, StreamableMCPServer
from app.core.rag.types import SearchMode, SearchRequest
from app.infra.redis.ratelimit import allow as redis_allow
from app.modules.chat.router import router as chat_router
from app.modules.eval.router import router as eval_router
from app.modules.knowledge.router import router as knowledge_router
from app.modules.user.router import router as user_router
from app.transport.http.middleware.cors import register_cors
from app.transport.http.middleware.trace import TraceMiddleware
from app.transport.http.response import register_exception_handlers


def create_app(settings_override: Settings | None = None) -> FastAPI:
    app = FastAPI(title="RecallFlow API", version="1.0.0", lifespan=make_lifespan(settings_override))

    # 1. 注册全局中间件与统一异常处理器
    app.add_middleware(TraceMiddleware)
    register_cors(app)
    register_exception_handlers(app)

    # 2. 健康检查端点（校验 PostgreSQL 与 Redis 连通性）
    @app.get("/healthz")
    async def healthz(request: Request) -> JSONResponse:
        container: AppContainer = request.app.state.container
        try:
            async with container.session_factory() as session:
                await session.execute(text("SELECT 1"))
            await container.redis.ping()
        except Exception:
            return JSONResponse(status_code=503, content={"code": 10500, "data": None, "msg": "基础服务暂不可用"})
        return JSONResponse(status_code=200, content={"code": 0, "data": {"status": "ok"}, "msg": "ok"})

    # 3. 挂载内置 Streamable HTTP MCP 协议端点 /mcp/{endpoint_id}
    @app.post("/mcp/{endpoint_id}")
    async def mcp_streamable_http(endpoint_id: int, request: Request) -> RawResponse:
        container: AppContainer = request.app.state.container
        api_key = request.headers.get("X-API-Key", "").strip()
        auth_header = request.headers.get("Authorization", "").strip()
        if auth_header.lower().startswith("bearer "):
            api_key = auth_header[7:].strip()
        if not api_key:
            return JSONResponse(status_code=401, content={"error": "需要 MCP API Key"})

        ep = await container.user_service.verify_mcp_endpoint(endpoint_id, api_key)
        if ep is None:
            return JSONResponse(status_code=401, content={"error": "MCP API Key 无效或端点未启用"})

        allowed, _ = await redis_allow(container.redis, f"mcp:{ep.id}", ep.rate_limit_per_minute, 60)
        if not allowed:
            return JSONResponse(status_code=429, content={"error": "MCP 端点已超过每分钟调用次数上限"})

        payload = await request.json()
        allowed_kb_ids = [int(x) for x in (ep.allowed_kb_ids or []) if str(x).isdigit()]
        mcp_srv = _build_mcp_server(container, ep.tenant_id, ep.owner_user_id, allowed_kb_ids)
        result = await mcp_srv.handle_rpc(payload, allowed_tools=set(ep.allowed_tools or []))
        if result is None:
            return RawResponse(status_code=202)
        return JSONResponse(status_code=200, content=result)

    # 4. 统一挂载 /api/v1 业务路由
    app.include_router(user_router, prefix="/api/v1")
    app.include_router(knowledge_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")
    app.include_router(eval_router, prefix="/api/v1")
    return app


def _build_mcp_server(container: AppContainer, tenant_id: int, owner_user_id: int, allowed_kb_ids: list[int]) -> StreamableMCPServer:
    srv = StreamableMCPServer(server_name="RecallFlow", server_version="1.0.0")
    allowed_set = set(allowed_kb_ids)

    def _resolve_kbs(raw: list[Any] | None) -> list[int]:
        if not raw:
            return allowed_kb_ids
        req_ids = [int(x) for x in raw if str(x).isdigit()]
        if any(kid not in allowed_set for kid in req_ids):
            raise PermissionError("无权限访问请求中的知识库")
        return req_ids

    async def _search(args: dict[str, Any]) -> dict[str, Any]:
        kbs = _resolve_kbs(args.get("kb_ids"))
        if not kbs:
            return {"contexts": [], "citations": []}
        res = await container.knowledge_service.search_knowledge_bases(
            tenant_id=tenant_id,
            user_id=owner_user_id,
            kb_ids=kbs,
            req=SearchRequest(
                query=str(args["query"]),
                mode=SearchMode(str(args.get("mode") or "hybrid")),
                top_k=int(args.get("top_k") or 0),
                include_wiki=bool(args.get("include_wiki", True)),
                expand_wiki_links=bool(args.get("expand_wiki_links", True)),
            ),
        )
        return {
            "contexts": [b.to_dict() for b in res.contexts],
            "citations": [c.to_dict() for c in res.citations],
        }

    async def _list_docs(args: dict[str, Any]) -> dict[str, Any]:
        kbs = _resolve_kbs(args.get("kb_ids"))
        if not kbs:
            return {"documents": []}
        docs = await container.knowledge_service.list_ready_documents(tenant_id, kbs, keyword=str(args.get("query") or ""))
        return {
            "documents": [
                {
                    "id": str(d.id),
                    "kb_id": str(d.kb_id),
                    "filename": d.filename,
                    "file_ext": d.file_ext,
                    "page_count": d.page_count,
                    "summary": d.summary,
                    "outline": d.outline,
                }
                for d in docs
            ]
        }

    async def _read_doc(args: dict[str, Any]) -> dict[str, Any]:
        doc_id = int(args["doc_id"])
        doc, chunks = await container.knowledge_service.read_document_sections(
            tenant_id=tenant_id,
            doc_id=doc_id,
            start_page=int(args.get("start_page") or 1),
            end_page=int(args.get("end_page") or 0),
            heading_filter=str(args.get("heading_path") or ""),
        )
        if doc is None or doc.kb_id not in allowed_set or doc.status != "ready":
            raise PermissionError("文档不存在或无权限读取")
        return {
            "doc_id": str(doc.id),
            "filename": doc.filename,
            "sections": [
                {"chunk_id": str(c.id), "page_num": c.page_num, "heading_path": c.heading_path, "content": c.content}
                for c in chunks
            ],
        }

    srv.register_tool(
        MCPToolSpec(
            name="search_knowledge",
            description="在授权知识库执行混合检索并返回带引用的父块上下文",
            input_schema={
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "kb_ids": {"type": "array", "items": {"type": "string"}},
                    "mode": {"type": "string", "enum": ["hybrid", "semantic", "keyword"]},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 100},
                },
                "required": ["query"],
            },
            handler=_search,
        )
    )
    srv.register_tool(
        MCPToolSpec(
            name="list_documents",
            description="列出授权知识库内已就绪文档的 L0 摘要与 L1 目录大纲",
            input_schema={
                "type": "object",
                "properties": {"kb_ids": {"type": "array", "items": {"type": "string"}}, "query": {"type": "string"}},
            },
            handler=_list_docs,
        )
    )
    srv.register_tool(
        MCPToolSpec(
            name="read_document",
            description="按页码或章节路径读取文档 L2 正文",
            input_schema={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string"},
                    "start_page": {"type": "integer", "minimum": 1},
                    "end_page": {"type": "integer", "minimum": 1},
                    "heading_path": {"type": "string"},
                },
                "required": ["doc_id"],
            },
            handler=_read_doc,
        )
    )
    return srv
