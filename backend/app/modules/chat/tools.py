import json
from typing import Any

from app.common.text import truncate_chars
from app.core.agent.collaboration.runtime import ChildExecutor, CollabScope, CollaborationRuntime
from app.core.agent.collaboration.tool import register_collaboration_tools
from app.core.agent.sandbox.manager import SandboxManager, SandboxScope
from app.core.agent.sandbox.tool import register_sandbox_tools
from app.core.agent.tool.base import FunctionTool, ToolResult
from app.core.agent.tool.registry import ToolRegistry
from app.core.agent.types import Citation
from app.core.rag.table_analyzer import analyze_table_bytes
from app.core.rag.types import SearchMode, SearchRequest
from app.infra.llm.web_search import WebSearchClient
from app.modules.chat.memory_service import MemoryService
from app.modules.chat.schemas import MemoryReq
from app.modules.knowledge.schemas import WikiIssueCreateReq
from app.modules.knowledge.service import KnowledgeService
from app.modules.knowledge.wiki_service import WikiService


def build_agent_tools(
    tenant_id: int,
    user_id: int,
    session_id: int,
    kb_map: dict[int, str],
    knowledge: KnowledgeService,
    wiki: WikiService,
    memories: MemoryService,
    web_search: WebSearchClient,
    sandbox: SandboxManager,
    collab: CollaborationRuntime,
    recent_history: list[str],
    enable_web_search: bool = False,
    enable_sandbox: bool = True,
    enable_collaboration: bool = False,
    collab_scope: CollabScope | None = None,
    child_executor: ChildExecutor | None = None,
    is_child: bool = False,
    child_name: str = "",
) -> ToolRegistry:
    registry = ToolRegistry()
    allowed_kb_ids = list(kb_map.keys())

    def _restrict_kbs(raw_ids: list[Any] | None) -> list[int]:
        if not raw_ids:
            return allowed_kb_ids
        parsed = [int(x) for x in raw_ids if str(x).isdigit()]
        for kid in parsed:
            if kid not in kb_map:
                raise ValueError(f"知识库 {kid} 不在当前会话授权范围内")
        return parsed

    # 1. L2 混合检索工具（集成文档与 Wiki 检索、同库一跳双链扩展、去重融合与多子查询并发召回）
    async def _search_knowledge(args: dict[str, Any]) -> ToolResult:
        target_kbs = _restrict_kbs(args.get("kb_ids"))
        if not target_kbs:
            return ToolResult(
                success=True,
                output="当前会话未绑定授权知识库，无法执行知识检索。",
                data={"citations": [], "retry_recommended": False, "retrieval_trace": {}},
            )
        mode = SearchMode(str(args.get("mode") or "hybrid"))
        top_k = int(args.get("top_k") or 0)
        sub_queries = [str(q).strip() for q in (args.get("queries") or []) if str(q).strip()]
        include_wiki = bool(args.get("include_wiki", True))
        expand_wiki_links = bool(args.get("expand_wiki_links", True))
        res = await knowledge.search_knowledge_bases(
            tenant_id=tenant_id,
            user_id=user_id,
            kb_ids=target_kbs,
            req=SearchRequest(
                query=str(args["query"]),
                mode=mode,
                top_k=top_k,
                history=recent_history,
                sub_queries=sub_queries,
                enable_rewrite=bool(args.get("enable_rewrite", False)),
                include_wiki=include_wiki,
                expand_wiki_links=expand_wiki_links,
            ),
        )
        lines: list[str] = []
        best_score = 0.0
        for block in res.contexts:
            c = block.citation
            best_score = max(best_score, c.score)
            if c.source_type == "wiki":
                ver_note = f", v{c.wiki_version}" if c.wiki_version else ""
                dir_note = f"/{c.link_direction}" if c.link_direction else ""
                link_note = f", 双链扩展自 [[{c.linked_from_slug}]]{dir_note}" if c.linked_from_slug else ""
                header = f"[{c.index}] {c.kb_name} | {c.doc_name} | {c.heading_path} (slug={c.wiki_slug}{ver_note}{link_note})"
            else:
                header = f"[{c.index}] {c.kb_name} | {c.doc_name} | 第 {c.page_num} 页 | {c.heading_path}"
            lines.append(f"{header}\n{truncate_chars(block.content, 1800)}")
        retry_recommended = len(res.citations) == 0 or best_score < 0.25
        if retry_recommended:
            lines.append("未检索到高置信度证据，建议改写查询词或先调用 list_documents 与 get_document_outline 定位文档章节。")
        return ToolResult(
            success=True,
            output="\n\n".join(lines).strip(),
            data={
                "citations": res.citations,
                "retry_recommended": retry_recommended,
                "retrieval_trace": res.trace.to_dict(),
            },
        )

    # 2. L0 文档目录与摘要工具
    async def _list_documents(args: dict[str, Any]) -> ToolResult:
        target_kbs = _restrict_kbs(args.get("kb_ids"))
        if not target_kbs:
            return ToolResult(success=True, output="当前会话未绑定授权知识库。", data={"documents": []})
        docs = await knowledge.list_ready_documents(tenant_id, target_kbs, keyword=str(args.get("keyword") or ""))
        if not docs:
            return ToolResult(success=True, output="授权知识库内暂无已就绪文档。", data={"documents": []})
        lines = [
            f"{d.filename} | doc_id={d.id} | {d.file_ext} | {d.page_count} 页 | L0摘要：{truncate_chars(d.summary, 180)}"
            for d in docs
        ]
        return ToolResult(
            success=True,
            output="\n".join(lines),
            data={
                "documents": [
                    {
                        "doc_id": str(d.id),
                        "kb_id": str(d.kb_id),
                        "filename": d.filename,
                        "page_count": d.page_count,
                        "summary": d.summary,
                    }
                    for d in docs
                ]
            },
        )

    # 3. L1 章节目录大纲工具
    async def _get_document_outline(args: dict[str, Any]) -> ToolResult:
        doc_id = int(args["doc_id"])
        doc, _ = await knowledge.read_document_sections(tenant_id, doc_id, start_page=1, end_page=1)
        if doc is None or doc.kb_id not in kb_map or doc.status != "ready":
            raise ValueError("文档不存在或不在授权知识库范围内")
        outline = doc.outline or []
        if not outline:
            return ToolResult(success=True, output=f"{doc.filename}（共 {doc.page_count} 页）暂无显式章节标题，可直接按页码调用 read_document。")
        lines = [f"文档：{doc.filename}（共 {doc.page_count} 页）\nL0摘要：{doc.summary}\nL1章节目录："]
        for node in outline:
            lines.append(
                f"- {node.get('heading_path', '')}（第 {node.get('start_page', 1)}-{node.get('end_page', 1)} 页，"
                f"{node.get('chunk_count', 0)} 个父分片，约 {node.get('token_count', 0)} tokens）"
            )
        return ToolResult(success=True, output="\n".join(lines), data={"doc_id": str(doc.id), "outline": outline})

    # 4. L2 按页码或章节路径定向读取文档正文工具
    async def _read_document(args: dict[str, Any]) -> ToolResult:
        doc_id = int(args["doc_id"])
        start_page = int(args.get("start_page") or 1)
        end_page = int(args.get("end_page") or 0)
        heading_filter = str(args.get("heading_path") or "")
        doc, chunks = await knowledge.read_document_sections(
            tenant_id, doc_id, start_page=start_page, end_page=end_page, heading_filter=heading_filter
        )
        if doc is None or doc.kb_id not in kb_map or doc.status != "ready":
            raise ValueError("文档不存在或尚未就绪")
        if not chunks:
            return ToolResult(success=True, output="指定页码或章节范围内没有正文内容。")
        lines: list[str] = []
        citations: list[Citation] = []
        for idx, ch in enumerate(chunks, start=1):
            citations.append(
                Citation(
                    index=idx,
                    kb_id=doc.kb_id,
                    kb_name=kb_map[doc.kb_id],
                    doc_id=doc.id,
                    doc_name=doc.filename,
                    chunk_id=ch.id,
                    page_num=ch.page_num,
                    heading_path=ch.heading_path,
                    start_offset=ch.start_offset,
                    end_offset=ch.end_offset,
                    snippet=truncate_chars(ch.content, 320),
                    score=1.0,
                )
            )
            header = f"[{idx}] {doc.filename} | 第 {ch.page_num} 页 | {ch.heading_path}".strip(" |")
            lines.append(f"{header}\n{ch.content}")
        return ToolResult(success=True, output="\n\n".join(lines), data={"citations": citations})

    # 5. CSV / Excel 只读 SQLite 聚合统计工具
    async def _analyze_table(args: dict[str, Any]) -> ToolResult:
        doc_id = int(args["doc_id"])
        action = str(args["action"])
        sql = str(args.get("sql") or "")
        doc, raw_bytes = await knowledge.download_document_bytes(tenant_id, doc_id)
        if doc is None or doc.kb_id not in kb_map or doc.status != "ready":
            raise ValueError("表格文档不存在或不在授权范围内")
        result = await analyze_table_bytes(doc.file_ext, raw_bytes, action=action, sql=sql)
        cit = Citation(
            index=1,
            kb_id=doc.kb_id,
            kb_name=kb_map[doc.kb_id],
            doc_id=doc.id,
            doc_name=doc.filename,
            snippet=str(result.get("snippet", "")),
            score=1.0,
        )
        output = f"[1] {doc.filename} (table_name=dataset)\n{json.dumps(result, ensure_ascii=False)}"
        return ToolResult(success=True, output=output, data={**result, "citations": [cit]})

    # 6. 联网搜索工具
    async def _web_search(args: dict[str, Any]) -> ToolResult:
        items = await web_search.search(str(args["query"]), top_k=int(args.get("top_k") or 5))
        if not items:
            return ToolResult(success=True, output="未检索到公开网页结果。", data={"results": []})
        lines = [f"{i}. {item.title}\n{item.url}\n{item.snippet}" for i, item in enumerate(items, start=1)]
        return ToolResult(
            success=True,
            output="\n\n".join(lines),
            data={"results": [{"title": i.title, "url": i.url, "snippet": i.snippet} for i in items]},
        )

    # 7. 长期记忆检索工具
    async def _memory_search(args: dict[str, Any]) -> ToolResult:
        items = await memories.search_active(tenant_id, user_id, str(args["query"]), top_k=int(args.get("top_k") or 5))
        if not items:
            return ToolResult(success=True, output="未找到相关的已确认长期记忆。", data={"memories": []})
        lines = [f"[{m.category}] {m.topic}：{m.content}" for m in items]
        return ToolResult(
            success=True,
            output="\n".join(lines),
            data={"memories": [{"id": str(m.id), "category": m.category, "topic": m.topic, "content": m.content} for m in items]},
        )

    # 8. 需 HITL 人工审批的高风险修改工具
    async def _update_chunk(args: dict[str, Any]) -> ToolResult:
        updated = await knowledge.update_chunk(tenant_id, user_id, int(args["chunk_id"]), str(args["content"]))
        return ToolResult(success=True, output="已修正文档分片并同步更新向量与全文索引。", data={"chunk_id": str(updated.id)})

    async def _save_memory(args: dict[str, Any]) -> ToolResult:
        cat = str(args.get("category") or "fact")
        content = str(args["content"]).strip()
        topic = str(args.get("topic") or content[:20]).strip()
        saved = await memories.create_memory(
            tenant_id, user_id, MemoryReq(category=cat, topic=topic, content=content), source_session_id=session_id
        )
        return ToolResult(success=True, output=f"已保存长期记忆：{saved.topic}。", data={"memory_id": str(saved.id)})

    registry.register(
        FunctionTool(
            name="search_knowledge",
            description="在授权知识库执行文档与 Wiki 融合检索（含同库一跳双链扩展、RRF 与重排），返回带 [1][2] 编号的可追溯证据；支持 queries 传入多条子查询一次并发召回",
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "minLength": 1},
                    "queries": {"type": "array", "items": {"type": "string"}},
                    "mode": {"type": "string", "enum": ["hybrid", "semantic", "keyword"]},
                    "kb_ids": {"type": "array", "items": {"type": "string"}},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 30},
                    "enable_rewrite": {"type": "boolean"},
                    "include_wiki": {"type": "boolean"},
                    "expand_wiki_links": {"type": "boolean"},
                },
                "required": ["query"],
            },
            handler=_search_knowledge,
            concurrent_safe=True,
        )
    )
    registry.register(
        FunctionTool(
            name="list_documents",
            description="列出授权知识库中已就绪文档及其 L0 摘要与页数",
            parameters={
                "type": "object",
                "properties": {"keyword": {"type": "string"}, "kb_ids": {"type": "array", "items": {"type": "string"}}},
            },
            handler=_list_documents,
            concurrent_safe=True,
        )
    )
    registry.register(
        FunctionTool(
            name="get_document_outline",
            description="读取指定文档的 L1 章节目录大纲与每章页码范围，适合长文档渐进式定位",
            parameters={"type": "object", "properties": {"doc_id": {"type": "string", "minLength": 1}}, "required": ["doc_id"]},
            handler=_get_document_outline,
            concurrent_safe=True,
        )
    )
    registry.register(
        FunctionTool(
            name="read_document",
            description="按文档标识及可选页码区间或章节标题读取 L2 连续原文",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "minLength": 1},
                    "start_page": {"type": "integer", "minimum": 1},
                    "end_page": {"type": "integer", "minimum": 1},
                    "heading_path": {"type": "string"},
                },
                "required": ["doc_id"],
            },
            handler=_read_document,
            concurrent_safe=True,
        )
    )
    registry.register(
        FunctionTool(
            name="analyze_table",
            description="针对 CSV/XLSX 文档查看表结构（表名固定为 dataset）或执行只读 SELECT 聚合统计 SQL",
            parameters={
                "type": "object",
                "properties": {
                    "doc_id": {"type": "string", "minLength": 1},
                    "action": {"type": "string", "enum": ["schema", "query"]},
                    "sql": {"type": "string"},
                },
                "required": ["doc_id", "action"],
            },
            handler=_analyze_table,
            concurrent_safe=True,
        )
    )
    if enable_web_search:
        registry.register(
            FunctionTool(
                name="web_search",
                description="检索公开互联网网页并返回标题、链接与摘要",
                parameters={
                    "type": "object",
                    "properties": {"query": {"type": "string", "minLength": 1}, "top_k": {"type": "integer", "minimum": 1, "maximum": 10}},
                    "required": ["query"],
                },
                handler=_web_search,
                concurrent_safe=True,
            )
        )
    registry.register(
        FunctionTool(
            name="memory_search",
            description="检索当前用户的跨会话有效长期记忆",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "minLength": 1}, "top_k": {"type": "integer", "minimum": 1, "maximum": 20}},
                "required": ["query"],
            },
            handler=_memory_search,
            concurrent_safe=True,
        )
    )
    registry.register(
        FunctionTool(
            name="update_chunk_content",
            description="经人工确认后在线修正知识库文档分片内容并重建索引",
            parameters={
                "type": "object",
                "properties": {"chunk_id": {"type": "string", "minLength": 1}, "content": {"type": "string", "minLength": 1}},
                "required": ["chunk_id", "content"],
            },
            handler=_update_chunk,
            concurrent_safe=False,
            requires_approval=True,
            approval_reason="该操作将直接修改知识库文档分片并更新检索索引，请确认修改内容。",
        )
    )
    registry.register(
        FunctionTool(
            name="save_memory",
            description="经人工确认后将用户明确陈述的长期信息写入跨会话记忆库",
            parameters={
                "type": "object",
                "properties": {
                    "content": {"type": "string", "minLength": 1},
                    "category": {"type": "string", "enum": ["preference", "fact", "profile", "habit"]},
                    "topic": {"type": "string"},
                },
                "required": ["content"],
            },
            handler=_save_memory,
            concurrent_safe=False,
            requires_approval=True,
            approval_reason="该操作将向您的跨会话长期记忆库写入新条目，请确认内容无误。",
        )
    )

    # 9. 注册 Wiki 协同工具（全工具强制校验会话授权 kb_map，检索/读取工具默认仅返回已发布页面并附带溯源引用）
    if allowed_kb_ids:
        default_kb = allowed_kb_ids[0]

        def _resolve_wiki_kb(raw_kb_id: Any) -> int:
            if raw_kb_id is None or str(raw_kb_id).strip() == "":
                return default_kb
            raw_str = str(raw_kb_id).strip()
            if not raw_str.isdigit():
                raise ValueError(f"知识库标识 {raw_kb_id} 格式无效")
            kid = int(raw_str)
            if kid not in kb_map:
                raise ValueError(f"知识库 {kid} 不在当前会话授权范围内")
            return kid

        async def _wiki_list(args: dict[str, Any]) -> ToolResult:
            kid = _resolve_wiki_kb(args.get("kb_id"))
            pages = await wiki.list_pages(tenant_id, user_id, kid, query=str(args.get("query") or ""))
            published_pages = [p for p in pages if p.status == "published"]
            text = "\n".join(f"{p.slug} | {p.title} | v{p.version} | {p.folder_path}" for p in published_pages)
            return ToolResult(success=True, output=text or "该知识库暂无已发布 Wiki 页面。")

        async def _wiki_read(args: dict[str, Any]) -> ToolResult:
            kid = _resolve_wiki_kb(args.get("kb_id"))
            detail = await wiki.get_page_detail(tenant_id, user_id, kid, str(args["slug"]))
            p = detail["page"]
            if p.get("status") != "published":
                raise ValueError("该 Wiki 页面尚未发布，不可用于问答引用")
            folder = str(p.get("folder_path") or "").strip("/")
            heading = f"wiki/{folder}/{p['slug']}" if folder else f"wiki/{p['slug']}"
            body = str(p.get("content") or "")
            cit = Citation(
                index=1,
                kb_id=kid,
                kb_name=kb_map[kid],
                doc_id=int(p["id"]),
                doc_name=f"Wiki: {p['title']}",
                heading_path=heading,
                start_offset=0,
                end_offset=len(body),
                snippet=truncate_chars(body or str(p["title"]), 320),
                score=1.0,
                source_type="wiki",
                wiki_slug=str(p["slug"]),
                wiki_version=int(p.get("version") or 1),
                source_doc_ids=[str(x) for x in (p.get("source_doc_ids") or [])],
            )
            return ToolResult(
                success=True,
                output=f"[1] {kb_map[kid]} | Wiki: {p['title']} | {heading} (slug={p['slug']}, v{p['version']})\n\n{body}",
                data={"citations": [cit]},
            )

        async def _wiki_write(args: dict[str, Any]) -> ToolResult:
            kid = _resolve_wiki_kb(args.get("kb_id"))
            saved = await wiki.write_page_upsert(
                tenant_id, user_id, kid, str(args["slug"]), str(args["title"]), str(args["content"]), str(args.get("change_summary") or "")
            )
            return ToolResult(success=True, output=f"已保存 Wiki 页面 {saved.slug}（v{saved.version}）。")

        async def _wiki_replace(args: dict[str, Any]) -> ToolResult:
            kid = _resolve_wiki_kb(args.get("kb_id"))
            saved = await wiki.replace_text(
                tenant_id, user_id, kid, str(args["slug"]), str(args["old_text"]), str(args["new_text"]), int(args["expected_version"])
            )
            return ToolResult(success=True, output=f"已替换 Wiki 页面 {saved.slug} 正文并升至 v{saved.version}。")

        async def _wiki_flag(args: dict[str, Any]) -> ToolResult:
            kid = _resolve_wiki_kb(args.get("kb_id"))
            issue = await wiki.create_issue(
                tenant_id,
                user_id,
                kid,
                WikiIssueCreateReq(
                    page_slug=str(args.get("page_slug") or ""),
                    issue_type=str(args.get("issue_type") or "todo"),
                    severity=str(args.get("severity") or "medium"),
                    title=str(args["title"]),
                    description=str(args.get("description") or ""),
                ),
            )
            return ToolResult(success=True, output=f"已创建 Wiki 协同问题单：{issue.title}。")

        registry.register(FunctionTool(name="wiki_list_pages", description="列出知识库 Wiki 页面目录", parameters={"type": "object", "properties": {"kb_id": {"type": "string"}, "query": {"type": "string"}}}, handler=_wiki_list))
        registry.register(FunctionTool(name="wiki_read_page", description="读取指定 Wiki 页面正文与版本号", parameters={"type": "object", "properties": {"kb_id": {"type": "string"}, "slug": {"type": "string", "minLength": 1}}, "required": ["slug"]}, handler=_wiki_read))
        registry.register(FunctionTool(name="wiki_write_page", description="创建或更新 Wiki 协同页面", parameters={"type": "object", "properties": {"kb_id": {"type": "string"}, "slug": {"type": "string"}, "title": {"type": "string"}, "content": {"type": "string"}, "change_summary": {"type": "string"}}, "required": ["slug", "title", "content"]}, handler=_wiki_write, concurrent_safe=False))
        registry.register(FunctionTool(name="wiki_replace_text", description="基于乐观锁版本号精确替换 Wiki 页面片段", parameters={"type": "object", "properties": {"kb_id": {"type": "string"}, "slug": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}, "expected_version": {"type": "integer", "minimum": 1}}, "required": ["slug", "old_text", "new_text", "expected_version"]}, handler=_wiki_replace, concurrent_safe=False))
        registry.register(FunctionTool(name="wiki_flag_issue", description="标记 Wiki 断链、矛盾或待修订协同问题单", parameters={"type": "object", "properties": {"kb_id": {"type": "string"}, "page_slug": {"type": "string"}, "issue_type": {"type": "string"}, "severity": {"type": "string"}, "title": {"type": "string"}, "description": {"type": "string"}}, "required": ["title"]}, handler=_wiki_flag, concurrent_safe=False))

    # 10. 注册会话级 Shell 沙箱工具
    if enable_sandbox:
        register_sandbox_tools(registry, sandbox, SandboxScope(tenant_id=tenant_id, user_id=user_id, session_id=session_id))

    # 11. 注册多 Agent 协作工具
    if enable_collaboration and collab_scope is not None:
        register_collaboration_tools(
            registry,
            collab,
            collab_scope,
            executor=child_executor,
            is_child=is_child,
            child_name=child_name,
        )

    return registry
