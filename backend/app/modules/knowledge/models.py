from datetime import datetime
from typing import Any

from pgvector.sqlalchemy import Vector
from sqlalchemy import BigInteger, Boolean, DateTime, Float, Integer, Text, func
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.db.session import Base


class KnowledgeBase(Base):
    __tablename__ = "knowledge_bases"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="知识库唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    owner_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    name: Mapped[str] = mapped_column(Text, nullable=False, comment="知识库显示名称")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="知识库用途描述")
    visibility: Mapped[str] = mapped_column(Text, nullable=False, default="tenant", comment="可见范围：tenant 或 private")
    parent_chunk_size: Mapped[int] = mapped_column(Integer, nullable=False, default=1200, comment="父分片最大字符数")
    chunk_size: Mapped[int] = mapped_column(Integer, nullable=False, default=400, comment="子分片最大字符数")
    chunk_overlap: Mapped[int] = mapped_column(Integer, nullable=False, default=80, comment="子分片重叠字符数")
    embedding_model: Mapped[str] = mapped_column(Text, nullable=False, default="local-hash-384", comment="默认向量模型名称")
    vector_weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.65, comment="混合检索向量权重")
    keyword_weight: Mapped[float] = mapped_column(Float, nullable=False, default=0.35, comment="混合检索关键词权重")
    rerank_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True, comment="是否启用相关性重排")
    rerank_top_k: Mapped[int] = mapped_column(Integer, nullable=False, default=6, comment="重排后返回的最大条数")
    score_threshold: Mapped[float] = mapped_column(Float, nullable=False, default=0.05, comment="重排最低相关性分数阈值")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="文档唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    kb_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 knowledge_bases.id")
    uploader_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    filename: Mapped[str] = mapped_column(Text, nullable=False, comment="原始文件名")
    file_ext: Mapped[str] = mapped_column(Text, nullable=False, comment="文件扩展名")
    mime_type: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="文件 MIME 类型")
    file_size: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="文件字节大小")
    file_hash: Mapped[str] = mapped_column(Text, nullable=False, comment="SHA256 文件哈希")
    storage_key: Mapped[str] = mapped_column(Text, nullable=False, comment="对象存储路径键")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="pending", comment="异步入库状态")
    error_message: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="失败错误详情")
    page_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="文档总页数")
    parent_chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="父分片数量")
    child_chunk_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="子分片数量")
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="L0 文档级摘要")
    outline: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list, comment="L1 章节目录大纲")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="覆盖重传版本号")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="上传时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    __table_args__ = {"postgresql_partition_by": "LIST (tenant_id)"}

    tenant_id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="逻辑外键，关联 tenants.id")
    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="分片唯一标识")
    kb_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 knowledge_bases.id")
    doc_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 documents.id")
    parent_chunk_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="父分片逻辑外键，父分片为 0")
    chunk_type: Mapped[str] = mapped_column(Text, nullable=False, comment="分片类型：parent 或 child")
    chunk_index: Mapped[int] = mapped_column(Integer, nullable=False, comment="文档内顺序编号")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="分片正文内容")
    heading_path: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="章节标题层级路径")
    page_num: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="分片所在页码")
    start_offset: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="起始字符位置")
    end_offset: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="结束字符位置")
    visibility: Mapped[str] = mapped_column(Text, nullable=False, default="tenant", comment="同步自知识库的可见范围")
    owner_user_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="知识库所有者用户标识")
    metadata_: Mapped[dict[str, Any]] = mapped_column("metadata", JSONB, nullable=False, default=dict, comment="分片扩展元数据")
    tsv: Mapped[Any] = mapped_column(TSVECTOR, nullable=True, comment="全文关键词检索向量")
    embedding: Mapped[Any] = mapped_column(Vector(384), nullable=True, comment="子分片 384 维语义向量")
    token_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0, comment="估算 Token 数")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class WikiPage(Base):
    __tablename__ = "wiki_pages"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="Wiki 页面唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    kb_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 knowledge_bases.id")
    slug: Mapped[str] = mapped_column(Text, nullable=False, comment="同知识库唯一短标识")
    title: Mapped[str] = mapped_column(Text, nullable=False, comment="页面标题")
    page_type: Mapped[str] = mapped_column(Text, nullable=False, default="concept", comment="页面类型")
    folder_path: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="层级目录路径")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="published", comment="发布状态：draft 或 published")
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="页面摘要")
    content: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="Markdown 正文")
    source_doc_ids: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list, comment="来源文档标识数组")
    outbound_links: Mapped[list[str]] = mapped_column(JSONB, nullable=False, default=list, comment="出站双向链接 slug 数组")
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1, comment="乐观锁版本号")
    created_by: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联创建人 users.id")
    updated_by: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联编辑人 users.id")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class WikiRevision(Base):
    __tablename__ = "wiki_revisions"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="快照唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    kb_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 knowledge_bases.id")
    page_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 wiki_pages.id")
    version: Mapped[int] = mapped_column(Integer, nullable=False, comment="对应页面版本号")
    title: Mapped[str] = mapped_column(Text, nullable=False, comment="历史标题快照")
    content: Mapped[str] = mapped_column(Text, nullable=False, comment="历史正文快照")
    change_summary: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="变更说明")
    editor_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    editor_name: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="编辑人账号快照")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")


class WikiIssue(Base):
    __tablename__ = "wiki_issues"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="问题单唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    kb_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 knowledge_bases.id")
    page_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，关联 wiki_pages.id")
    page_slug: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="关联页面 slug")
    issue_type: Mapped[str] = mapped_column(Text, nullable=False, default="todo", comment="问题分类")
    severity: Mapped[str] = mapped_column(Text, nullable=False, default="medium", comment="严重级别")
    title: Mapped[str] = mapped_column(Text, nullable=False, comment="问题标题")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="详细描述")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="open", comment="处理状态：open 或 resolved")
    is_auto: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False, comment="是否由自动巡检生成")
    resolution_note: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="处理结论说明")
    created_by: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")
