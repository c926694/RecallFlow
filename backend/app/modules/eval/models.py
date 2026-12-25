from datetime import datetime
from typing import Any

from sqlalchemy import BigInteger, DateTime, Integer, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.infra.db.session import Base


class EvalDataset(Base):
    __tablename__ = "eval_datasets"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="评测集唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    kb_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 knowledge_bases.id")
    name: Mapped[str] = mapped_column(Text, nullable=False, comment="评测集名称")
    description: Mapped[str] = mapped_column(Text, nullable=False, default="", comment="评测集说明")
    cases: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list, comment="评测用例列表")
    created_by: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="创建时间")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now(), comment="更新时间")


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, comment="评测运行唯一标识")
    tenant_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 tenants.id")
    dataset_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 eval_datasets.id")
    kb_id: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 knowledge_bases.id")
    top_k: Mapped[int] = mapped_column(Integer, nullable=False, default=5, comment="检索 Top-K 参数")
    mode: Mapped[str] = mapped_column(Text, nullable=False, default="retrieval_only", comment="评测模式：retrieval_only 或 full_pipeline")
    baseline_run_id: Mapped[int] = mapped_column(BigInteger, nullable=False, default=0, comment="逻辑外键，历史基线运行标识")
    status: Mapped[str] = mapped_column(Text, nullable=False, default="running", comment="运行状态")
    vector_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="纯向量检索层指标")
    hybrid_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="混合检索与重排层指标")
    generation_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="生成与引用层指标")
    trajectory_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="Agent 轨迹层指标")
    baseline_diff: Mapped[dict[str, Any]] = mapped_column(JSONB, nullable=False, default=dict, comment="历史基线差异对比")
    case_results: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False, default=list, comment="逐条用例详细结果")
    created_by: Mapped[int] = mapped_column(BigInteger, nullable=False, comment="逻辑外键，关联 users.id")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, server_default=func.now(), comment="开始时间")
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True, comment="完成时间")
