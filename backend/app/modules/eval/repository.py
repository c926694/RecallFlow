from typing import Protocol

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.modules.eval.models import EvalDataset, EvalRun


class Repository(Protocol):
    # 插入评测基准集记录
    async def create_dataset(self, session: AsyncSession, ds: EvalDataset) -> EvalDataset: ...

    # 按知识库 ID 列表查询评测集列表
    async def list_datasets(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> list[EvalDataset]: ...

    # 按主键查询单个评测集
    async def find_dataset(self, session: AsyncSession, tenant_id: int, dataset_id: int) -> EvalDataset | None: ...

    # 删除评测集记录
    async def delete_dataset(self, session: AsyncSession, tenant_id: int, dataset_id: int) -> int: ...

    # 插入评测运行记录
    async def create_run(self, session: AsyncSession, run: EvalRun) -> EvalRun: ...

    # 按知识库 ID 列表查询评测运行列表
    async def list_runs(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> list[EvalRun]: ...

    # 按主键查询单次评测运行记录
    async def find_run(self, session: AsyncSession, tenant_id: int, run_id: int) -> EvalRun | None: ...


class SQLRepository:
    # 插入评测基准集记录
    async def create_dataset(self, session: AsyncSession, ds: EvalDataset) -> EvalDataset:
        session.add(ds)
        await session.flush()
        return ds

    # 按知识库 ID 列表查询评测集列表
    async def list_datasets(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> list[EvalDataset]:
        if not kb_ids:
            return []
        stmt = (
            select(EvalDataset)
            .where(EvalDataset.tenant_id == tenant_id, EvalDataset.kb_id.in_(kb_ids))
            .order_by(EvalDataset.created_at.desc(), EvalDataset.id.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 按主键查询单个评测集
    async def find_dataset(self, session: AsyncSession, tenant_id: int, dataset_id: int) -> EvalDataset | None:
        stmt = select(EvalDataset).where(EvalDataset.tenant_id == tenant_id, EvalDataset.id == dataset_id)
        return (await session.execute(stmt)).scalar_one_or_none()

    # 删除评测集记录
    async def delete_dataset(self, session: AsyncSession, tenant_id: int, dataset_id: int) -> int:
        stmt = delete(EvalDataset).where(EvalDataset.tenant_id == tenant_id, EvalDataset.id == dataset_id)
        res = await session.execute(stmt)
        return int(res.rowcount or 0)

    # 插入评测运行记录
    async def create_run(self, session: AsyncSession, run: EvalRun) -> EvalRun:
        session.add(run)
        await session.flush()
        return run

    # 按知识库 ID 列表查询评测运行列表
    async def list_runs(self, session: AsyncSession, tenant_id: int, kb_ids: list[int]) -> list[EvalRun]:
        if not kb_ids:
            return []
        stmt = (
            select(EvalRun)
            .where(EvalRun.tenant_id == tenant_id, EvalRun.kb_id.in_(kb_ids))
            .order_by(EvalRun.created_at.desc(), EvalRun.id.desc())
        )
        return list((await session.execute(stmt)).scalars().all())

    # 按主键查询单次评测运行记录
    async def find_run(self, session: AsyncSession, tenant_id: int, run_id: int) -> EvalRun | None:
        stmt = select(EvalRun).where(EvalRun.tenant_id == tenant_id, EvalRun.id == run_id)
        return (await session.execute(stmt)).scalar_one_or_none()
