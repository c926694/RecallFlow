from alembic import op

revision = "0003_drop_global_memory_hnsw"
down_revision = "0002_partition_document_chunks_by_tenant"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP INDEX IF EXISTS idx_memories_embedding")
    op.execute(
        "COMMENT ON COLUMN agent_checkpoints.status IS "
        "'检查点状态：paused、resuming、resumed、failed 或 expired'"
    )


def downgrade() -> None:
    op.execute("CREATE INDEX IF NOT EXISTS idx_memories_embedding ON user_memories USING HNSW (embedding vector_cosine_ops)")
    op.execute("COMMENT ON COLUMN agent_checkpoints.status IS '检查点状态：paused、resumed 或 expired'")
