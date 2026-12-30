from alembic import op

revision = "0002_partition_document_chunks_by_tenant"
down_revision = "0001_initial_schema"
branch_labels = None
depends_on = None

_CREATE_TENANT_PARTITIONS = """
    FOR partition_tenant IN
        SELECT 1::bigint
        UNION SELECT id FROM tenants
        UNION SELECT tenant_id FROM document_chunks_previous
    LOOP
        IF partition_tenant <= 0 THEN
            RAISE EXCEPTION '无法为非法租户 ID % 创建文档分片分区', partition_tenant;
        END IF;
        EXECUTE format(
            'CREATE TABLE %I PARTITION OF document_chunks FOR VALUES IN (%s)',
            'document_chunks_t_' || partition_tenant, partition_tenant
        );
    END LOOP;
"""


def upgrade() -> None:
    # 完整的 revision 名超过 Alembic 默认的 32 字符宽度。
    op.execute("ALTER TABLE alembic_version ALTER COLUMN version_num TYPE varchar(64)")
    _rebuild_chunks(partitioned=True)


def downgrade() -> None:
    _rebuild_chunks(partitioned=False)


def _rebuild_chunks(*, partitioned: bool) -> None:
    source_kind = "r" if partitioned else "p"
    partition_clause = "PARTITION BY LIST (tenant_id)" if partitioned else ""
    create_partitions = _CREATE_TENANT_PARTITIONS if partitioned else ""
    primary_key = "tenant_id, id" if partitioned else "id"
    doc_index_columns = "tenant_id, doc_id, chunk_type, chunk_index" if partitioned else "doc_id, chunk_type, chunk_index"

    # 先锁定源表以保护复制期间的写入，再在同一事务中切换表结构。
    op.execute(
        f"""
        DO $chunks$
        DECLARE
            partition_tenant bigint;
        BEGIN
            IF (SELECT relkind FROM pg_class WHERE oid = 'document_chunks'::regclass) <> '{source_kind}' THEN
                RETURN;
            END IF;

            LOCK TABLE document_chunks IN ACCESS EXCLUSIVE MODE;
            ALTER TABLE document_chunks RENAME TO document_chunks_previous;
            CREATE TABLE document_chunks (LIKE document_chunks_previous INCLUDING ALL EXCLUDING INDEXES)
                {partition_clause};
            COMMENT ON TABLE document_chunks IS 'L2 文档父子分片、全文索引与语义向量表';
            {create_partitions}

            INSERT INTO document_chunks SELECT * FROM document_chunks_previous;
            DROP TABLE document_chunks_previous;

            -- 数据装载完成后批量构建索引，分区父索引会为各子表生成本地索引。
            ALTER TABLE document_chunks ADD PRIMARY KEY ({primary_key});
            CREATE INDEX idx_chunks_scope ON document_chunks (tenant_id, kb_id, chunk_type);
            CREATE INDEX idx_chunks_doc ON document_chunks ({doc_index_columns});
            CREATE INDEX idx_chunks_parent ON document_chunks (tenant_id, parent_chunk_id);
            CREATE INDEX idx_chunks_tsv ON document_chunks USING GIN (tsv);
            CREATE INDEX idx_chunks_embedding ON document_chunks USING HNSW (embedding vector_cosine_ops);
            ANALYZE document_chunks;
        END
        $chunks$;
        """
    )
