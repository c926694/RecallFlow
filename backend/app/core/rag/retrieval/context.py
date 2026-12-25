from app.common.text import truncate_chars
from app.core.agent.types import Citation
from app.core.rag.retrieval.fusion import FusedCandidate, KBWeightConfig
from app.core.rag.types import ContextBlock, ParentChunkRecord


def expand_and_merge_parents(
    selected: list[FusedCandidate],
    parents_by_id: dict[int, ParentChunkRecord],
    doc_names: dict[int, str],
    kb_configs: dict[int, KBWeightConfig],
) -> list[ContextBlock]:
    if not selected:
        return []

    # 1. 回溯父分片并保留每个父块的最高重排分数
    grouped: dict[int, list[tuple[ParentChunkRecord, float, int]]] = {}
    seen_parent: dict[int, tuple[ParentChunkRecord, float, int]] = {}
    for cand in selected:
        pid = cand.hit.parent_chunk_id or cand.hit.chunk_id
        parent = parents_by_id.get(pid)
        if parent is None or (cand.hit.content and cand.hit.content not in parent.content):
            # 若子分片已在线修正且内容不再属于原父块，则直接返回最新修订后的子分片正文
            parent = ParentChunkRecord(
                chunk_id=cand.hit.chunk_id,
                kb_id=cand.hit.kb_id,
                doc_id=cand.hit.doc_id,
                content=cand.hit.content,
                heading_path=cand.hit.heading_path,
                page_num=cand.hit.page_num,
                start_offset=cand.hit.start_offset,
                end_offset=cand.hit.end_offset,
            )
        prev = seen_parent.get(parent.chunk_id)
        if prev is None or cand.final_score > prev[1]:
            seen_parent[parent.chunk_id] = (parent, cand.final_score, cand.hit.chunk_id)

    for item in seen_parent.values():
        grouped.setdefault(item[0].doc_id, []).append(item)

    # 2. 同文档内按字符起止位置排序并合并相邻或重叠父块
    merged_blocks: list[tuple[float, ContextBlock]] = []
    for doc_id, entries in grouped.items():
        entries.sort(key=lambda x: (x[0].start_offset, x[0].chunk_id))
        cur_parent, cur_score, cur_chunk_id = entries[0]
        cur_content = cur_parent.content
        cur_start = cur_parent.start_offset
        cur_end = cur_parent.end_offset
        cur_page = cur_parent.page_num
        cur_heading = cur_parent.heading_path

        def flush_block() -> None:
            kb_cfg = kb_configs[cur_parent.kb_id]
            full_content = (
                f"{cur_heading}\n{cur_content}"
                if cur_heading and cur_heading not in cur_content
                else cur_content
            )
            cit = Citation(
                index=0,
                kb_id=cur_parent.kb_id,
                kb_name=kb_cfg.name,
                doc_id=doc_id,
                doc_name=doc_names.get(doc_id, str(doc_id)),
                chunk_id=cur_chunk_id,
                page_num=cur_page,
                heading_path=cur_heading,
                start_offset=cur_start,
                end_offset=cur_end,
                snippet=truncate_chars(full_content, 320),
                score=round(cur_score, 4),
            )
            merged_blocks.append((cur_score, ContextBlock(citation=cit, content=full_content)))

        for nxt_parent, nxt_score, nxt_chunk_id in entries[1:]:
            if nxt_parent.start_offset <= cur_end + 80 and len(cur_content) + len(nxt_parent.content) <= 3200:
                cur_content = f"{cur_content}\n\n{nxt_parent.content}"
                cur_end = max(cur_end, nxt_parent.end_offset)
                if nxt_score > cur_score:
                    cur_score = nxt_score
                    cur_chunk_id = nxt_chunk_id
            else:
                flush_block()
                cur_parent, cur_score, cur_chunk_id = nxt_parent, nxt_score, nxt_chunk_id
                cur_content = nxt_parent.content
                cur_start = nxt_parent.start_offset
                cur_end = nxt_parent.end_offset
                cur_page = nxt_parent.page_num
                cur_heading = nxt_parent.heading_path
        flush_block()

    # 3. 按综合得分降序排列并分配连续 [1][2] 引用角标
    merged_blocks.sort(key=lambda x: (-x[0], x[1].citation.doc_id, x[1].citation.start_offset))
    result: list[ContextBlock] = []
    for idx, (_, block) in enumerate(merged_blocks, start=1):
        block.citation.index = idx
        result.append(block)
    return result
