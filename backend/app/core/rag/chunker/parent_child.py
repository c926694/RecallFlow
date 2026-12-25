from app.common.text import estimate_tokens, normalize_whitespace, truncate_chars
from app.core.rag.types import ChunkNode, ChunkingOutput, OutlineNode, ParsedDocument


def _slice_text(text: str, max_size: int, overlap: int) -> list[tuple[int, int, str]]:
    if not text:
        return []
    if max_size <= 0 or len(text) <= max_size:
        return [(0, len(text), text)]
    step = max(1, max_size - max(0, min(overlap, max_size - 1)))
    slices: list[tuple[int, int, str]] = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + max_size)
        if end < n:
            # 优先在换行或句末标点切分，保持语义完整
            window = text[start:end]
            for sep in ("\n\n", "\n", "。", "！", "？", ". ", "；", "; "):
                pos = window.rfind(sep)
                if pos >= int(max_size * 0.55):
                    end = start + pos + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            slices.append((start, end, piece))
        if end >= n:
            break
        next_start = max(start + 1, end - max(0, min(overlap, max_size - 1)))
        if next_start <= start:
            next_start = start + step
        start = next_start
    return slices


def _heading_level(heading_path: str) -> int:
    if not heading_path:
        return 1
    last = heading_path.split(">")[-1].strip()
    hashes = len(last) - len(last.lstrip("#"))
    return max(1, min(6, hashes)) if hashes > 0 else 1


def build_parent_child_chunks(
    doc: ParsedDocument,
    parent_chunk_size: int = 1200,
    child_chunk_size: int = 400,
    chunk_overlap: int = 80,
) -> ChunkingOutput:
    parents: list[ChunkNode] = []
    children: list[ChunkNode] = []
    outline_map: dict[str, OutlineNode] = {}
    outline_order: list[str] = []

    parent_idx = 0
    child_idx = 0

    for sec in doc.sections:
        parent_slices = _slice_text(sec.content, parent_chunk_size, overlap=0)
        for p_rel_start, p_rel_end, p_text in parent_slices:
            p_start = sec.start_offset + p_rel_start
            p_end = sec.start_offset + p_rel_end
            p_tokens = estimate_tokens(p_text)
            parents.append(
                ChunkNode(
                    chunk_type="parent",
                    chunk_index=parent_idx,
                    content=p_text,
                    heading_path=sec.heading_path,
                    page_num=sec.page_num,
                    start_offset=p_start,
                    end_offset=p_end,
                    token_count=p_tokens,
                    parent_index=-1,
                )
            )

            # 同步维护 L1 章节目录大纲
            key = sec.heading_path or f"第 {sec.page_num} 页"
            if key not in outline_map:
                outline_map[key] = OutlineNode(
                    heading_path=key,
                    level=_heading_level(sec.heading_path),
                    start_page=sec.page_num,
                    end_page=sec.page_num,
                    chunk_count=1,
                    token_count=p_tokens,
                )
                outline_order.append(key)
            else:
                node = outline_map[key]
                node.start_page = min(node.start_page, sec.page_num)
                node.end_page = max(node.end_page, sec.page_num)
                node.chunk_count += 1
                node.token_count += p_tokens

            child_slices = _slice_text(p_text, child_chunk_size, overlap=chunk_overlap)
            for c_rel_start, c_rel_end, c_text in child_slices:
                children.append(
                    ChunkNode(
                        chunk_type="child",
                        chunk_index=child_idx,
                        content=c_text,
                        heading_path=sec.heading_path,
                        page_num=sec.page_num,
                        start_offset=p_start + c_rel_start,
                        end_offset=p_start + c_rel_end,
                        token_count=estimate_tokens(c_text),
                        parent_index=parent_idx,
                    )
                )
                child_idx += 1
            parent_idx += 1

    outline = [outline_map[k] for k in outline_order]

    # 生成 L0 文档级摘要：融合标题、顶层章节名与开篇正文
    top_headings = [n.heading_path.split(">")[-1].lstrip("# ").strip() for n in outline[:5]]
    opening = normalize_whitespace(parents[0].content) if parents else ""
    heading_hint = f"章节涵盖：{'、'.join(top_headings)}。" if top_headings else ""
    summary = truncate_chars(f"{doc.title}。{heading_hint}{opening}".strip(), 260)

    return ChunkingOutput(summary=summary, outline=outline, parents=parents, children=children)


def rebuild_children_for_parent(
    parent_content: str,
    heading_path: str,
    page_num: int,
    parent_start_offset: int,
    child_chunk_size: int = 400,
    chunk_overlap: int = 80,
) -> list[ChunkNode]:
    slices = _slice_text(parent_content, child_chunk_size, overlap=chunk_overlap)
    return [
        ChunkNode(
            chunk_type="child",
            chunk_index=idx,
            content=text,
            heading_path=heading_path,
            page_num=page_num,
            start_offset=parent_start_offset + rel_start,
            end_offset=parent_start_offset + rel_end,
            token_count=estimate_tokens(text),
            parent_index=0,
        )
        for idx, (rel_start, rel_end, text) in enumerate(slices)
    ]
