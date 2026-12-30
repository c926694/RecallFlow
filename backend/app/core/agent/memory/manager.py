import json
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import StrEnum
from typing import Protocol

import jieba

from app.common.text import estimate_tokens, truncate_chars
from app.core.agent.model.provider import ChatProvider, ChatRequest
from app.core.agent.types import Message

VALID_MEMORY_CATEGORIES = {"preference", "fact", "profile", "habit"}
DEFAULT_MEMORY_HALF_LIFE_DAYS = 30.0
DEFAULT_MEMORY_BUDGET_TOKENS = 320
DEFAULT_MEMORY_BUDGET_CHARS = 900


class MemoryAction(StrEnum):
    ADD = "ADD"
    UPDATE = "UPDATE"
    INVALIDATE = "INVALIDATE"
    NOOP = "NOOP"


@dataclass(slots=True)
class MemoryRecallConfig:
    half_life_days: float = DEFAULT_MEMORY_HALF_LIFE_DAYS
    relevance_weight: float = 0.65
    recency_weight: float = 0.35
    min_relevance_score: float = 0.0
    max_items: int = 4
    max_budget_tokens: int = DEFAULT_MEMORY_BUDGET_TOKENS
    max_budget_chars: int = DEFAULT_MEMORY_BUDGET_CHARS


@dataclass(slots=True)
class MemoryRecord:
    id: int
    category: str
    topic: str
    content: str
    status: str = "active"
    superseded_by: int = 0
    version: int = 1
    score: float = 0.0
    relevance_score: float = 0.0
    recency_score: float = 1.0
    updated_at: datetime | None = None
    created_at: datetime | None = None


def _ensure_utc(dt: datetime) -> datetime:
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)


def compute_time_decay(ref_time: datetime | None, now: datetime, half_life_days: float) -> float:
    if ref_time is None or half_life_days <= 0:
        return 1.0
    age_seconds = max(0.0, (_ensure_utc(now) - _ensure_utc(ref_time)).total_seconds())
    age_days = age_seconds / 86400.0
    return math.pow(0.5, age_days / half_life_days)


def _format_memory_line(rec: MemoryRecord) -> str:
    return f"- [{rec.category}] {rec.topic}：{rec.content}"


def score_and_select_memories(
    records: Sequence[MemoryRecord],
    config: MemoryRecallConfig | None = None,
    now: datetime | None = None,
) -> list[MemoryRecord]:
    cfg = config or MemoryRecallConfig()
    current_now = _ensure_utc(now or datetime.now(timezone.utc))
    weight_sum = cfg.relevance_weight + cfg.recency_weight
    rel_w = cfg.relevance_weight / weight_sum if weight_sum > 0 else 0.65
    rec_w = cfg.recency_weight / weight_sum if weight_sum > 0 else 0.35

    # 1. 排除已失效或非 active 记忆，并结合相关性与时间衰减重算综合分
    ranked: list[MemoryRecord] = []
    for rec in records:
        if rec.status != "active":
            continue
        raw_rel = rec.relevance_score if rec.relevance_score > 0.0 else rec.score
        rel = max(0.0, min(1.0, float(raw_rel)))
        if rel < cfg.min_relevance_score:
            continue
        recency = compute_time_decay(rec.updated_at or rec.created_at, current_now, cfg.half_life_days)
        # 采用相关性门控衰减：确保零相关噪声不会仅因时间新而超越高相关历史记忆
        combined = round(rel * (rel_w + rec_w * recency), 6)
        ranked.append(
            MemoryRecord(
                id=rec.id,
                category=rec.category,
                topic=rec.topic,
                content=rec.content,
                status=rec.status,
                superseded_by=rec.superseded_by,
                version=rec.version,
                score=combined,
                relevance_score=round(rel, 6),
                recency_score=round(recency, 6),
                updated_at=rec.updated_at,
                created_at=rec.created_at,
            )
        )

    ranked.sort(key=lambda r: (-r.score, -r.recency_score, r.id))

    # 2. 按最大条数与 Token/字符注入预算筛选，防止长期记忆挤占上下文窗口
    selected: list[MemoryRecord] = []
    used_tokens = 0
    used_chars = 0
    max_items = cfg.max_items if cfg.max_items > 0 else len(ranked)

    for rec in ranked:
        if len(selected) >= max_items:
            break
        line = _format_memory_line(rec)
        line_tokens = estimate_tokens(line)
        line_chars = len(line)
        exceeds_tokens = cfg.max_budget_tokens > 0 and (used_tokens + line_tokens > cfg.max_budget_tokens)
        exceeds_chars = cfg.max_budget_chars > 0 and (used_chars + line_chars > cfg.max_budget_chars)
        if not exceeds_tokens and not exceeds_chars:
            selected.append(rec)
            used_tokens += line_tokens
            used_chars += line_chars
            continue

        # 若首条最相关记忆本身超预算，按剩余预算截断其正文后注入，保证不突破总预算
        if not selected:
            prefix = f"- [{rec.category}] {rec.topic}："
            char_cap = cfg.max_budget_chars if cfg.max_budget_chars > 0 else line_chars
            if cfg.max_budget_tokens > 0:
                char_cap = min(char_cap, max(len(prefix) + 8, int(cfg.max_budget_tokens * 1.4)))
            avail = max(4, char_cap - len(prefix))
            clipped_content = truncate_chars(rec.content, avail)
            clipped = MemoryRecord(
                id=rec.id,
                category=rec.category,
                topic=rec.topic,
                content=clipped_content,
                status=rec.status,
                superseded_by=rec.superseded_by,
                version=rec.version,
                score=rec.score,
                relevance_score=rec.relevance_score,
                recency_score=rec.recency_score,
                updated_at=rec.updated_at,
                created_at=rec.created_at,
            )
            clipped_line = _format_memory_line(clipped)
            while (
                cfg.max_budget_tokens > 0
                and estimate_tokens(clipped_line) > cfg.max_budget_tokens
                and len(clipped.content) > 4
            ):
                clipped.content = truncate_chars(clipped.content, max(4, len(clipped.content) - 8))
                clipped_line = _format_memory_line(clipped)
            selected.append(clipped)
            used_tokens += estimate_tokens(clipped_line)
            used_chars += len(clipped_line)
            break

    return selected


def format_memories_within_budget(
    records: Sequence[MemoryRecord],
    max_budget_tokens: int = DEFAULT_MEMORY_BUDGET_TOKENS,
    max_budget_chars: int = DEFAULT_MEMORY_BUDGET_CHARS,
    max_items: int = 0,
) -> list[str]:
    lines: list[str] = []
    used_tokens = 0
    used_chars = 0
    for rec in records:
        if rec.status != "active":
            continue
        if max_items > 0 and len(lines) >= max_items:
            break
        line = _format_memory_line(rec)
        line_tokens = estimate_tokens(line)
        line_chars = len(line)
        if max_budget_tokens > 0 and used_tokens + line_tokens > max_budget_tokens:
            if lines:
                continue
            rem_chars = max(12, int(max_budget_tokens * 1.4))
            line = truncate_chars(line, rem_chars)
            while estimate_tokens(line) > max_budget_tokens and len(line) > 8:
                line = truncate_chars(line, max(8, len(line) - 6))
            line_tokens = estimate_tokens(line)
            line_chars = len(line)
        if max_budget_chars > 0 and used_chars + line_chars > max_budget_chars:
            if lines:
                continue
            line = truncate_chars(line, max_budget_chars)
            line_tokens = estimate_tokens(line)
            line_chars = len(line)
        lines.append(line)
        used_tokens += line_tokens
        used_chars += line_chars
    return lines


@dataclass(slots=True)
class CandidateMemory:
    category: str
    topic: str
    content: str


@dataclass(slots=True)
class EvolutionDecision:
    action: MemoryAction
    target_id: int = 0
    merged_content: str = ""
    merged_topic: str = ""
    reason: str = ""


class MemoryStore(Protocol):
    # 混合检索当前用户最相似的 Top-K 有效历史记忆
    async def search_active(
        self, tenant_id: int, user_id: int, query: str, top_k: int = 5
    ) -> list[MemoryRecord]: ...

    # 检查是否存在完全相同的有效记忆正文
    async def has_exact_active(self, tenant_id: int, user_id: int, content: str) -> bool: ...

    # 新增一条有效记忆并返回新记录标识
    async def add_memory(
        self, tenant_id: int, user_id: int, session_id: int, candidate: CandidateMemory
    ) -> int: ...

    # 合并改写旧记忆正文并递增版本号
    async def update_memory(
        self, tenant_id: int, user_id: int, memory_id: int, topic: str, content: str
    ) -> None: ...

    # 将冲突旧记忆标记失效并记录替代关系，同时插入新有效记忆
    async def invalidate_and_replace(
        self, tenant_id: int, user_id: int, session_id: int, old_memory_id: int, candidate: CandidateMemory
    ) -> int: ...


_SENTENCE_SPLIT_RE = re.compile(r"[。！？!?；;\n]+|\.\s+")
_MEMORY_RULES = [
    ("preference", re.compile(r"(?i)^(我(?:更喜欢|喜欢|不喜欢|更倾向|偏好|希望以后)|回答请|请用|i (?:prefer|like|dislike|love)\b)")),
    ("habit", re.compile(r"(?i)^(我(?:每天|通常|习惯|总是|经常|每周)|i (?:usually|always|often)\b)")),
    ("profile", re.compile(r"(?i)^(我(?:住在|居住在|来自|的名字是|目前在|现在在|现在负责|转做|做|是)|我的居住地|i (?:live in|am|work as)\b|my name is\b)")),
    ("fact", re.compile(r"(?i)^(我(?:的|正在做|使用|用|改用|不再|确认|已经确认)|项目|my\b|i (?:use|confirm)\b)")),
]

_PUNCT_STRIP_RE = re.compile(r"[\s。！？!?，,、：:；;“”\"'‘’（）()\[\]【】《》<>·~`]+")
_NUMBER_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?")
_WORD_TOKEN_RE = re.compile(r"[a-z0-9_+#.-]+|[\u4e00-\u9fff]+")

_NEGATION_RE = re.compile(
    r"(?i)(不再|不再使用|不再喜欢|不用|不使用|不喜欢|不偏好|不要|没在|没有|禁止|停止|取消|弃用|讨厌|拒绝|"
    r"\bno longer\b|\bnot\b|\bdon't\b|\bdo not\b|\bnever\b|\bdislike\b|\bhate\b|\bstop(?:ped)?\b|\bavoid\b)"
)
_REPLACEMENT_RE = re.compile(
    r"(?i)(改为|改用|改成|换成|换为|切换(?:到|为)?|迁往|迁移到|搬到|搬去|转做|转为|调到|调整为|升级为|替代|取代|"
    r"\binstead of\b|\bswitched to\b|\bmoved to\b|\bchanged to\b|\breplaced (?:by|with)\b)"
)
_TEMPORAL_SHIFT_RE = re.compile(r"(?i)(现在|目前已|如今|最新|\bnow\b|\bcurrently\b)")
_ADDITIVE_RE = re.compile(
    r"(?i)(以及|还有|同时|并且|另外|此外|而且|加上|新增|主要|尤其|特别是|包括|[和与及兼并也]|"
    r"\band\b|\balso\b|\bplus\b|\bas well as\b|\bmainly\b|\bespecially\b|\bincluding\b)"
)

_EXCLUSIVE_SLOT_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("residence", re.compile(r"(?i)(住在|居住地|居住在|居住|定居|家在|常住地|常住|\blive in\b|\breside in\b|\bliving in\b|\bresidence\b)")),
    ("age", re.compile(r"(?i)(年龄|\d+\s*岁|\byears old\b|\bage\b)")),
    ("birthday", re.compile(r"(?i)(生日|出生日期|出生于|\bbirthday\b|\bborn on\b)")),
    ("identity_name", re.compile(r"(?i)(名字|姓名|名叫|\bmy name is\b|\bcalled\b)")),
    ("contact", re.compile(r"(?i)(邮箱|手机号|电话|\bemail\b|\bphone\b)")),
    ("role_owner", re.compile(r"(?i)(职位是|岗位是|担任|现在负责|目前负责|\bwork as\b|\brole is\b)")),
    ("primary_setting", re.compile(r"(?i)(默认|首选|主语言|主数据库|端口|超时|阈值|\bdefault\b|\bprimary\b|\bport\b|\btimeout\b)")),
)

_PREDICATE_CANON_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("@residence", re.compile(r"(?i)^(住在|居住地|居住在|居住|定居|家在|常住地|常住|live|reside|residence)$")),
    ("@prefer", re.compile(r"(?i)^(更喜欢|喜欢|偏好|更倾向|倾向于|倾向|希望|请用|请使用|prefer|like|love|favor)$")),
    ("@use", re.compile(r"(?i)^(使用|采用|改用|基于|利用|用|use|using|adopt)$")),
    ("@work", re.compile(r"(?i)^(工作|办公|上班|从事|负责|开发|转做|做|work|working|develop)$")),
    ("@schedule", re.compile(r"(?i)^(开会|会议|例会|站会|周会|复盘|meeting|sync)$")),
)

_WRAPPER_STOP_TOKENS = frozenset(
    {
        "我",
        "我的",
        "本人",
        "自己",
        "个人",
        "我们",
        "是",
        "的",
        "了",
        "在",
        "于",
        "地",
        "得",
        "着",
        "过",
        "请",
        "要",
        "会",
        "能",
        "把",
        "被",
        "给",
        "里",
        "中",
        "上",
        "下",
        "目前",
        "现在",
        "如今",
        "平时",
        "通常",
        "日常",
        "一般",
        "已经",
        "已",
        "一只",
        "一个",
        "一名",
        "一套",
        "和",
        "与",
        "及",
        "以及",
        "还有",
        "同时",
        "主要",
        "尤其",
        "也",
        "不",
        "不再",
        "没",
        "没有",
        "别",
        "勿",
        "改为",
        "改",
        "换成",
        "换",
        "搬到",
        "搬",
        "岁",
        "年",
        "i",
        "my",
        "me",
        "we",
        "our",
        "am",
        "is",
        "are",
        "was",
        "were",
        "be",
        "the",
        "a",
        "an",
        "to",
        "in",
        "on",
        "at",
        "of",
        "for",
        "with",
        "and",
        "also",
        "please",
        "now",
        "currently",
        "not",
        "no",
        "longer",
    }
)


@dataclass(slots=True)
class _StatementProfile:
    normalized: str
    is_negative: bool
    has_replacement: bool
    has_temporal_shift: bool
    has_additive: bool
    exclusive_slots: set[str]
    predicates: set[str]
    arg_concepts: set[str]
    numbers: set[str]


def _canonicalize_token(tok: str) -> tuple[str | None, str | None]:
    for tag, pattern in _PREDICATE_CANON_RULES:
        if pattern.match(tok):
            return tag, None
    if tok in _WRAPPER_STOP_TOKENS:
        return None, None
    return None, tok


def _analyze_statement(text: str) -> _StatementProfile:
    lowered = text.strip().lower()
    normalized = _PUNCT_STRIP_RE.sub("", lowered)
    is_neg = _NEGATION_RE.search(lowered) is not None
    has_rep = _REPLACEMENT_RE.search(lowered) is not None
    has_temp = _TEMPORAL_SHIFT_RE.search(lowered) is not None
    has_add = _ADDITIVE_RE.search(lowered) is not None

    exclusive_slots = {name for name, pat in _EXCLUSIVE_SLOT_RULES if pat.search(lowered)}
    numbers = set(_NUMBER_TOKEN_RE.findall(lowered))

    # 在切词前先提取谓词习惯表达（如“请用”“住在”“居住地”），避免单字切碎丢失语义槽位
    predicates: set[str] = set()
    if "residence" in exclusive_slots:
        predicates.add("@residence")
    if re.search(r"(?i)(更喜欢|喜欢|偏好|倾向|请用|请使用|\bprefer\b|\blike\b|\blove\b)", lowered):
        predicates.add("@prefer")
    if re.search(r"(?i)(使用|采用|改用|用|\buse\b|\busing\b)", lowered):
        predicates.add("@use")

    cleaned_for_seg = _REPLACEMENT_RE.sub(" ", lowered)
    cleaned_for_seg = _NEGATION_RE.sub(" ", cleaned_for_seg)

    raw_tokens: list[str] = []
    for chunk in _WORD_TOKEN_RE.findall(cleaned_for_seg):
        if "\u4e00" <= chunk[0] <= "\u9fff":
            raw_tokens.extend(t.strip() for t in jieba.lcut(chunk) if t.strip())
        else:
            raw_tokens.append(chunk)

    arg_concepts: set[str] = set()
    for tok in raw_tokens:
        if tok in {"住", "居住"} and "@residence" in predicates:
            continue
        pred_tag, arg_tok = _canonicalize_token(tok)
        if pred_tag is not None:
            predicates.add(pred_tag)
        elif arg_tok is not None:
            arg_concepts.add(arg_tok)

    return _StatementProfile(
        normalized=normalized,
        is_negative=is_neg,
        has_replacement=has_rep,
        has_temporal_shift=has_temp,
        has_additive=has_add,
        exclusive_slots=exclusive_slots,
        predicates=predicates,
        arg_concepts=arg_concepts,
        numbers=numbers,
    )


def _is_ordered_subsequence(needle: str, haystack: str) -> bool:
    it = iter(haystack)
    return all(ch in it for ch in needle)


def _concept_covered(tok: str, pool: set[str], target_norm: str = "") -> bool:
    if tok in pool:
        return True
    if len(tok) >= 2 and not tok.isdigit():
        if any(tok in other for other in pool if len(other) > len(tok)):
            return True
        if (
            target_norm
            and all("\u4e00" <= ch <= "\u9fff" for ch in tok)
            and all(any(ch in item for item in pool) for ch in tok)
            and _is_ordered_subsequence(tok, target_norm)
        ):
            return True
    return False


def _coverage_ratio(source: set[str], target: set[str], target_norm: str = "") -> float:
    if not source:
        return 1.0 if not target else 0.0
    hits = sum(1 for tok in source if _concept_covered(tok, target, target_norm))
    return hits / len(source)


def _predicates_compatible(a: _StatementProfile, b: _StatementProfile) -> bool:
    if a.exclusive_slots and b.exclusive_slots:
        return bool(a.exclusive_slots & b.exclusive_slots)
    if not a.predicates or not b.predicates:
        return True
    if a.predicates & b.predicates:
        return True
    # “偏好中文回答”与“回答请用中文”同属偏好/指令选型表达
    directive_pair = {"@prefer", "@use"}
    return bool(a.predicates <= directive_pair and b.predicates <= directive_pair)


def _decide_pair_offline(
    candidate: CandidateMemory,
    existing: MemoryRecord,
    cand_prof: _StatementProfile,
) -> tuple[EvolutionDecision, float]:
    exist_prof = _analyze_statement(existing.content)

    # 1. 规范化文本一致：直接判定 NOOP
    if cand_prof.normalized and cand_prof.normalized == exist_prof.normalized:
        return EvolutionDecision(action=MemoryAction.NOOP, target_id=existing.id, reason="规范化文本一致"), 1.0

    old_in_new = _coverage_ratio(exist_prof.arg_concepts, cand_prof.arg_concepts, cand_prof.normalized)
    new_in_old = _coverage_ratio(cand_prof.arg_concepts, exist_prof.arg_concepts, exist_prof.normalized)
    shared_args = {
        t for t in exist_prof.arg_concepts if _concept_covered(t, cand_prof.arg_concepts, cand_prof.normalized)
    } | {
        t for t in cand_prof.arg_concepts if _concept_covered(t, exist_prof.arg_concepts, exist_prof.normalized)
    }
    union_size = max(1, len(exist_prof.arg_concepts | cand_prof.arg_concepts))
    arg_jaccard = len(shared_args) / union_size
    shared_exclusive = cand_prof.exclusive_slots & exist_prof.exclusive_slots
    pred_compat = _predicates_compatible(cand_prof, exist_prof)

    # 2. 同一事实/偏好目标上的肯定与否定极性反转 -> INVALIDATE
    if cand_prof.is_negative != exist_prof.is_negative and pred_compat:
        if exist_prof.arg_concepts and (old_in_new >= 0.75 or new_in_old >= 0.75 or arg_jaccard >= 0.6):
            return (
                EvolutionDecision(
                    action=MemoryAction.INVALIDATE,
                    target_id=existing.id,
                    reason="同一核心对象发生肯定与否定极性冲突",
                ),
                0.96,
            )

    # 3. 同一属性框架下的互斥数值/标量变更（如年龄 23->24、端口 8080->9090）-> INVALIDATE
    if (
        cand_prof.numbers
        and exist_prof.numbers
        and cand_prof.numbers != exist_prof.numbers
        and not cand_prof.has_additive
        and pred_compat
    ):
        old_non_num = exist_prof.arg_concepts - exist_prof.numbers
        new_non_num = cand_prof.arg_concepts - cand_prof.numbers
        if shared_exclusive or (
            old_non_num
            and new_non_num
            and _coverage_ratio(old_non_num, new_non_num) >= 0.75
            and _coverage_ratio(new_non_num, old_non_num) >= 0.75
        ):
            return (
                EvolutionDecision(
                    action=MemoryAction.INVALIDATE,
                    target_id=existing.id,
                    reason="同一属性下的数值状态发生变更替代",
                ),
                0.95,
            )

    # 4. 排他单值槽位（如居住地、年龄、主职位、默认项）值被替换 -> INVALIDATE
    if shared_exclusive and cand_prof.is_negative == exist_prof.is_negative and not cand_prof.has_additive:
        if old_in_new < 1.0 and cand_prof.arg_concepts != exist_prof.arg_concepts:
            return (
                EvolutionDecision(
                    action=MemoryAction.INVALIDATE,
                    target_id=existing.id,
                    reason=f"单值排他槽位 {sorted(shared_exclusive)[0]} 发生取值更替",
                ),
                0.93,
            )

    # 5. 显式迁移/替代信号（如“改用/换成/搬到/转为”或共享主体下的“现在”）且旧核心对象被替换 -> INVALIDATE
    if (cand_prof.has_replacement or (cand_prof.has_temporal_shift and shared_exclusive)) and not cand_prof.has_additive:
        has_anchor_overlap = bool(shared_args) or bool(cand_prof.predicates & exist_prof.predicates) or bool(shared_exclusive)
        if has_anchor_overlap and old_in_new < 1.0:
            return (
                EvolutionDecision(
                    action=MemoryAction.INVALIDATE,
                    target_id=existing.id,
                    reason="检测到显式状态迁移或选型替换信号",
                ),
                0.92,
            )

    # 6. 同极性、谓词兼容且核心概念双向等价（同义改写或候选已被旧记忆完整覆盖）-> NOOP
    if (
        cand_prof.is_negative == exist_prof.is_negative
        and not cand_prof.has_replacement
        and pred_compat
        and exist_prof.arg_concepts
        and cand_prof.arg_concepts
    ):
        if old_in_new >= 1.0 and new_in_old >= 1.0 and cand_prof.numbers == exist_prof.numbers:
            return (
                EvolutionDecision(
                    action=MemoryAction.NOOP,
                    target_id=existing.id,
                    reason="核心语义槽位与论元完全等价",
                ),
                0.98,
            )
        if new_in_old >= 1.0 and cand_prof.predicates <= (exist_prof.predicates | {"@prefer", "@use"}) and not cand_prof.numbers - exist_prof.numbers:
            return (
                EvolutionDecision(
                    action=MemoryAction.NOOP,
                    target_id=existing.id,
                    reason="候选信息已被已有记忆完整包含",
                ),
                0.90,
            )

    # 7. 同极性且保留旧记忆全部核心论元并补充新细节/并列项 -> UPDATE
    if (
        cand_prof.is_negative == exist_prof.is_negative
        and not cand_prof.has_replacement
        and exist_prof.arg_concepts
        and old_in_new >= 1.0
        and (len(cand_prof.arg_concepts) > len(exist_prof.arg_concepts) or len(cand_prof.normalized) > len(exist_prof.normalized))
        and (pred_compat or cand_prof.normalized.startswith(exist_prof.normalized))
    ):
        old_clean = existing.content.strip().rstrip("。.！!；;")
        new_clean = candidate.content.strip()
        if old_clean in new_clean or exist_prof.normalized in cand_prof.normalized:
            merged = new_clean
        else:
            merged = f"{old_clean}；{new_clean}"
        return (
            EvolutionDecision(
                action=MemoryAction.UPDATE,
                target_id=existing.id,
                merged_topic=existing.topic or candidate.topic,
                merged_content=merged,
                reason="保留原记忆核心事实并补充细化信息",
            ),
            0.88 + 0.05 * arg_jaccard,
        )

    return EvolutionDecision(action=MemoryAction.ADD, reason="无冲突独立记忆"), 0.0


class MemoryEvolutionManager:
    def __init__(self, store: MemoryStore) -> None:
        self._store = store

    async def extract_candidates(
        self, conversation: list[Message], chat: ChatProvider | None = None, chat_configured: bool = False
    ) -> list[CandidateMemory]:
        if chat_configured and chat is not None:
            payload = json.dumps([{"role": m.role, "content": m.content} for m in conversation], ensure_ascii=False)
            resp = await chat.chat(
                ChatRequest(
                    messages=[
                        Message(
                            role="system",
                            content=(
                                "提炼用户明确陈述或确认的长期信息。跳过疑问、假设、临时请求、密钥与助手自行陈述的内容。"
                                '只返回 JSON 对象 {"memories":[{"category":"preference|fact|profile|habit","topic":"简短主题","content":"忠实表述"}]}，'
                                "无信息返回空数组。"
                            ),
                        ),
                        Message(role="user", content=payload),
                    ],
                    temperature=0.0,
                    max_tokens=512,
                )
            )
            raw = resp.message.content.strip()
            s, e = raw.find("{"), raw.rfind("}")
            if s >= 0 and e > s:
                parsed = json.loads(raw[s : e + 1])
                result: list[CandidateMemory] = []
                for item in parsed.get("memories") or []:
                    cat = str(item.get("category", "fact")).strip().lower()
                    content = " ".join(str(item.get("content", "")).split())
                    topic = str(item.get("topic", "")).strip() or content[:20]
                    if content and cat in VALID_MEMORY_CATEGORIES:
                        result.append(CandidateMemory(category=cat, topic=topic, content=content))
                return result
            return []

        # 离线确定性规则提炼
        extracted: list[CandidateMemory] = []
        for msg in conversation:
            if msg.role != "user":
                continue
            text = msg.content.strip()
            if "?" in text or "？" in text:
                continue
            for sentence in _SENTENCE_SPLIT_RE.split(text):
                clean = sentence.strip(" .。")
                for prefix in ("是的，", "对，", "确认，", "是的,", "对,", "Yes, ", "yes, "):
                    if clean.startswith(prefix):
                        clean = clean[len(prefix) :].strip()
                if not clean or "吗" in clean or "么" in clean:
                    continue
                for cat, pattern in _MEMORY_RULES:
                    if pattern.match(clean):
                        extracted.append(CandidateMemory(category=cat, topic=clean[:20], content=clean))
                        break
        return extracted

    async def decide_evolution(
        self,
        candidate: CandidateMemory,
        similar: list[MemoryRecord],
        chat: ChatProvider | None = None,
        chat_configured: bool = False,
    ) -> EvolutionDecision:
        if not similar:
            return EvolutionDecision(action=MemoryAction.ADD, reason="无相似历史记忆")

        if chat_configured and chat is not None:
            existing_json = json.dumps(
                [
                    {"id": str(m.id), "category": m.category, "topic": m.topic, "content": m.content}
                    for m in similar
                ],
                ensure_ascii=False,
            )
            prompt = (
                "对比候选新记忆与已有 Top-5 相似记忆，决定执行且仅执行以下四类动作之一：\n"
                "- NOOP：语义重复，无需写入\n"
                "- ADD：全新不冲突信息，直接新增\n"
                "- UPDATE：对某条旧记忆的补充或细节细化，提供 target_id 与合并后的 merged_content\n"
                "- INVALIDATE：与某条旧记忆存在事实/职责/技术选型/习惯冲突（旧信息已过时），提供 target_id 将旧记忆标记失效并写入新记忆\n"
                '严格返回 JSON：{"action":"ADD|UPDATE|INVALIDATE|NOOP","target_id":"数字ID或空","merged_topic":"","merged_content":"","reason":""}\n\n'
                f"候选新记忆：{json.dumps({'category': candidate.category, 'topic': candidate.topic, 'content': candidate.content}, ensure_ascii=False)}\n"
                f"已有相似记忆：{existing_json}"
            )
            resp = await chat.chat(
                ChatRequest(
                    messages=[
                        Message(role="system", content="你是长期记忆冲突检测与演化裁判，只输出合法 JSON。"),
                        Message(role="user", content=prompt),
                    ],
                    temperature=0.0,
                    max_tokens=300,
                )
            )
            raw = resp.message.content.strip()
            s, e = raw.find("{"), raw.rfind("}")
            if s >= 0 and e > s:
                parsed = json.loads(raw[s : e + 1])
                act_str = str(parsed.get("action", "ADD")).upper()
                if act_str in {a.value for a in MemoryAction}:
                    tid_raw = str(parsed.get("target_id") or "").strip()
                    target_id = int(tid_raw) if tid_raw.isdigit() else 0
                    return EvolutionDecision(
                        action=MemoryAction(act_str),
                        target_id=target_id,
                        merged_topic=str(parsed.get("merged_topic") or candidate.topic).strip(),
                        merged_content=str(parsed.get("merged_content") or candidate.content).strip(),
                        reason=str(parsed.get("reason") or ""),
                    )

        # 离线确定性语义槽位、极性、包含与互斥检测（遍历相似候选择优匹配）
        cand_prof = _analyze_statement(candidate.content)
        best_decision = EvolutionDecision(action=MemoryAction.ADD, reason="无冲突新增")
        best_conf = 0.0
        for rec in similar:
            if rec.status != "active":
                continue
            decision, conf = _decide_pair_offline(candidate, rec, cand_prof)
            if decision.action != MemoryAction.ADD and conf > best_conf:
                best_decision = decision
                best_conf = conf
        return best_decision

    async def evolve(
        self,
        tenant_id: int,
        user_id: int,
        session_id: int,
        candidates: list[CandidateMemory],
        chat: ChatProvider | None = None,
        chat_configured: bool = False,
    ) -> list[dict[str, object]]:
        outcomes: list[dict[str, object]] = []
        for cand in candidates:
            content = " ".join(cand.content.split())
            if not content or cand.category not in VALID_MEMORY_CATEGORIES:
                continue
            cand.content = content
            # 1. 原文精确匹配快速跳过
            if await self._store.has_exact_active(tenant_id, user_id, content):
                outcomes.append({"action": MemoryAction.NOOP.value, "content": content})
                continue

            # 2. 混合检索该用户 Top-5 相似有效记忆
            similar = await self._store.search_active(tenant_id, user_id, content, top_k=5)
            decision = await self.decide_evolution(cand, similar, chat=chat, chat_configured=chat_configured)

            # 3. 执行四类演化动作之一
            valid_ids = {m.id for m in similar}
            if decision.action == MemoryAction.NOOP:
                outcomes.append({"action": MemoryAction.NOOP.value, "target_id": decision.target_id, "content": content})
            elif decision.action == MemoryAction.UPDATE and decision.target_id in valid_ids:
                await self._store.update_memory(
                    tenant_id,
                    user_id,
                    decision.target_id,
                    decision.merged_topic or cand.topic,
                    decision.merged_content or content,
                )
                outcomes.append({"action": MemoryAction.UPDATE.value, "target_id": decision.target_id, "content": decision.merged_content or content})
            elif decision.action == MemoryAction.INVALIDATE and decision.target_id in valid_ids:
                new_id = await self._store.invalidate_and_replace(tenant_id, user_id, session_id, decision.target_id, cand)
                outcomes.append({"action": MemoryAction.INVALIDATE.value, "target_id": decision.target_id, "new_id": new_id, "content": content})
            else:
                new_id = await self._store.add_memory(tenant_id, user_id, session_id, cand)
                outcomes.append({"action": MemoryAction.ADD.value, "new_id": new_id, "content": content})
        return outcomes
