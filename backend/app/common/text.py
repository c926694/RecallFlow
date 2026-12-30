import re
import unicodedata

import jieba

jieba.setLogLevel(60)

_HAN_RE = re.compile(r"[\u4e00-\u9fff]")
_WS_RE = re.compile(r"\s+")


def normalize_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def truncate_chars(text: str, max_chars: int) -> str:
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    if max_chars == 1:
        return "…"
    return text[: max_chars - 1] + "…"


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    han_count = len(_HAN_RE.findall(text))
    other_count = len(text) - han_count
    # 中文字符按约 1.5 字每 Token、英文及数字按约 4 字符每 Token 估算
    return max(1, int(han_count / 1.5 + other_count / 4.0))


def search_terms(text: str) -> tuple[list[str], list[str]]:
    lowered = text.lower()
    terms: list[str] = []
    bigrams: list[str] = []
    word_buf: list[str] = []
    prev_han = ""

    def flush_word() -> None:
        if word_buf:
            terms.append("".join(word_buf))
            word_buf.clear()

    for ch in lowered:
        if "\u4e00" <= ch <= "\u9fff":
            flush_word()
            terms.append(ch)
            if prev_han:
                bigrams.append(prev_han + ch)
            prev_han = ch
        elif ch.isalnum() or (word_buf and unicodedata.category(ch).startswith("M")):
            prev_han = ""
            word_buf.append(ch)
        else:
            flush_word()
            prev_han = ""
    flush_word()

    # 补充 jieba 中文词项提升短语精确匹配能力
    if _HAN_RE.search(lowered):
        for seg in jieba.cut_for_search(lowered):
            token = seg.strip()
            if len(token) >= 2 and _HAN_RE.search(token):
                terms.append(token)
    return terms, bigrams


def search_text(text: str) -> str:
    terms, bigrams = search_terms(text)
    return " ".join(terms + bigrams)


_STOP_PARTICLES = frozenset(
    "的了在是和与及或对中有呢吗么吧啊把被从向按将给为于上下内外个种类这那哪该其各每什多几"
)
_STOP_TERMS = frozenset(
    {
        *tuple(_STOP_PARTICLES),
        "什么",
        "是什么",
        "哪些",
        "有哪些",
        "多少",
        "是多少",
        "如何",
        "怎么",
        "怎样",
        "为什么",
        "为何",
        "请问",
        "分别",
        "分别是",
        "以及",
        "或者",
        "关于",
        "根据",
        "按照",
        "通过",
        "进行",
        "可以",
        "需要",
        "是否",
        "能否",
        "有没有",
        "有什么",
        "多长",
        "多久",
        "what",
        "how",
        "why",
        "which",
        "who",
        "whom",
        "whose",
        "when",
        "where",
        "is",
        "are",
        "was",
        "were",
        "be",
        "been",
        "being",
        "the",
        "a",
        "an",
        "in",
        "of",
        "to",
        "and",
        "or",
        "for",
        "with",
        "on",
        "at",
        "by",
        "from",
        "as",
        "into",
        "under",
        "about",
        "that",
        "this",
        "these",
        "those",
        "it",
        "its",
        "your",
        "our",
        "their",
        "can",
        "should",
        "would",
        "could",
        "does",
        "do",
        "did",
        "according",
    }
)
GENERIC_DOMAIN_TERMS = frozenset(
    {
        "公司",
        "企业",
        "集团",
        "科技",
        "星云",
        "星云科技",
        "云枢",
        "平台",
        "系统",
        "服务",
        "模块",
        "方案",
        "规范",
        "标准",
        "要求",
        "规定",
        "政策",
        "制度",
        "流程",
        "管理",
        "配置",
        "设置",
        "支持",
        "使用",
        "员工",
        "团队",
        "部门",
        "用户",
        "项目",
        "版本",
        "文档",
        "手册",
        "说明",
        "介绍",
        "架构",
        "上限",
        "最高",
        "最大",
        "最小",
        "最低",
        "时间",
        "周期",
        "方式",
        "原则",
        "内容",
        "信息",
        "数据",
        "结果",
        "处理",
        "场景",
    }
)


def canonicalize_ascii_token(token: str) -> str:
    if len(token) < 3 or not token.isascii() or not token.isalpha():
        return token
    token = token.lower()
    if len(token) >= 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) >= 5 and token.endswith(("shes", "ches", "xes", "sses", "zzes", "oes")):
        return token[:-2]
    if token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def expand_stem_tokens(tokens: list[str]) -> set[str]:
    return set(tokens) | {canonicalize_ascii_token(token) for token in tokens}


_VERSION_V_RE = re.compile(
    r"(?<![a-z0-9._-])v(\d+(?:\.\d+)*(?:\.x)?)(?![a-z0-9.%])",
    re.IGNORECASE,
)
_VERSION_DOT_RE = re.compile(
    r"(?<![a-z0-9.%-])(\d+\.\d+(?:\.\d+)*|\d+\.x)(?!\s*(?:%|ms|us|ns|s\b|kb|mb|gb|tb|mib|gib|kib|秒|毫秒|分钟|小时|天|日|周|月|年|万|亿|千|百|次|倍|元|美元|人|个|条|页|篇))",
    re.IGNORECASE,
)
_LATIN_TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._/\-]*[A-Za-z0-9]|[A-Za-z]{2,}")
_CODE_ID_RE = re.compile(r"(?<![A-Za-z0-9])(?:[A-Za-z]+\d+[A-Za-z0-9._-]*|\d+[A-Za-z]+[A-Za-z0-9._-]*)(?![A-Za-z0-9])")
_ASCII_WORD_RE = re.compile(r"(?<![a-z0-9])[a-z]+(?![a-z0-9])")
_TSQUERY_TOKEN_RE = re.compile(r"[0-9a-z\u4e00-\u9fff]+")


def extract_latin_word_bigrams(text: str) -> set[str]:
    lowered = text.lower()
    pairs: set[str] = set()
    previous_word = ""
    previous_end = 0
    for match in _ASCII_WORD_RE.finditer(lowered):
        raw_word = match.group()
        word = canonicalize_ascii_token(raw_word) if raw_word not in _STOP_TERMS else ""
        if word in _STOP_TERMS:
            word = ""
        if previous_word and word and not lowered[previous_end:match.start()].strip(" \t-_"):
            pairs.add(f"{previous_word} {word}")
        previous_word = word
        previous_end = match.end()
    return pairs


def _canonical_version(raw: str) -> str:
    low = raw.strip().lower()
    if low.startswith("v") and len(low) >= 2 and low[1].isdigit():
        body = low[1:]
        # 带点号的版本（如 v2.0 / v1.x）归一化为无前缀数字串，单段版本（如 v3）保留 v 前缀避免与普通数字混淆
        return body if "." in body else low
    return low


def extract_version_tokens(text: str) -> set[str]:
    if not text:
        return set()
    versions: set[str] = set()
    for match in _VERSION_V_RE.finditer(text):
        versions.add(_canonical_version("v" + match.group(1)))
    for match in _VERSION_DOT_RE.finditer(text):
        # 排除明显属于 IPv4/多段日期的 4 段数字（如 10.0.0.1），保留 2~3 段软件/协议版本
        val = match.group(1).lower()
        if val.count(".") <= 2:
            versions.add(val)
    return versions


def extract_distinctive_identifiers(text: str) -> tuple[set[str], set[str]]:
    # 返回 (all_distinctive_ids, strict_entity_ids)
    # strict_entity_ids 仅包含高辨识度专有代码/型号/驼峰或带连字符点号标识符，避免普通英文实词误判
    if not text:
        return set(), set()
    has_cjk = _HAN_RE.search(text) is not None
    all_ids: set[str] = set()
    strict_ids: set[str] = set()

    for match in _CODE_ID_RE.finditer(text):
        tok = match.group(0).strip("._-/").lower()
        if not tok or tok in _STOP_TERMS or tok in GENERIC_DOMAIN_TERMS:
            continue
        # 排除纯数值带常见计量单位（如 800ms、2400ms、1200ms、150ms、64mb、180s 等）
        if re.fullmatch(r"\d+(?:ms|us|ns|s|m|h|d|kb|mb|gb|tb|mib|gib|kib|hz|khz|mhz|ghz|px|pt|em)", tok):
            continue
        all_ids.add(tok)
        strict_ids.add(tok)

    for match in _LATIN_TOKEN_RE.finditer(text):
        raw_tok = match.group(0).strip("._-/")
        if not raw_tok:
            continue
        low = raw_tok.lower()
        if low in _STOP_TERMS or low in GENERIC_DOMAIN_TERMS:
            continue
        has_digit = any(ch.isdigit() for ch in raw_tok)
        has_dot_or_under = ("." in raw_tok) or ("_" in raw_tok)
        hyphen_count = raw_tok.count("-")
        is_camel = any(a.islower() and b.isupper() for a, b in zip(raw_tok, raw_tok[1:])) or (
            len(raw_tok) >= 3 and raw_tok[0].isupper() and raw_tok[1].isupper() and any(ch.islower() for ch in raw_tok[2:])
        )
        is_all_upper = len(raw_tok) >= 2 and raw_tok.isupper() and raw_tok.isalpha()
        is_tech_hyphen = hyphen_count >= 2 or (hyphen_count == 1 and raw_tok.islower() and len(raw_tok) >= 5)

        if has_digit or has_dot_or_under or is_camel or is_tech_hyphen:
            if not re.fullmatch(r"\d+(?:ms|us|ns|s|m|h|d|kb|mb|gb|tb|mib|gib|kib)", low):
                all_ids.add(low)
                if len(low) >= 3:
                    strict_ids.add(low)
        elif hyphen_count == 1:
            all_ids.add(low)
        elif has_cjk and len(low) >= 3:
            all_ids.add(low)
        elif is_all_upper and len(low) >= 3:
            all_ids.add(low)

    return all_ids, strict_ids


def extract_keyword_query_terms(query_text: str, max_terms: int = 14) -> list[str]:
    # 1. 按入库分词生成词项，专有标识符拆成可直接匹配 tsv 的原形子词
    terms, bigrams = search_terms(query_text)
    raw_terms = list(dict.fromkeys(t for t in terms if _TSQUERY_TOKEN_RE.fullmatch(t)))
    _, identifiers = extract_distinctive_identifiers(query_text)
    identifier_terms = {t for ident in identifiers for t in _TSQUERY_TOKEN_RE.findall(ident) if not t.isdigit()}

    # 2. 优先保留有效实词，普通中文二元组剔除含虚词的组合
    useful = [
        t for t in raw_terms
        if t not in _STOP_TERMS
        and (len(t) >= 2 or t in identifier_terms)
        and not (len(t) == 2 and _HAN_RE.search(t) and any(ch in _STOP_PARTICLES for ch in t))
    ]
    prioritized = [t for t in useful if t in identifier_terms]
    prioritized.extend(t for t in useful if t not in identifier_terms and t not in GENERIC_DOMAIN_TERMS)

    # 3. 实词不足时补少量领域词或干净二元组，最后为短查询保留原始词项
    if len(prioritized) < 3:
        clean_bigrams = (
            bg for bg in bigrams
            if bg not in _STOP_TERMS and not any(ch in _STOP_PARTICLES for ch in bg)
        )
        prioritized = list(dict.fromkeys([*prioritized, *useful, *clean_bigrams]))[:3]
    if not prioritized:
        prioritized = [t for t in raw_terms if t not in _STOP_TERMS]
    if not prioritized:
        prioritized = [t for t in raw_terms if len(t) >= 2] or raw_terms
    return prioritized[:max_terms]


def extract_content_features(text: str) -> tuple[set[str], set[str], set[str]]:
    norm = normalize_whitespace(text).lower()
    if not norm:
        return set(), set(), set()
    raw_terms, raw_bi = search_terms(norm)
    canonical_terms = {canonicalize_ascii_token(t) for t in raw_terms if t not in _STOP_TERMS}
    versions = extract_version_tokens(text)

    content_terms = {
        t for t in canonical_terms if t not in _STOP_TERMS and (len(t) >= 2 or t.isdigit())
    }
    content_terms.update(versions)
    if not content_terms:
        content_terms = canonical_terms - _STOP_TERMS

    char_bi: set[str] = set()
    for bg in raw_bi:
        if bg not in _STOP_TERMS and not any(ch in _STOP_PARTICLES for ch in bg):
            char_bi.add(bg)
    for tok in content_terms:
        if _HAN_RE.search(tok):
            for i in range(1, len(tok)):
                pair = tok[i - 1 : i + 1]
                if pair not in _STOP_TERMS and not any(ch in _STOP_PARTICLES for ch in pair):
                    char_bi.add(pair)

    # 单个孤立阿拉伯数字（如版本号 3.0 拆分后的 "3"、"0" 或条目序号 "1"）不作为高辨识度专属词项，防止弱匹配误召
    specific_terms = {
        t
        for t in content_terms
        if t not in GENERIC_DOMAIN_TERMS and not (len(t) == 1 and t.isdigit())
    }
    return content_terms, specific_terms, char_bi
