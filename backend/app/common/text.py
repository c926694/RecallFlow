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
