from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from app.config import Settings
from app.core.agent.model.provider import ChatProvider
from app.infra.llm.chat import LocalDeterministicPlanner, OpenAIChatProvider
from app.infra.llm.embedding import EmbeddingProvider, LocalHashEmbedder, OpenAIEmbeddingProvider
from app.infra.llm.rerank import LocalFeatureReranker, RemoteReranker, RerankProvider
from app.infra.llm.vlm import ExternalVLMClient
from app.infra.llm.web_search import WebSearchClient
from app.infra.vector.pgvector import STORAGE_EMBEDDING_DIM


def sanitize_base_url(raw: str) -> str:
    if not raw:
        return ""
    parts = urlsplit(raw)
    host = parts.hostname or ""
    if parts.port:
        host = f"{host}:{parts.port}"
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


@dataclass(slots=True)
class ResolvedProviders:
    chat: ChatProvider
    chat_configured: bool
    chat_source: str
    chat_model: str
    chat_base_url: str
    embedding: EmbeddingProvider
    embedding_mode: str
    embedding_model: str
    rerank: RerankProvider
    rerank_configured: bool
    rerank_source: str
    vlm: ExternalVLMClient | None
    vlm_configured: bool
    web_search: WebSearchClient
    web_search_configured: bool

    def to_runtime_status(self) -> dict[str, Any]:
        return {
            "chat_configured": self.chat_configured,
            "chat_source": self.chat_source,
            "chat_model": self.chat_model,
            "chat_base_url": self.chat_base_url,
            "embedding_mode": self.embedding_mode,
            "embedding_model": self.embedding_model,
            "rerank_configured": self.rerank_configured,
            "rerank_source": self.rerank_source,
            "vlm_configured": self.vlm_configured,
            "web_search_configured": self.web_search_configured,
        }


class ProviderResolver:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    def resolve_from_config(self, tenant_config: dict[str, Any] | None = None, override_embedding_model: str = "") -> ResolvedProviders:
        cfg = tenant_config or {}
        s = self._settings

        # 1. 解析 Chat 模型提供方（租户配置优先于环境变量）
        t_chat_key = str(cfg.get("openai_api_key") or "").strip()
        t_chat_url = str(cfg.get("openai_base_url") or "").strip()
        t_chat_model = str(cfg.get("openai_chat_model") or "").strip()
        if t_chat_key:
            chat_base = t_chat_url or s.openai_base_url or "https://api.openai.com/v1"
            chat_model = t_chat_model or s.openai_chat_model or "deepseek-chat"
            chat: ChatProvider = OpenAIChatProvider(chat_base, t_chat_key, chat_model)
            chat_configured, chat_source, chat_url_clean = True, "tenant", sanitize_base_url(chat_base)
        elif s.openai_api_key.strip():
            chat_base = s.openai_base_url or "https://api.openai.com/v1"
            chat_model = s.openai_chat_model or "deepseek-chat"
            chat = OpenAIChatProvider(chat_base, s.openai_api_key.strip(), chat_model)
            chat_configured, chat_source, chat_url_clean = True, "env", sanitize_base_url(chat_base)
        else:
            chat = LocalDeterministicPlanner()
            chat_configured, chat_source, chat_model, chat_url_clean = False, "local", "", ""

        # 2. 解析 Embedding 提供方，支持 Qwen3-Embedding / BGE-M3 / BGE-Large-ZH 与内置确定性向量
        emb_url = str(cfg.get("embedding_api_url") or "").strip() or s.embedding_api_url.strip()
        emb_key = str(cfg.get("embedding_api_key") or "").strip() or s.embedding_api_key.strip()
        emb_model = override_embedding_model.strip() or str(cfg.get("embedding_model") or "").strip() or s.embedding_model.strip()
        if emb_url and emb_key and emb_model and emb_model != "local-hash-384":
            embedding: EmbeddingProvider = OpenAIEmbeddingProvider(emb_url, emb_key, emb_model, STORAGE_EMBEDDING_DIM)
            emb_mode = "remote"
        else:
            embedding = LocalHashEmbedder(STORAGE_EMBEDDING_DIM)
            emb_mode = "local"
            emb_model = "local-hash-384"

        # 3. 解析 Rerank 提供方
        t_rr_url = str(cfg.get("rerank_api_url") or "").strip()
        t_rr_key = str(cfg.get("rerank_api_key") or "").strip()
        t_rr_model = str(cfg.get("rerank_model") or "").strip()
        if t_rr_url and t_rr_key:
            rerank: RerankProvider = RemoteReranker(t_rr_url, t_rr_key, t_rr_model, s.rerank_api_format)
            rerank_configured, rerank_source = True, "tenant"
        elif s.rerank_api_url.strip() and s.rerank_api_key.strip():
            rerank = RemoteReranker(s.rerank_api_url.strip(), s.rerank_api_key.strip(), s.rerank_model.strip(), s.rerank_api_format)
            rerank_configured, rerank_source = True, "env"
        else:
            rerank = LocalFeatureReranker()
            rerank_configured, rerank_source = False, "local"

        # 4. 解析外部 VLM 与 WebSearch 配置
        vlm_url = str(cfg.get("vlm_api_url") or "").strip() or s.vlm_api_url.strip()
        vlm_key = str(cfg.get("vlm_api_key") or "").strip() or s.vlm_api_key.strip()
        vlm_model = str(cfg.get("vlm_model") or "").strip() or s.vlm_model.strip()
        vlm = ExternalVLMClient(vlm_url, vlm_key, vlm_model) if vlm_url else None

        ws_url = str(cfg.get("web_search_api_url") or "").strip() or s.web_search_api_url.strip()
        ws_key = str(cfg.get("web_search_api_key") or "").strip() or s.web_search_api_key.strip()
        ws_provider = str(cfg.get("web_search_provider") or "").strip() or s.web_search_provider.strip()
        web_search = WebSearchClient(ws_url, ws_key, ws_provider)

        return ResolvedProviders(
            chat=chat,
            chat_configured=chat_configured,
            chat_source=chat_source,
            chat_model=chat_model,
            chat_base_url=chat_url_clean,
            embedding=embedding,
            embedding_mode=emb_mode,
            embedding_model=emb_model,
            rerank=rerank,
            rerank_configured=rerank_configured,
            rerank_source=rerank_source,
            vlm=vlm,
            vlm_configured=vlm is not None,
            web_search=web_search,
            web_search_configured=bool(ws_key),
        )
