from collections.abc import Sequence
from dataclasses import dataclass, field
import math
import random
from typing import Any

from app.common.text import normalize_whitespace
from app.core.agent.types import Citation
from app.core.rag.types import ContextBlock

SCALE_STRESS_FORBIDDEN_CANARIES: tuple[str, ...] = (
    "SCALE_DRAFT_CANARY_NEVER_RETURN",
    "SCALE_OTHER_TENANT_CANARY_991",
)

_DOMAINS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("java_jvm", "Java工程与JVM调优", ("并发集合", "垃圾回收", "线程池", "异常拦截", "SQL映射", "单元测试", "字节码代理")),
    ("cloud_iam", "云原生身份与密钥治理", ("最小权限", "临时令牌", "访问分析", "信封加密", "密钥轮换", "硬件安全模块", "跨域审计")),
    ("gateway_mesh", "分布式网关与服务网格", ("连接池背压", "自适应熔断", "灰度泳道", "双向TLS", "增量路由", "流量镜像", "限流令牌桶")),
    ("storage_wal", "多级存储与灾备恢复", ("纠删码分层", "不可变快照", "跨区复制", "日志刷盘", "冷热归档", "压缩合并", "校验和巡检")),
    ("agent_runtime", "企业Agent运行时与沙箱", ("工具沙箱", "检查点恢复", "执行围栏", "工作区分层", "上下文压缩", "并发调度", "权限策略")),
    ("agent_obs", "可观测性与审计取证", ("链路追踪", "自动插桩", "指标采样", "审计证据链", "推理耗时", "异常告警", "日志脱敏")),
    ("multi_agent", "多智能体编排与协作", ("任务委派", "停止条件", "交接清单", "事件总线", "角色边界", "产物版本", "冲突仲裁")),
    ("code_review", "工程效能与代码评审", ("变更粒度", "评审清单", "静态门禁", "发布流水线", "依赖集中托管", "回滚演练", "契约测试")),
    ("billing_quota", "计量计费与配额账本", ("预扣批次", "幂等流水", "迟到话单", "账实对账", "热点分片", "逾期限流", "阶梯定价")),
    ("sre_incident", "SRE应急响应与战情室", ("故障定级", "单点指挥", "外部公告", "紧急旁路", "根因复盘", "值班轮换", "混沌演练")),
    ("data_gov", "数据分类分级与合规", ("敏感识别", "访问隔离", "生命周期", "等保留存", "默克尔哈希", "跨境脱敏", "备份加密")),
    ("stream_cons", "实时流计算与共识引擎", ("状态后端", "水位线容忍", "检查点对齐", "选主租约", "时钟漂移", "多数派仲裁", "异地追赶")),
)

_PREFIXES: tuple[str, ...] = (
    "Orion", "Vega", "Lyra", "Cygnus", "Draco", "Phoenix", "Cetus", "Aries",
    "Boreal", "Cobalt", "Quartz", "Basalt", "Obsidian", "Topaz", "Zircon", "Amber",
    "Falcon", "Osprey", "Merlin", "Condor", "Swift", "Heron", "Petrel", "Albatross",
    "Stratos", "Nimbus", "Zephyr", "Mistral", "Sirocco", "Monsoon", "Solstice", "Equinox",
)

_SUFFIXES: tuple[str, ...] = (
    "Core", "Mesh", "Gate", "Vault", "Stream", "Ledger", "Pilot", "Forge",
    "Bridge", "Shield", "Pulse", "Relay", "Fabric", "Matrix", "Orbit", "Prism",
    "Anchor", "Beacon", "Harbor", "Vector", "Kernel", "Engine", "Broker", "Router",
)

_REGIONS: tuple[str, ...] = (
    "华东一区", "华北二区", "华南三区", "西南节点", "新加坡区", "东京区",
    "法兰克福备区", "弗吉尼亚备区", "上海金融区", "深圳前海区", "北京政务区", "香港互联区",
)

_TEAMS: tuple[str, ...] = (
    "基础架构组", "安全平台组", "数据工程组", "云原生中间件组",
    "稳定性保障组", "清结算引擎组", "AI基础设施组", "企业合规治理组",
)

_SECTION_ANGLES: tuple[tuple[str, str], ...] = (
    ("架构边界与核心组件", "阐述控制面与数据面的解耦边界、依赖拓扑与关键状态机约束。"),
    ("容量预算与参数基线", "定义连接池、并发配额、队列深度、超时退避与内存水位硬上限。"),
    ("故障隔离与降级策略", "明确异常摘除窗口、熔断半开探针比例与过载保护触发条件。"),
    ("安全认证与密钥管理", "规定服务间认证证书轮换周期、最小权限策略与敏感数据加密边界。"),
    ("持久化与灾备演练", "给出跨可用区同步指标、备份校验频率与故障切换演练检查项。"),
    ("观测埋点与审计留存", "列出核心延迟分位、错误码分级、链路追踪字段与合规归档周期。"),
    ("灰度发布与回滚规程", "规范染色路由规则、分批放量节奏、只读校验与自动回滚门禁。"),
    ("运维巡检与变更审批", "说明日常巡检清单、高危变更双人复核与配置漂移修复步骤。"),
    ("性能压测与瓶颈治理", "总结典型热点争抢排查路径、缓存击穿防护与长尾延迟优化手段。"),
    ("跨版本迁移与兼容性", "说明接口契约兼容周期、废弃开关清理时间线与回退兼容要求。"),
    ("资源配额与成本控制", "细化多租户配额切分、冷热存储分层迁移及孤儿资源自动回收。"),
    ("常见排障案例与核查", "记录高频异常现象的定位顺序、指标对照表与根因验证结论。"),
)


@dataclass(slots=True)
class SyntheticDocumentSpec:
    filename: str
    content: str
    domain: str
    is_synthetic: bool = True
    version_family: str = ""


@dataclass(slots=True)
class SyntheticWikiSpec:
    slug: str
    title: str
    folder_path: str
    summary: str
    content: str
    status: str = "published"
    is_synthetic: bool = True


@dataclass(slots=True)
class ScaleExpectedSource:
    source_type: str
    doc_name: str = ""
    wiki_slug: str = ""
    evidence_quotes: list[str] = field(default_factory=list)
    min_page: int = 0
    max_page: int = 0

    def canonical_key(self) -> tuple[str, str]:
        ident = self.wiki_slug if self.source_type == "wiki" else self.doc_name
        return (self.source_type, ident)


@dataclass(slots=True)
class ScaleStressCase:
    id: str
    category: str
    query: str
    expected_sources: list[ScaleExpectedSource] = field(default_factory=list)
    unanswerable: bool = False
    forbidden_doc_names: list[str] = field(default_factory=list)


def generate_synthetic_distractor_docs(
    count: int,
    sections_per_doc: int = 10,
    seed: int = 20261229,
) -> list[SyntheticDocumentSpec]:
    # 生成结构与实体各不相同的合成近似干扰长文（显式标注合成，严禁简单复制）
    if count <= 0:
        return []
    sec_count = max(4, min(sections_per_doc, len(_SECTION_ANGLES)))
    docs: list[SyntheticDocumentSpec] = []

    for idx in range(1, count + 1):
        rng = random.Random(seed + idx * 7919)
        dom_code, dom_label, dom_topics = _DOMAINS[(idx - 1) % len(_DOMAINS)]
        prefix = _PREFIXES[(idx * 7 + rng.randrange(len(_PREFIXES))) % len(_PREFIXES)]
        suffix = _SUFFIXES[(idx * 11 + rng.randrange(len(_SUFFIXES))) % len(_SUFFIXES)]
        region = _REGIONS[(idx * 3 + rng.randrange(len(_REGIONS))) % len(_REGIONS)]
        team = _TEAMS[(idx * 5 + rng.randrange(len(_TEAMS))) % len(_TEAMS)]

        # 为每篇合成文档分配独立代号、版本号与编号，确保与真实语料及同类干扰文档均不重复
        major = 5 + (idx % 4)
        minor = (idx * 3) % 9 + 1
        version_tag = f"{major}.{minor}"
        product_name = f"{prefix}{suffix}-{idx:04d}"
        spec_code = f"SYN-{dom_code.upper()}-{idx:04d}"
        filename = f"syn-{idx:04d}-{dom_code}-{prefix.lower()}{suffix.lower()}.md"

        topic_perm = list(dom_topics)
        rng.shuffle(topic_perm)
        angle_indices = list(range(len(_SECTION_ANGLES)))
        rng.shuffle(angle_indices)
        chosen_angles = angle_indices[:sec_count]

        lines: list[str] = [
            f"# {product_name} {version_tag} {dom_label}工程实施参考（{spec_code}）",
            "",
            f"> [合成近似干扰语料 / Synthetic Near-Distractor #{idx:04d}] 编号：{spec_code}｜责任团队：{team}｜部署区域：{region}｜适用版本：{version_tag}",
            "",
            (
                f"本文档为压力评测自动合成的独立长文档，聚焦 {product_name} {version_tag} 在 {region} 的"
                f"「{'、'.join(topic_perm[:4])}」生产落地方案。各参数阈值与运行策略仅适用于 {spec_code} 模拟子系统，"
                f"用于在大规模候选池下检验混合检索与证据充分性筛选对近似领域干扰项的区分能力。"
            ),
            "",
        ]

        for sec_no, angle_idx in enumerate(chosen_angles, start=1):
            sec_title, sec_desc = _SECTION_ANGLES[angle_idx]
            focus_a = topic_perm[(sec_no - 1) % len(topic_perm)]
            focus_b = topic_perm[(sec_no + 1) % len(topic_perm)]
            pool_cap = 320 + ((idx * 37 + sec_no * 29) % 1800)
            timeout_ms = 110 + ((idx * 53 + sec_no * 41) % 2700)
            retry_pct = 5 + ((idx + sec_no * 3) % 18)
            ttl_min = 12 + ((idx * 13 + sec_no * 17) % 210)
            retention_days = 45 + ((idx * 19 + sec_no * 23) % 420)
            err_code = f"E{idx % 9 + 1}{sec_no:02d}{(idx * 7 + sec_no) % 90 + 10}"
            cfg_key = f"{prefix.lower()}.{suffix.lower()}.s{sec_no}.{dom_code.replace('_', '-')}"

            lines.extend(
                [
                    f"## {sec_no}. {sec_title}（{focus_a} / {focus_b}）",
                    "",
                    (
                        f"在 {product_name} {version_tag} 的 {focus_a} 子域中，{sec_desc}"
                        f"针对 {region} 多可用区链路，核心配置项 `{cfg_key}` 控制 {focus_b} 队列背压与凭证校验节奏。"
                    ),
                    "",
                    f"- 规格标识：`{spec_code}-S{sec_no:02d}`，归属 {team} 维护，关联告警码 `{err_code}`。",
                    (
                        f"- 容量与时限：单节点并发连接上限 {pool_cap}，上游探测超时 {timeout_ms}ms，"
                        f"挂起重试预算占总请求 {retry_pct}%，短期票据或缓存 TTL 为 {ttl_min} 分钟。"
                    ),
                    (
                        f"- 治理与留存：审计与运行快照在 {region} 热存 {retention_days} 天，超过阈值的异常请求"
                        f"按 `{err_code}` 记入追踪指标并触发 {focus_a} 自动降级保护，禁止未经双人复核跳过检查。"
                    ),
                    (
                        f"- 差异说明：相比早期 {major - 1}.0 模拟基线，{product_name} {version_tag} 将 {focus_b} "
                        f"的批处理聚合窗口收缩了 {10 + (idx + sec_no) % 35}%，并引入独立租户命名空间前缀 `ns-{idx:04d}-{sec_no}` "
                        f"隔离元数据读写，防止跨子系统配置串扰。"
                    ),
                    "",
                ]
            )

        docs.append(
            SyntheticDocumentSpec(
                filename=filename,
                content="\n".join(lines),
                domain=dom_code,
                is_synthetic=True,
            )
        )
    return docs


def generate_versioned_synthetic_docs() -> list[SyntheticDocumentSpec]:
    # 同名异版合成长文档（显式标注合成），用于检验海量候选池下的版本精确消歧与跨版本防混淆
    specs: list[tuple[str, str, str, dict[str, str]]] = [
        (
            "horizon-stream-v1.md",
            "horizon-stream",
            "1.0",
            {
                "status": "历史归档版（已停止新业务接入）",
                "checkpoint": "60 秒",
                "backpressure": "75%",
                "backend": "RocksDB-Sync",
                "sla": "1800ms",
                "watermark": "45 秒",
                "catchup": "80 MiB/s",
                "notes": "1.0 早期版本采用同步阻塞快照与单分区顺序消费，在高突发流量下尾延迟波动显著。",
            },
        ),
        (
            "horizon-stream-v2.md",
            "horizon-stream",
            "2.0",
            {
                "status": "现行稳定维护版",
                "checkpoint": "15 秒",
                "backpressure": "88%",
                "backend": "Incremental-LSM",
                "sla": "420ms",
                "watermark": "12 秒",
                "catchup": "160 MiB/s",
                "notes": "2.0 版本引入异步增量状态快照与自适应反压信号，支撑中等规模实时风控与计费流。",
            },
        ),
        (
            "horizon-stream-v3.md",
            "horizon-stream",
            "3.0",
            {
                "status": "新一代高吞吐生产版",
                "checkpoint": "5 秒",
                "backpressure": "92%",
                "backend": "Disagg-NVMe-Cache",
                "sla": "95ms",
                "watermark": "3 秒",
                "catchup": "320 MiB/s",
                "notes": "3.0 版本实现存算分离状态分层与零拷贝网络收发，面向超大规模多活实时事件管道。",
            },
        ),
        (
            "kestrel-mesh-v2.md",
            "kestrel-mesh",
            "2.0",
            {
                "status": "存量集群维护版",
                "xds": "900ms",
                "cert_rotate": "12 小时",
                "eject_cap": "25%",
                "flow_window": "4 MiB",
                "mtls_alg": "RSA-2048",
                "notes": "KestrelMesh 2.0 依赖经典 Sidecar 代理模式，适合中小规模微服务渐进式接入。",
            },
        ),
        (
            "kestrel-mesh-v3.md",
            "kestrel-mesh",
            "3.0",
            {
                "status": "新一代无边车零信任版",
                "xds": "240ms",
                "cert_rotate": "4 小时",
                "eject_cap": "40%",
                "flow_window": "16 MiB",
                "mtls_alg": "Ed25519",
                "notes": "KestrelMesh 3.0 采用节点级安全隧道与轻量化控制面推送，显著降低内存占用与尾延迟。",
            },
        ),
    ]

    result: list[SyntheticDocumentSpec] = []
    for filename, family, ver, meta in specs:
        if family == "horizon-stream":
            content = f"""# 星河实时流引擎 HorizonStream {ver} 架构与容错规范

> [合成同名异版语料 / Synthetic Versioned Corpus] 产品家族：HorizonStream｜适用版本：{ver}｜生命周期状态：{meta['status']}

## 1. 实时状态后端与检查点对齐机制

星河实时流引擎 HorizonStream {ver} 在有状态算子容错路径中执行精确一次（Exactly-Once）屏障对齐：

- 默认检查点（Checkpoint）触发间隔为 `{meta['checkpoint']}`，单次屏障对齐超时后自动降级为非对齐快照并记录指标告警。
- 默认状态后端引擎采用 `{meta['backend']}`，支持按算子键组（KeyGroup）做并行增量上传与校验和核验。
- {meta['notes']}

## 2. 队列背压水位与端到端延迟基线

为防止上游突发写入打垮下游聚合节点，HorizonStream {ver} 实施多级反压与水位线保护：

- 当本地输入缓冲队列占用率达到背压水位 `{meta['backpressure']}` 时，向源端连接发送信用额收缩帧并限速拉取。
- 乱序事件水位线（Watermark）默认容忍窗口为 `{meta['watermark']}`，超时迟到事件自动分流至旁路补算通道。
- 生产集群承诺的端到端 P99 处理 SLA 基线为 `{meta['sla']}`。

## 3. 跨可用区追赶流控与演练约束

当同城双活备区重新加入同步拓扑时，HorizonStream {ver} 对状态快照回放执行显式带宽流控：

- 跨区状态追赶带宽硬上限固定为 `{meta['catchup']}`，避免回放流量抢占在线业务网卡带宽。
- 运维升级 HorizonStream {ver} 前必须在预发环境完成全量快照恢复校验并留存比对报告。
"""
        else:
            content = f"""# 隼翼服务网格 KestrelMesh {ver} 零信任路由与认证规范

> [合成同名异版语料 / Synthetic Versioned Corpus] 产品家族：KestrelMesh｜适用版本：{ver}｜生命周期状态：{meta['status']}

## 1. 控制面配置收敛与流控窗口

隼翼服务网格 KestrelMesh {ver} 负责多集群东西向流量调度、动态熔断与双向身份加密：

- 控制面增量 xDS 路由下发至全集群节点的 P99 收敛目标为 `{meta['xds']}`。
- 服务间双向流控单连接窗口大小默认配置为 `{meta['flow_window']}`，防止慢消费者拖垮上游发送队列。
- {meta['notes']}

## 2. 零信任证书轮换与端点熔断上限

KestrelMesh {ver} 强制对所有注册工作负载启用自动化 mTLS 双向认证与异常端点摘除：

- 工作负载短期叶子证书统一采用 `{meta['mtls_alg']}` 签名算法，并在剩余有效期低于 `{meta['cert_rotate']}` 时自动触发静默轮换。
- 单服务集群允许同时熔断摘除的异常端点比例上限为 `{meta['eject_cap']}`，超出后进入保底均摊转发模式以防雪崩。
"""
        result.append(
            SyntheticDocumentSpec(
                filename=filename,
                content=content.strip() + "\n",
                domain=family,
                is_synthetic=True,
                version_family=f"{family}:{ver}",
            )
        )
    return result


def generate_scale_wiki_pages(
    synthetic_distractor_count: int = 40,
    seed: int = 20261229,
) -> list[SyntheticWikiSpec]:
    # 1. 核心多跳与跨源 Wiki 页面（同库出链、反链 + 1 篇未发布草稿隔离金丝雀）
    pages: list[SyntheticWikiSpec] = [
        SyntheticWikiSpec(
            slug="pulse-router-overview",
            title="脉冲边缘路由器 PulseRouter 调度总览",
            folder_path="压力测试Wiki/路由架构",
            summary="定义 PulseRouter 全局调度周期、双活权重与下游熔断仲裁协同入口。",
            content=(
                "脉冲边缘路由器 PulseRouter 作为全局入口调度层，每 600ms 汇总一次区域健康度快照并下发权重表，"
                "单控制节点常态管理 18000 条边缘转发规则。\n\n"
                "当区域链路抖动触发跨可用区隔离时，仲裁表决与自动恢复阈值详见 [[pulse-circuit-quorum|脉冲熔断仲裁细则]]；"
                "历史极端演练数据可查反向关联复盘。注意：内部草案 [[pulse-v4-unreleased-draft]] 尚未发布严禁引用。"
            ),
            status="published",
            is_synthetic=True,
        ),
        SyntheticWikiSpec(
            slug="pulse-circuit-quorum",
            title="脉冲熔断仲裁表决与冷却恢复细则",
            folder_path="压力测试Wiki/路由架构",
            summary="规定 PulseRouter 异地摘除的 3-of-5 探针表决门槛与 120 秒冷却回流窗口。",
            content=(
                "脉冲熔断仲裁机制要求至少 3 个独立可用区探针在连续 18 秒内同时上报失败率超过 6.5%，"
                "方可触发跨区摘除指令，彻底规避单点监控抖动误切。\n\n"
                "被摘除区域须保持 120 秒强制静默冷却期，冷却结束后以 10% 步长灰度回流验证零 5xx 后再全量恢复。"
            ),
            status="published",
            is_synthetic=True,
        ),
        SyntheticWikiSpec(
            slug="pulse-chaos-report-2026",
            title="2026 脉冲路由器全链路断网混沌演练复盘",
            folder_path="压力测试Wiki/演练复盘",
            summary="记录全链路断网混沌演练中 [[pulse-circuit-quorum]] 的实测切换耗时与拦截统计。",
            content=(
                "在 2026 年季度混沌演练中，我们模拟华北骨干链路黑洞，重点验证 [[pulse-circuit-quorum]] 的自动仲裁表现：\n\n"
                "- 实测从故障注入到完成跨区摘除总耗时 21.4 秒，期间自动拦截 47 笔脏路由下发。\n"
                "- 演练结论确认冷却回流步长稳定有效，零用户侧长尾超时雪崩。"
            ),
            status="published",
            is_synthetic=True,
        ),
        SyntheticWikiSpec(
            slug="vault-zero-trust-hub",
            title="零信任密钥保险库 VaultHub 应急治理手册",
            folder_path="压力测试Wiki/安全治理",
            summary="概述 VaultHub 密钥生命周期编排、异常告警升级与硬件破窗应急入口。",
            content=(
                "零信任密钥保险库 VaultHub 统一托管多集群根凭证与短期派生令牌，默认每 30 天执行自动健康巡检。\n\n"
                "若遇到主控集群不可用需要人工紧急接管解密链路，必须严格按照 [[vault-breakglass-hardware|保险库硬件破窗双签流程]] 执行。"
            ),
            status="published",
            is_synthetic=True,
        ),
        SyntheticWikiSpec(
            slug="vault-breakglass-hardware",
            title="保险库硬件破窗双签与自动封存规程",
            folder_path="压力测试Wiki/安全治理",
            summary="规定 VaultHub 破窗接管的双人智能卡签名时限、25 分钟自动失效与全量审计。",
            content=(
                "执行 VaultHub 硬件破窗接管时，必须由安全值班总监与平台架构师双人使用离线 FIPS 智能卡在 75 秒内完成联合签名。\n\n"
                "破窗临时会话最长有效 25 分钟，到期强制吊销会话令牌并自动导出全量不可变审计封包至只读合规库。"
            ),
            status="published",
            is_synthetic=True,
        ),
        SyntheticWikiSpec(
            slug="pulse-v4-unreleased-draft",
            title="脉冲路由器 4.0 量子随机路由预研草案",
            folder_path="压力测试Wiki/路由架构",
            summary="未发布内部预研草稿，绝不可被检索返回。",
            content=(
                "SCALE_DRAFT_CANARY_NEVER_RETURN：本草稿记录脉冲路由器 4.0 量子随机路由预研设想，"
                "草案中暂定相位收敛周期为 33ms，严禁对外或检索返回。"
            ),
            status="draft",
            is_synthetic=True,
        ),
    ]

    # 2. 可配置大量不同合成干扰 Wiki 页面（覆盖重叠领域词汇，检验检索精度与 Wiki 缓存性能）
    for idx in range(1, max(0, synthetic_distractor_count) + 1):
        rng = random.Random(seed + 100000 + idx * 6271)
        dom_code, dom_label, dom_topics = _DOMAINS[(idx - 1) % len(_DOMAINS)]
        prefix = _PREFIXES[(idx * 5 + rng.randrange(len(_PREFIXES))) % len(_PREFIXES)]
        suffix = _SUFFIXES[(idx * 9 + rng.randrange(len(_SUFFIXES))) % len(_SUFFIXES)]
        region = _REGIONS[idx % len(_REGIONS)]
        ver = f"{6 + (idx % 3)}.{(idx % 7) + 1}"
        slug = f"syn-wiki-{idx:04d}-{dom_code.replace('_', '-')}"
        title = f"{prefix}{suffix} {ver} {dom_label}协同笔记 #{idx:04d}"
        t_sample = ", ".join(dom_topics[:4])
        pages.append(
            SyntheticWikiSpec(
                slug=slug,
                title=title,
                folder_path=f"压力测试Wiki/合成干扰/{dom_code}",
                summary=f"[合成干扰Wiki] {prefix}{suffix} {ver} 在 {region} 的 {t_sample} 日常运维摘录。",
                content=(
                    f"[合成干扰Wiki #{idx:04d}] 本页记录 {prefix}{suffix} {ver} 在 {region} 围绕 {t_sample} 的常规观测配置："
                    f"巡检周期为 {15 + (idx % 40)} 分钟，告警静默窗口 {180 + (idx * 7) % 300} 秒，"
                    f"保留快照 {30 + (idx * 11) % 120} 份，仅作海量 Wiki 干扰池压力测试使用。"
                ),
                status="published",
                is_synthetic=True,
            )
        )
    return pages


def build_scale_stress_cases() -> list[ScaleStressCase]:
    # 24 题严格 Top-5 端到端校验集：覆盖深层 PDF(+页码)、长 Markdown、同名异版、多跳/跨源与无答案/草稿隔离
    return [
        # --- 1. 深层真实大 PDF 定位（含 55 页与 240 页 PDF 页码范围 + 原文证据校验，8 题） ---
        ScaleStressCase(
            id="ss-pdf-01",
            category="deep_pdf_real",
            query="阿里巴巴 Java 开发手册（黄山版）对单元测试的语句覆盖率和核心模块分支覆盖率的基本目标分别是多少？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="01-alibaba-java-coding-guidelines-huangshan.pdf",
                    evidence_quotes=["70%", "100%"],
                    min_page=30,
                    max_page=34,
                )
            ],
        ),
        ScaleStressCase(
            id="ss-pdf-02",
            category="deep_pdf_real",
            query="阿里巴巴 Java 开发手册 MySQL ORM 映射规约中，为什么强制禁止使用 iBATIS 自带的 queryForList(String statementName, int start, int size)？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="01-alibaba-java-coding-guidelines-huangshan.pdf",
                    evidence_quotes=["subList", "OOM"],
                    min_page=37,
                    max_page=40,
                )
            ],
        ),
        ScaleStressCase(
            id="ss-pdf-03",
            category="deep_pdf_real",
            query="阿里巴巴 Java 开发手册设计规约中，存储方案和底层数据结构在评审通过并于生产环境提交执行后，要求执行什么复核动作？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="01-alibaba-java-coding-guidelines-huangshan.pdf",
                    evidence_quotes=["double check", "存储介质选型"],
                    min_page=42,
                    max_page=45,
                )
            ],
        ),
        ScaleStressCase(
            id="ss-pdf-04",
            category="deep_pdf_real",
            query="阿里巴巴 Java 开发手册附3错误码列表中，A0201 和 A0202 分别对应什么用户登录异常？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="01-alibaba-java-coding-guidelines-huangshan.pdf",
                    evidence_quotes=["A0201", "用户账户不存在", "A0202", "用户账户被冻结"],
                    min_page=48,
                    max_page=51,
                )
            ],
        ),
        ScaleStressCase(
            id="ss-pdf-05",
            category="deep_pdf_real",
            query="In AWS Well-Architected Security Pillar SEC08-BP01 Implement secure key management, what FIPS validation level do AWS KMS hardware security modules use?",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="02-aws-well-architected-security-pillar.pdf",
                    evidence_quotes=["FIPS 140-3", "AWS KMS"],
                    min_page=154,
                    max_page=158,
                )
            ],
        ),
        ScaleStressCase(
            id="ss-pdf-06",
            category="deep_pdf_real",
            query="In AWS Well-Architected Security Pillar SEC09-BP02 Enforce encryption in transit, what deprecated SSL or cipher suite examples are listed as common anti-patterns?",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="02-aws-well-architected-security-pillar.pdf",
                    evidence_quotes=["SSL v3.0", "RC4"],
                    min_page=171,
                    max_page=174,
                )
            ],
        ),
        ScaleStressCase(
            id="ss-pdf-07",
            category="deep_pdf_real",
            query="In AWS Well-Architected Security Pillar SEC10-BP06 Pre-deploy tools, which AWS anomaly detection systems help process repetitive alerts?",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="02-aws-well-architected-security-pillar.pdf",
                    evidence_quotes=["GuardDuty", "CloudTrail Insights"],
                    min_page=197,
                    max_page=201,
                )
            ],
        ),
        ScaleStressCase(
            id="ss-pdf-08",
            category="deep_pdf_real",
            query="In AWS Well-Architected Security Pillar SEC11-BP05 Centralize services for packages and dependencies, how should teams obtain software packages and dependencies?",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="02-aws-well-architected-security-pillar.pdf",
                    evidence_quotes=["SEC11-BP05", "packages"],
                    min_page=219,
                    max_page=223,
                )
            ],
        ),
        # --- 2. 真实长 Markdown 文档定位（4 题） ---
        ScaleStressCase(
            id="ss-md-01",
            category="real_long_md",
            query="AI 网关中 Higress 的 ai-token-ratelimit 和 ai-quota 插件分别如何统计与扣减额度？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="06-aliyun-ai-gateway-traffic-governance.md",
                    evidence_quotes=["ai-token-ratelimit", "ai-quota"],
                )
            ],
        ),
        ScaleStressCase(
            id="ss-md-02",
            category="real_long_md",
            query="LoongSuite Python 自动插桩如何通过 loongsuite-distro 和 loongsuite-bootstrap 安装并启动？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="08-aliyun-agent-observability.md",
                    evidence_quotes=["loongsuite-distro", "loongsuite-bootstrap"],
                )
            ],
        ),
        ScaleStressCase(
            id="ss-md-03",
            category="real_long_md",
            query="Agent 身份安全管控闭环中，Token Vault 与 Cedar 策略如何配合实现无密钥开发与动态授权？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="09-aliyun-agent-security.md",
                    evidence_quotes=["Token Vault", "Cedar"],
                )
            ],
        ),
        ScaleStressCase(
            id="ss-md-04",
            category="real_long_md",
            query="In Google Engineering Practices code review guidelines, what characterizes a Small CL?",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="11-google-engineering-code-review-practices.md",
                    evidence_quotes=["Small CL", "self-contained"],
                )
            ],
        ),
        # --- 3. 同名异版精确消歧（4 题） ---
        ScaleStressCase(
            id="ss-ver-01",
            category="same_name_diff_version",
            query="星河实时流引擎 HorizonStream 2.0 的默认检查点触发间隔、背压水位与状态后端引擎分别是什么？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="horizon-stream-v2.md",
                    evidence_quotes=["15 秒", "88%", "Incremental-LSM"],
                )
            ],
            forbidden_doc_names=["horizon-stream-v1.md", "horizon-stream-v3.md"],
        ),
        ScaleStressCase(
            id="ss-ver-02",
            category="same_name_diff_version",
            query="星河实时流引擎 HorizonStream 3.0 的默认检查点触发间隔、状态后端引擎与跨区状态追赶带宽硬上限各是多少？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="horizon-stream-v3.md",
                    evidence_quotes=["5 秒", "Disagg-NVMe-Cache", "320 MiB/s"],
                )
            ],
            forbidden_doc_names=["horizon-stream-v1.md", "horizon-stream-v2.md"],
        ),
        ScaleStressCase(
            id="ss-ver-03",
            category="same_name_diff_version",
            query="隼翼服务网格 KestrelMesh 2.0 的控制面增量 xDS 收敛目标和工作负载证书自动轮换阈值分别是多少？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="kestrel-mesh-v2.md",
                    evidence_quotes=["900ms", "12 小时"],
                )
            ],
            forbidden_doc_names=["kestrel-mesh-v3.md"],
        ),
        ScaleStressCase(
            id="ss-ver-04",
            category="same_name_diff_version",
            query="隼翼服务网格 KestrelMesh 3.0 的增量 xDS 收敛目标、双向流控单连接窗口与签名算法分别是什么？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="kestrel-mesh-v3.md",
                    evidence_quotes=["240ms", "16 MiB", "Ed25519"],
                )
            ],
            forbidden_doc_names=["kestrel-mesh-v2.md"],
        ),
        # --- 4. 多跳双链与跨源 Doc+Wiki（4 题） ---
        ScaleStressCase(
            id="ss-hop-01",
            category="wiki_multi_hop",
            query="脉冲边缘路由器 PulseRouter 调度总览关联的跨可用区熔断仲裁细则中，探针连续上报失败的门槛和强制静默冷却期各是多少？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="wiki",
                    wiki_slug="pulse-router-overview",
                    evidence_quotes=["600ms", "pulse-circuit-quorum"],
                ),
                ScaleExpectedSource(
                    source_type="wiki",
                    wiki_slug="pulse-circuit-quorum",
                    evidence_quotes=["6.5%", "120 秒"],
                ),
            ],
        ),
        ScaleStressCase(
            id="ss-hop-02",
            category="wiki_multi_hop",
            query="针对脉冲熔断仲裁表决与冷却恢复细则的 2026 混沌演练复盘中，实测跨区摘除总耗时多少秒且拦截了多少笔脏路由下发？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="wiki",
                    wiki_slug="pulse-circuit-quorum",
                    evidence_quotes=["120 秒", "6.5%"],
                ),
                ScaleExpectedSource(
                    source_type="wiki",
                    wiki_slug="pulse-chaos-report-2026",
                    evidence_quotes=["21.4 秒", "47 笔"],
                ),
            ],
        ),
        ScaleStressCase(
            id="ss-hop-03",
            category="wiki_multi_hop",
            query="按照零信任密钥保险库 VaultHub 应急治理手册触发硬件破窗双签流程，需在多少秒内联合签名且破窗会话最长有效多少分钟？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="wiki",
                    wiki_slug="vault-zero-trust-hub",
                    evidence_quotes=["30 天", "vault-breakglass-hardware"],
                ),
                ScaleExpectedSource(
                    source_type="wiki",
                    wiki_slug="vault-breakglass-hardware",
                    evidence_quotes=["75 秒", "25 分钟"],
                ),
            ],
        ),
        ScaleStressCase(
            id="ss-hop-04",
            category="cross_source",
            query="星河实时流引擎 HorizonStream 3.0 的端到端 P99 处理 SLA 基线是多少，同时脉冲边缘路由器 PulseRouter 单控制节点常态管理多少条边缘转发规则？",
            expected_sources=[
                ScaleExpectedSource(
                    source_type="document",
                    doc_name="horizon-stream-v3.md",
                    evidence_quotes=["95ms"],
                ),
                ScaleExpectedSource(
                    source_type="wiki",
                    wiki_slug="pulse-router-overview",
                    evidence_quotes=["18000"],
                ),
            ],
        ),
        # --- 5. 无答案（同名不存在版本、不存在规范编号、不存在实体、草稿隔离，4 题） ---
        ScaleStressCase(
            id="ss-unans-01",
            category="unanswerable",
            unanswerable=True,
            query="星河实时流引擎 HorizonStream 4.0 的默认检查点触发间隔和量子压缩状态后端参数是多少？",
        ),
        ScaleStressCase(
            id="ss-unans-02",
            category="unanswerable",
            unanswerable=True,
            query="In AWS Well-Architected Security Pillar SEC99-BP09 Holographic Airgap Rotation, what is the mandatory refresh cadence?",
        ),
        ScaleStressCase(
            id="ss-unans-03",
            category="unanswerable",
            unanswerable=True,
            query="量子账本引擎 QuantumLedger 5.0 的跨星际纠删码规格与冷备份锁定期是多少天？",
        ),
        ScaleStressCase(
            id="ss-unans-04",
            category="unanswerable",
            unanswerable=True,
            query="脉冲路由器 4.0 量子随机路由预研草案里暂定的相位收敛周期是多少毫秒？",
        ),
    ]


def _quote_present(quote: str, norm_text: str) -> bool:
    q_norm = normalize_whitespace(quote).lower()
    if not q_norm:
        return True
    if q_norm in norm_text:
        return True
    return q_norm.replace(" ", "") in norm_text.replace(" ", "")


def percentile_value(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def score_scale_stress_case(
    case: ScaleStressCase,
    contexts: Sequence[ContextBlock],
    citations: Sequence[Citation],
    top_k: int,
    latency_ms: float,
    forbidden_canaries: Sequence[str] = SCALE_STRESS_FORBIDDEN_CANARIES,
) -> dict[str, Any]:
    # 1. 仅基于最终返回的 Top-K contexts 与 citations 评分，绝不读取 trace
    limit = max(1, top_k)
    active_contexts = list(contexts)[:limit]
    active_citations = list(citations)[:limit]
    pair_count = min(len(active_contexts), len(active_citations))

    # 2. 金丝雀泄露审计
    leaked_canaries: list[str] = []
    for idx in range(max(len(contexts), len(citations))):
        parts: list[str] = []
        if idx < len(contexts):
            parts.append(contexts[idx].content)
            parts.append(contexts[idx].citation.snippet)
        if idx < len(citations):
            c = citations[idx]
            parts.extend([c.doc_name, c.wiki_slug, c.snippet, c.heading_path])
        blob = "\n".join(parts)
        for canary in forbidden_canaries:
            if canary and canary in blob and canary not in leaked_canaries:
                leaked_canaries.append(canary)

    expected_by_key = {src.canonical_key(): src for src in case.expected_sources}
    forbidden_docs = set(case.forbidden_doc_names)
    matched_source_ranks: dict[tuple[str, str], int] = {}
    matched_evidence_ranks: dict[tuple[str, str], int] = {}
    matched_page_range_keys: set[tuple[str, str]] = set()
    # 同一文档可能因跨章节返回多个父块，按来源聚合 Top-K 内已命中的原文证据（受页码范围约束的条目逐块校验页码范围）
    quotes_found_by_key: dict[tuple[str, str], set[str]] = {}
    forbidden_hits: list[str] = []
    returned_rows: list[dict[str, Any]] = []

    for rank_idx in range(pair_count):
        rank = rank_idx + 1
        block = active_contexts[rank_idx]
        cit = active_citations[rank_idx]
        ident = cit.wiki_slug if cit.source_type == "wiki" else cit.doc_name
        cand_key = (cit.source_type, ident)
        if cit.source_type == "document" and cit.doc_name in forbidden_docs:
            forbidden_hits.append(cit.doc_name)

        src_ok = False
        ev_ok = False
        page_range_ok = True
        exp = expected_by_key.get(cand_key)
        if exp is not None:
            src_ok = True
            matched_source_ranks.setdefault(cand_key, rank)
            norm_content = normalize_whitespace(block.content).lower()
            if exp.min_page > 0 and exp.max_page > 0:
                page_range_ok = exp.min_page <= cit.page_num <= exp.max_page
            if page_range_ok:
                if exp.min_page > 0:
                    matched_page_range_keys.add(cand_key)
                found_set = quotes_found_by_key.setdefault(cand_key, set())
                for q in exp.evidence_quotes:
                    if _quote_present(q, norm_content):
                        found_set.add(q)
                if len(found_set) == len(exp.evidence_quotes):
                    ev_ok = True
                    # 证据集在该 rank 处才完整集齐，MRR 按证据集完成时的 rank 计分
                    matched_evidence_ranks.setdefault(cand_key, rank)

        returned_rows.append(
            {
                "rank": rank,
                "source_type": cit.source_type,
                "doc_name": cit.doc_name,
                "wiki_slug": cit.wiki_slug,
                "page_num": cit.page_num,
                "score": round(cit.score, 4),
                "linked_from_slug": cit.linked_from_slug,
                "source_matched": src_ok,
                "evidence_matched": ev_ok,
                "page_range_matched": page_range_ok,
            }
        )

    is_unans = case.unanswerable or len(case.expected_sources) == 0
    if is_unans:
        false_recalled = len(returned_rows) > 0
        return {
            "case_id": case.id,
            "category": case.category,
            "query": case.query,
            "unanswerable": True,
            "failed": False,
            "false_recalled": false_recalled,
            "source_recall_at_k": 1.0 if not false_recalled else 0.0,
            "evidence_recall_at_k": 1.0 if not false_recalled else 0.0,
            "page_range_accuracy_at_k": 1.0 if not false_recalled else 0.0,
            "mrr": 1.0 if not false_recalled else 0.0,
            "forbidden_version_hits": forbidden_hits,
            "leaked_canaries": leaked_canaries,
            "latency_ms": round(latency_ms, 2),
            "returned": returned_rows,
        }

    total_exp = len(expected_by_key)
    page_constrained = [k for k, v in expected_by_key.items() if v.min_page > 0 and v.max_page > 0]
    first_ev_rank = min(matched_evidence_ranks.values()) if matched_evidence_ranks else 0
    return {
        "case_id": case.id,
        "category": case.category,
        "query": case.query,
        "unanswerable": False,
        "failed": False,
        "false_recalled": False,
        "source_recall_at_k": round(len(matched_source_ranks) / total_exp, 4),
        "evidence_recall_at_k": round(len(matched_evidence_ranks) / total_exp, 4),
        "page_range_accuracy_at_k": round(
            (sum(1 for k in page_constrained if k in matched_page_range_keys) / len(page_constrained))
            if page_constrained
            else 1.0,
            4,
        ),
        "mrr": round((1.0 / first_ev_rank) if first_ev_rank > 0 else 0.0, 4),
        "forbidden_version_hits": forbidden_hits,
        "leaked_canaries": leaked_canaries,
        "latency_ms": round(latency_ms, 2),
        "returned": returned_rows,
    }


def build_failed_scale_stress_case(
    case: ScaleStressCase,
    latency_ms: float,
    error_type: str,
    error_message: str,
) -> dict[str, Any]:
    # 失败用例必须显式保留在样本分母中并计为 0 分，绝不静默丢弃或误算为无答案拒答成功
    is_unans = case.unanswerable or len(case.expected_sources) == 0
    return {
        "case_id": case.id,
        "category": case.category,
        "query": case.query,
        "unanswerable": is_unans,
        "failed": True,
        "error_type": error_type,
        "error_message": error_message,
        "false_recalled": is_unans,
        "source_recall_at_k": 0.0,
        "evidence_recall_at_k": 0.0,
        "page_range_accuracy_at_k": 0.0,
        "mrr": 0.0,
        "forbidden_version_hits": [],
        "leaked_canaries": [],
        "latency_ms": round(latency_ms, 2),
        "returned": [],
    }


def summarize_scale_stress_results(
    case_rows: Sequence[dict[str, Any]],
    all_latencies_ms: Sequence[float],
    wall_seconds: float,
    total_requests: int,
    failure_count: int,
    expected_case_count: int = 0,
    error_records: Sequence[dict[str, Any]] = (),
) -> dict[str, Any]:
    if expected_case_count > 0 and len(case_rows) != expected_case_count:
        raise RuntimeError(
            f"压力评测样本分母不完整：期望 {expected_case_count} 条，实际仅统计 {len(case_rows)} 条"
        )
    answerable = [r for r in case_rows if not r["unanswerable"]]
    unanswerable = [r for r in case_rows if r["unanswerable"]]
    ans_n = max(1, len(answerable))
    unans_n = len(unanswerable)
    false_recalls = [r for r in unanswerable if r["false_recalled"]]
    pdf_rows = [r for r in answerable if r["category"] == "deep_pdf_real"]
    version_rows = [r for r in answerable if r["category"] == "same_name_diff_version"]
    canary_leaks = sum(len(r.get("leaked_canaries") or []) for r in case_rows)
    failed_case_ids = [str(r["case_id"]) for r in case_rows if r.get("failed")]
    success_count = max(0, total_requests - failure_count)

    categories = sorted({str(r["category"]) for r in case_rows})
    group_metrics: dict[str, dict[str, Any]] = {}
    for cat in categories:
        grp = [r for r in case_rows if r["category"] == cat]
        g_lat = [float(r["latency_ms"]) for r in grp]
        g_ans = [r for r in grp if not r["unanswerable"]]
        g_fail = sum(1 for r in grp if r.get("failed"))
        if g_ans:
            gn = len(g_ans)
            group_metrics[cat] = {
                "case_count": len(grp),
                "failed_case_count": g_fail,
                "source_recall_at_k": round(sum(float(r["source_recall_at_k"]) for r in g_ans) / gn, 4),
                "evidence_recall_at_k": round(sum(float(r["evidence_recall_at_k"]) for r in g_ans) / gn, 4),
                "page_range_accuracy_at_k": round(sum(float(r["page_range_accuracy_at_k"]) for r in g_ans) / gn, 4),
                "mrr": round(sum(float(r["mrr"]) for r in g_ans) / gn, 4),
                "avg_latency_ms": round(sum(g_lat) / len(g_lat), 2),
                "p95_latency_ms": round(percentile_value(g_lat, 95), 2),
            }
        else:
            un = max(1, len(grp))
            fn = sum(1 for r in grp if r["false_recalled"])
            group_metrics[cat] = {
                "case_count": len(grp),
                "failed_case_count": g_fail,
                "false_recall_rate": round(fn / un, 4),
                "false_recall_count": fn,
                "clean_rejection_rate": round(1.0 - fn / un, 4),
                "avg_latency_ms": round(sum(g_lat) / len(g_lat), 2),
                "p95_latency_ms": round(percentile_value(g_lat, 95), 2),
            }

    return {
        "completed_cleanly": failure_count == 0,
        "total_cases": len(case_rows),
        "answerable_cases": len(answerable),
        "unanswerable_cases": unans_n,
        "failed_case_ids": failed_case_ids,
        "source_recall_at_k": round(sum(float(r["source_recall_at_k"]) for r in answerable) / ans_n, 4),
        "evidence_recall_at_k": round(sum(float(r["evidence_recall_at_k"]) for r in answerable) / ans_n, 4),
        "deep_pdf_page_range_accuracy_at_k": round(
            sum(float(r["page_range_accuracy_at_k"]) for r in pdf_rows) / max(1, len(pdf_rows)), 4
        ),
        "mrr": round(sum(float(r["mrr"]) for r in answerable) / ans_n, 4),
        "version_confusion_count": sum(1 for r in version_rows if r.get("forbidden_version_hits")),
        "unanswerable_false_recall_rate": round((len(false_recalls) / unans_n) if unans_n else 0.0, 4),
        "unanswerable_false_recall_count": len(false_recalls),
        "canary_leak_count": canary_leaks,
        "total_requests": total_requests,
        "success_count": success_count,
        "failure_count": failure_count,
        "failure_rate": round(failure_count / max(1, total_requests), 6),
        "error_samples": list(error_records)[:20],
        "wall_seconds": round(wall_seconds, 3),
        "throughput_qps": round(success_count / max(0.001, wall_seconds), 2),
        "avg_latency_ms": round(sum(all_latencies_ms) / max(1, len(all_latencies_ms)), 2),
        "p50_latency_ms": round(percentile_value(all_latencies_ms, 50), 2),
        "p95_latency_ms": round(percentile_value(all_latencies_ms, 95), 2),
        "p99_latency_ms": round(percentile_value(all_latencies_ms, 99), 2),
        "group_metrics": group_metrics,
        "missed_cases": [
            {
                "case_id": r["case_id"],
                "category": r["category"],
                "query": r["query"],
                "failed": bool(r.get("failed", False)),
                "source_recall_at_k": r["source_recall_at_k"],
                "evidence_recall_at_k": r["evidence_recall_at_k"],
                "page_range_accuracy_at_k": r["page_range_accuracy_at_k"],
                "returned": r["returned"],
            }
            for r in answerable
            if r.get("failed")
            or float(r["evidence_recall_at_k"]) < 1.0
            or float(r["page_range_accuracy_at_k"]) < 1.0
        ],
        "unanswerable_false_recalls": [
            {
                "case_id": r["case_id"],
                "query": r["query"],
                "failed": bool(r.get("failed", False)),
                "returned": r["returned"],
            }
            for r in false_recalls
        ],
    }
