"""
定义远程重排结果与渠道运行配置，统一候选下标、相关度和请求连接参数。
"""

from dataclasses import dataclass


@dataclass
class RerankResult:
    """远程 rerank 标准化结果：index 指向本次请求 documents 数组的下标"""

    index: int
    relevance_score: float


@dataclass
class RerankConfig:
    """从 Profile 解析得到的 rerank 运行配置"""

    channel_id: int
    channel_name: str | None
    api_key: str
    base_url: str
    model_id: str
    protocol: str
    candidate_k: int
    timeout: float
    priority: int
    http_proxy: str | None = None
    custom_headers: dict[str, str] | None = None
    channel_usage_key: str | None = None
