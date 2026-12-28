"""
提供模型请求、响应、密钥处理与嵌入重排校验的中文提示文案，供翻译服务加载。
"""

MESSAGES = {
    "ERR_LLM_CONNECTION_FAILED": "连接大模型供应商网关失败，请检查网络或代理配置",
    "ERR_LLM_API_RESPONSE_ERROR": "大模型 API 返回异常响应",
    "ERR_LLM_UNEXPECTED_ERROR": "大模型接口调用发生非预期异常",
    "ERR_LLM_UNEXPECTED_ERROR_WITH_DETAIL": "大模型接口调用发生非预期异常: {detail}",
    "ERR_LLM_API_RESPONSE_ERROR_WITH_STATUS": "大模型 API 返回异常响应 [状态: {status}]: {detail}",
    "ERR_LLM_CONTEXT_LENGTH_CONFIG_MISMATCH": "模型供应商返回上下文长度超限，请检查当前渠道模型的上下文窗口配置是否与实际模型能力一致",
    "ERR_LLM_REQUEST_TOO_LARGE": "本次模型请求大小为 {request_size_bytes} 字节（约 {request_size_mib} MiB），超过全局设置的 {max_size_bytes} 字节（{max_size_mib} MiB）上限，已在本地拦截，本次调用未发送。请精简内容或附件；管理员可在确认上游限制后调整全局请求大小上限。",
    "ERR_LLM_UPSTREAM_REQUEST_TOO_LARGE": "上游因请求过大拒绝了本次调用（413）。请精简内容或附件，并联系管理员根据上游限制适当调低全局请求大小上限，以提前拦截类似请求。调低上限不会自动缩小请求。",
    "ERR_LLM_CHANNEL_NOT_CONFIGURED": "未检测到有效的模型渠道配置或 API Key。请检查并将包含有效密钥的 Profile 设为默认，或为当前会话/消息平台选择该 Profile。",
    "ERR_LLM_EMPTY_RESPONSE": "大模型返回了空的响应内容，请尝试重新发送指令或检查模型侧配置",
    "ERR_LLM_OUTPUT_LIMIT_REACHED": "本次回复已达到模型输出上限，内容未完成。请调整模型的最大输出 Token 数或推理强度后重试。",
    "ERR_LLM_RESPONSE_REFUSED": "模型服务拒绝或过滤了本次回复。请调整提问内容后重试。",
    "ERR_LLM_RESPONSE_INCOMPLETE": "模型服务返回的回复未完成。请重试。",
    "ERR_LLM_FINAL_REPLY_TOOL_CORRECTION_FAILED": "当前模型多次未能遵守 MonoLight 的最终回复规范，本次回复生成失败。请重试，或更换模型。",
    "ERR_LLM_FIRST_CHAR_TIMEOUT": "等待对话模型首字响应超时（{timeout} 秒）",
    "ERR_LLM_STREAM_TIMEOUT": "等待对话模型流响应超时（{timeout} 秒）",
    "ERR_API_KEY_CRYPTO_FAILED": "API Key 加解密失败：{reason}",
    "ERR_API_KEY_CRYPTO_KEY_MISSING": "API Key 加解密失败：系统密钥文件尚未初始化",
    "ERR_API_KEY_CRYPTO_KEY_INVALID": "API Key 加解密失败：系统密钥文件中的渠道加密密钥无效",
    "ERR_API_KEY_ENCRYPT_INPUT_EMPTY": "API Key 加密失败：待加密的 API Key 为空",
    "ERR_API_KEY_DECRYPT_INPUT_EMPTY": "API Key 解密失败：待解密的 API Key 为空",
    "ERR_API_KEY_DECRYPT_FAILED": "API Key 解密失败：密文无效或加密密钥不匹配",
    "ERR_API_KEY_DECRYPT_EMPTY": "API Key 解密失败：解密后的 API Key 为空",
    "ERR_RERANK_FORMAT_ERROR": "Rerank 接口返回格式异常：缺少 results 列表",
    "ERR_EMBEDDING_COUNT_MISMATCH": "嵌入模型返回数量与文本数量不一致",
    "ERR_EMBEDDING_DIMENSION_MISMATCH": "嵌入模型实际输出维度为 {actual}，与配置的 {expected} 不一致",
}
