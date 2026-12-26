"""
集中配置应用进程的特定运行时告警过滤。
仅忽略模型 json 字段与基类属性同名的已知用户告警。
"""

import warnings

warnings.filterwarnings(
    "ignore",
    message='Field name "json" .* shadows an attribute in parent "BaseModel"',
    category=UserWarning,
)
