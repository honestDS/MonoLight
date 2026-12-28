"""
提供提示模板管理、归属及配置引用处理的中文提示文案，供翻译服务加载。
"""

MESSAGES = {
    "MSG_PROMPT_CREATED": "提示词模板创建成功",
    "MSG_PROMPT_UPDATED": "提示词模板更新成功",
    "MSG_PROMPT_DELETED": "提示词模板已删除",
    "ERR_PROMPT_NOT_FOUND": "提示词模板不存在",
    "ERR_PROMPT_NAME_EXISTS": "提示词模板名称已存在",
    "ERR_PROMPT_OWNER_REQUIRED": "提示词必须指定所属用户",
    "ERR_PROMPT_IN_USE": "提示词模板正在被配置文件引用，请选择其他全局提示词后确认重置引用",
    "ERR_PROMPT_OWNER_CHANGE_IN_USE": "提示词正在被配置引用，请先为相关配置更换同一所属用户的提示词，再修改所属用户",
    "ERR_PROMPT_REPLACEMENT_INVALID": "替换提示词无效，请选择其他现有的全局提示词",
}
