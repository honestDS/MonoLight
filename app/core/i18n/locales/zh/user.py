"""
用户管理、登录认证、密码修改及管理员权限的中文提示文案，供翻译服务加载。
"""

MESSAGES = {
    "MSG_USER_CREATED": "用户添加成功",
    "MSG_USER_UPDATED": "用户信息更新成功",
    "MSG_USER_DELETED": "用户已删除",
    "MSG_USER_LIST_SUCCESS": "获取用户列表成功",
    "MSG_LOGIN_SUCCESS": "登录成功",
    "MSG_PASSWORD_CHANGED": "密码修改成功",
    "ERR_ADMIN_PASSWORD_WRONG": "用户名或密码错误",
    "ERR_CURRENT_PASSWORD_WRONG": "当前密码错误",
    "ERR_USER_NOT_FOUND_OR_DISABLED": "用户不存在或已被禁用",
    "ERR_INVALID_CREDENTIALS": "用户名或密码错误",
    "ERR_ONLY_ADMIN_ALLOWED": "只有系统超级管理员有权执行此操作",
    "ERR_UNAUTHORIZED": "无效的身份凭证",
    "ERR_LOGIN_REQUIRED": "请先登录以获取访问权限",
    "ERR_USER_NAME_EXISTS": "用户名已存在",
    "ERR_USER_NOT_FOUND": "用户不存在",
    "ERR_USER_SUPER_PROTECTED": "超级管理员账户受核心保护，严禁执行禁用或改名操作。",
    "ERR_USER_SUPER_DELETE_FORBIDDEN": "禁止删除超级管理员账户。",
}
