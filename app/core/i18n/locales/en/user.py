"""
本模块提供用户管理、登录认证、密码修改及管理员权限相关的英文提示文案，供翻译服务加载。
"""

MESSAGES = {
    "MSG_USER_CREATED": "User added successfully",
    "MSG_USER_UPDATED": "User info updated successfully",
    "MSG_USER_DELETED": "User deleted",
    "MSG_USER_LIST_SUCCESS": "User list retrieved successfully",
    "MSG_LOGIN_SUCCESS": "Login successful",
    "MSG_PASSWORD_CHANGED": "Password changed successfully",
    "ERR_ADMIN_PASSWORD_WRONG": "Incorrect username or password",
    "ERR_CURRENT_PASSWORD_WRONG": "Current password is incorrect",
    "ERR_USER_NOT_FOUND_OR_DISABLED": "User not found or disabled",
    "ERR_INVALID_CREDENTIALS": "Incorrect username or password",
    "ERR_ONLY_ADMIN_ALLOWED": "Only super administrators can perform this operation",
    "ERR_UNAUTHORIZED": "Invalid credentials",
    "ERR_LOGIN_REQUIRED": "Please login to access",
    "ERR_USER_NAME_EXISTS": "Username already exists",
    "ERR_USER_NOT_FOUND": "User not found",
    "ERR_USER_SUPER_PROTECTED": "Super administrator accounts are core protected, disabling or renaming is strictly forbidden.",
    "ERR_USER_SUPER_DELETE_FORBIDDEN": "Deleting super administrator accounts is forbidden.",
}
