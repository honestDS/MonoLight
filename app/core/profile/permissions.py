"""
按账号权限校验 Profile 受限配置变更，合并提交字段与当前配置，并通过统一配置模型生成完整结果。
"""

import copy

from app.core.constants import (
    ERR_ONLY_ADMIN_ALLOWED,
    PROFILE_CONFIG_SUPERUSER_ONLY_PATHS,
)
from app.core.exceptions import ForbiddenException
from app.models.profile import ProfileConfig

_MISSING = object()


def _get_path(data: dict, path: str):
    """依点分路径读取配置值并返回存在性标记。"""
    for part in path.split("."):
        if not isinstance(data, dict) or part not in data:
            return _MISSING
        data = data[part]
    return data


def _has_changed_leaf(submitted, baseline) -> bool:
    """递归比较已提交叶子字段与基准值的变化。"""
    if submitted is _MISSING:
        return False
    if isinstance(submitted, dict):
        baseline_dict = baseline if isinstance(baseline, dict) else {}
        return any(_has_changed_leaf(value, baseline_dict.get(key, _MISSING)) for key, value in submitted.items())
    return submitted != baseline


def _merge_dicts(baseline: dict, submitted: dict) -> dict:
    """深复制基准配置并递归合并提交字段。"""
    merged = copy.deepcopy(baseline)
    for key, value in submitted.items():
        baseline_value = merged.get(key)
        if isinstance(value, dict):
            merged[key] = _merge_dicts(
                baseline_value if isinstance(baseline_value, dict) else {},
                value,
            )
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def get_profile_config_permissions(current_user) -> dict[str, bool]:
    """返回账号对各管理员专属配置路径的编辑权限。"""
    return {path: getattr(current_user, "is_superuser", False) is True for path in PROFILE_CONFIG_SUPERUSER_ONLY_PATHS}


def prepare_profile_configs(
    configs: dict,
    current_user,
    *,
    existing_configs: dict | None = None,
) -> dict:
    """校验提交结构和受限字段权限，合并现有或默认配置并返回完整模型数据。"""
    submitted_model = ProfileConfig.model_validate(
        copy.deepcopy(configs),
        context={"partial_update": existing_configs is not None},
    )
    submitted = submitted_model.model_dump(exclude_unset=True)

    baseline_model = ProfileConfig.model_validate(copy.deepcopy(existing_configs)) if existing_configs is not None else ProfileConfig.model_validate({})
    baseline = baseline_model.model_dump()

    for path, is_allowed in get_profile_config_permissions(current_user).items():
        if is_allowed:
            continue
        submitted_value = _get_path(submitted, path)
        baseline_value = _get_path(baseline, path)
        if _has_changed_leaf(submitted_value, baseline_value):
            raise ForbiddenException(ERR_ONLY_ADMIN_ALLOWED)

    merged = _merge_dicts(baseline, submitted)
    return ProfileConfig.model_validate(merged).model_dump()
