"""
按模型输入预算整理工具结果，保持 JSON 可解析，并在指定目录保存完整结果及提供可分段读取的预览。
"""

import hashlib
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path

import tiktoken
from filelock import FileLock

from app.core.constants import (
    CONTEXT_WINDOW_TOKENS_PER_K,
    TOOL_RESULT_COMPACT_TRUNCATION_NOTICE,
    TOOL_RESULT_MINIMAL_TRUNCATION_NOTICE,
)
from app.core.i18n import t
from app.core.log import get_logger
from app.core.paths import TEMP_DIR
from app.core.utils.tokenizer import resolve_token_encoding_name
from app.models.message import InternalMessage

logger = get_logger(__name__)


def _get_truncation_notice() -> str:
    """读取当前语言的结果裁剪提示。"""
    return t("MSG_TOOL_RESULT_TRUNCATED")


def _get_truncation_notices() -> tuple[str, ...]:
    """按详尽程度排列可用裁剪提示。"""
    return (
        _get_truncation_notice(),
        TOOL_RESULT_COMPACT_TRUNCATION_NOTICE,
        TOOL_RESULT_MINIMAL_TRUNCATION_NOTICE,
    )


def _fit_truncation_notice_to_token_budget(encoding, limit_tokens: int) -> tuple[str, int]:
    """选取或裁剪符合预算的提示并返回用量。"""
    for notice in _get_truncation_notices():
        notice_token_ids = encoding.encode(notice, disallowed_special=())
        if len(notice_token_ids) <= limit_tokens:
            return notice, len(notice_token_ids)

    minimal_token_ids = encoding.encode(TOOL_RESULT_MINIMAL_TRUNCATION_NOTICE, disallowed_special=())
    fitted_token_ids = minimal_token_ids[:limit_tokens]
    return encoding.decode(fitted_token_ids), len(fitted_token_ids)


def _serialize_json(value: object) -> str:
    """紧凑序列化工具结果中的 JSON 内容。"""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _json_structure_placeholder(value: object) -> str:
    """为各类 JSON 值生成保留基础结构的占位内容。"""
    if isinstance(value, str):
        return _serialize_json("")
    if isinstance(value, list):
        return "[]"
    if isinstance(value, dict):
        return "{}"
    return _serialize_json(value)


def _serialize_json_object(parts: list[tuple[str, str]]) -> str:
    """按字段顺序拼合已序列化的 JSON 对象。"""
    return "{" + ",".join(f"{key}:{item}" for key, item in parts) + "}"


def _fit_json_child(
    value: object,
    prefix: str,
    suffix: str,
    limit_tokens: int,
    count_tokens,
    notices: tuple[str, ...],
) -> str | None:
    """在包含外层结构的预算内选取子值内容。"""
    serialized = _serialize_json(value)
    if count_tokens(prefix + serialized + suffix) <= limit_tokens:
        return serialized

    low = 1
    high = limit_tokens
    best: str | None = None
    while low <= high:
        child_limit = (low + high) // 2
        child = _truncate_json_value(value, child_limit, count_tokens, notices)
        if count_tokens(prefix + child + suffix) <= limit_tokens:
            best = child
            low = child_limit + 1
        else:
            high = child_limit - 1
    return best


def _truncate_json_string(
    value: str,
    limit_tokens: int,
    count_tokens,
    notices: tuple[str, ...],
) -> str:
    """按预算保留字符串前缀并附带裁剪提示。"""
    for notice in notices:
        best = _serialize_json(notice)
        if count_tokens(best) > limit_tokens:
            continue

        low = 0
        high = len(value)
        while low <= high:
            length = (low + high) // 2
            current = _serialize_json(value[:length] + notice)
            if count_tokens(current) <= limit_tokens:
                best = current
                low = length + 1
            else:
                high = length - 1
        return best
    return _serialize_json("")


def _truncate_json_value(value: object, limit_tokens: int, count_tokens, notices: tuple[str, ...]) -> str:
    """按类型和完整结构预算递归裁剪 JSON 值。"""
    serialized = _serialize_json(value)
    if count_tokens(serialized) <= limit_tokens:
        return serialized

    if isinstance(value, str):
        return _truncate_json_string(value, limit_tokens, count_tokens, notices)

    if isinstance(value, list):
        parts: list[str] = []
        for item in value:
            prefix = "[" + ",".join(parts) + ("," if parts else "")
            full_item = _serialize_json(item)
            if count_tokens(prefix + full_item + "]") <= limit_tokens:
                parts.append(full_item)
                continue
            child = _fit_json_child(item, prefix, "]", limit_tokens, count_tokens, notices)
            if child is None:
                break
            parts.append(child)
            break
        return "[" + ",".join(parts) + "]"

    if isinstance(value, dict):
        entries = [
            (
                _serialize_json(key),
                item,
                _json_structure_placeholder(item),
                _serialize_json(item),
            )
            for key, item in value.items()
        ]
        parts = [(key, placeholder) for key, _item, placeholder, _full_item in entries]
        if count_tokens(_serialize_json_object(parts)) > limit_tokens:
            return "{}"

        expandable = []
        for index, (_key, _item, placeholder, full_item) in enumerate(entries):
            if full_item == placeholder:
                continue
            extra_tokens = max(count_tokens(full_item) - count_tokens(placeholder), 0)
            expandable.append((extra_tokens, index, full_item))

        for _extra_tokens, index, full_item in sorted(expandable):
            candidate_parts = list(parts)
            candidate_parts[index] = (candidate_parts[index][0], full_item)
            if count_tokens(_serialize_json_object(candidate_parts)) <= limit_tokens:
                parts = candidate_parts

        for index, (key, item, _placeholder, full_item) in enumerate(entries):
            if parts[index][1] == full_item:
                continue
            prefix_parts = parts[:index]
            suffix_parts = parts[index + 1 :]
            prefix = "{" + ",".join(f"{part_key}:{part_value}" for part_key, part_value in prefix_parts)
            if prefix_parts:
                prefix += ","
            prefix += key + ":"
            suffix = ""
            if suffix_parts:
                suffix = "," + ",".join(f"{part_key}:{part_value}" for part_key, part_value in suffix_parts)
            suffix += "}"
            child = _fit_json_child(item, prefix, suffix, limit_tokens, count_tokens, notices)
            if child is not None:
                parts[index] = (key, child)

        return _serialize_json_object(parts)

    return "null"


def _minimal_json_values(payload: object) -> tuple[str, ...]:
    """按原始值类型排列最小 JSON 候选。"""
    if isinstance(payload, dict):
        return ("{}", "null", "[]", '""', "0", "false")
    if isinstance(payload, list):
        return ("[]", "null", "{}", '""', "0", "false")
    if isinstance(payload, str):
        return ('""', "null", "[]", "{}", "0", "false")
    return ("null", '""', "[]", "{}", "0", "false")


def _minimal_json_content(payload: object, limit_tokens: int, count_tokens) -> str:
    """选择预算可容纳的最小 JSON 表达。"""
    for minimal in _minimal_json_values(payload):
        try:
            if count_tokens(minimal) <= limit_tokens:
                return minimal
        except Exception:
            continue
    return "null"


def _truncate_json_content(
    payload: object,
    limit_tokens: int,
    count_tokens,
    notices: tuple[str, ...],
) -> str:
    """在目标预算内生成保留结构的 JSON 结果。"""
    compact = _serialize_json(payload)
    if count_tokens(compact) <= limit_tokens:
        return compact

    candidate = _truncate_json_value(payload, limit_tokens, count_tokens, notices)
    if count_tokens(candidate) <= limit_tokens:
        return candidate
    return _minimal_json_content(payload, limit_tokens, count_tokens)


def _truncate_json_result(payload: object, limit_tokens: int, count_tokens) -> tuple[str, int]:
    """生成可解析的预算内 JSON 并返回最终用量。"""
    candidate: str | None = None
    try:
        notices = _get_truncation_notices()
        candidate = _truncate_json_content(payload, limit_tokens, count_tokens, notices)
    except Exception:
        pass

    candidates = ([candidate] if candidate is not None else []) + list(_minimal_json_values(payload))
    for candidate in candidates:
        try:
            final_tokens = count_tokens(candidate)
        except Exception:
            continue
        if final_tokens <= limit_tokens:
            return candidate, final_tokens
    return "null", count_tokens("null")


def _truncate_text_with_encoding(
    token_ids: list[int],
    encoding,
    limit_tokens: int,
) -> tuple[str, str]:
    """使用模型编码裁剪正文并返回带提示文本及保留正文。"""
    truncation_notice, notice_tokens = _fit_truncation_notice_to_token_budget(
        encoding,
        limit_tokens,
    )
    if notice_tokens >= limit_tokens:
        return truncation_notice, ""

    def candidate(length: int) -> tuple[str, str]:
        """组装指定 Token 前缀和裁剪提示。"""
        body = encoding.decode(token_ids[:length])
        return body + truncation_notice, body

    low = 0
    high = len(token_ids)
    best_content, best_body = candidate(0)
    while low <= high:
        length = (low + high) // 2
        current_content, current_body = candidate(length)
        final_tokens = len(encoding.encode(current_content, disallowed_special=()))
        if final_tokens <= limit_tokens:
            best_content, best_body = current_content, current_body
            low = length + 1
        else:
            high = length - 1
    return best_content, best_body


def _truncate_text_with_estimate(
    content: str,
    limit_tokens: int,
) -> tuple[str, str]:
    """使用字符用量估算裁剪正文并保留提示。"""
    truncation_notice = ""
    notice_tokens = limit_tokens
    for notice in _get_truncation_notices():
        estimated_tokens = _estimate_tokens_by_chars(notice)
        if max(1, estimated_tokens) <= limit_tokens:
            truncation_notice = notice
            notice_tokens = max(1, estimated_tokens)
            break
    if notice_tokens >= limit_tokens:
        return truncation_notice, ""

    def candidate(length: int) -> tuple[str, str]:
        """组装指定字符前缀和裁剪提示。"""
        body = content[:length]
        return body + truncation_notice, body

    low = 0
    high = len(content)
    best_content, best_body = candidate(0)
    while low <= high:
        length = (low + high) // 2
        current_content, current_body = candidate(length)
        if _estimate_tokens_by_chars(current_content) <= limit_tokens:
            best_content, best_body = current_content, current_body
            low = length + 1
        else:
            high = length - 1
    return best_content, best_body


@dataclass(frozen=True)
class ToolResultTruncation:
    content: str
    truncated: bool
    original_tokens: int
    final_tokens: int
    removed_chars: int


@dataclass(frozen=True)
class ToolMessagesTruncationStats:
    truncated_count: int
    removed_chars: int


def _write_full_tool_result(content: str, spill_dir: str | Path) -> str:
    """按内容校验值在指定目录复用或原子保存完整结果。"""
    target_dir = Path(spill_dir).resolve(strict=False)
    target_dir.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8")
    target_path = target_dir / f"tool_result_{hashlib.sha256(data).hexdigest()}.txt"
    lock_key = hashlib.sha256(os.path.normcase(str(target_path)).encode("utf-8")).hexdigest()
    lock_dir = TEMP_DIR
    lock_dir.mkdir(parents=True, exist_ok=True)
    lock_path = lock_dir / f"tool_result_{lock_key}.lock"

    with FileLock(lock_path):
        try:
            existing = target_path.read_bytes()
            if existing == data:
                os.utime(target_path, None)
                return str(target_path)
        except FileNotFoundError:
            pass

        temp_path = target_dir / f"tool_result_{uuid.uuid4().hex}.tmp"
        try:
            temp_path.write_bytes(data)
            os.replace(temp_path, target_path)
        finally:
            temp_path.unlink(missing_ok=True)
    return str(target_path)


def _bound_json_for_spill(value: object, *, max_string_chars: int) -> object:
    """限定落盘预览载荷中的字符串和列表长度。"""
    if isinstance(value, str):
        return value[:max_string_chars]
    if isinstance(value, list):
        return [_bound_json_for_spill(item, max_string_chars=max_string_chars) for item in value[:100]]
    if isinstance(value, dict):
        return {str(key): _bound_json_for_spill(item, max_string_chars=max_string_chars) for key, item in value.items()}
    return value


def _build_spilled_tool_result_content(
    content: str,
    *,
    full_result_path: str,
    limit_tokens: int,
    model_id: str | None,
    protocol: str | None,
) -> tuple[str, int, int]:
    """组装包含完整结果路径的预览并计算用量与保留字符数。"""
    try:
        encoding = tiktoken.get_encoding(
            resolve_token_encoding_name(
                model_id,
                protocol=protocol,
            )
        )

        def count_tokens(value: str) -> int:
            """按当前模型编码计算预览用量。"""
            return len(encoding.encode(value, disallowed_special=()))

    except Exception:
        count_tokens = _estimate_tokens_by_chars

    try:
        parsed_content = json.loads(content)
    except (TypeError, ValueError, RecursionError):
        parsed_content = None

    if isinstance(parsed_content, dict):
        bounded_payload = _bound_json_for_spill(
            parsed_content,
            max_string_chars=max(2048, limit_tokens * 8),
        )
        assert isinstance(bounded_payload, dict)
        spill_payload = {
            **bounded_payload,
            "full_result_path": full_result_path,
            "full_result_saved": True,
            "original_chars": len(content),
        }
        truncated_content, final_tokens = _truncate_json_result(
            spill_payload,
            limit_tokens,
            count_tokens,
        )
        return truncated_content, final_tokens, min(len(content), len(truncated_content))

    base_payload = {
        "truncated": True,
        "original_chars": len(content),
        "full_result_path": full_result_path,
        "instruction": "The complete tool result was saved to full_result_path. Read that file in smaller chunks if more detail is needed.",
        "preview": "",
    }

    def serialize_preview(length: int) -> str:
        """组装指定正文前缀的文件读取预览。"""
        payload = dict(base_payload)
        payload["preview"] = content[:length]
        return _serialize_json(payload)

    base_content = serialize_preview(0)
    base_tokens = count_tokens(base_content)
    if base_tokens >= limit_tokens:
        return base_content, base_tokens, 0

    max_preview_chars = min(len(content), max(1024, limit_tokens * 2))
    low = 0
    high = max_preview_chars
    best_content = base_content
    best_tokens = base_tokens
    best_preview_chars = 0
    while low <= high:
        preview_chars = (low + high) // 2
        candidate = serialize_preview(preview_chars)
        candidate_tokens = count_tokens(candidate)
        if candidate_tokens <= limit_tokens:
            best_content = candidate
            best_tokens = candidate_tokens
            best_preview_chars = preview_chars
            low = preview_chars + 1
        else:
            high = preview_chars - 1
    return best_content, best_tokens, best_preview_chars


def _estimate_tokens_by_chars(text: str) -> int:
    """按中英文字符系数估算文本 Token 用量。"""
    c_coeff = float(os.getenv("TOKEN_COEFF_CHINESE", 1.5))
    o_coeff = float(os.getenv("TOKEN_COEFF_OTHER", 0.3))
    chinese_count = sum(1 for character in text if "\u4e00" <= character <= "\u9fff")
    other_count = len(text) - chinese_count
    return int(chinese_count * c_coeff + other_count * o_coeff)


def truncate_tool_result_with_stats(
    content: str,
    context_window_k: int,
    limit_tokens: int | None = None,
    *,
    model_id: str | None = None,
    protocol: str | None = None,
) -> ToolResultTruncation:
    """对单条工具响应做 token 级截断，并返回截断统计信息。

    默认按上下文窗口一半截断；传入 limit_tokens 时按显式预算截断，截断提示本身也必须计入该预算。
    """
    if not content:
        return ToolResultTruncation(content=content, truncated=False, original_tokens=0, final_tokens=0, removed_chars=0)

    limit_tokens = max(1, limit_tokens if limit_tokens is not None else (context_window_k * CONTEXT_WINDOW_TOKENS_PER_K) // 2)

    try:
        encoding = tiktoken.get_encoding(
            resolve_token_encoding_name(
                model_id,
                protocol=protocol,
            )
        )
        token_ids = encoding.encode(content, disallowed_special=())
        original_tokens = len(token_ids)
        if original_tokens <= limit_tokens:
            return ToolResultTruncation(content=content, truncated=False, original_tokens=original_tokens, final_tokens=original_tokens, removed_chars=0)

        try:
            payload = json.loads(content)
        except (TypeError, ValueError, RecursionError):
            pass
        else:
            try:
                truncated_content, final_tokens = _truncate_json_result(
                    payload,
                    limit_tokens,
                    lambda value: len(encoding.encode(value, disallowed_special=())),
                )
            except Exception:
                truncated_content = "null"
                final_tokens = len(encoding.encode(truncated_content, disallowed_special=()))
            return ToolResultTruncation(
                content=truncated_content,
                truncated=True,
                original_tokens=original_tokens,
                final_tokens=final_tokens,
                removed_chars=max(len(content) - len(truncated_content), 0),
            )

        truncated_content, truncated_body = _truncate_text_with_encoding(
            token_ids,
            encoding,
            limit_tokens,
        )
        final_tokens = len(encoding.encode(truncated_content, disallowed_special=()))
        return ToolResultTruncation(
            content=truncated_content,
            truncated=True,
            original_tokens=original_tokens,
            final_tokens=final_tokens,
            removed_chars=max(len(content) - len(truncated_body), 0),
        )
    except Exception:
        original_tokens = _estimate_tokens_by_chars(content)
        if original_tokens <= limit_tokens:
            return ToolResultTruncation(content=content, truncated=False, original_tokens=original_tokens, final_tokens=original_tokens, removed_chars=0)

        try:
            payload = json.loads(content)
        except (TypeError, ValueError, RecursionError):
            pass
        else:
            try:
                truncated_content, final_tokens = _truncate_json_result(
                    payload,
                    limit_tokens,
                    _estimate_tokens_by_chars,
                )
            except Exception:
                truncated_content = "null"
                final_tokens = _estimate_tokens_by_chars(truncated_content)
            return ToolResultTruncation(
                content=truncated_content,
                truncated=True,
                original_tokens=original_tokens,
                final_tokens=final_tokens,
                removed_chars=max(len(content) - len(truncated_content), 0),
            )

        truncated_content, truncated_body = _truncate_text_with_estimate(
            content,
            limit_tokens,
        )
        return ToolResultTruncation(
            content=truncated_content,
            truncated=True,
            original_tokens=original_tokens,
            final_tokens=_estimate_tokens_by_chars(truncated_content),
            removed_chars=max(len(content) - len(truncated_body), 0),
        )


def truncate_tool_messages_for_budget(
    tool_msgs: list[InternalMessage],
    context_window_k: int,
    budget_tokens: int,
    uid: str,
    session_id: str,
    model_id: str | None = None,
    protocol: str | None = None,
    spill_dir: str | Path | None = None,
) -> ToolMessagesTruncationStats:
    """为多条工具消息分配预算、更新正文并按需保存完整结果与统计。"""
    if not tool_msgs:
        return ToolMessagesTruncationStats(truncated_count=0, removed_chars=0)

    per_tool_budget = max(1, budget_tokens // len(tool_msgs))
    truncated_count = 0
    removed_chars = 0
    for msg in tool_msgs:
        original_content = msg.content or ""
        if spill_dir is not None and _estimate_tokens_by_chars(original_content) > per_tool_budget:
            full_result_path = _write_full_tool_result(original_content, spill_dir)
            spilled_content, _final_tokens, preview_chars = _build_spilled_tool_result_content(
                original_content,
                full_result_path=full_result_path,
                limit_tokens=per_tool_budget,
                model_id=model_id,
                protocol=protocol,
            )
            msg.content = spilled_content
            truncated_count += 1
            removed_chars += max(len(original_content) - preview_chars, 0)
            continue

        truncation = truncate_tool_result_with_stats(
            original_content,
            context_window_k,
            limit_tokens=per_tool_budget,
            model_id=model_id,
            protocol=protocol,
        )
        if truncation.truncated:
            if spill_dir is not None:
                full_result_path = _write_full_tool_result(original_content, spill_dir)
                spilled_content, _final_tokens, preview_chars = _build_spilled_tool_result_content(
                    original_content,
                    full_result_path=full_result_path,
                    limit_tokens=per_tool_budget,
                    model_id=model_id,
                    protocol=protocol,
                )
                msg.content = spilled_content
                removed_chars += max(len(original_content) - preview_chars, 0)
            else:
                msg.content = truncation.content
                removed_chars += truncation.removed_chars
            truncated_count += 1
        else:
            msg.content = truncation.content

    if truncated_count:
        logger.bind(uid=uid, session_id=session_id).info(
            t(
                "LOG_TOOL_RESULTS_TRUNCATED_FOR_BUDGET",
                count=truncated_count,
                removed_chars=removed_chars,
                context_window_k=context_window_k,
            )
        )

    return ToolMessagesTruncationStats(truncated_count=truncated_count, removed_chars=removed_chars)


def truncate_tool_result(
    content: str,
    context_window_k: int,
    *,
    model_id: str | None = None,
    protocol: str | None = None,
) -> tuple[str, bool]:
    """对单条工具响应做 token 级截断。

    返回 (处理后的内容, 是否发生截断)。
    """
    result = truncate_tool_result_with_stats(
        content,
        context_window_k,
        model_id=model_id,
        protocol=protocol,
    )
    return result.content, result.truncated
