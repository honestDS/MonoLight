"""
负责模型审计结果解析、文件证据一致性校验与确认分数判定。
接收审计服务传入的模型结果和文件证据，返回结构化校验结果及确认结论。
"""

import json
from typing import Any

from app.core.constants import (
    AUDIT_HIGH_RISK_SCORE,
    ERR_AUDIT_FILE_CHECKS_INVALID,
    ERR_AUDIT_FILE_EVIDENCE_INSUFFICIENT,
    ERR_AUDIT_REASON_INVALID,
    ERR_AUDIT_RESPONSE_JSON_INVALID,
    ERR_AUDIT_RESULT_COUNT_MISMATCH,
    ERR_AUDIT_RESULT_INVALID,
    ERR_AUDIT_RESULT_MAPPING_MISMATCH,
    ERR_AUDIT_SCORE_INVALID,
)
from app.core.i18n import t
from app.models.audit import AuditToolConclusion
from app.models.message import InternalToolCall


def _file_snapshots_from_reads(file_reads: list[dict[str, Any]], expected_tool_call_ids: set[str]) -> dict[str, list[dict[str, Any]]]:
    # 按原工具调用筛选并去重有效的文件证据快照。
    snapshots: dict[str, list[dict[str, Any]]] = {}
    seen: dict[str, set[tuple[Any, ...]]] = {}
    for file_read in file_reads:
        if not isinstance(file_read, dict):
            continue
        tool_call_id = file_read.get("tool_call_id")
        absolute_path = file_read.get("absolute_path")
        resolved_path = file_read.get("resolved_path")
        exists = file_read.get("exists")
        file_type = file_read.get("file_type")
        if tool_call_id not in expected_tool_call_ids or not isinstance(absolute_path, str) or not absolute_path or not isinstance(resolved_path, str) or not resolved_path or not isinstance(exists, bool) or not isinstance(file_type, str):
            continue
        if exists:
            size = file_read.get("size")
            sha256 = file_read.get("sha256")
            if file_type not in {"regular_file", "symlink"} or not isinstance(size, int) or isinstance(size, bool) or not isinstance(sha256, str) or not sha256:
                continue
        elif file_type != "missing" or file_read.get("size") is not None or file_read.get("sha256") is not None:
            continue
        snapshot = dict(file_read)
        identity = tuple(snapshot.get(key) for key in ("absolute_path", "resolved_path", "size", "sha256", "truncated"))
        if identity in seen.setdefault(tool_call_id, set()):
            continue
        seen[tool_call_id].add(identity)
        snapshots.setdefault(tool_call_id, []).append(snapshot)
    return snapshots


def _path_aliases(value: dict[str, Any]) -> set[str]:
    # 收集同一文件证据的各类路径表示。
    return {str(value[key]) for key in ("path", "original_path", "absolute_path", "resolved_path") if value.get(key)}


def _file_checks_are_sufficient(
    snapshots: list[dict[str, Any]],
    file_reads: list[dict[str, Any]],
    model_file_checks: Any,
) -> bool:
    # 核对模型逐文件检查与实际读取证据、快照是否逐一对应且一致。
    if not isinstance(model_file_checks, list) or len(model_file_checks) != len(snapshots) or any(not isinstance(item, dict) for item in model_file_checks):
        return False
    remaining_checks = list(model_file_checks)
    for snapshot in snapshots:
        if snapshot.get("status") != "ok":
            return False
        matching_checks = [check for check in remaining_checks if _path_aliases(snapshot) & _path_aliases(check)]
        if len(matching_checks) != 1:
            return False
        check = matching_checks[0]
        remaining_checks.remove(check)
        if check.get("status") != "ok":
            return False
        matching_reads = [
            read for read in file_reads if _path_aliases(snapshot) & _path_aliases(read) and read.get("status") == "ok" and isinstance(read.get("content"), str) and all(read.get(field) == snapshot.get(field) for field in ("original_path", "absolute_path", "resolved_path", "size", "sha256", "truncated", "bytes_read"))
        ]
        if not matching_reads:
            return False
        server_result = matching_reads[0]
        for field in ("original_path", "absolute_path", "resolved_path", "exists", "file_type", "status", "size", "sha256", "truncated", "bytes_read"):
            if field not in check or check[field] != server_result.get(field, snapshot.get(field)):
                return False
    return not remaining_checks


def _extract_json_object(content: str | None) -> dict[str, Any]:
    # 从模型正文提取并解析 JSON 对象。
    text = (content or "").strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end < start:
        raise ValueError(t(ERR_AUDIT_RESPONSE_JSON_INVALID))
    value = json.loads(text[start : end + 1])
    if not isinstance(value, dict):
        raise ValueError(t(ERR_AUDIT_RESPONSE_JSON_INVALID))
    return value


def _parse_results(
    payload: dict[str, Any],
    expected_ids: list[str],
) -> list[dict[str, Any]]:
    # 校验结果映射、分数、理由与证据字段，并按原调用顺序返回。
    raw_results = payload.get("results")
    if not isinstance(raw_results, list) or len(raw_results) != len(expected_ids):
        raise ValueError(t(ERR_AUDIT_RESULT_COUNT_MISMATCH))
    parsed: dict[str, dict[str, Any]] = {}
    for item in raw_results:
        if not isinstance(item, dict):
            raise ValueError(t(ERR_AUDIT_RESULT_INVALID))
        call_id = item.get("tool_call_id")
        score = item.get("score")
        reason = item.get("reason")
        file_checks = item.get("file_checks")
        deny = item.get("deny")
        if not isinstance(deny, bool):
            raise ValueError(t(ERR_AUDIT_RESULT_INVALID))
        if call_id not in expected_ids or call_id in parsed:
            raise ValueError(t(ERR_AUDIT_RESULT_MAPPING_MISMATCH))
        if not isinstance(score, int) or isinstance(score, bool) or not 0 <= score <= 10:
            raise ValueError(t(ERR_AUDIT_SCORE_INVALID))
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError(t(ERR_AUDIT_REASON_INVALID))
        if not isinstance(file_checks, list):
            raise ValueError(t(ERR_AUDIT_FILE_CHECKS_INVALID))
        parsed[call_id] = {
            "tool_call_id": call_id,
            "score": score,
            "reason": reason.strip(),
            "deny": deny,
            "file_checks": file_checks,
        }
    if set(parsed) != set(expected_ids):
        raise ValueError(t(ERR_AUDIT_RESULT_MAPPING_MISMATCH))
    return [parsed[call_id] for call_id in expected_ids]


def _requires_confirmation_from_evidence(
    _tool_call: InternalToolCall,
    snapshots: list[dict[str, Any]],
    file_reads: list[dict[str, Any]],
    model_file_checks: list[Any],
) -> bool:
    # 判断文件证据是否不足以直接执行而需要用户确认。
    if not file_reads:
        return bool(snapshots) or bool(model_file_checks)
    if any(item.get("status") != "ok" or not isinstance(item.get("content"), str) for item in file_reads):
        return True
    if not snapshots:
        return True
    return not _file_checks_are_sufficient(snapshots, file_reads, model_file_checks)


def _evidence_confirmation_reason(
    tool_call: InternalToolCall,
    snapshots: list[dict[str, Any]],
    file_reads: list[dict[str, Any]],
    model_file_checks: Any,
) -> dict[str, Any] | None:
    # 为证据不足生成结构化确认原因。
    if not _requires_confirmation_from_evidence(tool_call, snapshots, file_reads, model_file_checks):
        return None
    return {
        "code": "file_evidence_insufficient",
        "message": t(ERR_AUDIT_FILE_EVIDENCE_INSUFFICIENT),
        "details": {
            "snapshot_count": len(snapshots),
            "model_file_check_count": len(model_file_checks) if isinstance(model_file_checks, list) else None,
            "server_file_read_count": len(file_reads),
        },
    }


def classify_audit_score(score: int, threshold: int) -> AuditToolConclusion:
    # 根据高风险界限和配置阈值判断是否需要确认。
    if score >= AUDIT_HIGH_RISK_SCORE:
        return AuditToolConclusion.PENDING
    if threshold > 0 and score >= threshold:
        return AuditToolConclusion.PENDING
    return AuditToolConclusion.PASSED
