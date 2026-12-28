"""
按当前输入批次维护各终端的输出已读范围，并依据输出与状态变化确定继续等待的位置。
"""

from copy import deepcopy


def _is_offset(value: object) -> bool:
    """判断字节位置是否为整数。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _normalized_ranges(ranges: object) -> list[list[int]]:
    """收集有效的已读区间并合并重叠或相邻范围。"""
    if not isinstance(ranges, list):
        return []

    valid_ranges: list[list[int]] = []
    for interval in ranges:
        if not isinstance(interval, (list, tuple)) or len(interval) != 2:
            continue
        start, end = interval
        if not _is_offset(start) or not _is_offset(end) or start < 0 or start >= end:
            continue
        valid_ranges.append([start, end])

    merged_ranges: list[list[int]] = []
    for start, end in sorted(valid_ranges):
        if not merged_ranges:
            merged_ranges.append([start, end])
            continue
        if start <= merged_ranges[-1][1]:
            merged_ranges[-1][1] = max(merged_ranges[-1][1], end)
            continue
        merged_ranges.append([start, end])
    return merged_ranges


def get_terminal_read_progress(
    execution_state: dict,
    input_message_ids: list[int],
    terminal_session_id: str,
) -> dict:
    """读取当前输入批次下指定终端的进度副本。"""
    saved = execution_state.get("terminal_read_progress")
    if not isinstance(saved, dict):
        return {}
    if saved.get("input_message_ids") != input_message_ids:
        return {}

    terminals = saved.get("terminals")
    if not isinstance(terminals, dict):
        return {}
    progress = terminals.get(terminal_session_id)
    if not isinstance(progress, dict):
        return {}
    return deepcopy(progress)


def store_terminal_read_progress(
    execution_state: dict,
    input_message_ids: list[int],
    terminal_session_id: str,
    progress: dict,
) -> None:
    """将终端进度副本写入对应输入批次的执行状态。"""
    saved = deepcopy(execution_state.get("terminal_read_progress"))
    if not isinstance(saved, dict) or saved.get("input_message_ids") != input_message_ids:
        saved = {"input_message_ids": list(input_message_ids), "terminals": {}}

    terminals = saved.get("terminals")
    if not isinstance(terminals, dict):
        terminals = {}
        saved["terminals"] = terminals
    terminals[terminal_session_id] = deepcopy(progress)
    execution_state["terminal_read_progress"] = saved


def record_terminal_output(progress: dict, payload: dict) -> bool:
    """记录本次完整输出的字节范围并判断是否扩展已读内容。"""
    if payload.get("full_result_saved") is True or payload.get("truncated") is True:
        return False

    output = payload.get("output")
    start = payload.get("start_offset")
    end = payload.get("next_offset")
    if not isinstance(output, str) or not output:
        return False
    if not _is_offset(start) or not _is_offset(end) or start < 0 or start >= end:
        return False

    ranges = _normalized_ranges(progress.get("ranges", []))
    already_read = False
    for range_start, range_end in ranges:
        if range_start <= start and range_end >= end:
            already_read = True
            break

    progress["ranges"] = _normalized_ranges([*ranges, [start, end]])
    return not already_read


def _finish_wait(progress: dict, tool_call_id: str, wait_offset: int | None) -> int | None:
    """记录本次工具调用确定的等待位置并返回该位置。"""
    progress["last_tool_call_id"] = tool_call_id
    progress["last_wait_offset"] = wait_offset
    return wait_offset


def terminal_read_wait_offset(
    progress: dict,
    payload: dict,
    *,
    tool_call_id: str,
    read_output: bool,
) -> int | None:
    """根据工具调用、终端输出与状态变化更新进度并返回等待位置。"""
    if progress.get("last_tool_call_id") == tool_call_id:
        return progress.get("last_wait_offset")

    output_buffer = payload.get("output_buffer")
    if not isinstance(output_buffer, dict):
        output_buffer = {}
    signature = {
        "terminal_session_id": payload.get("terminal_session_id"),
        "status": payload.get("status"),
        "output_buffer_next_offset": output_buffer.get("next_offset"),
        "write_request": deepcopy(payload.get("write_request")),
    }
    status_changed = progress.get("status") != signature
    progress["status"] = signature

    if payload.get("eof") is True:
        return _finish_wait(progress, tool_call_id, None)
    if payload.get("status") not in {"starting", "running", "closing"}:
        return _finish_wait(progress, tool_call_id, None)

    if read_output and (payload.get("full_result_saved") is True or payload.get("truncated") is True):
        return _finish_wait(progress, tool_call_id, None)

    has_new_output = False
    if read_output:
        has_new_output = record_terminal_output(progress, payload)
    if read_output and has_new_output:
        return _finish_wait(progress, tool_call_id, None)
    if read_output:
        return _finish_wait(progress, tool_call_id, payload.get("latest_offset"))

    if status_changed:
        return _finish_wait(progress, tool_call_id, None)

    wait_offset = output_buffer.get("next_offset")
    if not _is_offset(wait_offset) or wait_offset < 0:
        return _finish_wait(progress, tool_call_id, None)
    return _finish_wait(progress, tool_call_id, wait_offset)
