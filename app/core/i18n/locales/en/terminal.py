"""
本文件提供终端会话、控制命令、输出读取、输入及驱动配置的英文校验提示资源，供翻译服务加载。
"""

from app.core.constants import TERMINAL_WRITE_MAX_CHARS

MESSAGES = {
    "ERR_TERMINAL_TOOL_OPERATION_INVALID": "Invalid terminal tool operation: {operation}",
    "ERR_TERMINAL_STATUS_TARGET_INVALID": "Invalid terminal session target status: {target}",
    "ERR_TERMINAL_STATUS_TRANSITION_INVALID": "Invalid terminal session status transition: {current} -> {target}",
    "ERR_TERMINAL_WATCH_CONDITION_INVALID": "Invalid terminal watch condition: {detail}",
    "ERR_TERMINAL_OUTPUT_OFFSET_ORDER_INVALID": "next_offset must not precede oldest_offset",
    "ERR_TERMINAL_OUTPUT_SEQUENCE_ORDER_INVALID": "next_sequence must not precede oldest_sequence",
    "ERR_TERMINAL_OUTPUT_CAPACITY_EXCEEDED": "retained output must not exceed capacity_bytes",
    "ERR_TERMINAL_EMPTY_BUFFER_SEQUENCE_INVALID": "empty buffers must keep next_sequence equal to oldest_sequence",
    "ERR_TERMINAL_NONEMPTY_BUFFER_SEQUENCE_INVALID": "nonempty buffers must advance next_sequence",
    "ERR_TERMINAL_READ_OFFSET_AHEAD": "requested_offset must not exceed latest_offset",
    "ERR_TERMINAL_READ_OFFSET_ORDER_INVALID": "read result offsets must be monotonic within available output",
    "ERR_TERMINAL_READ_TRUNCATED_INVALID": "truncated reads must start at the oldest available offset",
    "ERR_TERMINAL_READ_OK_INVALID": "ok reads must start at the requested available offset",
    "ERR_TERMINAL_READ_EMPTY_INVALID": "empty reads must have no unread output",
    "ERR_TERMINAL_READ_EXPIRED_INVALID": "expired reads must have no retained output",
    "ERR_TERMINAL_EXITED_OUTCOME_INVALID": "exited sessions require exit_code and no failure_reason",
    "ERR_TERMINAL_FAILURE_OUTCOME_INVALID": "failed and lost sessions require failure_reason and no exit_code",
    "ERR_TERMINAL_ACTIVE_OUTCOME_INVALID": "nonterminal sessions must not have exit_code or failure_reason",
    "ERR_TERMINAL_SESSION_NOT_FOUND": "Terminal session not found: {terminal_session_id}",
    "ERR_TERMINAL_SESSION_ACCESS_DENIED": "Access denied for terminal session: {terminal_session_id}",
    "ERR_TERMINAL_ACTION_NOT_ALLOWED": "Action {action} is not allowed for terminal session {terminal_session_id}",
    "ERR_TERMINAL_COMMAND_REQUEST_CONFLICT": "Request {request_id} conflicts with the existing command for terminal session {terminal_session_id}: {action}",
    "ERR_TERMINAL_COMMAND_FAILED": "Terminal command failed: {error}",
    "ERR_TERMINAL_COMMAND_TIMEOUT": "Timed out waiting for terminal command {command_id}: {timeout} seconds",
    "ERR_TERMINAL_COMMAND_RESULT_ERROR_EXCLUSIVE": "Exactly one of result or error must be provided for a terminal control command",
    "ERR_TERMINAL_MUTATING_REQUEST_REQUIRED": "A terminal write, resize, or close request is required",
    "ERR_TERMINAL_WRITE_INPUT_INVALID": (
        'Provide exactly one of `lines` or `data`: use `lines=["first line","second line"]` for line input, or `lines=[""]` to send Enter only. '
        "`lines` must be a non-empty array of strings, with each item containing exactly one line and no actual CR or LF characters; split multiline input into separate items. "
        f'Use non-empty `data="text"` for raw input; it adds no Enter and does not interpret a literal `\\n`, and the converted input must be no longer than {TERMINAL_WRITE_MAX_CHARS:,} characters.'
    ),
    "ERR_TERMINAL_PTY_CONFIG_INVALID": "Invalid PTY configuration: {field}",
    "ERR_TERMINAL_PTY_PLATFORM_UNSUPPORTED": "Unsupported PTY platform: {platform}",
    "ERR_TERMINAL_PTY_PLATFORM_MISMATCH": "PTY driver {driver} does not match platform {platform}",
    "ERR_TERMINAL_PTY_ALREADY_STARTED": "PTY has already been started",
    "ERR_TERMINAL_PTY_NOT_STARTED": "PTY has not been started",
    "ERR_TERMINAL_PTY_INPUT_INVALID": "Invalid PTY input: {field}",
    "ERR_TERMINAL_PTY_DIMENSIONS_INVALID": "Invalid PTY dimensions",
    "ERR_TERMINAL_PTY_CLOSED": "PTY is closed",
    "ERR_TERMINAL_PTY_DRAIN_UNAVAILABLE": "PTY output drain is unavailable",
    "ERR_TERMINAL_PTY_STATE_INVALID": "Invalid PTY state",
    "ERR_TERMINAL_PTY_WRITE_STALLED": "PTY write stalled",
    "ERR_TERMINAL_PTY_EXECUTABLE_NOT_FOUND": "PTY executable not found: {executable}",
    "ERR_TERMINAL_CONPTY_SPAWN_FAILED": "Failed to spawn the ConPTY process",
    "ERR_TERMINAL_CONPTY_PID_INVALID": "Invalid ConPTY process ID",
    "ERR_TERMINAL_PTY_EXIT_CODE_MISSING": "PTY exit code is missing",
    "ERR_TERMINAL_PROCESS_ACTION_INVALID": "Invalid process action: {action}",
    "ERR_TERMINAL_WORKER_STOPPED": "The terminal worker process stopped",
    "ERR_TERMINAL_SESSION_LEASE_LOST": "The terminal session lease was lost",
    "ERR_TERMINAL_SESSION_DELETED": "The terminal session was deleted",
    "ERR_TOOL_SHELL_INTERACTIVE_AUDIT_BINDING_REQUIRED": "Interactive shell requires an active audit execution binding",
}
