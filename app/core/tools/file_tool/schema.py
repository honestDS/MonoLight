"""
定义文本文件读取、整文件写入、精确替换、多段补丁和正则检索的工具协议与输出边界。
"""

from app.core.constants import (
    FILE_TOOL_GREP_MAX_OUTPUT_BYTES,
    FILE_TOOL_NAME,
    FILE_TOOL_READ_LINE_PREVIEW_BYTES,
    FILE_TOOL_READ_MAX_LINES,
    FILE_TOOL_READ_MAX_OUTPUT_BYTES,
)

FILE_TOOL_OPERATIONS = ("read", "write", "edit", "patch", "grep")


FILE_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": FILE_TOOL_NAME,
        "description": (
            "Read, write, precisely edit, patch, or grep UTF-8 text files. Prefer edit for ordinary code changes, patch for several nearby or multi-hunk changes, and grep for regex search. edit new_text and patch added lines are literal text: backslash sequences such as \\n are never interpreted by the tool."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "operation": {
                    "type": "string",
                    "enum": list(FILE_TOOL_OPERATIONS),
                    "description": "File operation: read, write, edit, patch, or grep.",
                },
                "path": {
                    "type": "string",
                    "description": (
                        "Target UTF-8 file path; grep may also target a directory. "
                        "Relative paths are resolved from the current user's working directory. "
                        "read and grep are not restricted by the directory write allowlist. "
                        "write, edit, and patch targets must be within the working directory or an explicitly allowed directory and are subject to system write protections. "
                        "Paths are literal: environment variables and ~ are not expanded; provide the explicit resolved path."
                    ),
                },
                "start_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "read only. Inclusive 1-based start line; defaults to 1.",
                },
                "end_line": {
                    "type": "integer",
                    "minimum": 1,
                    "description": (
                        "read only. Inclusive 1-based end line; defaults to a bounded page after start_line. "
                        f"The response content is line-numbered and includes at most {FILE_TOOL_READ_MAX_LINES} lines, "
                        f"with a UTF-8 preview of at most {FILE_TOOL_READ_LINE_PREVIEW_BYTES} bytes per line and "
                        f"at most {FILE_TOOL_READ_MAX_OUTPUT_BYTES} UTF-8 JSON bytes total. "
                        "omitted_lines lists lines whose displayed content is only the beginning of their text; "
                        "use grep with a specific pattern and before_chars/after_chars to inspect other parts of those lines. "
                        "Content omitted from a line is distinct from pagination: next_start_line gives the first later line to read, "
                        "and total_lines is accurate only at EOF of the file length captured for this read; otherwise it is null. "
                        "For growing logs, additions during a read are available on subsequent calls."
                    ),
                },
                "content": {
                    "type": "string",
                    "description": "write only. Complete literal file content; write fully overwrites the target.",
                },
                "old_text": {
                    "type": "string",
                    "minLength": 1,
                    "description": ("edit only. Literal text to replace. Include enough surrounding text to make the target unique. Line endings are normalized to the target file before matching."),
                },
                "new_text": {
                    "type": "string",
                    "description": ("edit only. Literal replacement text. The tool does not interpret escapes or regex replacement syntax; for example \\n remains a backslash followed by n in the file unless the JSON value contains an actual newline."),
                },
                "replace_all": {
                    "type": "boolean",
                    "default": False,
                    "description": "edit only. Replace every literal old_text match. Default false requires exactly one match.",
                },
                "patch": {
                    "type": "string",
                    "description": (
                        "patch only. One or more unified-diff-style hunks for this file. Start each hunk with @@; "
                        "prefix unchanged context with a space, removed lines with -, and added lines with +. "
                        "Do not include file headers or line-number ranges. Added text is literal and backslashes are not interpreted. "
                        "All hunks must locate uniquely before the file is written."
                    ),
                },
                "pattern": {
                    "type": "string",
                    "description": "grep only. Python regular expression used for search; never used for file modification.",
                },
                "recursive": {
                    "type": "boolean",
                    "default": True,
                    "description": "grep only. Recurse into subdirectories when path is a directory.",
                },
                "include": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "grep only. Optional glob patterns such as *.py or src/**/*.vue.",
                },
                "exclude": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "grep only. Optional glob patterns to exclude.",
                },
                "ignore_case": {
                    "type": "boolean",
                    "default": False,
                    "description": "grep only. Perform case-insensitive regex matching.",
                },
                "context_lines": {
                    "type": "integer",
                    "minimum": 0,
                    "maximum": 20,
                    "default": 2,
                    "description": "grep only. Number of surrounding lines returned around each match. Providing either before_chars or after_chars, including 0, switches to raw excerpts without line-number prefixes, ignores context_lines, and treats the omitted side as 0; omitting both keeps line-based output.",
                },
                "before_chars": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "grep only. Number of Unicode characters to return before each match; must be non-negative.",
                },
                "after_chars": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "grep only. Number of Unicode characters to return after each match; must be non-negative.",
                },
                "max_results": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 1000,
                    "default": 100,
                    "description": (
                        "grep only. Maximum number of matches returned before truncated=true. "
                        f"The total result is limited to {FILE_TOOL_GREP_MAX_OUTPUT_BYTES} UTF-8 JSON bytes; "
                        "content_omitted=true means the match location is retained but its content is not returned; "
                        "truncated=true means the match limit was reached or no more matching locations fit."
                    ),
                },
            },
            "required": ["operation", "path"],
            "additionalProperties": False,
        },
    },
}
