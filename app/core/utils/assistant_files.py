"""
管理助手正文与文件信息的组合及模型可见内容，将模型直接返回的生成图像按用户目录和文件规则保存为可下载附件。
"""

import asyncio
import base64
import hashlib
import io
import json
import os
import uuid
import warnings
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any
from urllib.parse import quote

from app.core.constants import (
    ERR_FILE_ARGUMENT_INVALID,
    ERR_FILE_EXTENSION_BLOCKED,
    ERR_FILE_SINGLE_SIZE_LIMIT_EXCEEDED,
    ERR_FILE_TOTAL_SIZE_LIMIT_EXCEEDED,
    ERR_LLM_IMAGE_OUTPUT_INVALID,
    ERR_LLM_IMAGE_OUTPUT_SAVE_FAILED,
)
from app.core.exceptions import LLMException
from app.core.paths import get_user_temp_dir
from app.models.message import InternalMessage, MessageRole


def build_assistant_files_content(text: Any, files: list[dict[str, Any]]) -> str:
    """将助手正文和文件列表组合为结构化消息内容。"""
    safe_text = parse_assistant_files_content(text)
    return json.dumps(
        {
            "type": "assistant_files",
            "text": safe_text,
            "files": files,
        },
        ensure_ascii=False,
    )


def parse_assistant_files_content(content: Any) -> str:
    """从助手文件消息中提取正文，普通内容按文本返回。"""
    if not isinstance(content, str):
        return str(content or "").strip()
    try:
        parsed = json.loads(content)
    except Exception:
        return content.strip()
    if not isinstance(parsed, dict) or parsed.get("type") != "assistant_files":
        return content.strip()
    text = str(parsed.get("text") or "").strip()
    return text


def model_visible_message_content(message: InternalMessage) -> Any:
    """从助手附件消息和文件工具结果中提取适合模型使用的正文与文件描述。"""
    content = message.content
    if not isinstance(content, str):
        return content

    if message.role == MessageRole.ASSISTANT and not message.tool_calls:
        try:
            payload = json.loads(content)
        except (TypeError, ValueError):
            payload = None
        if isinstance(payload, dict) and payload.get("type") == "assistant_files" and isinstance(payload.get("text"), str) and isinstance(payload.get("files"), list):
            return payload["text"]

    if message.role != MessageRole.TOOL:
        return content

    try:
        payload, end = json.JSONDecoder().raw_decode(content)
    except (TypeError, ValueError):
        return content
    if not isinstance(payload, dict) or payload.get("type") != "files_to_user" or not isinstance(payload.get("files"), list):
        return content

    visible_payload = {
        "status": payload.get("status"),
        "files": [
            {
                "name": file_item.get("name"),
                "description": file_item.get("description"),
                "mime_type": file_item.get("mime_type"),
                "size": file_item.get("size"),
            }
            for file_item in payload["files"]
            if isinstance(file_item, dict)
        ],
        "errors": payload.get("errors"),
        "allowed_operation_dirs": payload.get("allowed_operation_dirs"),
    }
    return json.dumps(visible_payload, ensure_ascii=False) + content[end:]


def merge_assistant_files(*file_groups: Any) -> list[dict[str, Any]]:
    """按文件标识或路径合并多组附件并保留首次出现顺序。"""
    files: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for items in file_groups:
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            file_id = str(item.get("id") or item.get("path") or "").strip()
            if file_id and file_id in seen_ids:
                continue
            if file_id:
                seen_ids.add(file_id)
            files.append(item)
    return files


async def materialize_generated_images(
    message: InternalMessage,
    *,
    project_root: str | Path,
    uid: str,
    session_id: str,
    cfg: Any,
) -> list[dict[str, Any]]:
    """校验并保存模型直接返回的图像，签发下载凭证后清除消息中的原始图像数据。"""
    generated_images = message.generated_images
    if not generated_images:
        return []

    from app.core.tools.send_file_to_user import (
        DEFAULT_MAX_FILE_COUNT,
        DEFAULT_MAX_SINGLE_FILE_SIZE_MB,
        DEFAULT_MAX_TOTAL_FILE_SIZE_MB,
        _encode_token,
        _is_previewable,
        _normalize_blocked_extensions,
    )

    def _materialize() -> list[dict[str, Any]]:
        """在线程中完成图像校验、逐文件保存和下载凭证签发。"""
        from PIL import Image

        tool_config = getattr(cfg, "tool", None)
        max_count = int(getattr(tool_config, "file_send_max_count", DEFAULT_MAX_FILE_COUNT) or DEFAULT_MAX_FILE_COUNT)
        max_single_size = int((getattr(tool_config, "file_send_max_single_size_mb", DEFAULT_MAX_SINGLE_FILE_SIZE_MB) or DEFAULT_MAX_SINGLE_FILE_SIZE_MB) * 1024 * 1024)
        max_total_size = int((getattr(tool_config, "file_send_max_total_size_mb", DEFAULT_MAX_TOTAL_FILE_SIZE_MB) or DEFAULT_MAX_TOTAL_FILE_SIZE_MB) * 1024 * 1024)
        blocked_extensions = _normalize_blocked_extensions(getattr(tool_config, "file_send_blocked_extensions", []) or [])

        if not isinstance(uid, str) or not uid or "\x00" in uid or uid in {".", ".."} or PurePosixPath(uid).name != uid or PureWindowsPath(uid).name != uid:
            raise LLMException(message=ERR_FILE_ARGUMENT_INVALID)

        def _resolve_child(path: Path, parent: Path) -> Path:
            """核验目标位于指定父目录且名称一致，并返回实际路径。"""
            resolved = path.resolve(strict=False)
            if resolved.parent != parent or resolved.name != path.name:
                raise LLMException(message=ERR_FILE_ARGUMENT_INVALID)
            return resolved

        try:
            user_dir = get_user_temp_dir(project_root, uid)
            user_parent = user_dir.parent.resolve(strict=False)
            user_dir = _resolve_child(user_dir, user_parent)
            generated_dir = _resolve_child(user_dir / "generated_images", user_dir)
        except (ValueError, RuntimeError) as exc:
            raise LLMException(message=ERR_FILE_ARGUMENT_INVALID) from exc
        except OSError as exc:
            raise LLMException(message=ERR_LLM_IMAGE_OUTPUT_SAVE_FAILED) from exc

        prepared: list[tuple[bytes, str, str, str]] = []
        seen_ids: set[str] = set()
        total_size = 0
        max_encoded_size = ((max_single_size + 2) // 3) * 4
        formats = {"PNG": ("png", "image/png"), "JPEG": ("jpg", "image/jpeg"), "WEBP": ("webp", "image/webp")}

        for generated_image in generated_images:
            if generated_image.id in seen_ids:
                continue
            seen_ids.add(generated_image.id)
            if len(seen_ids) > max_count:
                raise LLMException(message=ERR_FILE_ARGUMENT_INVALID)
            if len(generated_image.data) > max_encoded_size:
                raise LLMException(message=ERR_FILE_SINGLE_SIZE_LIMIT_EXCEEDED)
            try:
                image_bytes = base64.b64decode(generated_image.data, validate=True)
            except Exception as exc:
                raise LLMException(message=ERR_LLM_IMAGE_OUTPUT_INVALID) from exc
            if len(image_bytes) > max_single_size:
                raise LLMException(message=ERR_FILE_SINGLE_SIZE_LIMIT_EXCEEDED)
            total_size += len(image_bytes)
            if total_size > max_total_size:
                raise LLMException(message=ERR_FILE_TOTAL_SIZE_LIMIT_EXCEEDED)

            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", Image.DecompressionBombWarning)
                    with Image.open(io.BytesIO(image_bytes)) as image:
                        image_format = image.format.upper()
                        image.verify()
            except Exception as exc:
                raise LLMException(message=ERR_LLM_IMAGE_OUTPUT_INVALID) from exc

            format_detail = formats.get(image_format)
            if format_detail is None:
                raise LLMException(message=ERR_LLM_IMAGE_OUTPUT_INVALID)
            extension, mime_type = format_detail
            if generated_image.mime_type and generated_image.mime_type.strip().lower() != mime_type:
                raise LLMException(message=ERR_LLM_IMAGE_OUTPUT_INVALID)
            blocked_names = {f".{extension}"}
            if extension == "jpg":
                blocked_names.add(".jpeg")
            if blocked_names & blocked_extensions:
                raise LLMException(message=ERR_FILE_EXTENSION_BLOCKED)

            deterministic_id = hashlib.sha256(generated_image.id.encode("utf-8") + b"\x00" + image_bytes).hexdigest()
            prepared.append((image_bytes, mime_type, f"generated_image_{deterministic_id}.{extension}", deterministic_id))

        try:
            user_dir.mkdir(parents=True, exist_ok=True)
            generated_dir.mkdir(parents=True, exist_ok=True)
            user_dir = _resolve_child(user_dir, user_parent)
            generated_dir = _resolve_child(generated_dir, user_dir)
        except (ValueError, RuntimeError) as exc:
            raise LLMException(message=ERR_FILE_ARGUMENT_INVALID) from exc
        except OSError as exc:
            raise LLMException(message=ERR_LLM_IMAGE_OUTPUT_SAVE_FAILED) from exc

        files: list[dict[str, Any]] = []
        try:
            for image_bytes, mime_type, filename, deterministic_id in prepared:
                target_path = generated_dir / filename
                temporary_path = generated_dir / f".{filename}.{uuid.uuid4().hex}.tmp"
                temporary_created = False
                try:
                    with temporary_path.open("xb") as output_file:
                        temporary_created = True
                        output_file.write(image_bytes)
                    os.replace(temporary_path, target_path)
                    temporary_path = None
                finally:
                    if temporary_created and temporary_path is not None:
                        try:
                            temporary_path.unlink()
                        except OSError:
                            pass

                token = _encode_token({"path": str(target_path), "uid": uid, "id": deterministic_id})
                files.append(
                    {
                        "id": token,
                        "name": filename,
                        "mime_type": mime_type,
                        "size": len(image_bytes),
                        "download_url": f"/api/v1/download-sent?token={quote(token)}",
                        "previewable": _is_previewable(mime_type),
                    }
                )
        except OSError as exc:
            raise LLMException(message=ERR_LLM_IMAGE_OUTPUT_SAVE_FAILED) from exc

        return files

    files = await asyncio.to_thread(_materialize)
    message.generated_images = None
    return files
