"""
验证引用图片和文件从临时目录准备到模型协议投影、快照恢复的完整行为。
"""

import base64
import io
import json
import random
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from app.core.utils import file_access
from app.core.utils.dispatcher.checkpoint_message import CheckpointMessageSerializer
from app.core.utils.dispatcher.frozen_context import compact_frozen_context_messages, load_frozen_context_messages, serialize_frozen_context_messages
from app.core.utils.dispatcher.markdown_instruction import materialize_user_environment_prompts
from app.core.utils.message_assembler import MessageAssembler
from app.core.utils.message_reference_inputs import prepare_message_reference_inputs
from app.models.message import (
    ImagePart,
    InternalMessage,
    InternalMessageReference,
    InternalQuotedMessage,
    MessageReferenceAttachment,
    MessageRole,
    MessageType,
    TextPart,
)
from app.models.profile import ProfileConfig, ToolConfig
from app.transformers.deepseek.responses import DeepSeekResponsesTransformer
from app.transformers.openai import OpenAIChatCompletionsTransformer, OpenAIResponsesTransformer
from tests.integration.context.context_summary_workflow_support import _context_summary_database as _context_summary_database
from tests.integration.context.test_message_references_summary import _patch_summary_model

TRANSFORMERS = (OpenAIChatCompletionsTransformer, OpenAIResponsesTransformer, DeepSeekResponsesTransformer)


@pytest.fixture
def reference_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """在 tmp_path/temp 下建立当前用户和其他用户的真实 PNG、文件，并替换临时根。"""
    root = tmp_path / "temp"
    owner = root / "temp_owner"
    other = root / "temp_other_owner"
    owner.mkdir(parents=True)
    other.mkdir(parents=True)
    monkeypatch.setattr(file_access, "TEMP_DIR", root)
    paths = {
        "image": owner / "reference.png",
        "second_image": owner / "second-reference.png",
        "other_image": other / "other-reference.png",
        "file": owner / "reference.txt",
    }
    _write_png(paths["image"], size=(12, 9), seed=11)
    _write_png(paths["second_image"], size=(10, 8), seed=23)
    _write_png(paths["other_image"], size=(9, 7), seed=37)
    paths["file"].write_text("引用文件正文\n", encoding="utf-8")
    return {key: path.resolve() for key, path in paths.items()}


def _write_png(path: Path, *, size: tuple[int, int], seed: int) -> bytes:
    """用确定性随机像素生成真实 PNG 并返回落盘字节。"""
    generator = random.Random(seed)
    pixels = bytes(generator.randrange(256) for _ in range(size[0] * size[1] * 3))
    Image.frombytes("RGB", size, pixels).save(path, format="PNG", compress_level=0)
    return path.read_bytes()


def _attachment(path: Path, attachment_type: str) -> MessageReferenceAttachment:
    """构造带明确类型和路径的引用附件。"""
    return MessageReferenceAttachment(type=attachment_type, path=str(path))


def _quote(path: Path, attachment_type: str, content: str | None) -> InternalQuotedMessage:
    """构造仅携带一个媒体附件的引用消息。"""
    return InternalQuotedMessage(content=content, attachments=[_attachment(path, attachment_type)])


def _group(*quotes: InternalQuotedMessage, source: str = "引用来源") -> InternalMessageReference:
    """按顺序构造引用分组。"""
    return InternalMessageReference(user_message=source, quoted_messages=list(quotes))


async def _prepare(message: InternalMessage, *, image_understanding: bool = True, config: ToolConfig | None = None) -> None:
    """调用真实引用附件准备入口。"""
    config = config or ToolConfig(image_compression_enabled=False, image_compression_threshold_kb=1)
    await prepare_message_reference_inputs([message], uid="owner", image_understanding=image_understanding, tool_config=config)


def _to_provider(messages: list[InternalMessage], transformer_cls: type) -> list[dict[str, Any]]:
    """将已物化的内部消息交给指定协议转换器。"""
    return transformer_cls.to_provider(materialize_user_environment_prompts(messages), model_id="reference-model", channel_id=7)


def _users(provider_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """筛选协议输出中的用户消息。"""
    return [item for item in provider_messages if item.get("role") == MessageRole.USER.value]


def _payload(provider_message: dict[str, Any]) -> dict[str, Any]:
    """从用户消息的首段文本读取模型可见 JSON。"""
    content = provider_message.get("content")
    if isinstance(content, str):
        result = json.loads(content)
        assert isinstance(result, dict)
        return result
    assert isinstance(content, list)
    for part in content:
        if part.get("type") not in {"text", "input_text"}:
            continue
        text = part.get("text")
        if isinstance(text, str) and text.startswith("{"):
            result = json.loads(text)
            assert isinstance(result, dict)
            return result
    raise AssertionError("missing materialized JSON")


def _attachments(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """展开模型引用 JSON 中的附件记录。"""
    return [attachment for reference in payload.get("message_references", []) for quote in reference.get("quoted_messages", []) for attachment in quote.get("attachments", [])]


def _image_urls(provider_messages: list[dict[str, Any]]) -> list[str]:
    """读取三种协议中的图片 data URL。"""
    urls: list[str] = []
    for message in _users(provider_messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") == "image_url" and isinstance(part.get("image_url"), dict):
                urls.append(part["image_url"]["url"])
            if part.get("type") == "input_image":
                urls.append(part["image_url"])
    return urls


def _file_descriptions(provider_messages: list[dict[str, Any]]) -> list[str]:
    """读取协议为文件附件生成的现有路径描述。"""
    descriptions: list[str] = []
    for message in _users(provider_messages):
        content = message.get("content")
        if not isinstance(content, list):
            continue
        for part in content:
            if part.get("type") not in {"text", "input_text"}:
                continue
            if isinstance(part.get("text"), str) and part["text"].startswith("[Attached File"):
                descriptions.append(part["text"])
    return descriptions


def _decode_image(url: str) -> tuple[bytes, str | None, tuple[int, int]]:
    """解码 data URL 并读取可解码图片的格式和尺寸。"""
    _header, separator, encoded = url.partition(",")
    assert separator == ","
    image_bytes = base64.b64decode(encoded)
    with Image.open(io.BytesIO(image_bytes)) as image:
        image.load()
        return image_bytes, image.format, image.size


def _assert_not_persisted(payload: dict[str, Any]) -> None:
    """确认持久化载荷不包含当前请求图片数据或临时字段。"""
    serialized = json.dumps(payload, ensure_ascii=False, default=str)
    assert "reference_attachment_inputs" not in payload
    assert "reference_attachment_inputs" not in serialized
    assert "data:image/" not in serialized


@pytest.mark.asyncio
@pytest.mark.parametrize("transformer_cls", TRANSFORMERS, ids=["openai-chat-completions", "openai-responses", "deepseek-responses"])
async def test_reference_media_inputs_project_to_each_provider(reference_files: dict[str, Path], transformer_cls: type) -> None:
    """验证图片字节、文件路径和引用索引贯穿三种模型协议且不改原消息。"""
    image_path = reference_files["image"]
    file_path = reference_files["file"]
    message = InternalMessage.from_user_input(
        content="当前请求",
        attachments=[str(file_path)],
        message_references=[_group(_quote(image_path, "image", "图片说明"), _quote(file_path, "file", "文件说明"))],
    )
    original = (deepcopy(message.content), deepcopy(message.attachments), deepcopy(message.message_references))
    await _prepare(message)
    assert message.reference_attachment_inputs is not None
    assert [item.status for item in message.reference_attachment_inputs] == ["attached", "attached"]
    provider_messages = _to_provider([message], transformer_cls)
    projected = _attachments(_payload(_users(provider_messages)[0]))
    assert [(item["type"], item["path"], item["attachment_index"]) for item in projected] == [("image", str(image_path), 0), ("file", str(file_path), 1)]
    assert all(item["status"] == "attached" and item["content_available"] for item in projected)
    decoded, image_format, image_size = _decode_image(_image_urls(provider_messages)[0])
    assert decoded == image_path.read_bytes()
    assert image_format == "PNG"
    assert image_size == (12, 9)
    file_prefix = "[Attached File:" if transformer_cls is DeepSeekResponsesTransformer else "[Attached File: "
    assert _file_descriptions(provider_messages) == [f"{file_prefix}{file_path}]"]
    assert (message.content, message.attachments, message.message_references) == original


@pytest.mark.asyncio
@pytest.mark.parametrize("transformer_cls", TRANSFORMERS, ids=["openai-chat-completions", "openai-responses", "deepseek-responses"])
async def test_duplicate_references_reuse_direct_image_indexes(reference_files: dict[str, Path], transformer_cls: type) -> None:
    """验证重复引用、多张直接图片和文件共享去重后的媒体索引。"""
    first = reference_files["image"]
    second = reference_files["second_image"]
    file_path = reference_files["file"]
    config = ToolConfig(image_compression_enabled=False, image_compression_threshold_kb=1)
    first_url = MessageAssembler._image_to_data_url(str(first), config)
    second_url = MessageAssembler._image_to_data_url(str(second), config)
    message = InternalMessage.from_user_input(
        content=[TextPart(text="直接图片"), ImagePart(image_url={"url": first_url}), ImagePart(image_url={"url": second_url})],
        message_references=[
            _group(InternalQuotedMessage(content="第一组", attachments=[_attachment(first, "image"), _attachment(second, "image"), _attachment(first, "image")])),
            _group(InternalQuotedMessage(content="第二组", attachments=[_attachment(first, "image"), _attachment(file_path, "file"), _attachment(first, "image")])),
        ],
    )
    original = (deepcopy(message.content), deepcopy(message.message_references))
    await _prepare(message, config=config)
    assert message.reference_attachment_inputs is not None
    assert [(item.attachment.type, item.attachment.path) for item in message.reference_attachment_inputs] == [("image", str(first)), ("image", str(second)), ("file", str(file_path))]
    provider_messages = _to_provider([message], transformer_cls)
    payload = _payload(_users(provider_messages)[0])
    assert payload["user_message"] == [
        {"type": "text", "text": "直接图片"},
        {"type": "attachment", "index": 0, "media_type": "image_url"},
        {"type": "attachment", "index": 1, "media_type": "image_url"},
    ]
    projected = _attachments(payload)
    assert [(item["type"], item["path"], item["attachment_index"]) for item in projected] == [("image", str(first), 0), ("image", str(second), 1), ("image", str(first), 0), ("image", str(first), 0), ("file", str(file_path), 2), ("image", str(first), 0)]
    assert _image_urls(provider_messages) == [first_url, second_url]
    assert len(_file_descriptions(provider_messages)) == 1
    assert (message.content, message.message_references) == original


@pytest.mark.asyncio
async def test_reference_statuses_and_disabled_image_capability(reference_files: dict[str, Path]) -> None:
    """验证缺失、跨用户、坏图和关闭图片能力时的状态及正文可用性。"""
    missing = (reference_files["image"].parent / "missing.png").resolve()
    invalid = (reference_files["image"].parent / "invalid.png").resolve()
    invalid.write_bytes(b"not an image")
    message = InternalMessage.from_user_input(
        content="状态检查",
        message_references=[_group(_quote(reference_files["image"], "image", "valid"), _quote(missing, "image", ""), _quote(reference_files["other_image"], "image", None), _quote(invalid, "image", None))],
    )
    await _prepare(message)
    assert message.reference_attachment_inputs is not None
    assert {item.attachment.path: item.status for item in message.reference_attachment_inputs} == {str(reference_files["image"]): "attached", str(missing): "missing", str(reference_files["other_image"]): "unavailable", str(invalid): "unavailable"}
    provider_messages = _to_provider([message], OpenAIChatCompletionsTransformer)
    quotes = _payload(_users(provider_messages)[0])["message_references"][0]["quoted_messages"]
    assert quotes[0]["attachments"][0]["attachment_index"] == 0
    assert quotes[1]["attachments"][0]["status"] == "missing"
    assert "attachment_index" not in quotes[1]["attachments"][0]
    assert quotes[1]["content_available"] is False
    assert all("attachment_index" not in quote["attachments"][0] for quote in quotes[2:])

    disabled = InternalMessage.from_user_input(
        content="关闭图片能力",
        message_references=[_group(_quote(reference_files["image"], "image", "图片"), _quote(reference_files["file"], "file", "文件"))],
    )
    await _prepare(disabled, image_understanding=False)
    provider_messages = _to_provider([disabled], OpenAIResponsesTransformer)
    projected = _attachments(_payload(_users(provider_messages)[0]))
    assert [item["status"] for item in projected] == ["unsupported", "attached"]
    assert "attachment_index" not in projected[0]
    assert projected[1]["attachment_index"] == 0
    assert _image_urls(provider_messages) == []
    assert _file_descriptions(provider_messages) == [f"[Attached File: {reference_files['file']}]"]


@pytest.mark.asyncio
async def test_history_preparation_only_attaches_latest_user_reference(reference_files: dict[str, Path]) -> None:
    """验证历史引用只准备最近用户消息的真实媒体。"""
    old = InternalMessage.from_user_input(content="历史请求", message_references=[_group(_quote(reference_files["second_image"], "image", "旧图"))])
    latest = InternalMessage.from_user_input(content="当前请求", message_references=[_group(_quote(reference_files["image"], "image", "当前图"))])
    messages = [old, InternalMessage(role=MessageRole.ASSISTANT, content="历史回答"), latest]
    await prepare_message_reference_inputs(
        messages,
        uid="owner",
        image_understanding=True,
        tool_config=ToolConfig(image_compression_enabled=False, image_compression_threshold_kb=1),
    )
    assert old.reference_attachment_inputs is None
    assert latest.reference_attachment_inputs is not None
    for transformer_cls in TRANSFORMERS:
        provider_messages = _to_provider(messages, transformer_cls)
        users = _users(provider_messages)
        old_attachment = _attachments(_payload(users[0]))[0]
        latest_attachment = _attachments(_payload(users[1]))[0]
        assert old_attachment["status"] == "not_attached"
        assert "attachment_index" not in old_attachment
        assert latest_attachment["attachment_index"] == 0
        assert len(_image_urls(provider_messages)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("transformer_cls", TRANSFORMERS, ids=["openai-chat-completions", "openai-responses", "deepseek-responses"])
@pytest.mark.parametrize(
    ("marker_type", "marker_id", "marker_content"),
    [
        pytest.param(None, None, "系统临时提示", id="anonymous-system-prompt"),
        pytest.param(MessageType.BACKGROUND_TASK_RESULT, 2, "后台外部结果", id="background-result"),
        pytest.param(MessageType.SUBAGENT_RESULT, 2, "子代理外部结果", id="subagent-result"),
    ],
)
async def test_reference_preparation_skips_non_user_round_markers_but_stops_at_real_user(
    reference_files: dict[str, Path],
    transformer_cls: type,
    marker_type: MessageType | None,
    marker_id: int | None,
    marker_content: str,
) -> None:
    """验证临时提示和外部用户结果不截断引用，真实无引用用户轮次会截断媒体。"""
    image_path = reference_files["image"]
    referenced = InternalMessage.from_user_input(
        id=1,
        type=MessageType.TEXT,
        content="带引用的真实用户请求",
        message_references=[_group(_quote(image_path, "image", "原图"))],
    )
    marker = InternalMessage(
        role=MessageRole.USER,
        id=marker_id,
        type=marker_type,
        content=marker_content,
    )
    messages = [referenced, InternalMessage(role=MessageRole.ASSISTANT, content="助手回复"), marker]
    config = ToolConfig(image_compression_enabled=False, image_compression_threshold_kb=1)
    await prepare_message_reference_inputs(
        messages,
        uid="owner",
        image_understanding=True,
        tool_config=config,
    )
    assert referenced.reference_attachment_inputs is not None
    assert referenced.reference_attachment_inputs[0].status == "attached"
    first_provider = _to_provider(messages, transformer_cls)
    first_user = _users(first_provider)[0]
    first_attachment = _attachments(_payload(first_user))[0]
    assert first_attachment["status"] == "attached"
    assert first_attachment["attachment_index"] == 0
    assert len(_image_urls(first_provider)) == 1
    assert _decode_image(_image_urls(first_provider)[0])[0] == image_path.read_bytes()

    final_user = InternalMessage.from_user_input(id=3, type=MessageType.TEXT, content="最终普通用户请求")
    messages.append(final_user)
    await prepare_message_reference_inputs(
        messages,
        uid="owner",
        image_understanding=True,
        tool_config=config,
    )
    assert referenced.reference_attachment_inputs is None
    second_provider = _to_provider(messages, transformer_cls)
    second_user = _users(second_provider)[0]
    second_attachment = _attachments(_payload(second_user))[0]
    assert second_attachment["status"] == "not_attached"
    assert "attachment_index" not in second_attachment
    assert _image_urls(second_provider) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "marker_type",
    [
        pytest.param(MessageType.BACKGROUND_TASK_RESULT, id="background-result"),
        pytest.param(MessageType.SUBAGENT_RESULT, id="subagent-result"),
    ],
)
async def test_frozen_compaction_preserves_prepared_reference_media_until_restore(
    reference_files: dict[str, Path],
    context_summary_database,
    monkeypatch: pytest.MonkeyPatch,
    marker_type: MessageType,
) -> None:
    """验证引用媒体保护旧前缀压缩边界，并在冻结序列化恢复后继续发送原图。"""
    image_path = reference_files["image"]
    source_image_bytes = image_path.read_bytes()
    references = [_group(_quote(image_path, "image", "当前引用原图"))]
    messages = [
        InternalMessage(role=MessageRole.SYSTEM, content="稳定系统提示"),
        InternalMessage(id=1, role=MessageRole.USER, type=MessageType.TEXT, content="旧用户请求"),
        InternalMessage(id=2, role=MessageRole.ASSISTANT, type=MessageType.TEXT, content="old answer " * 2000),
        InternalMessage(
            id=3,
            role=MessageRole.USER,
            type=MessageType.TEXT,
            content="当前引用请求",
            message_references=references,
        ),
        InternalMessage(id=4, role=MessageRole.ASSISTANT, type=MessageType.TEXT, content="当前助手回复"),
        InternalMessage(id=5, role=MessageRole.USER, type=marker_type, content="外部结果"),
    ]
    config = ToolConfig(image_compression_enabled=False, image_compression_threshold_kb=1)
    await prepare_message_reference_inputs(
        messages,
        uid="owner",
        image_understanding=True,
        tool_config=config,
    )
    current_source = messages[3]
    assert current_source.reference_attachment_inputs is not None
    assert current_source.reference_attachment_inputs[0].status == "attached"

    prompts: list[str] = []
    _patch_summary_model(monkeypatch, prompts, ["旧对话摘要"])
    cfg = ProfileConfig.model_validate({})
    async with context_summary_database() as db:
        compacted = await compact_frozen_context_messages(
            db,
            session_id="reference-media-frozen-session",
            uid="reference-media-frozen-user",
            profile=SimpleNamespace(id=1),
            cfg=cfg,
            messages=messages,
            context_window_k=4,
            max_tokens=512,
            tools=[],
            model_id="summary-model",
            protocol="openai",
            channel_id=11,
            work_id=701,
            safety_margin_tokens=0,
            force=True,
        )

    assert prompts
    assert [message.id for message in compacted[2:]] == [3, 4, 5]
    assert compacted[1].id is None
    assert compacted[1].conversation_summary is not None
    assert compacted[1].conversation_summary.content == "旧对话摘要"
    assert compacted[1].content == "旧用户请求"
    compacted_source = compacted[2]
    assert compacted_source.id == 3
    assert compacted_source.type == MessageType.TEXT
    assert compacted_source.content == "当前引用请求"
    assert compacted_source.message_references == references
    assert compacted_source.reference_attachment_inputs is not None
    assert compacted[4].id == 5
    assert compacted[4].type == marker_type

    for transformer_cls in TRANSFORMERS:
        provider_messages = _to_provider(compacted, transformer_cls)
        current_provider = next(message for message in _users(provider_messages) if isinstance(message.get("content"), list))
        current_payload = _payload(current_provider)
        projected = _attachments(current_payload)
        assert projected[0]["type"] == "image"
        assert projected[0]["path"] == str(image_path)
        assert projected[0]["attachment_index"] == 0
        assert projected[0]["status"] == "attached"
        assert _decode_image(_image_urls(provider_messages)[0])[0] == source_image_bytes

    frozen_payload = serialize_frozen_context_messages(compacted)
    restored = load_frozen_context_messages(frozen_payload)
    assert restored is not None
    restored_source = next(message for message in restored if message.id == 3)
    assert restored_source.reference_attachment_inputs is None
    assert restored_source.message_references == references
    await prepare_message_reference_inputs(
        restored,
        uid="owner",
        image_understanding=True,
        tool_config=config,
    )
    assert restored_source.reference_attachment_inputs is not None
    assert restored_source.reference_attachment_inputs[0].status == "attached"
    assert next(message for message in restored if message.id == 5).type == marker_type
    for transformer_cls in TRANSFORMERS:
        provider_messages = _to_provider(restored, transformer_cls)
        current_provider = next(message for message in _users(provider_messages) if isinstance(message.get("content"), list))
        current_payload = _payload(current_provider)
        projected = _attachments(current_payload)
        assert projected[0]["attachment_index"] == 0
        assert projected[0]["status"] == "attached"
        assert _decode_image(_image_urls(provider_messages)[0])[0] == source_image_bytes


@pytest.mark.asyncio
async def test_reference_compression_and_snapshot_restore_are_idempotent(reference_files: dict[str, Path]) -> None:
    """验证引用图片压缩可解码变小，且所有快照恢复后可重新准备同图。"""
    large = reference_files["image"].parent / "random-reference.png"
    source = _write_png(large, size=(128, 96), seed=20261229)
    compressed = InternalMessage.from_user_input(content="压缩图片", message_references=[_group(_quote(large, "image", "大图"))])
    await _prepare(compressed, config=ToolConfig(image_compression_enabled=True, image_compression_threshold_kb=1))
    compressed_url = compressed.reference_attachment_inputs[0].part.image_url["url"]  # type: ignore[union-attr]
    decoded, image_format, image_size = _decode_image(compressed_url)
    assert image_format == "JPEG" and len(decoded) < len(source) and image_size[0] < 128 and image_size[1] < 96

    message = InternalMessage.from_user_input(content="恢复图片", message_references=[_group(_quote(reference_files["image"], "image", "恢复图"))])
    await _prepare(message)
    expected_url = message.reference_attachment_inputs[0].part.image_url["url"]  # type: ignore[union-attr]
    await _prepare(message)
    assert len(message.reference_attachment_inputs or []) == 1
    serializer = CheckpointMessageSerializer()
    checkpoint = serializer.serialize_groups(([message], [message]))
    assert serializer.serialize_groups(([message], [message])) == checkpoint
    frozen = serialize_frozen_context_messages([message])
    assert serialize_frozen_context_messages([message]) == frozen
    _assert_not_persisted(message.model_dump(exclude_none=True))
    _assert_not_persisted(checkpoint[0][0])
    _assert_not_persisted(frozen[0])
    restored_frozen = load_frozen_context_messages(frozen)
    assert restored_frozen is not None
    restored = [InternalMessage.model_validate(checkpoint[0][0]), restored_frozen[0]]
    for item in restored:
        assert item.reference_attachment_inputs is None
        await _prepare(item)
        for transformer_cls in TRANSFORMERS:
            assert _image_urls(_to_provider([item], transformer_cls)) == [expected_url]
