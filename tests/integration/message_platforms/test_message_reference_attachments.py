"""验证微信 ID 引用的图片和文件从平台快照经真实队列进入模型请求。"""

import base64
import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

import app.core.utils.file_access as file_access_module
from app.adapters.weixin_openclaw.constants import FILE_ITEM_TYPE, IMAGE_ITEM_TYPE, TEXT_ITEM_TYPE
from app.adapters.weixin_openclaw.message import convert_inbound_message
from app.core.constants import SESSION_REPLY_WORK_CLAIM_INFO_KEY
from app.core.crud.message_platform.message import message_platform_message_crud
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.message_platforms.message_flow import submit_message_platform_input
from app.core.session_reply_queue import executor_replies
from app.core.utils.message_references import load_message_references
from app.models.channel import ModelChannel
from app.models.message import FilePart, InternalMessage, Message, MessageRole, MessageType, TextPart
from app.models.message_platform import MessagePlatform, MessagePlatformStatus, MessagePlatformType
from app.models.message_platform_message import MessagePlatformMessageDirection
from app.models.profile import Profile
from app.models.session import ChatSession
from app.models.user import User
from app.schemas.message_platform import MessagePlatformMessage as PlatformMessagePayload
from app.schemas.message_platform import MessagePlatformMessageReference
from tests.integration.chat.test_message_references_workflow import (
    MODEL_ID,
    PROFILE_ID,
    SESSION_ID,
    UID,
    WORKER_ID,
    _patch_database,
    _patch_model_http,
    _seed_context,
)

PLATFORM_ID = 1
PLATFORM_PEER_ID = "message-reference-weixin-peer"
SESSION_SOURCE = "weixin-openclaw"
OTHER_PLATFORM_ID = 2
OTHER_UID = "message-reference-other-user"
OTHER_PEER_ID = "message-reference-other-peer"
OTHER_CONVERSATION_SESSION_ID = "message-reference-other-conversation-session"
OTHER_SESSION_ID = "message-reference-other-session"
OTHER_UID_PLATFORM_ID = 3
OTHER_UID_PEER_ID = "message-reference-other-uid-peer"
OTHER_UID_SESSION_ID = "message-reference-other-uid-session"


def _write_png(path: Path, color: tuple[int, int, int]) -> bytes:
    """使用 Pillow 写入小型 PNG 并返回实际文件字节。"""
    with Image.new("RGB", (2, 2), color=color) as image:
        image.save(path, format="PNG")
    return path.read_bytes()


def _prepare_user_temp_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """将引用文件访问根目录切换到隔离临时目录并创建当前用户目录。"""
    temp_root = tmp_path / "temp"
    user_temp_dir = temp_root / f"temp_{UID}"
    user_temp_dir.mkdir(parents=True)
    monkeypatch.setattr(file_access_module, "TEMP_DIR", temp_root)
    return user_temp_dir


async def _seed_weixin_context(factory, monkeypatch: pytest.MonkeyPatch) -> Profile:
    """复用消息引用工作流种子并绑定微信平台和支持图像理解的模型渠道。"""
    profile = await _seed_context(factory, with_channel=True)
    _patch_database(monkeypatch, factory)

    async with factory() as db:
        channel = await db.get(ModelChannel, 1)
        assert channel is not None
        model_ids: list[dict[str, Any]] = []
        for item in channel.model_ids:
            model_item = dict(item)
            if model_item.get("model_id") == MODEL_ID:
                model_item["image_understanding"] = True
            model_ids.append(model_item)
        channel.model_ids = model_ids

        session = await db.get(ChatSession, SESSION_ID)
        assert session is not None
        session.source = SESSION_SOURCE
        session.message_platform_id = PLATFORM_ID
        session.message_platform_user_id = PLATFORM_PEER_ID
        session.stream_llm_request = False
        session.goal_mode = False
        session.max_turns = 4
        session.enable_markdown = False

        db.add(
            MessagePlatform(
                id=PLATFORM_ID,
                name="message-reference-weixin-platform",
                platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                is_enabled=True,
                status=MessagePlatformStatus.CONNECTED,
                uid=UID,
                profile_id=PROFILE_ID,
                config={"stream_llm_request": False},
            )
        )
        await db.commit()
    return profile


def _build_inbound_payload(
    *,
    current_message_id: str,
    current_text: str,
    reference_id: str,
    reference_content: str | None = None,
) -> dict[str, Any]:
    """构造仅含当前文本和微信服务端引用 ID 的入站协议消息。"""
    ref_msg: dict[str, Any] = {"svr_id": reference_id}
    if reference_content is not None:
        ref_msg["message_item"] = {"text_item": {"text": reference_content}}
    return {
        "from_user_id": PLATFORM_PEER_ID,
        "message_id": current_message_id,
        "item_list": [
            {"type": TEXT_ITEM_TYPE, "text_item": {"text": current_text}},
            {"type": TEXT_ITEM_TYPE, "ref_msg": ref_msg},
        ],
    }


class _MediaBoundaryAdapter:
    """返回测试临时文件的微信媒体边界适配器。"""

    def __init__(self, *, image_path: Path, file_path: Path) -> None:
        self.image_path = image_path
        self.file_path = file_path

    async def resolve_inbound_image(self, _item: dict[str, Any]) -> Path:
        """返回协议图片项对应的真实临时路径。"""
        return self.image_path

    async def resolve_inbound_file(self, _item: dict[str, Any]) -> Path:
        """返回协议文件项对应的真实临时路径。"""
        return self.file_path


async def _save_processed_snapshot(
    db,
    *,
    uid: str,
    platform_id: int,
    session_id: str,
    external_conversation_id: str,
    external_message_id: str,
    external_sender_id: str,
    snapshot: InternalMessage,
    history_content: str | None,
    history_attachments: list[str] | None,
) -> tuple[Any, Message]:
    """保存真实平台快照、独立的已处理历史消息并建立内部关联。"""
    stored = await message_platform_message_crud.save(
        db,
        uid=uid,
        platform_id=platform_id,
        direction=MessagePlatformMessageDirection.INBOUND,
        message=PlatformMessagePayload(
            message=snapshot,
            external_message_id=external_message_id,
            external_conversation_id=external_conversation_id,
            external_sender_id=external_sender_id,
        ),
    )
    assert stored is not None
    assert stored.id is not None

    history_message = Message(
        session_id=session_id,
        uid=uid,
        role=snapshot.role,
        type=snapshot.type or MessageType.TEXT,
        content=history_content,
        attachments=history_attachments,
        profile_id=PROFILE_ID,
        is_processed=True,
    )
    db.add(history_message)
    await db.flush()
    assert history_message.id is not None
    assert (
        await message_platform_message_crud.link_internal_message(
            db,
            uid=uid,
            platform_id=platform_id,
            record_id=stored.id,
            session_id=session_id,
            internal_message_id=history_message.id,
        )
        is True
    )
    return stored, history_message


def _load_model_user_payload(model_message: dict[str, Any]) -> dict[str, Any]:
    """从供应商用户消息的文本片段中读取独立 JSON 正文。"""
    content = model_message["content"]
    if isinstance(content, str):
        payload = json.loads(content)
        assert isinstance(payload, dict)
        return payload
    assert isinstance(content, list)
    for part in content:
        if not isinstance(part, dict) or part.get("type") != "text":
            continue
        try:
            payload = json.loads(part.get("text", ""))
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "user_message" in payload:
            return payload
    raise AssertionError("供应商用户消息缺少 JSON TextPart")


def _find_current_model_message(
    model_messages: list[dict[str, Any]],
    current_text: str,
) -> tuple[int, dict[str, Any], dict[str, Any]]:
    """按当前用户原文定位供应商载荷中的当前消息及其 JSON 投影。"""
    user_messages = [message for message in model_messages if message.get("role") == MessageRole.USER.value]
    for index, message in enumerate(user_messages):
        payload = _load_model_user_payload(message)
        if payload.get("user_message") == current_text:
            return index, message, payload
    raise AssertionError("供应商载荷缺少当前用户消息")


async def _submit_and_execute(
    factory,
    *,
    profile: Profile,
    platform_message: PlatformMessagePayload,
    current_external_message_id: str,
) -> tuple[Message, Any, list[Any] | None, dict[str, Any]]:
    """通过真实平台提交、领取并执行一条前台消息，返回持久化观测结果。"""
    async with factory() as db:
        result = await submit_message_platform_input(
            db,
            uid=UID,
            session_id=SESSION_ID,
            profile=profile,
            message=platform_message.message.content,
            attachments=None,
            source=SESSION_SOURCE,
            platform_id=PLATFORM_ID,
            platform_messages=[platform_message],
            stream_requested=False,
        )
        assert result is not None
        initial_message, work, submission_status, confirmation_events = result
        assert submission_status == "accepted"
        assert confirmation_events == []
        assert initial_message.attachments is None
        assert initial_message.id is not None
        assert work.id is not None

        current_message = await db.get(Message, initial_message.id)
        assert current_message is not None
        assert not current_message.attachments
        assert current_message.content == platform_message.message.content
        assert current_message.message_references is not None

        stored_platform_message = await message_platform_message_crud.get_by_external_id(
            db,
            uid=UID,
            platform_id=PLATFORM_ID,
            external_conversation_id=PLATFORM_PEER_ID,
            external_message_id=current_external_message_id,
        )
        assert stored_platform_message is not None
        resolved_references = load_message_references(current_message.message_references)
        assert resolved_references is not None

        claimed = await session_reply_work_item_crud.claim_next(db, worker_id=WORKER_ID, lease_seconds=300)
        assert claimed is not None
        assert claimed.id == work.id
        db.info[SESSION_REPLY_WORK_CLAIM_INFO_KEY] = (claimed.id, WORKER_ID)
        response = await executor_replies._execute_foreground(db, claimed, WORKER_ID)
        assert response["choices"][0]["message"]["content"] == "模型回答"
        return current_message, stored_platform_message, resolved_references, response


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "current_text": "请看这张图片",
                "quote_text": None,
                "colors": ((20, 80, 140),),
            },
            id="pure-image",
        ),
        pytest.param(
            {
                "current_text": "请结合两张图片中的内容回答",
                "quote_text": "两张图片的原始说明",
                "colors": ((180, 40, 60), (40, 150, 90)),
            },
            id="multiple-images-with-text",
        ),
    ],
)
async def test_weixin_id_reference_images_reach_model_as_actual_parts(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: dict[str, Any],
) -> None:
    """验证图片引用快照进入队列后，历史图片占位而新引用图片按原字节进入模型。"""
    async with database_factory(foreign_keys=True, wal=True) as factory:
        profile = await _seed_weixin_context(factory, monkeypatch)
        user_temp_dir = _prepare_user_temp_dir(tmp_path, monkeypatch)
        payloads = _patch_model_http(monkeypatch)

        old_image_path = user_temp_dir / "old-history.png"
        _write_png(old_image_path, (10, 20, 30))
        quoted_image_paths: list[Path] = []
        for index, color in enumerate(case["colors"], start=1):
            image_path = user_temp_dir / f"quoted-{index}.png"
            _write_png(image_path, color)
            quoted_image_paths.append(image_path)

        quote_external_message_id = "weixin-quoted-image"
        current_external_message_id = "weixin-current-image-reference"
        async with factory() as db:
            await _save_processed_snapshot(
                db,
                uid=UID,
                platform_id=PLATFORM_ID,
                session_id=SESSION_ID,
                external_conversation_id=PLATFORM_PEER_ID,
                external_message_id="weixin-old-history-image",
                external_sender_id=PLATFORM_PEER_ID,
                snapshot=InternalMessage(
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="旧图片历史正文",
                    attachments=[str(old_image_path)],
                    attachment_types={str(old_image_path): "image"},
                ),
                history_content="旧图片历史正文",
                history_attachments=[str(old_image_path)],
            )
            quoted_snapshot = InternalMessage(
                role=MessageRole.USER,
                type=MessageType.TEXT,
                content=case["quote_text"],
                attachments=[str(path) for path in quoted_image_paths],
                attachment_types={str(path): "image" for path in quoted_image_paths},
            )
            await _save_processed_snapshot(
                db,
                uid=UID,
                platform_id=PLATFORM_ID,
                session_id=SESSION_ID,
                external_conversation_id=PLATFORM_PEER_ID,
                external_message_id=quote_external_message_id,
                external_sender_id=PLATFORM_PEER_ID,
                snapshot=quoted_snapshot,
                history_content=case["quote_text"],
                history_attachments=[str(path) for path in quoted_image_paths],
            )
            await db.commit()

        converted = await convert_inbound_message(
            None,
            _build_inbound_payload(
                current_message_id=current_external_message_id,
                current_text=case["current_text"],
                reference_id=quote_external_message_id,
            ),
        )
        assert converted is not None
        assert converted.attachments == []
        assert len(converted.platform_messages) == 1
        platform_message = converted.platform_messages[0]
        assert platform_message.message.attachments is None
        assert platform_message.references[0].external_message_id == quote_external_message_id
        assert platform_message.references[0].content is None

        current_message, stored_platform_message, resolved_references, _response = await _submit_and_execute(
            factory,
            profile=profile,
            platform_message=platform_message,
            current_external_message_id=current_external_message_id,
        )
        assert current_message.content == case["current_text"]
        assert not current_message.attachments
        quote = resolved_references[0].quoted_messages[0]
        expected_paths = [str(path) for path in quoted_image_paths]
        assert quote.role == MessageRole.USER
        assert quote.content == case["quote_text"]
        assert [(item.type, item.path) for item in quote.attachments] == [("image", path) for path in expected_paths]

        stored_reference = MessagePlatformMessageReference.model_validate(stored_platform_message.references[0])
        assert [(item.type, item.path) for item in stored_reference.attachments] == [("image", path) for path in expected_paths]
        assert stored_platform_message.session_id == SESSION_ID
        assert stored_platform_message.internal_message_id == current_message.id

        assert len(payloads) == 1
        model_messages = payloads[0]["messages"]
        user_messages = [message for message in model_messages if message["role"] == MessageRole.USER.value]
        current_index, current_model_message, current_payload = _find_current_model_message(user_messages, case["current_text"])
        assert current_index == len(user_messages) - 1
        assert current_payload["user_message"] == case["current_text"]
        projected_quote = current_payload["message_references"][0]["quoted_messages"][0]
        assert projected_quote["role"] == MessageRole.USER.value
        assert projected_quote["content"] == case["quote_text"]
        assert projected_quote["content_available"] is True
        assert [item["path"] for item in projected_quote["attachments"]] == expected_paths
        assert [item["type"] for item in projected_quote["attachments"]] == ["image"] * len(expected_paths)
        assert [item["status"] for item in projected_quote["attachments"]] == ["attached"] * len(expected_paths)
        assert [item["attachment_index"] for item in projected_quote["attachments"]] == list(range(len(expected_paths)))

        current_content = current_model_message["content"]
        assert isinstance(current_content, list)
        assert len(current_content) == 1 + len(expected_paths)
        assert current_content[0]["type"] == "text"
        image_parts = [part for part in current_content if part.get("type") == "image_url"]
        assert len(image_parts) == len(expected_paths)
        for path, image_part in zip(expected_paths, image_parts, strict=True):
            data_url = image_part["image_url"]["url"]
            header, encoded = data_url.split(",", 1)
            assert header == "data:image/png;base64"
            assert base64.b64decode(encoded, validate=True) == Path(path).read_bytes()

        history_payloads = [_load_model_user_payload(message) for message in user_messages[:current_index]]
        history_texts: list[str] = []
        for payload in history_payloads:
            user_message = payload["user_message"]
            if isinstance(user_message, str):
                history_texts.append(user_message)
                continue
            if not isinstance(user_message, list):
                continue
            for part in user_message:
                if not isinstance(part, dict) or part.get("type") != "text":
                    continue
                text = part.get("text")
                if isinstance(text, str):
                    history_texts.append(text)
        assert any(f"[历史图片：{old_image_path}]" in text for text in history_texts)
        for history_message in user_messages[:current_index]:
            history_content = history_message["content"]
            if isinstance(history_content, list):
                assert not any(part.get("type") == "image_url" for part in history_content if isinstance(part, dict))


@pytest.mark.asyncio
async def test_weixin_id_reference_file_reaches_model_as_attached_file_text(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证文件引用保留 FilePart 路径，并在 OpenAI 载荷中转换为 Attached File 文本。"""
    async with database_factory(foreign_keys=True, wal=True) as factory:
        profile = await _seed_weixin_context(factory, monkeypatch)
        user_temp_dir = _prepare_user_temp_dir(tmp_path, monkeypatch)
        payloads = _patch_model_http(monkeypatch)

        file_path = user_temp_dir / "quoted.txt"
        file_body = "普通文本文件内容，不应被假定为已上传"
        file_path.write_text(file_body, encoding="utf-8")
        quote_external_message_id = "weixin-quoted-file"
        current_external_message_id = "weixin-current-file-reference"
        quote_text = "引用文件的原始说明"

        async with factory() as db:
            stored_source, _history_message = await _save_processed_snapshot(
                db,
                uid=UID,
                platform_id=PLATFORM_ID,
                session_id=SESSION_ID,
                external_conversation_id=PLATFORM_PEER_ID,
                external_message_id=quote_external_message_id,
                external_sender_id=PLATFORM_PEER_ID,
                snapshot=InternalMessage(
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content=[TextPart(text=quote_text), FilePart(path=str(file_path))],
                ),
                history_content=quote_text,
                history_attachments=[str(file_path)],
            )
            await db.commit()

        rebuilt_source = InternalMessage.model_validate(stored_source.message)
        assert isinstance(rebuilt_source.content, list)
        assert any(isinstance(part, FilePart) and part.path == str(file_path) for part in rebuilt_source.content)

        converted = await convert_inbound_message(
            None,
            _build_inbound_payload(
                current_message_id=current_external_message_id,
                current_text="请读取引用文件的路径",
                reference_id=quote_external_message_id,
            ),
        )
        assert converted is not None
        assert converted.attachments == []
        platform_message = converted.platform_messages[0]
        assert platform_message.message.attachments is None

        current_message, stored_platform_message, resolved_references, _response = await _submit_and_execute(
            factory,
            profile=profile,
            platform_message=platform_message,
            current_external_message_id=current_external_message_id,
        )
        assert current_message.content == "请读取引用文件的路径"
        assert not current_message.attachments
        quote = resolved_references[0].quoted_messages[0]
        assert quote.role == MessageRole.USER
        assert quote.content == quote_text
        assert [(item.type, item.path) for item in quote.attachments] == [("file", str(file_path))]
        stored_reference = MessagePlatformMessageReference.model_validate(stored_platform_message.references[0])
        assert [(item.type, item.path) for item in stored_reference.attachments] == [("file", str(file_path))]

        assert len(payloads) == 1
        model_messages = payloads[0]["messages"]
        user_messages = [message for message in model_messages if message["role"] == MessageRole.USER.value]
        _current_index, current_model_message, current_payload = _find_current_model_message(
            user_messages,
            "请读取引用文件的路径",
        )
        projected_quote = current_payload["message_references"][0]["quoted_messages"][0]
        assert projected_quote["role"] == MessageRole.USER.value
        assert projected_quote["content"] == quote_text
        assert projected_quote["content_available"] is True
        assert projected_quote["attachments"] == [
            {
                "type": "file",
                "path": str(file_path),
                "content_available": True,
                "status": "attached",
                "attachment_index": 0,
            }
        ]

        current_content = current_model_message["content"]
        assert isinstance(current_content, list)
        assert current_content == [
            current_content[0],
            {"type": "text", "text": f"[Attached File: {file_path}]"},
        ]
        assert all(part["type"] == "text" for part in current_content)
        assert file_body not in json.dumps(current_payload, ensure_ascii=False)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        pytest.param(
            {
                "item_type": IMAGE_ITEM_TYPE,
                "item_key": "image_item",
                "media_key": "image_path",
                "expected_attachment_type": "image",
                "model_media_type": "image",
                "snapshot_marker": "快照图片原文",
                "inline_content": "内联图片引用原文",
            },
            id="protocol-image-bin-path",
        ),
        pytest.param(
            {
                "item_type": FILE_ITEM_TYPE,
                "item_key": "file_item",
                "media_key": "file_path",
                "expected_attachment_type": "file",
                "model_media_type": "file",
                "snapshot_marker": "快照文件原文",
                "inline_content": "内联文件引用原文",
            },
            id="protocol-file-png-path",
        ),
    ],
)
async def test_weixin_protocol_media_types_survive_snapshot_reference_and_model_payload(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    case: dict[str, Any],
) -> None:
    """验证微信协议媒体类型覆盖扩展名后仍贯穿快照、引用、队列和模型载荷。"""
    async with database_factory(foreign_keys=True, wal=True) as factory:
        profile = await _seed_weixin_context(factory, monkeypatch)
        user_temp_dir = _prepare_user_temp_dir(tmp_path, monkeypatch)
        payloads = _patch_model_http(monkeypatch)

        image_path = user_temp_dir / "picture.bin"
        image_bytes = _write_png(image_path, (70, 120, 180))
        file_path = user_temp_dir / "report.png"
        file_body = "协议文件正文不是图片内容"
        file_path.write_text(file_body, encoding="utf-8")
        media_paths = {"image_path": image_path, "file_path": file_path}
        expected_path = media_paths[case["media_key"]]
        adapter = _MediaBoundaryAdapter(image_path=image_path, file_path=file_path)

        source_external_message_id = f"weixin-protocol-media-{case['model_media_type']}"
        history_media_item: dict[str, Any] = {
            "type": case["item_type"],
            case["item_key"]: {},
        }
        if case["item_type"] == FILE_ITEM_TYPE:
            history_media_item["file_item"] = {"file_name": file_path.name}
        history_payload = {
            "from_user_id": PLATFORM_PEER_ID,
            "message_id": source_external_message_id,
            "item_list": [
                {
                    "type": TEXT_ITEM_TYPE,
                    "text_item": {"text": case["snapshot_marker"]},
                },
                history_media_item,
            ],
        }
        converted_history = await convert_inbound_message(adapter, history_payload)
        assert converted_history is not None
        assert len(converted_history.platform_messages) == 1
        source_platform_message = converted_history.platform_messages[0]
        assert source_platform_message.external_message_id == source_external_message_id
        assert source_platform_message.message.attachments == [str(expected_path)]
        assert source_platform_message.message.attachment_types == {str(expected_path): case["expected_attachment_type"]}
        assert isinstance(source_platform_message.message.content, str)
        assert case["snapshot_marker"] in source_platform_message.message.content

        async with factory() as db:
            stored_source, _history_message = await _save_processed_snapshot(
                db,
                uid=UID,
                platform_id=PLATFORM_ID,
                session_id=SESSION_ID,
                external_conversation_id=PLATFORM_PEER_ID,
                external_message_id=source_external_message_id,
                external_sender_id=PLATFORM_PEER_ID,
                snapshot=source_platform_message.message,
                history_content=source_platform_message.message.content,
                history_attachments=source_platform_message.message.attachments,
            )
            await db.commit()

        assert stored_source.message["attachment_types"] == {str(expected_path): case["expected_attachment_type"]}

        current_external_message_id = f"weixin-protocol-media-current-{case['model_media_type']}"
        current_text = "当前协议媒体引用请求"
        converted_current = await convert_inbound_message(
            None,
            _build_inbound_payload(
                current_message_id=current_external_message_id,
                current_text=current_text,
                reference_id=source_external_message_id,
                reference_content=case["inline_content"],
            ),
        )
        assert converted_current is not None
        current_platform_message = converted_current.platform_messages[0]
        assert current_platform_message.message.attachments is None
        assert current_platform_message.references[0].content == case["inline_content"]

        current_message, stored_platform_message, resolved_references, _response = await _submit_and_execute(
            factory,
            profile=profile,
            platform_message=current_platform_message,
            current_external_message_id=current_external_message_id,
        )
        assert current_message.content == current_text
        assert case["snapshot_marker"] not in current_message.content
        quote = resolved_references[0].quoted_messages[0]
        assert quote.role == MessageRole.USER
        assert quote.content == case["inline_content"]
        assert [(item.type, item.path) for item in quote.attachments] == [(case["expected_attachment_type"], str(expected_path))]

        stored_reference = MessagePlatformMessageReference.model_validate(stored_platform_message.references[0])
        assert stored_reference.content == case["inline_content"]
        assert [(item.type, item.path) for item in stored_reference.attachments] == [(case["expected_attachment_type"], str(expected_path))]

        assert len(payloads) == 1
        model_messages = payloads[0]["messages"]
        user_messages = [message for message in model_messages if message["role"] == MessageRole.USER.value]
        _current_index, current_model_message, current_payload = _find_current_model_message(user_messages, current_text)
        projected_quote = current_payload["message_references"][0]["quoted_messages"][0]
        assert projected_quote["role"] == MessageRole.USER.value
        assert projected_quote["content"] == case["inline_content"]
        assert projected_quote["content_available"] is True
        assert projected_quote["attachments"] == [
            {
                "type": case["expected_attachment_type"],
                "path": str(expected_path),
                "content_available": True,
                "status": "attached",
                "attachment_index": 0,
            }
        ]

        current_content = current_model_message["content"]
        assert isinstance(current_content, list)
        if case["model_media_type"] == "image":
            assert len(current_content) == 2
            image_parts = [part for part in current_content if part.get("type") == "image_url"]
            assert len(image_parts) == 1
            data_url = image_parts[0]["image_url"]["url"]
            header, encoded = data_url.split(",", 1)
            assert header == "data:image/png;base64"
            assert base64.b64decode(encoded, validate=True) == image_bytes
        if case["model_media_type"] == "file":
            assert current_content == [
                current_content[0],
                {"type": "text", "text": f"[Attached File: {file_path}]"},
            ]
            assert all(part["type"] == "text" for part in current_content)
            assert file_body not in json.dumps(current_payload, ensure_ascii=False)


@pytest.mark.asyncio
async def test_weixin_id_reference_same_id_isolated_by_conversation_platform_and_uid(
    database_factory,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """验证相同微信消息 ID 只解析当前外部会话、平台和用户范围内的附件。"""
    async with database_factory(foreign_keys=True, wal=True) as factory:
        profile = await _seed_weixin_context(factory, monkeypatch)
        user_temp_dir = _prepare_user_temp_dir(tmp_path, monkeypatch)
        payloads = _patch_model_http(monkeypatch)

        current_path = user_temp_dir / "scope-current.png"
        other_conversation_path = user_temp_dir / "scope-other-conversation.png"
        other_platform_path = user_temp_dir / "scope-other-platform.png"
        other_uid_path = user_temp_dir / "scope-other-uid.png"
        current_bytes = _write_png(current_path, (15, 90, 160))
        _write_png(other_conversation_path, (160, 90, 15))
        _write_png(other_platform_path, (90, 15, 160))
        _write_png(other_uid_path, (15, 160, 90))

        async with factory() as db:
            db.add(User(uid=OTHER_UID, username="message_reference_other_user"))
            db.add_all(
                [
                    MessagePlatform(
                        id=OTHER_PLATFORM_ID,
                        name="message-reference-secondary-platform",
                        platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                        is_enabled=True,
                        uid=UID,
                    ),
                    MessagePlatform(
                        id=OTHER_UID_PLATFORM_ID,
                        name="message-reference-other-user-platform",
                        platform_type=MessagePlatformType.WEIXIN_OPENCLAW,
                        is_enabled=True,
                        uid=OTHER_UID,
                    ),
                    ChatSession(
                        session_id=OTHER_CONVERSATION_SESSION_ID,
                        uid=UID,
                        source=SESSION_SOURCE,
                        message_platform_id=PLATFORM_ID,
                        message_platform_user_id=OTHER_PEER_ID,
                    ),
                    ChatSession(
                        session_id=OTHER_SESSION_ID,
                        uid=UID,
                        source=SESSION_SOURCE,
                        message_platform_id=OTHER_PLATFORM_ID,
                        message_platform_user_id=PLATFORM_PEER_ID,
                    ),
                    ChatSession(
                        session_id=OTHER_UID_SESSION_ID,
                        uid=OTHER_UID,
                        source=SESSION_SOURCE,
                        message_platform_id=OTHER_UID_PLATFORM_ID,
                        message_platform_user_id=OTHER_UID_PEER_ID,
                    ),
                ]
            )
            await db.flush()

            same_external_message_id = "weixin-same-reference-id"
            await _save_processed_snapshot(
                db,
                uid=UID,
                platform_id=PLATFORM_ID,
                session_id=SESSION_ID,
                external_conversation_id=PLATFORM_PEER_ID,
                external_message_id=same_external_message_id,
                external_sender_id=PLATFORM_PEER_ID,
                snapshot=InternalMessage(
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="当前范围图片",
                    attachments=[str(current_path)],
                    attachment_types={str(current_path): "image"},
                ),
                history_content="当前范围图片",
                history_attachments=[str(current_path)],
            )
            await _save_processed_snapshot(
                db,
                uid=UID,
                platform_id=PLATFORM_ID,
                session_id=OTHER_CONVERSATION_SESSION_ID,
                external_conversation_id=OTHER_PEER_ID,
                external_message_id=same_external_message_id,
                external_sender_id=OTHER_PEER_ID,
                snapshot=InternalMessage(
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="其他会话图片",
                    attachments=[str(other_conversation_path)],
                    attachment_types={str(other_conversation_path): "image"},
                ),
                history_content="其他会话图片",
                history_attachments=[str(other_conversation_path)],
            )
            await _save_processed_snapshot(
                db,
                uid=UID,
                platform_id=OTHER_PLATFORM_ID,
                session_id=OTHER_SESSION_ID,
                external_conversation_id=PLATFORM_PEER_ID,
                external_message_id=same_external_message_id,
                external_sender_id=PLATFORM_PEER_ID,
                snapshot=InternalMessage(
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="其他平台图片",
                    attachments=[str(other_platform_path)],
                    attachment_types={str(other_platform_path): "image"},
                ),
                history_content="其他平台图片",
                history_attachments=[str(other_platform_path)],
            )
            await _save_processed_snapshot(
                db,
                uid=OTHER_UID,
                platform_id=OTHER_UID_PLATFORM_ID,
                session_id=OTHER_UID_SESSION_ID,
                external_conversation_id=PLATFORM_PEER_ID,
                external_message_id=same_external_message_id,
                external_sender_id=PLATFORM_PEER_ID,
                snapshot=InternalMessage(
                    role=MessageRole.USER,
                    type=MessageType.TEXT,
                    content="其他用户图片",
                    attachments=[str(other_uid_path)],
                    attachment_types={str(other_uid_path): "image"},
                ),
                history_content="其他用户图片",
                history_attachments=[str(other_uid_path)],
            )
            await db.commit()

        current_external_message_id = "weixin-current-scope-reference"
        converted = await convert_inbound_message(
            None,
            _build_inbound_payload(
                current_message_id=current_external_message_id,
                current_text="当前范围引用请求",
                reference_id=same_external_message_id,
            ),
        )
        assert converted is not None
        assert converted.platform_messages[0].message.attachments is None

        current_message, stored_platform_message, resolved_references, _response = await _submit_and_execute(
            factory,
            profile=profile,
            platform_message=converted.platform_messages[0],
            current_external_message_id=current_external_message_id,
        )
        quote = resolved_references[0].quoted_messages[0]
        assert quote.role == MessageRole.USER
        assert [(item.type, item.path) for item in quote.attachments] == [("image", str(current_path))]
        stored_reference = MessagePlatformMessageReference.model_validate(stored_platform_message.references[0])
        assert [(item.type, item.path) for item in stored_reference.attachments] == [("image", str(current_path))]

        assert len(payloads) == 1
        model_messages = payloads[0]["messages"]
        user_messages = [message for message in model_messages if message["role"] == MessageRole.USER.value]
        _current_index, current_model_message, current_payload = _find_current_model_message(user_messages, "当前范围引用请求")
        projected_quote = current_payload["message_references"][0]["quoted_messages"][0]
        assert projected_quote["role"] == MessageRole.USER.value
        assert projected_quote["attachments"][0]["path"] == str(current_path)
        assert projected_quote["attachments"][0]["attachment_index"] == 0
        current_content = current_model_message["content"]
        assert isinstance(current_content, list)
        image_parts = [part for part in current_content if part.get("type") == "image_url"]
        assert len(image_parts) == 1
        data_url = image_parts[0]["image_url"]["url"]
        _header, encoded = data_url.split(",", 1)
        assert base64.b64decode(encoded, validate=True) == current_bytes
