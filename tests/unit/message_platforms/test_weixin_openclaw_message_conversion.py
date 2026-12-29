"""
验证微信 OpenClaw 入站消息转换、引用快照、媒体边界、逐条消息合并和轮询处理行为。
覆盖独立转换入口与轮询入口的通用消息快照，确认当前正文、引用结构及上下文同步结果。
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

from app.adapters.weixin_openclaw.adapter import WeixinOpenClawAdapter
from app.adapters.weixin_openclaw.config import WeixinOpenClawConfig
from app.adapters.weixin_openclaw.constants import (
    FILE_ITEM_TYPE,
    IMAGE_ITEM_TYPE,
    TEXT_ITEM_TYPE,
    VOICE_ITEM_TYPE,
)
from app.adapters.weixin_openclaw.message import (
    convert_inbound_message,
    extract_message_id,
    extract_message_references,
    merge_message_pair,
)
from app.core.utils.context_messages import to_jsonable
from app.models.message import VoiceTextPart


class _FakeInboundMediaAdapter:
    """为入站转换隔离媒体解析并记录实际调用边界。"""

    def __init__(self) -> None:
        """初始化媒体调用记录和既有上下文凭证。"""
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.context_tokens = {"peer": "existing-context"}

    async def resolve_inbound_image(self, item: dict[str, Any]) -> Path:
        """记录图片解析并返回稳定的虚拟图片路径。"""
        self.calls.append(("image", item))
        return Path("inbound-image.png")

    async def resolve_inbound_file(self, item: dict[str, Any]) -> Path:
        """记录文件解析并返回稳定的虚拟文件路径。"""
        self.calls.append(("file", item))
        return Path("inbound-file.txt")


def _reference_values(references: list[Any]) -> list[tuple[Any, ...]]:
    """提取引用快照字段，便于集中断言字段值和顺序。"""
    return [
        (
            reference.external_message_id,
            reference.external_conversation_id,
            reference.external_sender_id,
            reference.role,
            reference.content,
            reference.title,
        )
        for reference in references
    ]


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (
            {
                "message_id": " 00000000000000000042 ",
                "item_list": [{"msg_id": "item-id"}],
            },
            "00000000000000000042",
        ),
        (
            {
                "message_id": 10**50 + 17,
                "item_list": [{"msg_id": "00000000000000000007"}],
            },
            str(10**50 + 17),
        ),
        (
            {
                "item_list": [{"msg_id": " 00000000000000000007 "}],
            },
            "00000000000000000007",
        ),
        (
            {
                "message_id": "top-level-id",
                "item_list": [{"msg_id": "current-item-id"}],
            },
            "top-level-id",
        ),
        (
            {
                "client_id": "client-id",
                "seq": 42,
                "item_list": [
                    {
                        "ref_msg": {
                            "svr_id": "reference-id",
                            "message_item": {"msg_id": "reference-item-id"},
                        }
                    }
                ],
            },
            None,
        ),
        ({}, None),
        ({"item_list": None}, None),
        (
            {"message_id": True, "item_list": [{"msg_id": False}]},
            None,
        ),
    ],
    ids=[
        "top-leading-zero-string",
        "top-huge-integer",
        "current-item-leading-zero-string",
        "top-level-priority",
        "ignore-client-seq-and-reference-id",
        "missing-fields",
        "non-list-items",
        "boolean-is-not-id",
    ],
)
def test_extract_message_id_uses_only_current_message_identifiers(message, expected):
    """当前消息标识按顶层优先级提取并保留原始精度与前导零。"""
    assert extract_message_id(message) == expected


@pytest.mark.parametrize(
    ("item", "expected"),
    [
        ({}, []),
        ({"ref_msg": None}, []),
        ({"ref_msg": "malformed-ref"}, []),
        (
            {"ref_msg": {}},
            [(None, "peer", None, None, None, None)],
        ),
        (
            {"ref_msg": {"message_item": None}},
            [(None, "peer", None, None, None, None)],
        ),
        (
            {"ref_msg": {"message_item": "malformed-message-item"}},
            [(None, "peer", None, None, None, None)],
        ),
        (
            {"ref_msg": {"message_item": {"text_item": None}}},
            [(None, "peer", None, None, None, None)],
        ),
        (
            {"ref_msg": {"message_item": {"text_item": "malformed-text-item"}}},
            [(None, "peer", None, None, None, None)],
        ),
        (
            {
                "ref_msg": {
                    "message_item": {"text_item": {"text": 7, "body": 8}},
                    "body": 9,
                }
            },
            [(None, "peer", None, None, None, None)],
        ),
        ({"ref_msg": {"body": {"text": "not-a-text-item"}}}, [(None, "peer", None, None, None, None)]),
        ("malformed-item", []),
    ],
    ids=[
        "no-reference",
        "none-reference",
        "non-dict-reference",
        "empty-reference",
        "none-message-item",
        "non-dict-message-item",
        "none-text-item",
        "non-dict-text-item",
        "non-string-content-and-body",
        "non-string-body",
        "non-dict-item",
    ],
)
def test_extract_message_references_handles_optional_and_malformed_shapes(item, expected):
    """纯引用提取在可选层级缺失或类型异常时保留可表达的空引用。"""
    message = {"from_user_id": "peer", "item_list": [item]}

    assert _reference_values(extract_message_references(message)) == expected


def test_extract_message_references_preserves_fields_order_and_duplicates():
    """引用提取保留服务端标识优先级、正文空白、标题和重复顺序。"""
    message = {
        "from_user_id": "peer",
        "item_list": [
            {
                "ref_msg": {
                    "svr_id": "server-id",
                    "title": "带正文摘要",
                    "message_item": {
                        "msg_id": "nested-id",
                        "text_item": {"text": "直接原文"},
                    },
                }
            },
            {"ref_msg": {"svr_id": "only-server-id"}},
            {"ref_msg": {"message_item": {"msg_id": "only-item-id"}}},
            {"ref_msg": {"message_item": {"text_item": {"text": "仅原文"}}}},
            {"ref_msg": {"title": "仅标题"}},
            {"ref_msg": {"message_item": {"text_item": {"text": ""}}}},
            {"ref_msg": {"message_item": {"text_item": {"text": " \t\n "}}}},
            {
                "ref_msg": {
                    "svr_id": "duplicate-id",
                    "message_item": {"text_item": {"text": "重复引用"}},
                }
            },
            {
                "ref_msg": {
                    "svr_id": "duplicate-id",
                    "message_item": {"text_item": {"text": "重复引用"}},
                }
            },
        ],
    }

    assert _reference_values(extract_message_references(message)) == [
        ("server-id", "peer", None, None, "直接原文", "带正文摘要"),
        ("only-server-id", "peer", None, None, None, None),
        ("only-item-id", "peer", None, None, None, None),
        (None, "peer", None, None, "仅原文", None),
        (None, "peer", None, None, None, "仅标题"),
        (None, "peer", None, None, "", None),
        (None, "peer", None, None, " \t\n ", None),
        ("duplicate-id", "peer", None, None, "重复引用", None),
        ("duplicate-id", "peer", None, None, "重复引用", None),
    ]


def test_extract_message_references_keeps_only_direct_target_text():
    """引用目标带有嵌套引用时只保存直接目标的正文和标识。"""
    message = {
        "from_user_id": "peer",
        "item_list": [
            {
                "ref_msg": {
                    "svr_id": "direct-server-id",
                    "message_item": {
                        "msg_id": "direct-item-id",
                        "text_item": {"text": "直接目标正文"},
                        "ref_msg": {
                            "svr_id": "nested-server-id",
                            "message_item": {"text_item": {"text": "嵌套目标正文"}},
                        },
                    },
                }
            }
        ],
    }

    assert _reference_values(extract_message_references(message)) == [("direct-server-id", "peer", None, None, "直接目标正文", None)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("current_text", "expected_text"),
    [("当前正文", "当前正文"), ("", "")],
    ids=["ordinary-text-with-reference", "reference-only"],
)
async def test_convert_inbound_message_separates_current_text_and_references(current_text, expected_text):
    """入站转换保留微信外壳，并将当前正文和引用写入独立快照字段。"""
    adapter = _FakeInboundMediaAdapter()
    message = {
        "from_user_id": "peer",
        "message_id": "current-id",
        "context_token": "context-token",
        "create_time_ms": 1_800_000_001_234,
        "item_list": [
            {
                "type": TEXT_ITEM_TYPE,
                "text_item": {"text": current_text},
                "ref_msg": {
                    "svr_id": "quoted-id",
                    "title": "引用标题",
                    "message_item": {
                        "type": TEXT_ITEM_TYPE,
                        "text_item": {"text": "引用正文"},
                    },
                },
            }
        ],
    }
    raw_snapshot = deepcopy(message)

    converted = await convert_inbound_message(adapter, message)

    assert converted is not None
    assert converted.user_id == "peer"
    assert converted.text == expected_text
    assert converted.session_id == "weixin-openclaw:peer"
    assert converted.context_token == "context-token"
    assert converted.created_at == 1_800_000_001.234
    assert converted.attachments == []
    assert converted.raw is message
    assert message == raw_snapshot
    assert adapter.context_tokens == {"peer": "existing-context"}
    assert len(converted.platform_messages) == 1

    platform_message = converted.platform_messages[0]
    assert platform_message.message.content == expected_text
    assert platform_message.message.created_at == 1_800_000_001.234
    assert platform_message.external_message_id == "current-id"
    assert platform_message.external_conversation_id == "peer"
    assert platform_message.external_sender_id == "peer"
    assert _reference_values(platform_message.references) == [("quoted-id", "peer", None, None, "引用正文", "引用标题")]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "message",
    [
        {"item_list": [{"type": TEXT_ITEM_TYPE, "text_item": {"text": "有正文"}}]},
        {
            "from_user_id": "peer",
            "message_type": 2,
            "item_list": [{"type": TEXT_ITEM_TYPE, "text_item": {"text": "有正文"}}],
        },
        {"from_user_id": "peer", "item_list": []},
        {
            "from_user_id": "peer",
            "item_list": [{"type": TEXT_ITEM_TYPE, "text_item": {"text": " \t\n "}}],
        },
    ],
    ids=["missing-sender", "non-user-message-type", "empty-item-list", "blank-content"],
)
async def test_convert_inbound_message_rejects_unusable_messages(message):
    """入站转换只为当前用户消息生成可分发内容。"""
    assert await convert_inbound_message(_FakeInboundMediaAdapter(), message) is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("item", "expected_text", "expected_attachments", "expected_calls"),
    [
        (
            {
                "type": IMAGE_ITEM_TYPE,
                "image_item": {"media": {"encrypt_query_param": "image-token"}},
            },
            "",
            ["inbound-image.png"],
            ["image"],
        ),
        (
            {
                "type": FILE_ITEM_TYPE,
                "file_item": {
                    "file_name": "original.txt",
                    "media": {"encrypt_query_param": "file-token", "aes_key": "key"},
                },
            },
            "[文件:inbound-file.txt]",
            ["inbound-file.txt"],
            ["file"],
        ),
        (
            {"type": VOICE_ITEM_TYPE, "voice_item": {"text": " 语音转写 "}},
            [VoiceTextPart(text="语音转写", input_source="voice")],
            [],
            [],
        ),
    ],
    ids=["current-image-uses-media-parser", "current-file-uses-media-parser", "current-voice-keeps-source"],
)
async def test_convert_inbound_message_reuses_current_media_parsing(item, expected_text, expected_attachments, expected_calls):
    """当前图片、文件和语音沿用媒体解析结果并保留语音来源。"""
    adapter = _FakeInboundMediaAdapter()
    message = {"from_user_id": "peer", "item_list": [item]}

    converted = await convert_inbound_message(adapter, message)

    assert converted is not None
    assert to_jsonable(converted.text) == to_jsonable(expected_text)
    assert converted.attachments == expected_attachments
    assert [name for name, _item in adapter.calls] == expected_calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("message_item", "expected_id"),
    [
        (
            {
                "type": IMAGE_ITEM_TYPE,
                "msg_id": "image-reference-id",
                "image_item": {"media": {"encrypt_query_param": "image-token"}},
            },
            "image-reference-id",
        ),
        (
            {
                "type": FILE_ITEM_TYPE,
                "msg_id": "file-reference-id",
                "file_item": {"file_name": "reference.txt"},
            },
            "file-reference-id",
        ),
        (
            {
                "type": VOICE_ITEM_TYPE,
                "msg_id": "voice-reference-id",
                "voice_item": {"text": "引用语音"},
            },
            "voice-reference-id",
        ),
    ],
    ids=["referenced-image", "referenced-file", "referenced-voice"],
)
async def test_convert_inbound_message_does_not_download_referenced_media(message_item, expected_id):
    """引用媒体只生成标识和标题快照，不进入当前附件或媒体下载边界。"""
    adapter = _FakeInboundMediaAdapter()
    message = {
        "from_user_id": "peer",
        "item_list": [
            {
                "type": TEXT_ITEM_TYPE,
                "text_item": {"text": "当前正文"},
                "ref_msg": {"title": "媒体引用标题", "message_item": message_item},
            }
        ],
    }

    converted = await convert_inbound_message(adapter, message)

    assert converted is not None
    assert converted.text == "当前正文"
    assert converted.attachments == []
    assert adapter.calls == []
    assert _reference_values(converted.platform_messages[0].references) == [(expected_id, "peer", None, None, None, "媒体引用标题")]


@pytest.mark.asyncio
async def test_convert_inbound_message_snapshots_voice_part_before_outer_mutation():
    """逐条平台快照深复制语音正文并保留 VoiceTextPart 来源标记。"""
    adapter = _FakeInboundMediaAdapter()
    message = {
        "from_user_id": "peer",
        "message_id": "voice-id",
        "item_list": [{"type": VOICE_ITEM_TYPE, "voice_item": {"text": "原始语音"}}],
    }

    converted = await convert_inbound_message(adapter, message)

    assert converted is not None
    assert isinstance(converted.text, list)
    assert len(converted.text) == 1
    assert type(converted.text[0]) is VoiceTextPart
    assert converted.text[0].text == "原始语音"
    assert converted.text[0].input_source == "voice"
    snapshot_content = converted.platform_messages[0].message.content
    assert isinstance(snapshot_content, list)
    assert type(snapshot_content[0]) is VoiceTextPart
    assert snapshot_content[0].text == "原始语音"
    assert snapshot_content[0].input_source == "voice"

    converted.text[0].text = "外壳被修改"

    assert snapshot_content[0].text == "原始语音"
    assert snapshot_content[0].input_source == "voice"


async def _convert_message_with_reference(
    adapter: _FakeInboundMediaAdapter,
    *,
    message_id: str,
    context_token: str,
    current_text: str,
    reference_id: str,
    reference_text: str,
    create_time_ms: int,
):
    """构造带独立引用和时间的真实入站转换结果供合并测试使用。"""
    return await convert_inbound_message(
        adapter,
        {
            "from_user_id": "peer",
            "message_id": message_id,
            "context_token": context_token,
            "create_time_ms": create_time_ms,
            "item_list": [
                {
                    "type": TEXT_ITEM_TYPE,
                    "text_item": {"text": current_text},
                    "ref_msg": {
                        "svr_id": reference_id,
                        "title": f"{reference_id}-title",
                        "message_item": {
                            "type": TEXT_ITEM_TYPE,
                            "text_item": {"text": reference_text},
                        },
                    },
                }
            ],
        },
    )


@pytest.mark.asyncio
async def test_merge_message_pair_flattens_three_platform_snapshots_without_aliasing_sources():
    """三条带引用消息在右侧已有合并组时保持平坦顺序、元数据和源快照独立。"""
    adapter = _FakeInboundMediaAdapter()
    first = await _convert_message_with_reference(
        adapter,
        message_id="message-1",
        context_token="context-1",
        current_text="第一条",
        reference_id="reference-1",
        reference_text="引用一",
        create_time_ms=1_800_000_003_000,
    )
    second = await _convert_message_with_reference(
        adapter,
        message_id="message-2",
        context_token="context-2",
        current_text="第二条",
        reference_id="reference-2",
        reference_text="引用二",
        create_time_ms=1_800_000_001_000,
    )
    third = await _convert_message_with_reference(
        adapter,
        message_id="message-3",
        context_token="context-3",
        current_text="第三条",
        reference_id="reference-3",
        reference_text="引用三",
        create_time_ms=1_800_000_002_000,
    )

    assert first is not None
    assert second is not None
    assert third is not None
    first.attachments = ["first.bin"]
    second.attachments = ["second.bin"]
    third.attachments = ["third.bin"]
    first.platform_messages[0].message.attachments = ["first.bin"]
    second.platform_messages[0].message.attachments = ["second.bin"]
    third.platform_messages[0].message.attachments = ["third.bin"]

    source_platform_snapshots = [[platform_message.model_dump(mode="json") for platform_message in message.platform_messages] for message in (first, second, third)]
    source_text_snapshots = [to_jsonable(message.text) for message in (first, second, third)]
    source_raw_snapshots = [deepcopy(message.raw) for message in (first, second, third)]
    source_attachment_snapshots = [list(message.attachments) for message in (first, second, third)]

    right_group = merge_message_pair(second, third)
    right_group_snapshot = [platform_message.model_dump(mode="json") for platform_message in right_group.platform_messages]
    merged = merge_message_pair(first, right_group)

    assert merged.text == "第一条\n第二条\n第三条"
    assert merged.context_token == "context-3"
    assert merged.attachments == ["first.bin", "second.bin", "third.bin"]
    assert merged.created_at == 1_800_000_001.0
    assert [platform_message.message.content for platform_message in merged.platform_messages] == [
        "第一条",
        "第二条",
        "第三条",
    ]
    assert [platform_message.external_message_id for platform_message in merged.platform_messages] == [
        "message-1",
        "message-2",
        "message-3",
    ]
    assert [platform_message.message.created_at for platform_message in merged.platform_messages] == [
        1_800_000_003.0,
        1_800_000_001.0,
        1_800_000_002.0,
    ]
    assert [_reference_values(platform_message.references) for platform_message in merged.platform_messages] == [
        [("reference-1", "peer", None, None, "引用一", "reference-1-title")],
        [("reference-2", "peer", None, None, "引用二", "reference-2-title")],
        [("reference-3", "peer", None, None, "引用三", "reference-3-title")],
    ]
    assert merged.raw["messages"][0] == first.raw
    assert merged.raw["messages"][1] == right_group.raw

    merged.platform_messages[0].message.content = "合并后正文"
    merged.platform_messages[0].references[0].content = "合并后引用"
    merged.attachments.append("merged.bin")

    assert [[platform_message.model_dump(mode="json") for platform_message in message.platform_messages] for message in (first, second, third)] == source_platform_snapshots
    assert [platform_message.model_dump(mode="json") for platform_message in right_group.platform_messages] == right_group_snapshot
    assert [to_jsonable(message.text) for message in (first, second, third)] == source_text_snapshots
    assert [message.raw for message in (first, second, third)] == source_raw_snapshots
    assert [message.attachments for message in (first, second, third)] == source_attachment_snapshots


@pytest.mark.asyncio
async def test_poll_messages_once_builds_reference_snapshot_and_updates_context_token(monkeypatch):
    """轮询入口保留当前正文并生成引用快照，同时更新上下文凭证和同步游标。"""
    adapter = WeixinOpenClawAdapter(WeixinOpenClawConfig(sync_buf="before-sync"))
    response = {
        "ret": 0,
        "errcode": 0,
        "get_updates_buf": "after-sync",
        "msgs": [
            {
                "from_user_id": "peer",
                "context_token": "poll-context",
                "message_id": "poll-message-id",
                "item_list": [
                    {
                        "type": TEXT_ITEM_TYPE,
                        "text_item": {"text": "当前正文"},
                        "ref_msg": {
                            "svr_id": "poll-reference-id",
                            "message_item": {
                                "type": TEXT_ITEM_TYPE,
                                "text_item": {"text": "引用正文"},
                            },
                        },
                    }
                ],
            }
        ],
    }

    async def request_json(_method: str, _endpoint: str, **_kwargs: Any) -> dict[str, Any]:
        """返回一次固定的微信更新响应，隔离外部 HTTP 请求。"""
        return response

    monkeypatch.setattr(adapter, "request_json", request_json)

    converted_messages = await adapter.poll_messages_once()

    assert len(converted_messages) == 1
    converted = converted_messages[0]
    assert converted.text == "当前正文"
    assert converted.context_token == "poll-context"
    assert len(converted.platform_messages) == 1
    platform_message = converted.platform_messages[0]
    assert platform_message.message.content == "当前正文"
    assert platform_message.external_message_id == "poll-message-id"
    assert len(platform_message.references) == 1
    assert platform_message.references[0].external_message_id == "poll-reference-id"
    assert platform_message.references[0].content == "引用正文"
    assert adapter.context_tokens == {"peer": "poll-context"}
    assert adapter.sync_buf == "after-sync"
