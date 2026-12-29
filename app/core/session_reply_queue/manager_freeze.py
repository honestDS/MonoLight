"""
冻结前台工作实际处理的用户输入，按操作者与确认边界合并连续消息，并同步请求标识、展示设置和检索窗口。
"""

from sqlalchemy import update
from sqlalchemy.ext.asyncio import AsyncSession
from sqlmodel import select

from app.core.constants import (
    ERR_SESSION_REPLY_LEASE_LOST_FREEZING_INPUT,
    ERR_SESSION_REPLY_NO_FOREGROUND_INPUT,
)
from app.core.crud.session.reply_work_item import session_reply_work_item_crud
from app.core.i18n import t
from app.core.retrieval.chat_cache import merge_chat_search_windows
from app.core.utils.context_messages import merge_user_message_contents
from app.core.utils.dispatcher.user_input_batch import UserInputBatch
from app.core.utils.message_references import (
    format_message_for_log,
    load_message_references,
    merge_message_references,
    serialize_message_references,
)
from app.core.utils.time import to_timestamp
from app.models.message import InternalMessage, Message, MessagePart, MessageRole, MessageType, decode_message_content
from app.models.session_reply_work_item import (
    SessionReplyWorkItem,
    SessionReplyWorkStatus,
    SessionReplyWorkType,
)

from .manager_common import (
    logger,
    merge_work_request_ids,
)

__all__ = [
    "SessionReplyFreeze",
]


class SessionReplyFreeze:
    async def freeze_foreground_input(
        self,
        db: AsyncSession,
        *,
        work: SessionReplyWorkItem,
        worker_id: str,
    ) -> tuple[str | list[MessagePart], list[str], list[int]]:
        """载入已冻结输入或合并同一操作者的连续输入，保存工作边界并提交。"""
        if work.input_message_ids:
            return await self._load_frozen_input(db, work.input_message_ids)

        contiguous = await session_reply_work_item_crud.list_contiguous_foreground(db, work=work)
        bounded_contiguous: list[SessionReplyWorkItem] = []
        actor_uid = (work.execution_state or {}).get("actor_uid") or work.uid
        for item in contiguous:
            item_actor_uid = (item.execution_state or {}).get("actor_uid") or item.uid
            if item_actor_uid != actor_uid:
                break
            is_audit_decision = bool((item.execution_state or {}).get("audit_decision_response"))
            if is_audit_decision and item.id != work.id:
                break
            bounded_contiguous.append(item)
            if is_audit_decision:
                break
        contiguous = bounded_contiguous
        source_message_ids = [int(item.source_id) for item in contiguous]
        message_types = [MessageType.AUDIT_DECISION] if bool((work.execution_state or {}).get("audit_decision_response")) else [MessageType.TEXT]
        message_result = await db.execute(
            select(Message).where(
                Message.id.in_(source_message_ids),
                Message.uid == work.uid,
                Message.session_id == work.session_id,
                Message.role == MessageRole.USER,
                Message.type.in_(message_types),
                Message.is_processed == False,  # noqa: E712
            )
        )
        messages = self._reorder_messages_by_ids(
            list(message_result.scalars().all()),
            source_message_ids,
        )
        if messages is None or not messages:
            if work.input_message_ids:
                return await self._load_frozen_input(db, work.input_message_ids)
            raise RuntimeError(t(ERR_SESSION_REPLY_NO_FOREGROUND_INPUT))
        message_ids = list(source_message_ids)

        merged_ids = [item.id for item in contiguous[1:] if item.id is not None]
        if len(merged_ids) != len(contiguous[1:]):
            await db.rollback()
            raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST_FREEZING_INPUT))
        if merged_ids:
            updated_merged_ids = await session_reply_work_item_crud.merge_ready_foreground(
                db,
                work_ids=merged_ids,
                merged_into_id=work.id,
            )
            if updated_merged_ids is None or len(updated_merged_ids) != len(merged_ids) or set(updated_merged_ids) != set(merged_ids):
                await db.rollback()
                raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST_FREEZING_INPUT))

        message_update_result = await db.execute(
            update(Message)
            .where(
                Message.id.in_(message_ids),
                Message.is_processed == False,  # noqa: E712
            )
            .values(is_processed=True)
        )
        if (message_update_result.rowcount or 0) != len(message_ids):
            await db.rollback()
            raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST_FREEZING_INPUT))
        stream_requested = any(bool((item.execution_state or {}).get("stream_requested")) for item in contiguous)
        context_summary_events_requested = any(bool((item.execution_state or {}).get("context_summary_events_requested")) for item in contiguous)
        show_tool_calls = all(bool((item.execution_state or {}).get("show_tool_calls", True)) for item in contiguous)
        expose_tool_call_content = all(bool((item.execution_state or {}).get("expose_tool_call_content", True)) for item in contiguous)
        latest_guidance_prompt = next(
            (message.guidance_prompt for message in reversed(messages) if isinstance(message.guidance_prompt, str) and message.guidance_prompt.strip()),
            None,
        )
        message_references = merge_message_references(messages)
        execution_state = {
            **(work.execution_state or {}),
            "stream_requested": stream_requested,
            "context_summary_events_requested": context_summary_events_requested,
            "show_tool_calls": show_tool_calls,
            "expose_tool_call_content": expose_tool_call_content,
            "request_ids": merge_work_request_ids(*contiguous),
        }
        if latest_guidance_prompt is not None:
            execution_state["guidance_prompt"] = latest_guidance_prompt
        if message_references:
            execution_state["message_references"] = serialize_message_references(message_references)
        updated = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work.id,
            worker_id=worker_id,
            values={
                "input_message_ids": message_ids,
                "execution_state": execution_state,
            },
            commit=False,
        )
        if not updated:
            await db.rollback()
            raise RuntimeError(t(ERR_SESSION_REPLY_LEASE_LOST_FREEZING_INPUT))
        await merge_chat_search_windows(
            db,
            uid=work.uid,
            work_id=work.id,
            source_work_ids=merged_ids,
            before_message_id=max(message_ids),
        )
        await db.commit()
        work.input_message_ids = message_ids
        work.execution_state = execution_state
        return self._merge_messages(messages)

    async def absorb_contiguous_foreground_messages(
        self,
        db: AsyncSession,
        *,
        work_id: int,
        worker_id: str,
    ) -> UserInputBatch | None:
        """在当前工作占用有效时吸收后续连续输入，并返回合并后的用户消息批次。"""
        work = await session_reply_work_item_crud.get(db, work_id)
        if (
            work is None
            or work.status != SessionReplyWorkStatus.RUNNING
            or work.locked_by != worker_id
            or work.work_type
            not in {
                SessionReplyWorkType.FOREGROUND_REPLY,
                SessionReplyWorkType.CONFIRMED_TOOL_EXECUTION,
            }
        ):
            return None
        if isinstance((work.execution_state or {}).get("frozen_context_message_ids"), list):
            return None
        if bool((work.execution_state or {}).get("audit_decision_response")):
            return None

        contiguous = await session_reply_work_item_crud.list_contiguous_foreground(db, work=work)
        additional_work: list[SessionReplyWorkItem] = []
        actor_uid = (work.execution_state or {}).get("actor_uid") or work.uid
        for item in contiguous:
            if item.id == work.id:
                continue
            item_actor_uid = (item.execution_state or {}).get("actor_uid") or item.uid
            if item_actor_uid != actor_uid:
                break
            if bool((item.execution_state or {}).get("audit_decision_response")):
                break
            if item.status != SessionReplyWorkStatus.READY_FOR_LLM or not item.source_id:
                continue
            additional_work.append(item)
        if not additional_work:
            return None

        source_work_message_ids = [int(item.source_id) for item in additional_work]
        if len(set(source_work_message_ids)) != len(source_work_message_ids):
            return None
        message_result = await db.execute(
            select(Message).where(
                Message.id.in_(source_work_message_ids),
                Message.uid == work.uid,
                Message.session_id == work.session_id,
                Message.role == MessageRole.USER,
                Message.type == MessageType.TEXT,
                Message.is_processed == False,  # noqa: E712
            )
        )
        messages = self._reorder_messages_by_ids(
            list(message_result.scalars().all()),
            source_work_message_ids,
        )
        if messages is None:
            return None
        message_ids = list(source_work_message_ids)

        merged_work_ids = [item.id for item in additional_work if item.id is not None]
        if len(merged_work_ids) != len(additional_work):
            return None
        updated_merged_work_ids = await session_reply_work_item_crud.merge_ready_foreground(
            db,
            work_ids=merged_work_ids,
            merged_into_id=work.id,
        )
        if updated_merged_work_ids is None or len(updated_merged_work_ids) != len(merged_work_ids) or set(updated_merged_work_ids) != set(merged_work_ids):
            await db.rollback()
            return None

        message_update_result = await db.execute(
            update(Message)
            .where(
                Message.id.in_(message_ids),
                Message.is_processed == False,  # noqa: E712
            )
            .values(is_processed=True)
        )
        if (message_update_result.rowcount or 0) != len(message_ids):
            await db.rollback()
            return None
        frozen_message_ids = list(work.input_message_ids or [])
        merged_work = [work, *additional_work]
        execution_state = {
            **(work.execution_state or {}),
            "request_ids": merge_work_request_ids(work, *additional_work),
            "show_tool_calls": all(bool((item.execution_state or {}).get("show_tool_calls", True)) for item in merged_work),
            "expose_tool_call_content": all(bool((item.execution_state or {}).get("expose_tool_call_content", True)) for item in merged_work),
        }
        additional_message_references = merge_message_references(messages)
        if additional_message_references:
            existing_message_references = load_message_references(execution_state.get("message_references")) or []
            execution_state["message_references"] = serialize_message_references([*existing_message_references, *additional_message_references])
        updated = await session_reply_work_item_crud.update_claimed(
            db,
            work_id=work.id,
            worker_id=worker_id,
            values={
                "input_message_ids": [*frozen_message_ids, *message_ids],
                "execution_state": execution_state,
            },
            commit=False,
        )
        if not updated:
            await db.rollback()
            return None

        await merge_chat_search_windows(
            db,
            uid=work.uid,
            work_id=work.id,
            source_work_ids=merged_work_ids,
            before_message_id=max(message_ids),
        )
        await db.commit()
        work.input_message_ids = [*frozen_message_ids, *message_ids]
        work.execution_state = execution_state
        content, attachments, _ids = self._merge_messages(messages)
        latest_guidance_prompt = next(
            (message.guidance_prompt for message in reversed(messages) if isinstance(message.guidance_prompt, str) and message.guidance_prompt.strip()),
            None,
        )
        source_message_ids = tuple(dict.fromkeys(message_ids))
        combined_message = InternalMessage.from_user_input(
            id=source_message_ids[-1],
            created_at=to_timestamp(messages[-1].created_at),
            content=content or None,
            attachments=attachments or None,
            guidance_prompt=latest_guidance_prompt,
            message_references=additional_message_references,
        )
        log_content = content
        if additional_message_references:
            log_content = format_message_for_log(combined_message)
        logger.bind(
            uid=work.uid,
            session_id=work.session_id,
            work_id=work.id,
            message_ids=message_ids,
        ).info(
            t(
                "LOG_DISPATCHER_NON_STREAM_ADDITIONAL_MESSAGES",
                message=log_content,
                attachments=str(attachments),
            )
        )
        return UserInputBatch(
            messages=(combined_message,),
            source_message_ids=source_message_ids,
        )

    @staticmethod
    def _reorder_messages_by_ids(messages: list[Message], message_ids: list[int]) -> list[Message] | None:
        """核对消息集合完整性并按指定标识顺序还原列表。"""
        if len(set(message_ids)) != len(message_ids):
            return None
        messages_by_id = {message.id: message for message in messages if message.id is not None}
        if len(messages) != len(message_ids) or len(messages_by_id) != len(message_ids) or set(messages_by_id) != set(message_ids):
            return None
        return [messages_by_id[message_id] for message_id in message_ids]

    async def _load_frozen_input(
        self,
        db: AsyncSession,
        message_ids: list[int],
    ) -> tuple[str | list[MessagePart], list[str], list[int]]:
        """读取冻结消息并还原正文、附件与原始消息顺序。"""
        result = await db.execute(select(Message).where(Message.id.in_(message_ids)))
        messages = self._reorder_messages_by_ids(list(result.scalars().all()), message_ids)
        if messages is None:
            raise RuntimeError(t(ERR_SESSION_REPLY_NO_FOREGROUND_INPUT))
        content, attachments, _ids = self._merge_messages(messages)
        return content, attachments, message_ids

    @staticmethod
    def _merge_messages(messages: list[Message]) -> tuple[str | list[MessagePart], list[str], list[int]]:
        """合并消息正文、整理附件并返回来源消息标识。"""
        contents = [decode_message_content(message.content, message.content_format) or "" for message in messages]
        attachments: list[str] = []
        seen: set[str] = set()
        for message in messages:
            for attachment in message.attachments or []:
                if attachment not in seen:
                    seen.add(attachment)
                    attachments.append(attachment)
        return merge_user_message_contents(contents), attachments, [message.id for message in messages if message.id is not None]
