"""维护知识库向量集合的归属登记与回收状态。

本模块在知识库写入事务中使用同步 SQLAlchemy 连接维护集合所有权记录。
"""

from typing import Any

from sqlalchemy import insert, select, update
from sqlalchemy.engine import Connection

from app.core.constants import ERR_KB_COLLECTION_OWNER_CONFLICT
from app.core.i18n import t
from app.core.utils.time import get_local_time
from app.models.knowledge_base import KnowledgeBase, KnowledgeBaseCollectionOwner


def maintain_knowledge_collection_owners(connection: Connection, changes: list[dict[str, Any]]) -> None:
    """根据知识库写入变更登记集合归属并推进失效集合的回收状态。"""
    knowledge_base_table = KnowledgeBase.__table__
    owner_table = KnowledgeBaseCollectionOwner.__table__
    collection_fields = (
        "collection_name",
        "active_collection_name",
        "target_collection_name",
        "old_collection_name",
    )

    for change in changes:
        if change.get("table") != knowledge_base_table.name:
            continue

        before = change.get("before")
        after = change.get("after")
        if after is None:
            continue

        previous_values: dict[str, Any] = {}
        if before is not None:
            previous_values = before
        changed = before is None
        for field in collection_fields:
            if previous_values.get(field) != after.get(field):
                changed = True
                break
        if not changed:
            continue

        knowledge_base_id = after["id"]
        names: list[str] = []
        for field in collection_fields:
            name = after.get(field)
            if name is None:
                continue
            if not name.strip():
                continue
            if name in names:
                continue
            names.append(name)
        names.sort()

        owner_statement = select(owner_table).where(owner_table.c.collection_name.in_(names)).order_by(owner_table.c.collection_name)
        if connection.dialect.name == "mysql":
            owner_statement = owner_statement.with_for_update()

        owners_by_name: dict[str, Any] = {}
        if names:
            result = connection.execute(owner_statement)
            for row in result:
                row_mapping = row._mapping
                owners_by_name[row_mapping["collection_name"]] = row_mapping

        for name in names:
            owner_row = owners_by_name.get(name)
            if owner_row is None:
                continue
            if owner_row["knowledge_base_id"] != knowledge_base_id:
                raise ValueError(t(ERR_KB_COLLECTION_OWNER_CONFLICT, collection_name=name))

        now = get_local_time()
        for name in names:
            if name in owners_by_name:
                continue
            connection.execute(
                insert(owner_table).values(
                    collection_name=name,
                    knowledge_base_id=knowledge_base_id,
                    cleanup_revision=0,
                    cleanup_attempt_count=0,
                    cleanup_error=None,
                    created_at=now,
                    updated_at=now,
                )
            )

        cleanup_conditions = [owner_table.c.knowledge_base_id == knowledge_base_id]
        if names:
            cleanup_conditions.append(~owner_table.c.collection_name.in_(names))
        cleanup_statement = (
            update(owner_table)
            .where(*cleanup_conditions)
            .values(
                knowledge_base_id=None,
                cleanup_revision=owner_table.c.cleanup_revision + 1,
                cleanup_attempt_count=0,
                cleanup_error=None,
                updated_at=now,
            )
        )
        if before is not None:
            connection.execute(cleanup_statement)
