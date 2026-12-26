"""
定义聊天历史与向量集合的稀疏检索派生数据结构。
保存分词缓存、集合版本和工作级历史窗口，供聊天及知识检索复用。
"""

from sqlmodel import JSON, Column, Field, SQLModel


class ChatHistorySearchToken(SQLModel, table=True):
    __tablename__ = "chat_history_search_token"

    message_id: int = Field(primary_key=True, foreign_key="message.id", ondelete="CASCADE")
    uid: str = Field(index=True, max_length=100)
    content_hash: str = Field(max_length=64)
    tokenizer_version: int
    tokens: list[str] = Field(sa_column=Column(JSON, nullable=False))


class SparseSearchCollection(SQLModel, table=True):
    __tablename__ = "sparse_search_collection"

    collection_name: str = Field(primary_key=True, max_length=255)
    generation: int = Field(default=0)
    deleted: bool = Field(default=False)


class CollectionSearchToken(SQLModel, table=True):
    __tablename__ = "collection_search_token"

    collection_name: str = Field(
        primary_key=True,
        max_length=255,
        foreign_key="sparse_search_collection.collection_name",
        ondelete="CASCADE",
    )
    item_id: str = Field(primary_key=True, max_length=255)
    content_hash: str = Field(max_length=64)
    tokenizer_version: int
    tokens: list[str] = Field(sa_column=Column(JSON, nullable=False))


class ChatHistorySearchWindow(SQLModel, table=True):
    __tablename__ = "chat_history_search_window"

    work_id: int = Field(primary_key=True, foreign_key="session_reply_work_item.id", ondelete="CASCADE")
    uid: str = Field(index=True, max_length=100)
    before_message_id: int | None = Field(default=None)
    candidate_k: int
