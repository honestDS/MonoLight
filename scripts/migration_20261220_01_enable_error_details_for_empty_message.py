from sqlalchemy import Column, MetaData, String, Table, insert, select, update
from sqlalchemy.ext.asyncio import AsyncSession

MIGRATION_ID = "20261220_01_enable_error_details_for_empty_message"


async def migrate(session: AsyncSession) -> None:
    system_setting = Table(
        "system_setting",
        MetaData(),
        Column("key", String(100)),
        Column("value", String(1000)),
    )
    result = await session.execute(select(system_setting.c.key, system_setting.c.value).where(system_setting.c.key.in_(("custom_error_message", "show_error_details"))))
    settings = dict(result.all())
    custom_error_message = settings.get("custom_error_message")
    if custom_error_message is not None and custom_error_message.strip():
        return

    if "show_error_details" in settings:
        await session.execute(update(system_setting).where(system_setting.c.key == "show_error_details").values(value="true"))
        return

    await session.execute(insert(system_setting).values(key="show_error_details", value="true"))
