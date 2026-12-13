from sqlalchemy import JSON, Column, Integer, MetaData, Table, select, update
from sqlalchemy.ext.asyncio import AsyncSession

MIGRATION_ID = "20261213_01_add_profile_session_defaults_v1"

MIGRATION_BATCH_SIZE = 200
SESSION_DEFAULTS = {
    "goal_mode": True,
    "max_turns": 5,
    "stream_llm_request": True,
    "enable_markdown": True,
    "show_tool_calls": True,
    "show_reasoning": True,
}


async def migrate(session: AsyncSession) -> None:
    profile = Table(
        "profile",
        MetaData(),
        Column("id", Integer, primary_key=True),
        Column("configs", JSON),
    )

    last_profile_id = None
    while True:
        statement = select(profile.c.id, profile.c.configs).order_by(profile.c.id).limit(MIGRATION_BATCH_SIZE)
        if last_profile_id is not None:
            statement = statement.where(profile.c.id > last_profile_id)

        result = await session.execute(statement)
        rows = result.mappings().all()
        if not rows:
            break

        for row in rows:
            profile_id = row["id"]
            last_profile_id = profile_id

            configs = row["configs"]
            if configs is None:
                configs = {}
            elif not isinstance(configs, dict):
                raise TypeError(f"profile {profile_id} configs must be a JSON object")

            session_config = configs.get("session", {})
            if not isinstance(session_config, dict):
                raise TypeError(f"profile {profile_id} session config must be a JSON object")

            updated_session_config = dict(session_config)
            changed = False
            for name, value in SESSION_DEFAULTS.items():
                if name not in updated_session_config:
                    updated_session_config[name] = value
                    changed = True

            if not changed:
                continue

            updated_configs = dict(configs)
            updated_configs["session"] = updated_session_config
            await session.execute(update(profile).where(profile.c.id == profile_id).values(configs=updated_configs))
