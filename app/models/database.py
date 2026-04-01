from typing import AsyncGenerator

from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

engine = create_async_engine(settings.database_url, echo=settings.debug)

async_session = sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

async_session_factory = async_session


class Base(DeclarativeBase):
    pass


async def get_db() -> AsyncGenerator[AsyncSession, None]:
    async with async_session() as session:
        try:
            yield session
        finally:
            await session.close()


async def init_db():
    """初始化数据库"""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        # 启用 WAL 模式（支持并发读写）
        from sqlalchemy import text
        await conn.execute(text("PRAGMA journal_mode=WAL"))
        await conn.execute(text("PRAGMA busy_timeout=5000"))

        # 为已有表添加新列（安全忽略已存在的列）
        def _migrate(sync_conn):
            from sqlalchemy import inspect as sa_inspect
            inspector = sa_inspect(sync_conn)
            if 'images_new' in inspector.get_table_names():
                cols = [c['name'] for c in inspector.get_columns('images_new')]
                if 'is_deleted' not in cols:
                    sync_conn.execute(text(
                        "ALTER TABLE images_new ADD COLUMN is_deleted BOOLEAN DEFAULT 0"
                    ))
            # 新增: models_new 表的迁移
            if 'models_new' in inspector.get_table_names():
                cols = [c['name'] for c in inspector.get_columns('models_new')]
                if 'model_type' not in cols:
                    sync_conn.execute(text(
                        "ALTER TABLE models_new ADD COLUMN model_type VARCHAR(20) DEFAULT 'classification'"
                    ))
                if 'classes' not in cols:
                    sync_conn.execute(text(
                        "ALTER TABLE models_new ADD COLUMN classes TEXT"
                    ))
                if 'description' not in cols:
                    sync_conn.execute(text(
                        "ALTER TABLE models_new ADD COLUMN description TEXT"
                    ))
        await conn.run_sync(_migrate)
