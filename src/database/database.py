"""
SentiScope - Database Connection Manager
Async SQLAlchemy setup for non-blocking database operations.
"""

from sqlalchemy.ext.asyncio import create_async_engine, AsyncSession, async_sessionmaker
from loguru import logger

from config.settings import get_settings
from src.database.models import Base

settings = get_settings()

# Create async engine
engine = create_async_engine(
    settings.DATABASE_URL,
    echo=settings.DEBUG,
    future=True
)

# Session factory
async_session = async_sessionmaker(
    engine,
    class_=AsyncSession,
    expire_on_commit=False
)


async def init_database():
    """Initialize database - create all tables."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    logger.info("Database initialized successfully")


async def get_session() -> AsyncSession:
    """Get a database session (dependency injection for FastAPI)."""
    async with async_session() as session:
        yield session


async def close_database():
    """Close database connections."""
    await engine.dispose()
    logger.info("Database connections closed")
