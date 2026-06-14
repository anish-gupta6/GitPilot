import os
import logging
from motor.motor_asyncio import AsyncIOMotorClient
from beanie import init_beanie

from models import GitEventDocument, RepositoryDocument, UserDocument

logger = logging.getLogger(__name__)

MONGO_URI = os.getenv("MONGO_URI")
MONGO_DB_NAME = os.getenv("MONGO_DB_NAME")

_motor_client: AsyncIOMotorClient | None = None

#init DB
async def init_database() -> None:
    """Initialize Motor client and Beanie ODM."""
    global _motor_client

    logger.info(f"Connecting to MongoDB at {MONGO_URI}, db={MONGO_DB_NAME}")
    _motor_client = AsyncIOMotorClient(
        MONGO_URI,
        serverSelectionTimeoutMS=5000,
        connectTimeoutMS=5000,
    )

    # Verify connection
    await _motor_client.admin.command("ping")
    logger.info("MongoDB connection established.")

    db = _motor_client[MONGO_DB_NAME]

    await init_beanie(
        database=db,
        document_models=[
            RepositoryDocument,
            UserDocument,
            GitEventDocument,
        ],
    )
    logger.info("Beanie ODM initialized with all document models.")


async def close_database() -> None:
    """Gracefully close the Motor client."""
    global _motor_client
    if _motor_client:
        _motor_client.close()
        _motor_client = None
        logger.info("MongoDB connection closed.")


def get_motor_client() -> AsyncIOMotorClient:
    if _motor_client is None:
        raise RuntimeError("Database not initialised. Call init_database() first.")
    return _motor_client