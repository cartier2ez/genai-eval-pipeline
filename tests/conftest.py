"""Shared fixtures for tests — uses Docker Postgres with a test schema."""

import os
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.models import Base, Generation, Prompt

# Use the same Postgres host as the app (db inside Docker, localhost outside)
DB_HOST = os.getenv("DB_HOST", "db")
TEST_DB_URL = f"postgresql+asyncpg://postgres:postgres@{DB_HOST}:5432/genai_eval_test"
ADMIN_DB_URL = f"postgresql+asyncpg://postgres:postgres@{DB_HOST}:5432/postgres"


@pytest.fixture(scope="session")
def event_loop():
    """Use a single event loop for the entire test session."""
    import asyncio
    loop = asyncio.new_event_loop()
    yield loop
    loop.close()


@pytest_asyncio.fixture(scope="session", autouse=True)
async def setup_test_db():
    """Create the test database and tables once for all tests."""
    admin_engine = create_async_engine(ADMIN_DB_URL, isolation_level="AUTOCOMMIT")
    async with admin_engine.connect() as conn:
        result = await conn.execute(
            text("SELECT 1 FROM pg_database WHERE datname='genai_eval_test'")
        )
        if not result.scalar():
            await conn.execute(text("CREATE DATABASE genai_eval_test"))
    await admin_engine.dispose()

    engine = create_async_engine(TEST_DB_URL, echo=False)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    await engine.dispose()


@pytest_asyncio.fixture
async def session(setup_test_db):
    """Yield a test DB session and truncate all tables after each test."""
    engine = create_async_engine(TEST_DB_URL, echo=False)
    session_factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with session_factory() as s:
        yield s

    # Clean up data after each test
    async with engine.begin() as conn:
        for table in reversed(Base.metadata.sorted_tables):
            await conn.execute(text(f"TRUNCATE TABLE {table.name} CASCADE"))
    await engine.dispose()


@pytest_asyncio.fixture
async def seed_data(session: AsyncSession):
    """Insert a prompt and generation for tests that need existing data."""
    prompt = Prompt(
        id=uuid.UUID("aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"),
        text="A cat sitting on a chair",
        category="portrait",
        difficulty="easy",
    )
    session.add(prompt)
    await session.flush()

    # Create a small dummy PNG image
    img_dir = Path("generated_images")
    img_dir.mkdir(exist_ok=True)
    img_path = img_dir / "test-gen-id.png"
    if not img_path.exists():
        from PIL import Image as PILImage
        img = PILImage.new("RGB", (64, 64), color=(128, 128, 128))
        img.save(str(img_path))

    generation = Generation(
        id=uuid.UUID("bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"),
        prompt_id=prompt.id,
        image_path=str(img_path),
        model_name="test-model",
        seed=42,
        inference_ms=100,
    )
    session.add(generation)
    await session.commit()

    return {"prompt": prompt, "generation": generation}


@pytest_asyncio.fixture
async def client(session: AsyncSession):
    """Yield an AsyncClient with DB overridden and services mocked."""
    from app.database import get_session
    from app.main import app

    async def _override_session():
        yield session

    app.dependency_overrides[get_session] = _override_session

    with (
        patch("app.routers.generate.generator") as mock_gen,
        patch("app.routers.evaluate.clip_scorer") as mock_clip,
        patch("app.routers.generate.wandb_logger"),
        patch("app.routers.evaluate.wandb_logger"),
        patch("app.routers.rate.wandb_logger"),
    ):
        mock_gen.generate = AsyncMock(return_value={
            "generation_id": uuid.UUID("cccccccc-cccc-cccc-cccc-cccccccccccc"),
            "image_path": "generated_images/test-gen-id.png",
            "seed": 42,
            "inference_ms": 100,
            "model_name": "test-model",
        })
        mock_clip.score = MagicMock(return_value=0.35)

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as ac:
            yield ac

    app.dependency_overrides.clear()
