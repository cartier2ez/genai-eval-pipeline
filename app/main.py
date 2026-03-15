"""FastAPI application entry point."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import create_tables, get_session
from app.models import Prompt
from app.routers import analytics, evaluate, generate, rate
from app.schemas import HealthResponse, PromptResponse
from app.services.wandb_logger import wandb_logger

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown events."""
    logger.info("Creating database tables...")
    await create_tables()
    logger.info("Database tables created.")
    wandb_logger.init()
    yield
    wandb_logger.finish()
    logger.info("Shutting down.")


app = FastAPI(
    title="GenAI Model Evaluation Pipeline",
    description="End-to-end pipeline for generating and evaluating AI images",
    version="0.1.0",
    lifespan=lifespan,
)

# Register routers
app.include_router(generate.router)
app.include_router(evaluate.router)
app.include_router(rate.router)
app.include_router(analytics.router)

# Mount generated images as static files (must be after routers)
app.mount("/images", StaticFiles(directory="generated_images"), name="images")


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="ok", version="0.1.0")


@app.get("/prompts", response_model=list[PromptResponse])
async def list_prompts(
    skip: int = 0,
    limit: int = 50,
    session: AsyncSession = Depends(get_session),
) -> list[PromptResponse]:
    """List all prompts with pagination."""
    result = await session.execute(
        select(Prompt).offset(skip).limit(limit).order_by(Prompt.created_at)
    )
    prompts = result.scalars().all()
    return [PromptResponse.model_validate(p) for p in prompts]
