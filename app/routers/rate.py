"""Endpoints for human rating of generated images."""

import logging
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_session
from app.models import AutomatedScore, Generation, HumanRating
from app.schemas import RatingCreate, RateSubmitResponse
from app.services.wandb_logger import wandb_logger

logger = logging.getLogger(__name__)
router = APIRouter()

templates = Jinja2Templates(directory="app/templates")


@router.get("/rate", response_class=HTMLResponse)
async def get_rating_form(
    request: Request,
    session: AsyncSession = Depends(get_session),
):
    """Serve the next unrated image for human review."""
    # Count total generations and rated ones
    total = await session.scalar(
        select(func.count()).select_from(Generation)
    )
    rated = await session.scalar(
        select(func.count(func.distinct(HumanRating.generation_id)))
    )

    # Find next unrated generation
    rated_ids = select(HumanRating.generation_id).distinct()
    result = await session.execute(
        select(Generation)
        .options(selectinload(Generation.prompt))
        .where(~Generation.id.in_(rated_ids))
        .order_by(Generation.created_at)
        .limit(1)
    )
    generation = result.scalar_one_or_none()

    if not generation:
        return templates.TemplateResponse("rate.html", {
            "request": request,
            "complete": True,
            "total": total,
        })

    image_filename = Path(generation.image_path).name

    return templates.TemplateResponse("rate.html", {
        "request": request,
        "complete": False,
        "generation_id": str(generation.id),
        "image_filename": image_filename,
        "prompt_text": generation.prompt.text,
        "category": generation.prompt.category or "unknown",
        "difficulty": generation.prompt.difficulty or "unknown",
        "rated": rated,
        "total": total,
    })


@router.post("/rate", response_model=RateSubmitResponse)
async def submit_rating(
    rating: RatingCreate,
    session: AsyncSession = Depends(get_session),
) -> RateSubmitResponse:
    """Submit a human rating for a generation."""
    human_rating = HumanRating(
        generation_id=rating.generation_id,
        visual_quality=rating.visual_quality,
        prompt_faithfulness=rating.prompt_faithfulness,
        naturalness=rating.naturalness,
        has_artifacts=rating.has_artifacts,
        overall=rating.overall,
        reviewer_id=rating.reviewer_id,
    )
    session.add(human_rating)
    await session.commit()

    # Get CLIP score for W&B logging
    clip_result = await session.execute(
        select(AutomatedScore.score).where(
            AutomatedScore.generation_id == rating.generation_id,
            AutomatedScore.metric_name == "clip_score",
        )
    )
    clip_score = clip_result.scalar_one_or_none()

    # Get generation for image path and prompt
    gen_result = await session.execute(
        select(Generation)
        .options(selectinload(Generation.prompt))
        .where(Generation.id == rating.generation_id)
    )
    generation = gen_result.scalar_one_or_none()

    if generation:
        wandb_logger.log_rating(
            prompt_text=generation.prompt.text,
            image_path=generation.image_path,
            clip_score=clip_score,
            human_rating={
                "visual_quality": rating.visual_quality,
                "prompt_faithfulness": rating.prompt_faithfulness,
                "naturalness": rating.naturalness,
                "has_artifacts": rating.has_artifacts,
                "overall": rating.overall,
            },
        )

    # Count remaining
    rated_count = await session.scalar(
        select(func.count(func.distinct(HumanRating.generation_id)))
    )
    total = await session.scalar(
        select(func.count()).select_from(Generation)
    )
    remaining = total - rated_count

    return RateSubmitResponse(status="saved", remaining=remaining)
