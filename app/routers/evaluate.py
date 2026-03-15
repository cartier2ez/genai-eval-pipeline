"""Endpoints for automated evaluation (CLIP scoring)."""

import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_session
from app.models import AutomatedScore, Generation
from app.schemas import BatchScoreResponse, ScoreResponse
from app.services.clip_scorer import CLIPScorer
from app.services.wandb_logger import wandb_logger

logger = logging.getLogger(__name__)
router = APIRouter()

clip_scorer = CLIPScorer()


@router.post("/evaluate/batch", response_model=BatchScoreResponse)
async def evaluate_batch(
    session: AsyncSession = Depends(get_session),
) -> BatchScoreResponse:
    """Run CLIP scoring on all generations that don't have scores yet."""
    # Find generations without CLIP scores
    scored_ids = select(AutomatedScore.generation_id).where(
        AutomatedScore.metric_name == "clip_score"
    )
    result = await session.execute(
        select(Generation)
        .options(selectinload(Generation.prompt))
        .where(~Generation.id.in_(scored_ids))
    )
    generations = result.scalars().all()
    total = len(generations)

    if total == 0:
        # Return stats for existing scores
        all_scores_result = await session.execute(
            select(AutomatedScore.score).where(
                AutomatedScore.metric_name == "clip_score"
            )
        )
        all_scores = [r[0] for r in all_scores_result.all()]
        if all_scores:
            return BatchScoreResponse(
                total=0, scored=0,
                avg_score=sum(all_scores) / len(all_scores),
                min_score=min(all_scores),
                max_score=max(all_scores),
            )
        return BatchScoreResponse(
            total=0, scored=0, avg_score=0.0, min_score=0.0, max_score=0.0
        )

    logger.info("Scoring %d generations with CLIP", total)

    scores = []
    for i, gen in enumerate(generations, 1):
        try:
            logger.info("Scoring %d/%d: '%.50s...'", i, total, gen.prompt.text)
            score_value = clip_scorer.score(gen.image_path, gen.prompt.text)

            score = AutomatedScore(
                generation_id=gen.id,
                metric_name="clip_score",
                score=score_value,
            )
            session.add(score)
            scores.append(score_value)

            wandb_logger.log_score(
                prompt_text=gen.prompt.text,
                image_path=gen.image_path,
                clip_score=score_value,
            )

        except Exception as e:
            logger.error("Failed to score generation %s: %s", gen.id, e)

    await session.commit()

    # Log summary dashboard to W&B
    summary_records = []
    for i, gen in enumerate(generations):
        if i < len(scores):
            summary_records.append({
                "image_path": gen.image_path,
                "prompt": gen.prompt.text,
                "category": gen.prompt.category,
                "difficulty": gen.prompt.difficulty,
                "clip_score": scores[i],
                "seed": gen.seed,
            })
    wandb_logger.log_score_summary(summary_records)

    return BatchScoreResponse(
        total=total,
        scored=len(scores),
        avg_score=sum(scores) / len(scores) if scores else 0.0,
        min_score=min(scores) if scores else 0.0,
        max_score=max(scores) if scores else 0.0,
    )


@router.post("/evaluate/{generation_id}", response_model=ScoreResponse)
async def evaluate_generation(
    generation_id: uuid.UUID,
    session: AsyncSession = Depends(get_session),
) -> ScoreResponse:
    """Run CLIP scoring on a single generation."""
    result = await session.execute(
        select(Generation)
        .options(selectinload(Generation.prompt))
        .where(Generation.id == generation_id)
    )
    generation = result.scalar_one_or_none()
    if not generation:
        raise HTTPException(status_code=404, detail="Generation not found")

    score_value = clip_scorer.score(generation.image_path, generation.prompt.text)

    score = AutomatedScore(
        generation_id=generation.id,
        metric_name="clip_score",
        score=score_value,
    )
    session.add(score)
    await session.commit()
    await session.refresh(score)

    wandb_logger.log_score(
        prompt_text=generation.prompt.text,
        image_path=generation.image_path,
        clip_score=score_value,
    )

    return ScoreResponse.model_validate(score)
