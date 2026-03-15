"""Endpoints for analytics and human vs CLIP comparison."""

import logging
from collections import defaultdict

from fastapi import APIRouter, Depends
from scipy import stats
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.database import get_session
from app.models import AutomatedScore, Generation, HumanRating, Prompt
from app.schemas import AnalyticsSummary, CorrelationResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/analytics", response_model=AnalyticsSummary)
async def get_analytics(
    session: AsyncSession = Depends(get_session),
) -> AnalyticsSummary:
    """Return summary stats: counts, averages, and correlation."""
    total_prompts = await session.scalar(
        select(func.count()).select_from(Prompt)
    )
    total_generated = await session.scalar(
        select(func.count()).select_from(Generation)
    )
    total_scored = await session.scalar(
        select(func.count()).select_from(AutomatedScore).where(
            AutomatedScore.metric_name == "clip_score"
        )
    )
    total_rated = await session.scalar(
        select(func.count(func.distinct(HumanRating.generation_id)))
    )

    # Average CLIP score overall
    avg_clip = await session.scalar(
        select(func.avg(AutomatedScore.score)).where(
            AutomatedScore.metric_name == "clip_score"
        )
    )

    # Average human overall rating
    avg_human = await session.scalar(
        select(func.avg(HumanRating.overall))
    )

    # Per-category CLIP averages
    clip_by_cat_result = await session.execute(
        select(Prompt.category, func.avg(AutomatedScore.score))
        .join(Generation, Generation.prompt_id == Prompt.id)
        .join(AutomatedScore, AutomatedScore.generation_id == Generation.id)
        .where(AutomatedScore.metric_name == "clip_score")
        .group_by(Prompt.category)
    )
    avg_clip_by_category = {
        row[0]: round(row[1], 4) for row in clip_by_cat_result.all() if row[0]
    }

    # Per-category human averages
    human_by_cat_result = await session.execute(
        select(Prompt.category, func.avg(HumanRating.overall))
        .join(Generation, Generation.prompt_id == Prompt.id)
        .join(HumanRating, HumanRating.generation_id == Generation.id)
        .group_by(Prompt.category)
    )
    avg_human_by_category = {
        row[0]: round(row[1], 4) for row in human_by_cat_result.all() if row[0]
    }

    # Pearson correlation between CLIP and human overall
    correlation = await _compute_correlation(session)

    return AnalyticsSummary(
        total_prompts=total_prompts or 0,
        total_generated=total_generated or 0,
        total_scored=total_scored or 0,
        total_rated=total_rated or 0,
        avg_clip_score=round(avg_clip, 4) if avg_clip else None,
        avg_human_overall=round(avg_human, 4) if avg_human else None,
        avg_clip_by_category=avg_clip_by_category,
        avg_human_by_category=avg_human_by_category,
        clip_human_correlation=correlation,
    )


@router.get("/analytics/correlation", response_model=CorrelationResponse)
async def get_correlation(
    session: AsyncSession = Depends(get_session),
) -> CorrelationResponse:
    """Return scatter data, Pearson r, agreement rate, and disagreement examples."""
    # Get paired data: generations with both CLIP scores and human ratings
    result = await session.execute(
        select(
            Generation.id,
            Prompt.text,
            Prompt.category,
            AutomatedScore.score,
            HumanRating.overall,
        )
        .join(Prompt, Generation.prompt_id == Prompt.id)
        .join(AutomatedScore, AutomatedScore.generation_id == Generation.id)
        .join(HumanRating, HumanRating.generation_id == Generation.id)
        .where(AutomatedScore.metric_name == "clip_score")
    )
    rows = result.all()

    if not rows:
        return CorrelationResponse(scatter_data=[], pearson_r=None, agreement_rate=None)

    scatter_data = []
    clip_scores = []
    human_scores = []
    disagreements = []

    for row in rows:
        gen_id, prompt_text, category, clip_score, human_overall = row
        clip_scores.append(clip_score)
        human_scores.append(human_overall)

        entry = {
            "clip_score": round(clip_score, 4),
            "human_overall": human_overall,
            "category": category,
            "prompt_text": prompt_text,
        }
        scatter_data.append(entry)

        # Check for disagreement
        clip_good = clip_score > 0.25
        human_good = human_overall >= 4
        if clip_good != human_good:
            disagreements.append({
                **entry,
                "reason": (
                    "CLIP says good, human says bad"
                    if clip_good else "CLIP says bad, human says good"
                ),
            })

    # Pearson correlation
    pearson_r = None
    if len(clip_scores) >= 3:
        r, _ = stats.pearsonr(clip_scores, human_scores)
        pearson_r = round(r, 4)

    # Agreement rate
    agreements = sum(
        1 for c, h in zip(clip_scores, human_scores)
        if (c > 0.25) == (h >= 4)
    )
    agreement_rate = round(agreements / len(rows) * 100, 1) if rows else None

    # Sort disagreements by magnitude of difference
    disagreements.sort(
        key=lambda x: abs(x["clip_score"] - x["human_overall"] / 5),
        reverse=True,
    )

    return CorrelationResponse(
        scatter_data=scatter_data,
        pearson_r=pearson_r,
        agreement_rate=agreement_rate,
        disagreement_examples=disagreements[:5],
    )


async def _compute_correlation(session: AsyncSession) -> float | None:
    """Compute Pearson correlation between CLIP scores and human ratings."""
    result = await session.execute(
        select(AutomatedScore.score, HumanRating.overall)
        .join(Generation, AutomatedScore.generation_id == Generation.id)
        .join(HumanRating, HumanRating.generation_id == Generation.id)
        .where(AutomatedScore.metric_name == "clip_score")
    )
    rows = result.all()

    if len(rows) < 3:
        return None

    clip_scores = [r[0] for r in rows]
    human_scores = [r[1] for r in rows]
    r, _ = stats.pearsonr(clip_scores, human_scores)
    return round(r, 4)
