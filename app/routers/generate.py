"""Endpoints for image generation."""

import asyncio
import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_session
from app.models import Generation, Prompt
from app.schemas import BatchGenerateResponse, GenerateRequest, GenerationResponse
from app.services.generator import ImageGenerator
from app.services.wandb_logger import wandb_logger

logger = logging.getLogger(__name__)
router = APIRouter()

generator = ImageGenerator()


@router.post("/generate", response_model=GenerationResponse)
async def generate_image(
    request: GenerateRequest,
    session: AsyncSession = Depends(get_session),
) -> GenerationResponse:
    """Generate an image from a prompt_id."""
    # Fetch the prompt
    result = await session.execute(
        select(Prompt).where(Prompt.id == request.prompt_id)
    )
    prompt = result.scalar_one_or_none()
    if not prompt:
        raise HTTPException(status_code=404, detail="Prompt not found")

    # Generate the image
    gen_result = generator.generate(prompt.text)
    gen_data = await gen_result

    # Save to database
    generation = Generation(
        id=gen_data["generation_id"],
        prompt_id=prompt.id,
        image_path=gen_data["image_path"],
        model_name=gen_data["model_name"],
        seed=gen_data["seed"],
        inference_ms=gen_data["inference_ms"],
    )
    session.add(generation)
    await session.commit()
    await session.refresh(generation)

    wandb_logger.log_generation(
        prompt_text=prompt.text,
        image_path=gen_data["image_path"],
        model_name=gen_data["model_name"],
        seed=gen_data["seed"],
        inference_ms=gen_data["inference_ms"],
    )

    return GenerationResponse.model_validate(generation)


@router.post("/generate/batch", response_model=BatchGenerateResponse)
async def generate_batch(
    session: AsyncSession = Depends(get_session),
) -> BatchGenerateResponse:
    """Generate images for all prompts that don't have generations yet."""
    # Find prompts without generations
    result = await session.execute(
        select(Prompt).where(
            ~Prompt.id.in_(select(Generation.prompt_id))
        )
    )
    prompts = result.scalars().all()
    total = len(prompts)

    if total == 0:
        return BatchGenerateResponse(total=0, generated=0, failed=0)

    logger.info("Starting batch generation for %d prompts", total)

    generated = 0
    failed = 0

    for i, prompt in enumerate(prompts, 1):
        try:
            logger.info("Generating %d/%d: '%.50s...'", i, total, prompt.text)
            gen_data = await generator.generate(prompt.text)

            generation = Generation(
                id=gen_data["generation_id"],
                prompt_id=prompt.id,
                image_path=gen_data["image_path"],
                model_name=gen_data["model_name"],
                seed=gen_data["seed"],
                inference_ms=gen_data["inference_ms"],
            )
            session.add(generation)
            await session.commit()
            generated += 1

            wandb_logger.log_generation(
                prompt_text=prompt.text,
                image_path=gen_data["image_path"],
                model_name=gen_data["model_name"],
                seed=gen_data["seed"],
                inference_ms=gen_data["inference_ms"],
            )

        except Exception as e:
            logger.error("Failed to generate for prompt %s: %s", prompt.id, e)
            failed += 1

        # Rate limiting delay between calls
        if i < total:
            await asyncio.sleep(2)

    logger.info(
        "Batch complete: %d generated, %d failed out of %d total",
        generated, failed, total,
    )

    return BatchGenerateResponse(total=total, generated=generated, failed=failed)
