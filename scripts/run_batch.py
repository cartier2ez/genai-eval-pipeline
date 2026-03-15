"""Run full batch image generation from the command line."""

import argparse
import asyncio
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import func, select

from app.database import async_session, create_tables
from app.models import Generation, Prompt
from app.services.generator import ImageGenerator
from app.services.wandb_logger import wandb_logger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def run_batch(limit: int | None = None) -> None:
    """Generate images for prompts without existing generations.

    Args:
        limit: Max number of prompts to generate. None means all remaining.
    """
    await create_tables()
    wandb_logger.init()

    generator = ImageGenerator()

    async with async_session() as session:
        # Count existing generations
        existing_count = await session.scalar(
            select(func.count()).select_from(Generation)
        )

        # Find prompts without generations
        query = select(Prompt).where(
            ~Prompt.id.in_(select(Generation.prompt_id))
        )
        if limit:
            query = query.limit(limit)

        result = await session.execute(query)
        prompts = result.scalars().all()

        total_prompts = await session.scalar(
            select(func.count()).select_from(Prompt)
        )

    remaining = len(prompts)
    if remaining == 0:
        print(f"\nAll {total_prompts} prompts already have generations. Nothing to do.")
        wandb_logger.finish()
        return

    print(f"\nExisting generations: {existing_count}/{total_prompts}")
    print(f"Generating: {remaining} images\n")

    successful = 0
    failed = 0
    total_inference_ms = 0
    start_time = time.time()

    for i, prompt in enumerate(prompts, 1):
        try:
            logger.info("Generating %d/%d: '%.60s...'", i, remaining, prompt.text)
            gen_data = await generator.generate(prompt.text)

            async with async_session() as session:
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

            wandb_logger.log_generation(
                prompt_text=prompt.text,
                image_path=gen_data["image_path"],
                model_name=gen_data["model_name"],
                seed=gen_data["seed"],
                inference_ms=gen_data["inference_ms"],
            )

            successful += 1
            total_inference_ms += gen_data["inference_ms"]

        except Exception as e:
            logger.error("Failed prompt %s: %s", prompt.id, e)
            failed += 1
            # Stop early on payment/auth errors
            if "402" in str(e) or "401" in str(e):
                logger.error("Credit/auth limit reached — stopping batch early.")
                break

        if i < remaining:
            await asyncio.sleep(2)

    elapsed = time.time() - start_time
    avg_ms = total_inference_ms // successful if successful > 0 else 0

    print("\n" + "=" * 50)
    print("BATCH GENERATION SUMMARY")
    print("=" * 50)
    print(f"Already existed:     {existing_count}")
    print(f"Generated this run:  {successful}")
    print(f"Failed:              {failed}")
    print(f"Total in DB now:     {existing_count + successful}/{total_prompts}")
    print(f"Avg inference time:  {avg_ms}ms")
    print(f"Total elapsed time:  {elapsed:.1f}s")
    print("=" * 50)

    wandb_logger.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Batch image generation")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Max number of images to generate (default: all remaining)",
    )
    args = parser.parse_args()
    asyncio.run(run_batch(limit=args.limit))
