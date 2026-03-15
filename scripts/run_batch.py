"""Run full batch image generation from the command line."""

import asyncio
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.database import async_session, create_tables
from app.models import Generation, Prompt
from app.services.generator import ImageGenerator
from app.services.wandb_logger import wandb_logger

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


async def run_batch() -> None:
    """Generate images for all prompts without existing generations."""
    await create_tables()
    wandb_logger.init()

    generator = ImageGenerator()

    async with async_session() as session:
        # Find prompts without generations
        result = await session.execute(
            select(Prompt).where(
                ~Prompt.id.in_(select(Generation.prompt_id))
            )
        )
        prompts = result.scalars().all()

    total = len(prompts)
    if total == 0:
        logger.info("All prompts already have generations. Nothing to do.")
        wandb_logger.finish()
        return

    logger.info("Starting batch generation for %d prompts", total)

    successful = 0
    failed = 0
    total_inference_ms = 0
    start_time = time.time()

    for i, prompt in enumerate(prompts, 1):
        try:
            logger.info("Generating %d/%d: '%.60s...'", i, total, prompt.text)
            gen_data = await generator.generate(prompt.text)

            # Save to database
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

        # Rate limiting delay
        if i < total:
            await asyncio.sleep(2)

    elapsed = time.time() - start_time
    avg_ms = total_inference_ms // successful if successful > 0 else 0

    print("\n" + "=" * 50)
    print("BATCH GENERATION SUMMARY")
    print("=" * 50)
    print(f"Total prompts:       {total}")
    print(f"Successful:          {successful}")
    print(f"Failed:              {failed}")
    print(f"Avg inference time:  {avg_ms}ms")
    print(f"Total elapsed time:  {elapsed:.1f}s")
    print("=" * 50)

    wandb_logger.finish()


if __name__ == "__main__":
    asyncio.run(run_batch())
