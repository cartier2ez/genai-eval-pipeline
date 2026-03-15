"""Log existing generations to W&B without regenerating images."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.database import async_session, create_tables
from app.models import Generation
from app.services.wandb_logger import wandb_logger


async def log_existing() -> None:
    """Read all generations from DB and log them to W&B."""
    await create_tables()
    wandb_logger.init()

    if not wandb_logger.enabled:
        print("W&B not enabled — check WANDB_API_KEY")
        return

    async with async_session() as session:
        result = await session.execute(
            select(Generation).options(selectinload(Generation.prompt))
        )
        generations = result.scalars().all()

    logged = 0
    for gen in generations:
        if not Path(gen.image_path).exists():
            print(f"Skipping {gen.id} — image not found at {gen.image_path}")
            continue

        wandb_logger.log_generation(
            prompt_text=gen.prompt.text,
            image_path=gen.image_path,
            model_name=gen.model_name or "unknown",
            seed=gen.seed or 0,
            inference_ms=gen.inference_ms or 0,
        )
        logged += 1
        print(f"Logged {logged}/{len(generations)}: '{gen.prompt.text[:50]}...'")

    wandb_logger.finish()
    print(f"\nDone — {logged} generations logged to W&B")


if __name__ == "__main__":
    asyncio.run(log_existing())
