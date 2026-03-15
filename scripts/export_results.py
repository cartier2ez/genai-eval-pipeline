"""Export evaluation results to CSV for analysis."""

import asyncio
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.database import async_session, create_tables
from app.models import AutomatedScore, Generation, HumanRating


async def export() -> None:
    """Export all generations with scores and ratings to CSV."""
    await create_tables()

    async with async_session() as session:
        result = await session.execute(
            select(Generation)
            .options(
                selectinload(Generation.prompt),
                selectinload(Generation.scores),
                selectinload(Generation.ratings),
            )
            .order_by(Generation.created_at)
        )
        generations = result.scalars().all()

    if not generations:
        print("No generations found.")
        return

    output_path = Path(__file__).resolve().parent.parent / "data" / "results.csv"

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "generation_id", "prompt_text", "category", "difficulty",
            "model_name", "seed", "inference_ms", "image_path",
            "clip_score",
            "human_visual_quality", "human_prompt_faithfulness",
            "human_naturalness", "human_has_artifacts",
            "human_overall", "reviewer_id",
        ])

        for gen in generations:
            clip_score = None
            for s in gen.scores:
                if s.metric_name == "clip_score":
                    clip_score = round(s.score, 4)
                    break

            rating = gen.ratings[0] if gen.ratings else None

            writer.writerow([
                str(gen.id),
                gen.prompt.text,
                gen.prompt.category,
                gen.prompt.difficulty,
                gen.model_name,
                gen.seed,
                gen.inference_ms,
                gen.image_path,
                clip_score,
                rating.visual_quality if rating else None,
                rating.prompt_faithfulness if rating else None,
                rating.naturalness if rating else None,
                rating.has_artifacts if rating else None,
                rating.overall if rating else None,
                rating.reviewer_id if rating else None,
            ])

    print(f"Exported {len(generations)} records to {output_path}")


if __name__ == "__main__":
    asyncio.run(export())
