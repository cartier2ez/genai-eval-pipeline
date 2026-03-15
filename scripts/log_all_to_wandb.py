"""Log all data (images, CLIP scores, human ratings) to a single W&B run."""

import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import wandb
from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.config import settings
from app.database import async_session, create_tables
from app.models import AutomatedScore, Generation, HumanRating


async def log_all() -> None:
    """Create a single W&B run with all pipeline data."""
    await create_tables()

    if not settings.WANDB_API_KEY:
        print("WANDB_API_KEY not set")
        return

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

    run = wandb.init(
        project="genai-eval-pipeline",
        name="full-pipeline-report",
        config={
            "model": "stable-diffusion-xl-base-1.0",
            "total_images": len(generations),
            "pipeline": "genai-eval",
        },
    )

    # --- Log individual metrics per image ---
    for i, gen in enumerate(generations):
        clip_score = None
        for s in gen.scores:
            if s.metric_name == "clip_score":
                clip_score = s.score
                break

        rating = gen.ratings[0] if gen.ratings else None

        log_data = {
            "inference_ms": gen.inference_ms or 0,
            "seed": gen.seed or 0,
        }

        if clip_score is not None:
            log_data["clip_score"] = clip_score

        if rating:
            log_data["human_overall"] = rating.overall
            log_data["human_visual_quality"] = rating.visual_quality
            log_data["human_prompt_faithfulness"] = rating.prompt_faithfulness
            log_data["human_naturalness"] = rating.naturalness

        if Path(gen.image_path).exists():
            log_data["image"] = wandb.Image(
                gen.image_path, caption=gen.prompt.text[:80]
            )

        wandb.log(log_data, step=i + 1)

    # --- Comparison table: images with CLIP + human side by side ---
    comparison_columns = [
        "image", "prompt", "category", "difficulty",
        "clip_score", "human_overall", "human_visual_quality",
        "human_faithfulness", "human_naturalness", "artifacts", "agreement",
    ]
    comparison_table = wandb.Table(columns=comparison_columns)

    clip_scores = []
    human_scores = []

    for gen in generations:
        clip_score = None
        for s in gen.scores:
            if s.metric_name == "clip_score":
                clip_score = s.score
                break

        rating = gen.ratings[0] if gen.ratings else None
        img = wandb.Image(gen.image_path) if Path(gen.image_path).exists() else None

        human_overall = rating.overall if rating else None

        # Agreement logic
        if clip_score is not None and human_overall is not None:
            clip_good = clip_score > 0.25
            human_good = human_overall >= 4
            agreement = "agree" if clip_good == human_good else "disagree"
            clip_scores.append(clip_score)
            human_scores.append(human_overall)
        else:
            agreement = "N/A"

        comparison_table.add_data(
            img,
            gen.prompt.text,
            gen.prompt.category,
            gen.prompt.difficulty,
            round(clip_score, 4) if clip_score else None,
            human_overall,
            rating.visual_quality if rating else None,
            rating.prompt_faithfulness if rating else None,
            rating.naturalness if rating else None,
            rating.has_artifacts if rating else None,
            agreement,
        )

    wandb.log({"comparison_table": comparison_table})

    # --- Score distribution ---
    if clip_scores:
        wandb.log({"clip_score_distribution": wandb.Histogram(clip_scores)})

    # --- Per-category table ---
    from collections import defaultdict
    by_category_clip = defaultdict(list)
    by_category_human = defaultdict(list)

    for gen in generations:
        cat = gen.prompt.category or "unknown"
        for s in gen.scores:
            if s.metric_name == "clip_score":
                by_category_clip[cat].append(s.score)
        if gen.ratings:
            by_category_human[cat].append(gen.ratings[0].overall)

    cat_table = wandb.Table(
        columns=["category", "avg_clip_score", "avg_human_overall", "count"],
        data=[
            [
                cat,
                round(sum(scores) / len(scores), 4),
                round(sum(by_category_human.get(cat, [0])) / max(len(by_category_human.get(cat, [1])), 1), 2),
                len(scores),
            ]
            for cat, scores in sorted(by_category_clip.items())
        ],
    )
    wandb.log({
        "avg_score_by_category": wandb.plot.bar(
            cat_table, "category", "avg_clip_score",
            title="Average CLIP Score by Category",
        )
    })

    # --- Summary stats ---
    if clip_scores and human_scores:
        from scipy import stats
        r, _ = stats.pearsonr(clip_scores, human_scores)
        agreements = sum(1 for c, h in zip(clip_scores, human_scores) if (c > 0.25) == (h >= 4))
        agreement_rate = agreements / len(clip_scores) * 100

        wandb.log({
            "pearson_r": round(r, 4),
            "agreement_rate": round(agreement_rate, 1),
            "avg_clip_score": round(sum(clip_scores) / len(clip_scores), 4),
            "avg_human_overall": round(sum(human_scores) / len(human_scores), 2),
            "total_images": len(generations),
            "total_rated": len(human_scores),
        })

        print(f"\nPearson r: {r:.4f}")
        print(f"Agreement rate: {agreement_rate:.1f}%")
        print(f"Avg CLIP: {sum(clip_scores)/len(clip_scores):.4f}")
        print(f"Avg Human: {sum(human_scores)/len(human_scores):.2f}")

    wandb.finish()
    print(f"\nDone — logged {len(generations)} generations to W&B run 'full-pipeline-report'")


if __name__ == "__main__":
    asyncio.run(log_all())
