"""Weights & Biases logging helper for experiment tracking."""

import logging
from pathlib import Path

import wandb

from app.config import settings

logger = logging.getLogger(__name__)


class WandbLogger:
    """Logs generations, scores, and ratings to Weights & Biases."""

    def __init__(self, project: str = "genai-eval-pipeline") -> None:
        self.project = project
        self._run: wandb.sdk.wandb_run.Run | None = None
        self._step = 0

    def init(self) -> None:
        """Initialize a W&B run."""
        if not settings.WANDB_API_KEY:
            logger.warning("WANDB_API_KEY not set — W&B logging disabled")
            return

        self._run = wandb.init(
            project=self.project,
            config={
                "model": "stable-diffusion-xl-base-1.0",
                "pipeline": "genai-eval",
            },
        )
        logger.info("W&B run initialized: %s", self._run.url if self._run else "N/A")

    @property
    def enabled(self) -> bool:
        """Check if W&B logging is active."""
        return self._run is not None

    def log_generation(
        self,
        prompt_text: str,
        image_path: str,
        model_name: str,
        seed: int,
        inference_ms: int,
    ) -> None:
        """Log a generated image with metadata."""
        if not self.enabled:
            return

        self._step += 1
        wandb.log(
            {
                "prompt": prompt_text,
                "image": wandb.Image(image_path, caption=prompt_text),
                "model_name": model_name,
                "seed": seed,
                "inference_ms": inference_ms,
            },
            step=self._step,
        )

    def log_score(
        self,
        prompt_text: str,
        image_path: str,
        clip_score: float,
    ) -> None:
        """Log a CLIP score alongside its image."""
        if not self.enabled:
            return

        self._step += 1
        wandb.log(
            {
                "prompt": prompt_text,
                "image": wandb.Image(image_path, caption=f"CLIP: {clip_score:.4f}"),
                "clip_score": clip_score,
            },
            step=self._step,
        )

    def log_rating(
        self,
        prompt_text: str,
        image_path: str,
        clip_score: float | None,
        human_rating: dict,
    ) -> None:
        """Log a comparison row with image, CLIP score, and human scores."""
        if not self.enabled:
            return

        self._step += 1
        log_data = {
            "prompt": prompt_text,
            "image": wandb.Image(image_path, caption=prompt_text),
            "human_visual_quality": human_rating.get("visual_quality"),
            "human_prompt_faithfulness": human_rating.get("prompt_faithfulness"),
            "human_naturalness": human_rating.get("naturalness"),
            "human_has_artifacts": human_rating.get("has_artifacts"),
            "human_overall": human_rating.get("overall"),
        }
        if clip_score is not None:
            log_data["clip_score"] = clip_score

        wandb.log(log_data, step=self._step)

    def create_comparison_table(self, records: list[dict]) -> None:
        """Create a W&B Table comparing automated and human evaluations."""
        if not self.enabled:
            return

        columns = [
            "image", "prompt", "category", "clip_score",
            "human_overall", "agreement",
        ]
        table = wandb.Table(columns=columns)

        for r in records:
            image_path = r.get("image_path", "")
            img = wandb.Image(image_path) if Path(image_path).exists() else None

            clip = r.get("clip_score")
            human = r.get("human_overall")

            # Agreement: high CLIP (>0.25) matches high human (>=4)
            if clip is not None and human is not None:
                clip_good = clip > 0.25
                human_good = human >= 4
                agreement = "yes" if clip_good == human_good else "no"
            else:
                agreement = "N/A"

            table.add_data(
                img,
                r.get("prompt", ""),
                r.get("category", ""),
                clip,
                human,
                agreement,
            )

        wandb.log({"comparison_table": table})

    def log_score_summary(self, records: list[dict]) -> None:
        """Log CLIP score summary: distribution, per-category averages, best/worst.

        Args:
            records: List of dicts with image_path, prompt, category,
                     difficulty, clip_score, seed.
        """
        if not self.enabled or not records:
            return

        scores = [r["clip_score"] for r in records]

        # Score distribution histogram
        wandb.log({"clip_score_distribution": wandb.Histogram(scores)})

        # Per-category averages as a bar chart
        from collections import defaultdict
        by_category = defaultdict(list)
        for r in records:
            by_category[r.get("category", "unknown")].append(r["clip_score"])

        cat_table = wandb.Table(
            columns=["category", "avg_clip_score"],
            data=[[cat, sum(s) / len(s)] for cat, s in sorted(by_category.items())],
        )
        wandb.log({
            "avg_score_by_category": wandb.plot.bar(
                cat_table, "category", "avg_clip_score",
                title="Average CLIP Score by Category",
            )
        })

        # Full scored images table
        columns = ["image", "prompt", "category", "difficulty", "clip_score", "seed"]
        table = wandb.Table(columns=columns)
        for r in sorted(records, key=lambda x: x["clip_score"]):
            img_path = r.get("image_path", "")
            img = wandb.Image(img_path) if Path(img_path).exists() else None
            table.add_data(
                img,
                r.get("prompt", ""),
                r.get("category", ""),
                r.get("difficulty", ""),
                r["clip_score"],
                r.get("seed"),
            )
        wandb.log({"scored_images": table})

        # Best and worst
        best = max(records, key=lambda x: x["clip_score"])
        worst = min(records, key=lambda x: x["clip_score"])
        wandb.log({
            "best_clip_score": best["clip_score"],
            "best_prompt": best.get("prompt", ""),
            "worst_clip_score": worst["clip_score"],
            "worst_prompt": worst.get("prompt", ""),
        })

    def finish(self) -> None:
        """Finish the W&B run."""
        if self.enabled:
            wandb.finish()
            self._run = None
            logger.info("W&B run finished")


# Singleton instance
wandb_logger = WandbLogger()
