"""Hugging Face Inference API wrapper for image generation."""

import asyncio
import logging
import random
import time
import uuid
from pathlib import Path

from huggingface_hub import InferenceClient

from app.config import settings

logger = logging.getLogger(__name__)

HF_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
IMAGES_DIR = Path("generated_images")


class ImageGenerator:
    """Generates images from text prompts via Hugging Face Inference API."""

    def __init__(self, api_token: str | None = None) -> None:
        self.api_token = api_token or settings.HF_API_TOKEN
        self.client = InferenceClient(token=self.api_token)

    async def generate(self, prompt_text: str, seed: int | None = None) -> dict:
        """Generate an image from a text prompt.

        Args:
            prompt_text: The text prompt to generate an image from.
            seed: Random seed for reproducibility. If None, a random seed is used.

        Returns:
            Dict with generation_id, image_path, seed, inference_ms, and model_name.
        """
        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        generation_id = uuid.uuid4()
        image_path = str(IMAGES_DIR / f"{generation_id}.png")

        start_time = time.time()

        image = await self._generate_with_retries(prompt_text, seed)

        inference_ms = int((time.time() - start_time) * 1000)

        # Save image to disk
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        image.save(image_path)

        logger.info(
            "Generated image for prompt '%.50s...' in %dms (seed=%d)",
            prompt_text, inference_ms, seed,
        )

        return {
            "generation_id": generation_id,
            "image_path": image_path,
            "seed": seed,
            "inference_ms": inference_ms,
            "model_name": HF_MODEL,
        }

    async def _generate_with_retries(
        self, prompt_text: str, seed: int, max_retries: int = 3
    ):
        """Call HF InferenceClient with retry logic for rate limits and loading."""
        for attempt in range(max_retries + 1):
            try:
                # Run sync client in thread pool to avoid blocking
                image = await asyncio.to_thread(
                    self.client.text_to_image,
                    prompt_text,
                    model=HF_MODEL,
                    seed=seed,
                )
                return image

            except Exception as e:
                error_msg = str(e)
                if "429" in error_msg or "rate" in error_msg.lower():
                    wait_time = 30
                    logger.warning(
                        "Rate limited. Waiting %ds before retry %d/%d",
                        wait_time, attempt + 1, max_retries,
                    )
                    await asyncio.sleep(wait_time)
                    continue

                if "503" in error_msg or "loading" in error_msg.lower():
                    wait_time = 60
                    logger.warning(
                        "Model loading. Waiting %ds before retry %d/%d",
                        wait_time, attempt + 1, max_retries,
                    )
                    await asyncio.sleep(wait_time)
                    continue

                if attempt < max_retries:
                    logger.warning(
                        "Generation failed (%s). Retry %d/%d",
                        error_msg, attempt + 1, max_retries,
                    )
                    await asyncio.sleep(5)
                    continue

                raise

        raise RuntimeError(f"Failed to generate image after {max_retries} retries")
