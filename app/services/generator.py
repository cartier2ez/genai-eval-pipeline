"""Hugging Face Inference API wrapper for image generation."""

import logging
import random
import time
import uuid
from pathlib import Path

import httpx

from app.config import settings

logger = logging.getLogger(__name__)

HF_MODEL = "stabilityai/stable-diffusion-xl-base-1.0"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
IMAGES_DIR = Path("generated_images")


class ImageGenerator:
    """Generates images from text prompts via Hugging Face Inference API."""

    def __init__(self, api_token: str | None = None) -> None:
        self.api_token = api_token or settings.HF_API_TOKEN
        self.headers = {"Authorization": f"Bearer {self.api_token}"}

    async def generate(self, prompt_text: str, seed: int | None = None) -> dict:
        """Generate an image from a text prompt.

        Args:
            prompt_text: The text prompt to generate an image from.
            seed: Random seed for reproducibility. If None, a random seed is used.

        Returns:
            Dict with image_path, seed, and inference_ms.
        """
        if seed is None:
            seed = random.randint(0, 2**32 - 1)

        payload = {
            "inputs": prompt_text,
            "parameters": {"seed": seed},
        }

        generation_id = uuid.uuid4()
        image_path = str(IMAGES_DIR / f"{generation_id}.png")

        start_time = time.time()

        async with httpx.AsyncClient(timeout=120.0) as client:
            image_bytes = await self._request_with_retries(client, payload)

        inference_ms = int((time.time() - start_time) * 1000)

        # Save image to disk
        IMAGES_DIR.mkdir(parents=True, exist_ok=True)
        Path(image_path).write_bytes(image_bytes)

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

    async def _request_with_retries(
        self, client: httpx.AsyncClient, payload: dict, max_retries: int = 3
    ) -> bytes:
        """Send request to HF API with retry logic for rate limits and loading."""
        import asyncio

        for attempt in range(max_retries + 1):
            response = await client.post(
                HF_API_URL, headers=self.headers, json=payload
            )

            if response.status_code == 200:
                return response.content

            if response.status_code == 429:
                wait_time = 30
                logger.warning(
                    "Rate limited (429). Waiting %ds before retry %d/%d",
                    wait_time, attempt + 1, max_retries,
                )
                await asyncio.sleep(wait_time)
                continue

            if response.status_code == 503:
                wait_time = 60
                logger.warning(
                    "Model loading (503). Waiting %ds before retry %d/%d",
                    wait_time, attempt + 1, max_retries,
                )
                await asyncio.sleep(wait_time)
                continue

            response.raise_for_status()

        raise RuntimeError(
            f"Failed to generate image after {max_retries} retries. "
            f"Last status: {response.status_code}"
        )
