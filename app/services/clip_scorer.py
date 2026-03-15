"""CLIP scoring service for evaluating image-prompt alignment."""

import logging
from pathlib import Path

import open_clip
import torch
from PIL import Image

logger = logging.getLogger(__name__)


class CLIPScorer:
    """Scores image-prompt alignment using OpenCLIP (runs locally on CPU)."""

    def __init__(self) -> None:
        logger.info("Loading CLIP model (ViT-B-32)...")
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="laion2b_s34b_b79k"
        )
        self.tokenizer = open_clip.get_tokenizer("ViT-B-32")
        self.model.eval()
        logger.info("CLIP model loaded.")

    def score(self, image_path: str, prompt_text: str) -> float:
        """Compute cosine similarity between an image and prompt.

        Args:
            image_path: Path to the image file.
            prompt_text: The text prompt to compare against.

        Returns:
            Cosine similarity as a float (0.0 to 1.0).
        """
        try:
            image = Image.open(image_path).convert("RGB")
        except Exception as e:
            logger.error("Failed to open image %s: %s", image_path, e)
            raise

        image_tensor = self.preprocess(image).unsqueeze(0)
        text_tokens = self.tokenizer([prompt_text])

        with torch.no_grad():
            image_features = self.model.encode_image(image_tensor)
            text_features = self.model.encode_text(text_tokens)

            # Normalize embeddings
            image_features = image_features / image_features.norm(dim=-1, keepdim=True)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)

            # Cosine similarity
            similarity = (image_features @ text_features.T).item()

        # Clamp to [0, 1]
        return max(0.0, min(1.0, similarity))

    def batch_score(self, items: list[dict]) -> list[dict]:
        """Score multiple image-prompt pairs.

        Args:
            items: List of dicts with generation_id, image_path, prompt_text.

        Returns:
            List of dicts with generation_id and score.
        """
        results = []
        for item in items:
            try:
                s = self.score(item["image_path"], item["prompt_text"])
                results.append({
                    "generation_id": item["generation_id"],
                    "score": s,
                })
            except Exception as e:
                logger.error(
                    "Failed to score generation %s: %s",
                    item["generation_id"], e,
                )
        return results
