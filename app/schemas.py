"""Pydantic schemas for API request/response models."""

import uuid
from datetime import datetime

from pydantic import BaseModel, Field


# --- Prompt Schemas ---

class PromptBase(BaseModel):
    text: str
    category: str | None = None
    difficulty: str | None = None


class PromptCreate(PromptBase):
    pass


class PromptResponse(PromptBase):
    id: uuid.UUID
    created_at: datetime

    model_config = {"from_attributes": True}


# --- Generation Schemas ---

class GenerateRequest(BaseModel):
    prompt_id: uuid.UUID


class GenerationResponse(BaseModel):
    id: uuid.UUID
    prompt_id: uuid.UUID
    image_path: str
    model_name: str | None = None
    seed: int | None = None
    inference_ms: int | None = None
    created_at: datetime

    model_config = {"from_attributes": True}


class BatchGenerateResponse(BaseModel):
    total: int
    generated: int
    failed: int


# --- Score Schemas ---

class ScoreResponse(BaseModel):
    id: uuid.UUID
    generation_id: uuid.UUID
    metric_name: str
    score: float
    created_at: datetime

    model_config = {"from_attributes": True}


class BatchScoreResponse(BaseModel):
    total: int
    scored: int
    avg_score: float
    min_score: float
    max_score: float


# --- Rating Schemas ---

class RatingCreate(BaseModel):
    generation_id: uuid.UUID
    visual_quality: int = Field(ge=1, le=5)
    prompt_faithfulness: int = Field(ge=1, le=5)
    naturalness: int = Field(ge=1, le=5)
    has_artifacts: bool
    overall: int = Field(ge=1, le=5)
    reviewer_id: str = "jonathan"


class RatingResponse(BaseModel):
    id: uuid.UUID
    generation_id: uuid.UUID
    visual_quality: int
    prompt_faithfulness: int
    naturalness: int
    has_artifacts: bool
    overall: int
    reviewer_id: str | None
    created_at: datetime

    model_config = {"from_attributes": True}


class RateSubmitResponse(BaseModel):
    status: str
    remaining: int


# --- Analytics Schemas ---

class AnalyticsSummary(BaseModel):
    total_prompts: int
    total_generated: int
    total_scored: int
    total_rated: int
    avg_clip_score: float | None = None
    avg_human_overall: float | None = None
    avg_clip_by_category: dict[str, float] = {}
    avg_human_by_category: dict[str, float] = {}
    clip_human_correlation: float | None = None


class CorrelationResponse(BaseModel):
    scatter_data: list[dict]
    pearson_r: float | None = None
    agreement_rate: float | None = None
    disagreement_examples: list[dict] = []


# --- Health ---

class HealthResponse(BaseModel):
    status: str
    version: str
