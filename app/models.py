"""SQLAlchemy 2.0 async models for the evaluation pipeline."""

import uuid
from datetime import datetime

from sqlalchemy import Boolean, CheckConstraint, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship
from sqlalchemy.sql import func


class Base(DeclarativeBase):
    pass


class Prompt(Base):
    """A text prompt used for image generation."""

    __tablename__ = "prompts"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    text: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[str | None] = mapped_column(String(50))
    difficulty: Mapped[str | None] = mapped_column(String(20))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    generations: Mapped[list["Generation"]] = relationship(back_populates="prompt")


class Generation(Base):
    """A generated image from a prompt."""

    __tablename__ = "generations"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    prompt_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("prompts.id"), nullable=False)
    image_path: Mapped[str] = mapped_column(Text, nullable=False)
    model_name: Mapped[str | None] = mapped_column(String(100))
    seed: Mapped[int | None] = mapped_column(Integer)
    inference_ms: Mapped[int | None] = mapped_column(Integer)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    prompt: Mapped["Prompt"] = relationship(back_populates="generations")
    scores: Mapped[list["AutomatedScore"]] = relationship(back_populates="generation")
    ratings: Mapped[list["HumanRating"]] = relationship(back_populates="generation")


class AutomatedScore(Base):
    """An automated evaluation score (e.g., CLIP) for a generation."""

    __tablename__ = "automated_scores"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    generation_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("generations.id"), nullable=False)
    metric_name: Mapped[str] = mapped_column(String(50), nullable=False)
    score: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    generation: Mapped["Generation"] = relationship(back_populates="scores")


class HumanRating(Base):
    """A human evaluation rating for a generation."""

    __tablename__ = "human_ratings"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    generation_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("generations.id"), nullable=False)
    visual_quality: Mapped[int] = mapped_column(Integer, CheckConstraint("visual_quality BETWEEN 1 AND 5"))
    prompt_faithfulness: Mapped[int] = mapped_column(Integer, CheckConstraint("prompt_faithfulness BETWEEN 1 AND 5"))
    naturalness: Mapped[int] = mapped_column(Integer, CheckConstraint("naturalness BETWEEN 1 AND 5"))
    has_artifacts: Mapped[bool] = mapped_column(Boolean, nullable=False)
    overall: Mapped[int] = mapped_column(Integer, CheckConstraint("overall BETWEEN 1 AND 5"))
    reviewer_id: Mapped[str | None] = mapped_column(String(50))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())

    generation: Mapped["Generation"] = relationship(back_populates="ratings")
