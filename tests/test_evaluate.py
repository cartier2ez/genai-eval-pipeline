"""Tests for CLIP evaluation endpoints."""

import pytest


@pytest.mark.asyncio
async def test_evaluate_single(client, seed_data):
    """POST /evaluate/{id} scores a generation and returns the result."""
    gen_id = str(seed_data["generation"].id)
    resp = await client.post(f"/evaluate/{gen_id}")
    assert resp.status_code == 200
    data = resp.json()
    assert data["generation_id"] == gen_id
    assert data["metric_name"] == "clip_score"
    assert 0.0 <= data["score"] <= 1.0


@pytest.mark.asyncio
async def test_evaluate_not_found(client, seed_data):
    """POST /evaluate/{id} with invalid id returns 404."""
    resp = await client.post("/evaluate/00000000-0000-0000-0000-000000000000")
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_evaluate_batch(client, seed_data):
    """POST /evaluate/batch scores all unscored generations."""
    resp = await client.post("/evaluate/batch")
    assert resp.status_code == 200
    data = resp.json()
    assert data["scored"] == 1
    assert data["total"] == 1
    assert 0.0 <= data["avg_score"] <= 1.0
    assert data["min_score"] == data["max_score"]  # only 1 image
