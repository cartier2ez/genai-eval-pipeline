"""Tests for image generation endpoints."""

import pytest


@pytest.mark.asyncio
async def test_health(client):
    """Health endpoint returns 200 with status ok."""
    resp = await client.get("/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "ok"
    assert data["version"] == "0.1.0"


@pytest.mark.asyncio
async def test_generate_single(client, seed_data):
    """POST /generate creates a generation record."""
    prompt_id = str(seed_data["prompt"].id)
    resp = await client.post("/generate", json={"prompt_id": prompt_id})
    assert resp.status_code == 200
    data = resp.json()
    assert data["prompt_id"] == prompt_id
    assert data["model_name"] == "test-model"
    assert data["seed"] == 42
    assert data["inference_ms"] == 100


@pytest.mark.asyncio
async def test_generate_not_found(client, seed_data):
    """POST /generate with invalid prompt_id returns 404."""
    resp = await client.post(
        "/generate",
        json={"prompt_id": "00000000-0000-0000-0000-000000000000"},
    )
    assert resp.status_code == 404


@pytest.mark.asyncio
async def test_list_prompts(client, seed_data):
    """GET /prompts returns seeded prompts."""
    resp = await client.get("/prompts")
    assert resp.status_code == 200
    data = resp.json()
    assert len(data) >= 1
    assert data[0]["text"] == "A cat sitting on a chair"
