"""Tests for human rating endpoints."""

import pytest


@pytest.mark.asyncio
async def test_rate_form(client, seed_data):
    """GET /rate serves the rating form HTML."""
    resp = await client.get("/rate")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    assert "A cat sitting on a chair" in resp.text
    assert "Rating" in resp.text


@pytest.mark.asyncio
async def test_submit_rating(client, seed_data):
    """POST /rate saves a rating and returns remaining count."""
    gen_id = str(seed_data["generation"].id)
    resp = await client.post("/rate", json={
        "generation_id": gen_id,
        "visual_quality": 4,
        "prompt_faithfulness": 3,
        "naturalness": 4,
        "has_artifacts": False,
        "overall": 4,
        "reviewer_id": "test",
    })
    assert resp.status_code == 200
    data = resp.json()
    assert data["status"] == "saved"
    assert data["remaining"] == 0  # only 1 generation, now rated


@pytest.mark.asyncio
async def test_rate_complete_after_all_rated(client, seed_data):
    """GET /rate shows complete page after all images are rated."""
    gen_id = str(seed_data["generation"].id)

    # Rate the only image
    await client.post("/rate", json={
        "generation_id": gen_id,
        "visual_quality": 3,
        "prompt_faithfulness": 3,
        "naturalness": 3,
        "has_artifacts": False,
        "overall": 3,
        "reviewer_id": "test",
    })

    # Now GET /rate should show complete
    resp = await client.get("/rate")
    assert resp.status_code == 200
    assert "All Done" in resp.text


@pytest.mark.asyncio
async def test_analytics(client, seed_data):
    """GET /analytics returns summary stats."""
    resp = await client.get("/analytics")
    assert resp.status_code == 200
    data = resp.json()
    assert data["total_prompts"] >= 1
    assert data["total_generated"] >= 1
