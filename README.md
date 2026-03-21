# GenAI Model Evaluation Pipeline

An end-to-end pipeline that generates images from text prompts using Stable Diffusion XL, evaluates them with both automated CLIP scoring and structured human ratings, logs everything to Weights & Biases, validates data quality with Great Expectations, and exposes the system through a FastAPI service — all containerized with Docker.

## The Problem

Automated metrics like CLIP score capture semantic similarity between images and prompts, but they miss subtle quality issues that humans catch instantly — weird hands, unnatural lighting, text artifacts, spatial relationship errors. Companies like Google, Meta, and OpenAI need evaluation systems that combine automated metrics with structured human review. This project demonstrates that capability.

## Architecture

```
[Prompt Dataset CSV]
       |
       v
[Great Expectations] --> validates prompts
       |
       v
[PostgreSQL] <-- stores prompts, generations, scores, ratings
       |
       v
[FastAPI Server]
  |         |          |            |
  v         v          v            v
POST      POST       GET/POST     GET
/generate  /evaluate  /rate        /analytics
  |         |          |            |
  v         v          v            v
[HuggingFace] [CLIP]  [HTML Form]  [JSON stats]
  |         |          |            |
  +----+----+----+-----+            |
       |                            |
       v                            |
[Weights & Biases] <----------------+
  (images, scores, ratings, dashboards)
```

### Technologies

| Tool | Purpose |
|------|---------|
| Python 3.11 | Core language |
| FastAPI | Backend API framework |
| SQLAlchemy 2.0 (async) | Database ORM with asyncpg |
| PostgreSQL 15 | Relational database |
| Hugging Face Inference API | Image generation (SDXL) |
| OpenCLIP (ViT-B-32) | Automated CLIP scoring (local CPU) |
| Weights & Biases | Experiment tracking and dashboards |
| Great Expectations | Data validation |
| Docker & docker-compose | Containerization |

## W&B Report

[View the full Weights & Biases report](https://api.wandb.ai/links/cartier2ez-university-of-san-francisco/z3lfgdbf)

## Key Findings

- **Average CLIP score**: 0.356 (range: 0.305–0.399)
- **Average human overall rating**: 2.13 / 5
- **Pearson correlation (CLIP vs human)**: r = 0.42 (moderate)
- **Agreement rate**: 6.7% — CLIP rated nearly all images as "good" (>0.25), while humans rated most as poor
- **Top disagreement**: "A desert oasis with date palms and a small waterfall" — CLIP score 0.391 (2nd highest), human rating 1/5

### What this tells us

CLIP measures semantic similarity — whether the image conceptually matches the prompt. But it misses visual quality issues like artifacts, unnatural compositions, and rendering errors that humans immediately notice. This is why companies still need human evaluation pipelines alongside automated metrics.

### Category breakdown

| Category | Avg CLIP Score | Avg Human Rating |
|----------|---------------|-----------------|
| Portrait | 0.360 | 2.33 |
| Landscape | 0.351 | 1.83 |

Portraits scored slightly higher on both metrics. Landscapes had the biggest CLIP-human gap, suggesting CLIP handles scenic descriptions well semantically but the generated images had more noticeable quality issues.

## Setup & Run

### Prerequisites
- Docker Desktop installed
- Hugging Face API token ([get one free](https://huggingface.co/settings/tokens))
- Weights & Biases API key ([get one free](https://wandb.ai/authorize)) *(optional)*

### Quick start

```bash
# Clone the repo
git clone https://github.com/cartier2ez/genai-eval-pipeline.git
cd genai-eval-pipeline

# Set up environment variables
cp .env.example .env
# Edit .env with your HF_API_TOKEN and WANDB_API_KEY

# Start everything
docker compose up --build

# In another terminal:
# Seed the prompt database
docker compose exec api python scripts/seed_prompts.py

# Validate the prompt dataset
docker compose exec api python -m app.validation.expectations

# Generate images (use --limit to control batch size)
docker compose exec api python scripts/run_batch.py --limit 10

# Run CLIP scoring on all generated images
curl -X POST http://localhost:8000/evaluate/batch

# Rate images manually
# Open http://localhost:8000/rate in your browser

# View analytics
curl http://localhost:8000/analytics | python -m json.tool
curl http://localhost:8000/analytics/correlation | python -m json.tool
```

### API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | /health | Health check |
| GET | /prompts | List prompts with pagination |
| POST | /generate | Generate image from a prompt_id |
| POST | /generate/batch | Generate images for all unprocessed prompts |
| POST | /evaluate/batch | Run CLIP scoring on all unscored images |
| POST | /evaluate/{id} | Run CLIP scoring on a single generation |
| GET | /rate | Human rating form (HTML) |
| POST | /rate | Submit a human rating |
| GET | /analytics | Summary stats and correlation |
| GET | /analytics/correlation | CLIP vs human scatter data and disagreements |
| GET | /docs | Swagger UI |

## What I'd Do With More Time

- **Multi-model comparison** — evaluate SDXL vs FLUX vs DALL-E 3 on the same prompts
- **Inter-rater reliability** — have multiple raters evaluate the same images, compute Cohen's Kappa
- **More evaluation axes** — identity preservation, text rendering quality, spatial reasoning accuracy
- **Active learning** — route the most uncertain or lowest-scoring images to human review first
- **LLM-generated evaluation summaries** — use GPT-4V or Claude to provide natural language critiques of each image

## Tech Stack

| Tool | Version | Purpose |
|------|---------|---------|
| Python | 3.11+ | Core language |
| FastAPI | 0.104.1 | Backend API |
| SQLAlchemy | 2.0.23 | Async ORM |
| asyncpg | 0.29.0 | Postgres driver |
| PostgreSQL | 15 | Database |
| open-clip-torch | 2.24.0 | CLIP scoring |
| wandb | 0.16.1 | Experiment tracking |
| great-expectations | 1.x | Data validation |
| Docker | latest | Containerization |

## License

MIT
