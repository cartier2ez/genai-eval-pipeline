"""Seed the database with prompts from data/prompts.csv."""

import asyncio
import csv
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import select

from app.database import async_session, create_tables
from app.models import Prompt


async def seed() -> None:
    """Read prompts.csv and insert into the database, skipping duplicates."""
    await create_tables()

    csv_path = Path(__file__).resolve().parent.parent / "data" / "prompts.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)

    async with async_session() as session:
        # Get existing prompt texts to skip duplicates
        result = await session.execute(select(Prompt.text))
        existing_texts = {row[0] for row in result.all()}

        inserted = 0
        skipped = 0
        for row in rows:
            text = row["text"].strip()
            if text in existing_texts:
                skipped += 1
                continue

            prompt = Prompt(
                text=text,
                category=row["category"].strip(),
                difficulty=row["difficulty"].strip(),
            )
            session.add(prompt)
            existing_texts.add(text)
            inserted += 1

        await session.commit()

    print(f"Inserted: {inserted}, Skipped (duplicates): {skipped}, Total in CSV: {len(rows)}")


if __name__ == "__main__":
    asyncio.run(seed())
