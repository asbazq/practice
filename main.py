from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

BREWERY_API_URL = "https://api.openbrewerydb.org/breweries"
PAGE_SIZE = 20
FETCH_PAGES = 3

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


class BreweryRecord(BaseModel):
    id: str
    name: str
    brewery_type: str
    city: str
    state: str | None = None
    country: str
    postal_code: str | None = None
    website_url: str | None = None

    model_config = ConfigDict(extra="ignore")

    @field_validator("country")
    @classmethod
    def validate_country(cls, value: str) -> str:
        if not value:
            raise ValueError("country must not be empty")
        return value


async def fetch_brewery_page(
    page: int, client: httpx.AsyncClient
) -> list[dict[str, Any]]:
    response = await client.get(
        BREWERY_API_URL, params={"page": page, "per_page": PAGE_SIZE}
    )
    response.raise_for_status()
    return response.json()


async def fetch_all_brewery_pages(page_count: int = FETCH_PAGES) -> list[dict[str, Any]]:
    async with httpx.AsyncClient(timeout=10.0) as client:
        tasks = [fetch_brewery_page(page, client) for page in range(1, page_count + 1)]
        pages = await asyncio.gather(*tasks)
    return [record for page in pages for record in page]


def validate_brewery_records(
    raw_records: list[dict[str, Any]]
) -> tuple[list[BreweryRecord], list[str]]:
    valid_records: list[BreweryRecord] = []
    errors: list[str] = []

    for record in raw_records:
        try:
            brewery = BreweryRecord.model_validate(record)
            valid_records.append(brewery)
        except ValidationError as exc:
            errors.append(f"id={record.get('id', '<unknown>')} error={exc}")
    return valid_records, errors


def save_records_to_parquet(records: list[BreweryRecord], path: Path) -> None:
    df = pd.DataFrame([record.model_dump() for record in records])
    # Parquet is chosen over CSV because it preserves schema and compresses structured data efficiently.
    df.to_parquet(path, index=False)


async def main() -> None:
    raw_records = await fetch_all_brewery_pages()
    valid_records, errors = validate_brewery_records(raw_records)

    for error in errors:
        logger.warning(error)

    if not valid_records:
        raise RuntimeError("No valid brewery records were collected.")

    output_path = OUTPUT_DIR / "breweries.parquet"
    save_records_to_parquet(valid_records, output_path)
    logger.info("Saved %d validated brewery records to %s", len(valid_records), output_path)


if __name__ == "__main__":
    asyncio.run(main())
