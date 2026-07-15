from pathlib import Path

from main import BreweryRecord, save_records_to_parquet, validate_brewery_records


def test_validate_brewery_records_accepts_valid_payload():
    payload = [
        {
            "id": "123",
            "name": "Example Brewery",
            "brewery_type": "micro",
            "city": "Seoul",
            "state": "Seoul",
            "country": "South Korea",
            "postal_code": "12345",
            "website_url": "https://example.com",
        }
    ]

    valid_records, errors = validate_brewery_records(payload)
    assert len(valid_records) == 1
    assert valid_records[0].id == "123"
    assert errors == []


def test_validate_brewery_records_filters_invalid_payload():
    payload = [
        {
            "id": "123",
            "name": "Example Brewery",
            "brewery_type": "micro",
            "city": "Seoul",
            "state": "Seoul",
            "country": "",
            "postal_code": "12345",
            "website_url": "https://example.com",
        }
    ]

    valid_records, errors = validate_brewery_records(payload)
    assert valid_records == []
    assert errors


def test_save_records_to_parquet_writes_file(tmp_path: Path):
    record = BreweryRecord(
        id="123",
        name="Example Brewery",
        brewery_type="micro",
        city="Seoul",
        state="Seoul",
        country="South Korea",
        postal_code="12345",
        website_url="https://example.com",
    )

    path = tmp_path / "breweries.parquet"
    save_records_to_parquet([record], path)

    assert path.exists()
    df = path.read_bytes()
    assert df
