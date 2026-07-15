import asyncio
from pathlib import Path

import httpx
import pytest
import main
from main import (
    APIRequestError,
    OPEN_METEO_URL,
    IP_API_URL,
    PayloadValidationError,
    RESTCOUNTRIES_URL,
    StorageError,
    build_dataframes,
    fetch_all,
    fetch_json,
    save_dataframe,
)


# Open-Meteo URL 상수가 올바르게 구성되어 있는지 확인한다.
def test_fetch_json_open_meteo_returns_dict():
    assert OPEN_METEO_URL.startswith("https://api.open-meteo.com")


# build_dataframes()가 예상 컬럼 이름과 구조를 가진 DataFrame을 생성하는지 검증한다.
def test_build_dataframes_structure():
    sample_open_meteo = {
        "hourly": {
            "time": ["2026-07-15T00:00", "2026-07-15T01:00"],
            "temperature_2m": [25.0, 24.5],
            "precipitation_probability": [10, 0],
        }
    }
    sample_rest_country = {
        "name": "Korea (Republic of)",
        "alpha2Code": "KR",
        "alpha3Code": "KOR",
        "region": "Asia",
        "subregion": "Eastern Asia",
        "capital": "Seoul",
        "population": 51780579,
        "languages": [{"name": "Korean"}],
        "currencies": [{"code": "KRW", "name": "South Korean won", "symbol": "₩"}],
    }
    sample_ip = {
        "status": "success",
        "query": "8.8.8.8",
        "country": "United States",
        "countryCode": "US",
        "regionName": "California",
        "city": "Mountain View",
        "lat": 37.386,
        "lon": -122.0838,
        "timezone": "America/Los_Angeles",
        "isp": "Google LLC",
    }

    from main import OpenMeteoResponse, RestCountryModel, IPAPIResponse

    open_meteo = OpenMeteoResponse.model_validate(sample_open_meteo)
    rest_country = RestCountryModel.model_validate(sample_rest_country)
    ip_api = IPAPIResponse.model_validate(sample_ip)
    df_weather, df_country, df_ip = build_dataframes(open_meteo, rest_country, ip_api)

    assert list(df_weather.columns) == ["time", "temperature_2m", "precipitation_probability"]
    assert list(df_country.columns) == ["name_common", "cca2", "cca3", "region", "subregion", "capital", "population", "languages", "currencies"]
    assert list(df_ip.columns) == ["query", "country", "countryCode", "regionName", "city", "lat", "lon", "timezone", "isp"]


# save_dataframe()가 Parquet과 CSV 파일을 올바르게 생성하는지 테스트한다.
def test_save_dataframe_writes_parquet_and_csv(tmp_path: Path):
    import pandas as pd

    monkeypatch_output = tmp_path
    df = pd.DataFrame({"a": [1, 2, 3]})

    from main import OUTPUT_DIR as original_output_dir

    try:
        import main as main_module
        main_module.OUTPUT_DIR = monkeypatch_output

        parquet_path = save_dataframe(df, "test_parquet", format="parquet")
        csv_path = save_dataframe(df, "test_csv", format="csv")

        assert parquet_path.exists()
        assert parquet_path.suffix == ".parquet"
        assert csv_path.exists()
        assert csv_path.suffix == ".csv"
    finally:
        main_module.OUTPUT_DIR = original_output_dir


# measure_io_performance()가 읽기 및 쓰기 시간 메트릭을 반환하고 파일을 생성하는지 확인한다.
def test_measure_io_performance_returns_metrics(tmp_path: Path):
    import pandas as pd

    df = pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "z"]})
    import main as main_module

    original_output_dir = main_module.OUTPUT_DIR
    try:
        main_module.OUTPUT_DIR = tmp_path
        metrics = main_module.measure_io_performance(df, "performance_test")

        assert set(metrics.keys()) == {"parquet_write", "csv_write", "parquet_read", "csv_read"}
        assert all(isinstance(value, float) for value in metrics.values())
        assert all(value >= 0 for value in metrics.values())
        assert (tmp_path / "performance_test.parquet").exists()
        assert (tmp_path / "performance_test.csv").exists()
    finally:
        main_module.OUTPUT_DIR = original_output_dir


# Pydantic 모델에서 생성된 DataFrame이 기대한 shape과 필드를 가지는지 확인한다.
def test_build_dataframes_from_valid_models():
    sample_open_meteo = {
        "hourly": {
            "time": ["2026-07-15T00:00", "2026-07-15T01:00"],
            "temperature_2m": [25.0, 24.5],
            "precipitation_probability": [10, 0],
        }
    }
    sample_rest_country = {
        "name": "Korea (Republic of)",
        "alpha2Code": "KR",
        "alpha3Code": "KOR",
        "region": "Asia",
        "subregion": "Eastern Asia",
        "capital": "Seoul",
        "population": 51780579,
        "languages": [{"name": "Korean"}],
        "currencies": [{"code": "KRW", "name": "South Korean won", "symbol": "₩"}],
    }
    sample_ip = {
        "status": "success",
        "query": "8.8.8.8",
        "country": "United States",
        "countryCode": "US",
        "regionName": "California",
        "city": "Mountain View",
        "lat": 37.386,
        "lon": -122.0838,
        "timezone": "America/Los_Angeles",
        "isp": "Google LLC",
    }

    from main import OpenMeteoResponse, RestCountryModel, IPAPIResponse

    open_meteo = OpenMeteoResponse.model_validate(sample_open_meteo)
    rest_country = RestCountryModel.model_validate(sample_rest_country)
    ip_api = IPAPIResponse.model_validate(sample_ip)
    df_weather, df_country, df_ip = build_dataframes(open_meteo, rest_country, ip_api)

    assert df_weather.shape == (2, 3)
    assert df_country.iloc[0]["cca2"] == "KR"
    assert df_ip.iloc[0]["query"] == "8.8.8.8"


# fetch_all()가 내부 fetch_json 호출을 통해 세 API를 모두 처리하고 올바른 모델을 반환하는지 테스트한다.
def test_fetch_all_with_mocked_responses(monkeypatch):
    sample_open_meteo = {
        "hourly": {
            "time": ["2026-07-15T00:00", "2026-07-15T01:00"],
            "temperature_2m": [25.0, 24.5],
            "precipitation_probability": [10, 0],
        }
    }
    sample_rest_country = {
        "name": "Korea (Republic of)",
        "alpha2Code": "KR",
        "alpha3Code": "KOR",
        "region": "Asia",
        "subregion": "Eastern Asia",
        "capital": "Seoul",
        "population": 51780579,
        "languages": [{"name": "Korean"}],
        "currencies": [{"code": "KRW", "name": "South Korean won", "symbol": "₩"}],
    }
    sample_ip = {
        "status": "success",
        "query": "8.8.8.8",
        "country": "United States",
        "countryCode": "US",
        "regionName": "California",
        "city": "Mountain View",
        "lat": 37.386,
        "lon": -122.0838,
        "timezone": "America/Los_Angeles",
        "isp": "Google LLC",
    }

    async def fake_fetch_json(url, client):
        if url == OPEN_METEO_URL:
            return sample_open_meteo
        if url == RESTCOUNTRIES_URL:
            return sample_rest_country
        if url == IP_API_URL:
            return sample_ip
        raise ValueError("Unexpected URL")

    monkeypatch.setattr(main, "fetch_json", fake_fetch_json)

    open_meteo, rest_country, ip_api = asyncio.run(fetch_all())

    assert open_meteo.hourly.time == ["2026-07-15T00:00", "2026-07-15T01:00"]
    assert rest_country.alpha2Code == "KR"
    assert ip_api.status == "success"


def test_fetch_json_wraps_http_status_error():
    async def run():
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(503, request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(APIRequestError, match="HTTP 503"):
                await fetch_json("https://example.com/api", client)

    asyncio.run(run())


def test_fetch_json_rejects_non_object_json():
    async def run():
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, json=[1, 2, 3], request=request)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(APIRequestError, match="최상위 값"):
                await fetch_json("https://example.com/api", client)

    asyncio.run(run())


def test_fetch_all_wraps_payload_validation_error(monkeypatch):
    async def fake_fetch_json(url, client):
        return {}

    monkeypatch.setattr(main, "fetch_json", fake_fetch_json)

    with pytest.raises(PayloadValidationError, match="Open-Meteo"):
        asyncio.run(fetch_all())


def test_save_dataframe_wraps_file_error(tmp_path: Path):
    import pandas as pd

    original_output_dir = main.OUTPUT_DIR
    main.OUTPUT_DIR = tmp_path / "not-a-directory"
    main.OUTPUT_DIR.write_text("file")
    try:
        with pytest.raises(StorageError, match="저장하지 못했습니다"):
            save_dataframe(pd.DataFrame({"a": [1]}), "result", format="csv")
    finally:
        main.OUTPUT_DIR = original_output_dir
