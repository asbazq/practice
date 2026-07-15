# 작성자: 장정훈
# 작성 목적: Open-Meteo, countries.dev, ip-api 데이터를 비동기 수집하고 검증하여 CSV/Parquet으로 저장하며 I/O 성능을 비교하기 위함
# 작성일: 2026-07-15
# 코드 설명: Open-Meteo, countries.dev, ip-api 3개 공공 API를 동시에 호출하고 Pydantic으로 응답을 검증한 뒤
#           pandas DataFrame으로 변환하여 Parquet/CSV로 저장하고 읽기/쓰기 시간을 측정한다.
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError, field_validator

# 결과 저장용 디렉터리
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "output"
OUTPUT_DIR.mkdir(exist_ok=True)

# 요청할 공공 API 엔드포인트
OPEN_METEO_URL = (
    "https://api.open-meteo.com/v1/forecast?"
    "latitude=37.5665&longitude=126.9780&hourly=temperature_2m,precipitation_probability&"
    "forecast_days=3&timezone=Asia/Seoul"
)
RESTCOUNTRIES_URL = "https://countries.dev/alpha/KR"
IP_API_URL = "http://ip-api.com/json/8.8.8.8"


class PipelineError(Exception):
    """데이터 수집 파이프라인에서 복구할 수 없는 오류."""


class APIRequestError(PipelineError):
    """API 요청 또는 JSON 응답 처리 오류."""


class PayloadValidationError(PipelineError):
    """API 응답 데이터 검증 오류."""


class StorageError(PipelineError):
    """결과 파일 읽기/쓰기 오류."""


class OpenMeteoHourlyData(BaseModel):
    """Open-Meteo API의 hourly 데이터 구조를 검증하는 모델."""

    time: list[str]
    temperature_2m: list[float]
    precipitation_probability: list[int]

    model_config = ConfigDict(extra="forbid")

    @field_validator("time", "temperature_2m", "precipitation_probability")
    @classmethod
    def _non_empty(cls, value: list):
        if not value:
            raise ValueError("hourly 배열은 비어 있으면 안 됩니다.")
        return value

    @field_validator("precipitation_probability")
    @classmethod
    def _validate_precipitation_range(cls, values: list[int]):
        for value in values:
            if not (0 <= value <= 100):
                raise ValueError("precipitation_probability는 0~100 사이여야 합니다.")
        return values

    @field_validator("temperature_2m")
    @classmethod
    def _validate_temperature_range(cls, values: list[float]):
        for value in values:
            if not (-100.0 <= value <= 100.0):
                raise ValueError("temperature_2m는 현실적인 범위여야 합니다.")
        return values

    @field_validator("temperature_2m", mode="after")
    @classmethod
    def _validate_lengths(cls, value: list[float], info):
        if len(value) != len(info.data["time"]):
            raise ValueError("time과 temperature_2m 길이가 일치해야 합니다.")
        return value

    @field_validator("precipitation_probability", mode="after")
    @classmethod
    def _validate_lengths_precip(cls, value: list[int], info):
        if len(value) != len(info.data["time"]):
            raise ValueError("time과 precipitation_probability 길이가 일치해야 합니다.")
        return value


class OpenMeteoResponse(BaseModel):
    """Open-Meteo API 응답 최상위 모델."""

    hourly: OpenMeteoHourlyData

    model_config = ConfigDict(extra="ignore")


class RestCountryModel(BaseModel):
    """countries.dev API의 국가 정보 모델."""

    name: str
    alpha2Code: str
    alpha3Code: str
    region: str
    subregion: str | None = None
    capital: str | None = None
    population: int
    languages: list[dict[str, object]] | None = None
    currencies: list[dict[str, object]] | None = None

    model_config = ConfigDict(extra="ignore")

    @field_validator("population")
    @classmethod
    def _positive_population(cls, value: int):
        if value < 0:
            raise ValueError("population은 0 이상이어야 합니다.")
        return value


class IPAPIResponse(BaseModel):
    """IP 기반 지역 정보 API 모델."""

    status: str
    query: str
    country: str
    countryCode: str
    regionName: str
    city: str
    lat: float
    lon: float
    timezone: str
    isp: str

    model_config = ConfigDict(extra="ignore")

    @field_validator("status")
    @classmethod
    def _status_ok(cls, value: str):
        if value != "success":
            raise ValueError("IP API 응답 status는 success여야 합니다.")
        return value


# 지정된 URL을 비동기 HTTP로 호출하여 JSON 응답을 반환한다.
async def fetch_json(url: str, client: httpx.AsyncClient) -> dict[str, Any]:
    """단일 URL을 호출하여 JSON 응답을 반환한다."""
    try:
        response = await client.get(url, follow_redirects=True)
        response.raise_for_status()
        payload = response.json()
    except httpx.TimeoutException as exc:
        raise APIRequestError(f"API 요청 시간이 초과되었습니다: {url}") from exc
    except httpx.HTTPStatusError as exc:
        raise APIRequestError(
            f"API가 HTTP {exc.response.status_code} 오류를 반환했습니다: {url}"
        ) from exc
    except httpx.RequestError as exc:
        raise APIRequestError(f"API에 연결할 수 없습니다: {url} ({exc})") from exc
    except (json.JSONDecodeError, ValueError) as exc:
        raise APIRequestError(f"API 응답이 올바른 JSON이 아닙니다: {url}") from exc

    if not isinstance(payload, dict):
        raise APIRequestError(f"API JSON 최상위 값이 객체가 아닙니다: {url}")
    return payload


# Open-Meteo, RestCountries, IP-API 데이터를 동시에 요청하고 각각을 Pydantic 모델로 검증한다.
async def fetch_all() -> tuple[OpenMeteoResponse, RestCountryModel, IPAPIResponse]:
    """세 API를 동시에 비동기 수집하고 모델 검증을 수행한다."""
    async with httpx.AsyncClient(timeout=10.0) as client:
        tasks = [
            fetch_json(OPEN_METEO_URL, client),
            fetch_json(RESTCOUNTRIES_URL, client),
            fetch_json(IP_API_URL, client),
        ]
        open_meteo_raw, restcountries_raw, ip_api_raw = await asyncio.gather(*tasks)

    validated: list[BaseModel] = []
    for api_name, model, payload in (
        ("Open-Meteo", OpenMeteoResponse, open_meteo_raw),
        ("RestCountries", RestCountryModel, restcountries_raw),
        ("IP-API", IPAPIResponse, ip_api_raw),
    ):
        try:
            validated.append(model.model_validate(payload))
        except ValidationError as exc:
            raise PayloadValidationError(
                f"{api_name} 응답 검증에 실패했습니다: {exc}"
            ) from exc

    open_meteo, rest_country, ip_api = validated

    return open_meteo, rest_country, ip_api


# 검증된 Pydantic 모델을 pandas DataFrame으로 변환하여 후속 저장/분석에 사용한다.
def build_dataframes(
    open_meteo: OpenMeteoResponse,
    rest_country: RestCountryModel,
    ip_api: IPAPIResponse,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """검증된 데이터를 pandas DataFrame으로 변환한다."""
    hourly = open_meteo.hourly
    df_weather = pd.DataFrame(
        {
            "time": hourly.time,
            "temperature_2m": hourly.temperature_2m,
            "precipitation_probability": hourly.precipitation_probability,
        }
    )

    df_country = pd.DataFrame(
        [
            {
                "name_common": rest_country.name,
                "cca2": rest_country.alpha2Code,
                "cca3": rest_country.alpha3Code,
                "region": rest_country.region,
                "subregion": rest_country.subregion,
                "capital": rest_country.capital,
                "population": rest_country.population,
                "languages": ", ".join(
                    lang.get("name", "") for lang in (rest_country.languages or []) if lang.get("name")
                ) or None,
                "currencies": ", ".join(
                    f"{cur.get('code', '')}:{cur.get('name', '')}"
                    for cur in (rest_country.currencies or [])
                    if cur.get("code") and cur.get("name")
                ),
            }
        ]
    )

    df_ip = pd.DataFrame(
        [
            {
                "query": ip_api.query,
                "country": ip_api.country,
                "countryCode": ip_api.countryCode,
                "regionName": ip_api.regionName,
                "city": ip_api.city,
                "lat": ip_api.lat,
                "lon": ip_api.lon,
                "timezone": ip_api.timezone,
                "isp": ip_api.isp,
            }
        ]
    )
    return df_weather, df_country, df_ip


# DataFrame을 Parquet 또는 CSV 형식으로 디스크에 저장한다.
def save_dataframe(df: pd.DataFrame, name: str, format: str = "parquet") -> Path:
    """DataFrame을 Parquet 또는 CSV 파일로 저장한다."""
    if format not in {"parquet", "csv"}:
        raise ValueError("지원하지 않는 형식입니다. 'parquet' 또는 'csv'를 사용하세요.")

    path = OUTPUT_DIR / f"{name}.{format}"
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        if format == "parquet":
            df.to_parquet(path, index=False)
        else:
            df.to_csv(path, index=False)
    except (OSError, ImportError, ValueError) as exc:
        raise StorageError(f"파일을 저장하지 못했습니다: {path} ({exc})") from exc

    return path


# CSV와 Parquet 저장/로드 성능을 측정하기 위한 유틸리티 함수.
def measure_io_performance(df: pd.DataFrame, name: str) -> dict[str, float]:
    """CSV와 Parquet의 쓰기/읽기 시간을 측정하고 비교한다."""
    parquet_path = OUTPUT_DIR / f"{name}.parquet"
    csv_path = OUTPUT_DIR / f"{name}.csv"

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        start = time.perf_counter()
        df.to_parquet(parquet_path, index=False)
        parquet_write = time.perf_counter() - start

        start = time.perf_counter()
        df.to_csv(csv_path, index=False)
        csv_write = time.perf_counter() - start

        start = time.perf_counter()
        pd.read_parquet(parquet_path)
        parquet_read = time.perf_counter() - start

        start = time.perf_counter()
        pd.read_csv(csv_path)
        csv_read = time.perf_counter() - start
    except (OSError, ImportError, ValueError) as exc:
        raise StorageError(f"I/O 성능 측정에 실패했습니다: {name} ({exc})") from exc

    return {
        "parquet_write": parquet_write,
        "csv_write": csv_write,
        "parquet_read": parquet_read,
        "csv_read": csv_read,
    }


# 전체 파이프라인을 실행하고 각 데이터셋의 저장 및 읽기 성능을 출력한다.
async def main() -> None:
    """전체 API 수집-검증-저장 파이프라인을 실행한다."""
    open_meteo, rest_country, ip_api = await fetch_all()
    open_meteo_df, rest_country_df, ip_api_df = build_dataframes(open_meteo, rest_country, ip_api)

    for name, df in [
        ("open_meteo", open_meteo_df),
        ("rest_countries", rest_country_df),
        ("ip_api", ip_api_df),
    ]:
        metrics = measure_io_performance(df, name)
        print(
            f"{name}: parquet write={metrics['parquet_write']:.6f}s, csv write={metrics['csv_write']:.6f}s, "
            f"parquet read={metrics['parquet_read']:.6f}s, csv read={metrics['csv_read']:.6f}s"
        )

    print("Open-Meteo, RestCountries, IP-API 데이터를 CSV 및 Parquet으로 저장하고 I/O 시간을 비교했습니다.")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except PipelineError as exc:
        print(f"오류: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    except KeyboardInterrupt:
        print("\n사용자가 실행을 중단했습니다.", file=sys.stderr)
        raise SystemExit(130) from None
