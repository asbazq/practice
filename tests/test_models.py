import pytest
from pydantic import ValidationError

from main import IPAPIResponse, OpenMeteoResponse, RestCountryModel


# Open-Meteo 응답이 모델 스키마에 맞는지 검증한다.
def test_open_meteo_validation_success():
    payload = {
        "hourly": {
            "time": ["2026-07-15T00:00", "2026-07-15T01:00"],
            "temperature_2m": [25.0, 24.5],
            "precipitation_probability": [10, 0],
        }
    }

    result = OpenMeteoResponse.model_validate(payload)
    assert result.hourly.time[0] == "2026-07-15T00:00"
    assert result.hourly.temperature_2m == [25.0, 24.5]
    assert result.hourly.precipitation_probability == [10, 0]


# 시간/온도 길이 불일치가 ValidationError로 처리되는지 확인한다.
def test_open_meteo_validation_length_mismatch():
    payload = {
        "hourly": {
            "time": ["2026-07-15T00:00"],
            "temperature_2m": [25.0, 24.5],
            "precipitation_probability": [10, 0],
        }
    }

    with pytest.raises(ValidationError):
        OpenMeteoResponse.model_validate(payload)


# countries.dev API 페이로드가 RestCountryModel에 맞게 검증되는지 테스트한다.
def test_rest_country_validation_success():
    payload = {
        "name": "Korea (Republic of)",
        "alpha2Code": "KR",
        "alpha3Code": "KOR",
        "region": "Asia",
        "subregion": "Eastern Asia",
        "capital": "Seoul",
        "population": 51780579,
        "languages": [
            {"bcp47": "ko", "iso639_1": "ko", "iso639_2b": "kor", "name": "Korean"}
        ],
        "currencies": [{"code": "KRW", "name": "South Korean won", "symbol": "₩"}],
    }

    result = RestCountryModel.model_validate(payload)
    assert result.alpha2Code == "KR"
    assert result.population == 51780579


# IP-API 응답이 IPAPIResponse 모델 스키마를 만족하는지 검증한다.
def test_ip_api_validation_success():
    payload = {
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

    result = IPAPIResponse.model_validate(payload)
    assert result.query == "8.8.8.8"
    assert result.status == "success"
