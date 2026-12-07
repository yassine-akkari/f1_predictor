"""Fixed-host Open-Meteo geocoding and daily weather cache."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
from datetime import date, datetime, timedelta, timezone
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    HistoricalCircuit,
    HistoricalRace,
    HistoricalRaceWeather,
    OpenMeteoDailyCache,
    OpenMeteoGeocodeCache,
)


GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
PREVIOUS_RUNS_URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
_REQUEST_TIMEOUT_SECONDS = 8
_MAX_RESPONSE_BYTES = 1_500_000
_GEOCODE_TTL = timedelta(days=30)
_FORECAST_TTL = timedelta(minutes=30)
_ARCHIVE_START = date(1940, 1, 1)
_FORECAST_DAYS = 16
_logger = logging.getLogger(__name__)

_FORECAST_DAILY_FIELDS = (
    "temperature_2m_min",
    "temperature_2m_max",
    "relative_humidity_2m_mean",
    "precipitation_sum",
    "wind_speed_10m_max",
    "weather_code",
)
_ARCHIVE_HOURLY_FIELDS = ("relative_humidity_2m", "wind_speed_10m")
_PREVIOUS_RUN_HOURLY_FIELDS = (
    "temperature_2m_previous_day1",
    "relative_humidity_2m_previous_day1",
    "precipitation_previous_day1",
    "wind_speed_10m_previous_day1",
    "weather_code_previous_day1",
)


class WeatherProviderError(RuntimeError):
    """An actionable Open-Meteo connection or response error."""


def normalize_event_name(value: str | None) -> str:
    """Normalize event/circuit names consistently for safe historical joins."""
    if not value:
        return ""
    parts = re.findall(r"[a-z0-9]+", value.casefold())
    return " ".join(parts)


def _normalize_query(value: str) -> str:
    normalized = " ".join(value.strip().split())
    if not 2 <= len(normalized) <= 100:
        raise ValueError("Location search must be between 2 and 100 characters.")
    if any(ord(character) < 32 for character in normalized):
        raise ValueError("Location search contains unsupported control characters.")
    return normalized


def _safe_number(value: Any, *, minimum: float, maximum: float) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number) or not minimum <= number <= maximum:
        return None
    return number


def _http_json(base_url: str, params: dict[str, Any]) -> dict[str, Any]:
    """Read bounded JSON from one of the module's fixed Open-Meteo hosts."""
    if base_url not in {GEOCODING_URL, FORECAST_URL, PREVIOUS_RUNS_URL, ARCHIVE_URL}:
        raise WeatherProviderError("Weather provider host is not allowed.")
    query = urlencode(params)
    request = Request(
        f"{base_url}?{query}",
        headers={"Accept": "application/json", "User-Agent": "F1-Strategy-Lab/0.1"},
    )
    try:
        with urlopen(request, timeout=_REQUEST_TIMEOUT_SECONDS) as response:
            payload = response.read(_MAX_RESPONSE_BYTES + 1)
    except HTTPError as error:
        _logger.info("Open-Meteo request returned HTTP %s", error.code)
        if error.code == 429:
            raise WeatherProviderError("Open-Meteo is rate limiting requests. Please wait and retry.") from error
        raise WeatherProviderError("Open-Meteo could not provide this weather request.") from error
    except (URLError, TimeoutError, OSError) as error:
        raise WeatherProviderError("Open-Meteo could not be reached from the API server.") from error

    if len(payload) > _MAX_RESPONSE_BYTES:
        raise WeatherProviderError("Open-Meteo returned more data than this request accepts.")
    try:
        decoded = json.loads(payload)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise WeatherProviderError("Open-Meteo returned an invalid response.") from error
    if not isinstance(decoded, dict):
        raise WeatherProviderError("Open-Meteo returned an unexpected response format.")
    if decoded.get("error"):
        reason = decoded.get("reason")
        raise WeatherProviderError(
            "Open-Meteo rejected the weather request."
            if not isinstance(reason, str)
            else f"Open-Meteo rejected the weather request: {reason[:180]}"
        )
    return decoded


def _geocode_key(query: str) -> str:
    return hashlib.sha256(query.casefold().encode("utf-8")).hexdigest()


def search_locations(db: Session, query: str) -> list[dict[str, Any]]:
    query = _normalize_query(query)
    key = _geocode_key(query)
    cached = db.get(OpenMeteoGeocodeCache, key)
    now = datetime.now(timezone.utc)
    if cached is not None and _aware_utc(cached.fetched_at) > now - _GEOCODE_TTL:
        try:
            results = json.loads(cached.results_json)
            return results if isinstance(results, list) else []
        except json.JSONDecodeError:
            pass

    payload = _http_json(
        GEOCODING_URL,
        {"name": query, "count": 8, "language": "en", "format": "json"},
    )
    normalized_results: list[dict[str, Any]] = []
    for row in payload.get("results", [])[:8]:
        if not isinstance(row, dict):
            continue
        latitude = _safe_number(row.get("latitude"), minimum=-90, maximum=90)
        longitude = _safe_number(row.get("longitude"), minimum=-180, maximum=180)
        name = row.get("name")
        if latitude is None or longitude is None or not isinstance(name, str):
            continue
        normalized_results.append(
            {
                "id": row.get("id"),
                "name": name[:120],
                "location": str(row.get("admin1") or "")[:120],
                "country": str(row.get("country") or "")[:100],
                "latitude": latitude,
                "longitude": longitude,
                "timezone": str(row.get("timezone") or "")[:80] or None,
            }
        )

    if cached is None:
        cached = OpenMeteoGeocodeCache(query_key=key, query=query)
        db.add(cached)
    cached.query = query
    cached.results_json = json.dumps(normalized_results, ensure_ascii=False)
    cached.fetched_at = now
    db.commit()
    return normalized_results


def _aware_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value.astimezone(timezone.utc)


def _cache_key(latitude: float, longitude: float, when: date, dataset_kind: str) -> str:
    material = f"{latitude:.4f}|{longitude:.4f}|{when.isoformat()}|{dataset_kind}"
    return hashlib.sha256(material.encode("ascii")).hexdigest()


def _from_cache(db: Session, key: str, dataset_kind: str) -> OpenMeteoDailyCache | None:
    cached = db.get(OpenMeteoDailyCache, key)
    if cached is None:
        return None
    age = datetime.now(timezone.utc) - _aware_utc(cached.fetched_at)
    if dataset_kind == "forecast_daily" and age > _FORECAST_TTL:
        return None
    if not cached.available and age > timedelta(minutes=15):
        return None
    return cached


def _daily_index(payload: dict[str, Any], when: date) -> tuple[dict[str, Any], int] | None:
    daily = payload.get("daily")
    if not isinstance(daily, dict) or not isinstance(daily.get("time"), list):
        return None
    try:
        index = daily["time"].index(when.isoformat())
    except ValueError:
        return None
    return daily, index


def _at(daily: dict[str, Any], key: str, index: int) -> Any:
    values = daily.get(key)
    return values[index] if isinstance(values, list) and index < len(values) else None


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _weather_code_severity(code: int) -> int:
    if code == 0:
        return 0
    if code in {1, 2, 3}:
        return 1
    if code in {45, 48}:
        return 2
    if code in {51, 53, 55, 56, 57}:
        return 3
    if code in {61, 63, 65, 66, 67, 80, 81, 82}:
        return 4
    if code in {71, 73, 75, 77, 85, 86}:
        return 5
    if code in {95, 96, 99}:
        return 6
    return 1


def _hourly_day_values(payload: dict[str, Any], when: date) -> dict[str, Any] | None:
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or not isinstance(hourly.get("time"), list):
        return None
    selected = [index for index, stamp in enumerate(hourly["time"]) if isinstance(stamp, str) and stamp[:10] == when.isoformat()]
    if not selected:
        return None

    def values(name: str) -> list[Any]:
        field = hourly.get(name)
        if not isinstance(field, list):
            return []
        return [field[index] for index in selected if index < len(field) and field[index] is not None]

    def floats(name: str) -> list[float]:
        return [number for value in values(name) if (number := _as_float(value)) is not None]

    temperatures = floats("temperature_2m_previous_day1")
    humidities = floats("relative_humidity_2m_previous_day1")
    rain_values = floats("precipitation_previous_day1")
    winds = floats("wind_speed_10m_previous_day1")
    code_values = [int(value) for value in values("weather_code_previous_day1") if str(value).lstrip("-").isdigit()]
    return {
        "temperature_2m_min_c": min(temperatures) if temperatures else None,
        "temperature_2m_max_c": max(temperatures) if temperatures else None,
        "relative_humidity_2m_mean_pct": sum(humidities) / len(humidities) if humidities else None,
        "precipitation_sum_mm": sum(rain_values) if rain_values else None,
        "wind_speed_10m_max_kmh": max(winds) if winds else None,
        "weather_code": max(code_values, key=_weather_code_severity) if code_values else None,
    }


def _previous_run_values(
    latitude: float, longitude: float, when: date, timezone_name: str | None
) -> dict[str, Any] | None:
    payload = _http_json(
        PREVIOUS_RUNS_URL,
        {
            "latitude": f"{latitude:.4f}",
            "longitude": f"{longitude:.4f}",
            "start_date": when.isoformat(),
            "end_date": when.isoformat(),
            "hourly": ",".join(_PREVIOUS_RUN_HOURLY_FIELDS),
            "models": "jma_gsm",
            "timezone": timezone_name or "auto",
            "timeformat": "iso8601",
        },
    )
    values = _hourly_day_values(payload, when)
    if values and any(value is not None for value in values.values()):
        return values
    return None


def _archive_values(latitude: float, longitude: float, when: date, timezone_name: str | None) -> dict[str, Any] | None:
    payload = _http_json(
        ARCHIVE_URL,
        {
            "latitude": f"{latitude:.4f}",
            "longitude": f"{longitude:.4f}",
            "start_date": when.isoformat(),
            "end_date": when.isoformat(),
            "daily": "temperature_2m_min,temperature_2m_max,precipitation_sum,weather_code",
            "hourly": ",".join(_ARCHIVE_HOURLY_FIELDS),
            "timezone": timezone_name or "auto",
            "timeformat": "iso8601",
        },
    )
    daily_result = _daily_index(payload, when)
    if daily_result is None:
        return None
    daily, index = daily_result
    hourly = payload.get("hourly") or {}
    humidity_values = [
        number
        for value in (hourly.get("relative_humidity_2m") or [])
        if (number := _as_float(value)) is not None
    ]
    wind_values = [
        number
        for value in (hourly.get("wind_speed_10m") or [])
        if (number := _as_float(value)) is not None
    ]
    code_value = _at(daily, "weather_code", index)
    try:
        code_value = int(code_value) if code_value is not None else None
    except (TypeError, ValueError):
        code_value = None
    return {
        "temperature_2m_min_c": _as_float(_at(daily, "temperature_2m_min", index)),
        "temperature_2m_max_c": _as_float(_at(daily, "temperature_2m_max", index)),
        "relative_humidity_2m_mean_pct": sum(humidity_values) / len(humidity_values) if humidity_values else None,
        "precipitation_sum_mm": _as_float(_at(daily, "precipitation_sum", index)),
        "wind_speed_10m_max_kmh": max(wind_values) if wind_values else None,
        "weather_code": code_value,
    }


def _forecast_values(
    latitude: float, longitude: float, when: date, timezone_name: str | None
) -> dict[str, Any] | None:
    payload = _http_json(
        FORECAST_URL,
        {
            "latitude": f"{latitude:.4f}",
            "longitude": f"{longitude:.4f}",
            "daily": ",".join(_FORECAST_DAILY_FIELDS),
            "forecast_days": _FORECAST_DAYS,
            "timezone": timezone_name or "auto",
            "temperature_unit": "celsius",
            "wind_speed_unit": "kmh",
            "precipitation_unit": "mm",
            "timeformat": "iso8601",
        },
    )
    daily_result = _daily_index(payload, when)
    if daily_result is None:
        return None
    daily, index = daily_result
    code_value = _at(daily, "weather_code", index)
    try:
        code_value = int(code_value) if code_value is not None else None
    except (TypeError, ValueError):
        code_value = None
    return {
        "temperature_2m_min_c": _as_float(_at(daily, "temperature_2m_min", index)),
        "temperature_2m_max_c": _as_float(_at(daily, "temperature_2m_max", index)),
        "relative_humidity_2m_mean_pct": _as_float(_at(daily, "relative_humidity_2m_mean", index)),
        "precipitation_sum_mm": _as_float(_at(daily, "precipitation_sum", index)),
        "wind_speed_10m_max_kmh": _as_float(_at(daily, "wind_speed_10m_max", index)),
        "weather_code": code_value,
    }


def _cache_weather(
    db: Session,
    *,
    latitude: float,
    longitude: float,
    when: date,
    dataset_kind: str,
    timezone_name: str | None,
    location_name: str | None,
    country: str | None,
    values: dict[str, Any] | None,
    source_name: str,
    classification: str,
    prediction_safe: bool,
) -> OpenMeteoDailyCache:
    key = _cache_key(latitude, longitude, when, dataset_kind)
    record = db.get(OpenMeteoDailyCache, key)
    now = datetime.now(timezone.utc)
    if record is None:
        record = OpenMeteoDailyCache(cache_key=key)
        db.add(record)
    record.latitude = latitude
    record.longitude = longitude
    record.date = when.isoformat()
    record.dataset_kind = dataset_kind
    record.timezone_name = timezone_name
    record.location_name = location_name
    record.country = country
    for field in (
        "temperature_2m_min_c",
        "temperature_2m_max_c",
        "relative_humidity_2m_mean_pct",
        "precipitation_sum_mm",
        "wind_speed_10m_max_kmh",
        "weather_code",
    ):
        setattr(record, field, (values or {}).get(field))
    record.source_name = source_name
    record.classification = classification
    record.available = bool(values and any(value is not None for value in values.values()))
    record.prediction_safe = prediction_safe and record.available
    record.fetched_at = now
    db.commit()
    db.refresh(record)
    return record


def _as_weather_dict(record: OpenMeteoDailyCache, *, cache_hit: bool = False) -> dict[str, Any]:
    return {
        "available": record.available,
        "date": record.date,
        "dataset_kind": record.dataset_kind,
        "source_name": record.source_name,
        "classification": record.classification,
        "prediction_safe": record.prediction_safe,
        "weather_code": record.weather_code,
        "temperature_2m_min_c": record.temperature_2m_min_c,
        "temperature_2m_max_c": record.temperature_2m_max_c,
        "relative_humidity_2m_mean_pct": record.relative_humidity_2m_mean_pct,
        "precipitation_sum_mm": record.precipitation_sum_mm,
        "wind_speed_10m_max_kmh": record.wind_speed_10m_max_kmh,
        "location": {
            "name": record.location_name,
            "country": record.country,
            "latitude": record.latitude,
            "longitude": record.longitude,
            "timezone": record.timezone_name,
        },
        "cache_hit": cache_hit,
    }


def get_daily_weather(
    db: Session,
    *,
    latitude: float,
    longitude: float,
    when: date,
    timezone_name: str | None = None,
    location_name: str | None = None,
    country: str | None = None,
) -> dict[str, Any]:
    latitude_value = _safe_number(latitude, minimum=-90, maximum=90)
    longitude_value = _safe_number(longitude, minimum=-180, maximum=180)
    if latitude_value is None or longitude_value is None:
        raise ValueError("Latitude or longitude is outside the valid range.")
    today = datetime.now(timezone.utc).date()
    if when < _ARCHIVE_START or when > today + timedelta(days=_FORECAST_DAYS - 1):
        raise ValueError(
            f"Weather dates must fall between {_ARCHIVE_START.isoformat()} and "
            f"{(today + timedelta(days=_FORECAST_DAYS - 1)).isoformat()}."
        )

    if when >= today:
        dataset_kind = "forecast_daily"
        cached = _from_cache(db, _cache_key(latitude_value, longitude_value, when, dataset_kind), dataset_kind)
        if cached is not None:
            return _as_weather_dict(cached, cache_hit=True)
        values = _forecast_values(latitude_value, longitude_value, when, timezone_name)
        if not values or not any(value is not None for value in values.values()):
            raise WeatherProviderError("A forecast is not available for the selected date and location.")
        record = _cache_weather(
            db,
            latitude=latitude_value,
            longitude=longitude_value,
            when=when,
            dataset_kind=dataset_kind,
            timezone_name=timezone_name,
            location_name=location_name,
            country=country,
            values=values,
            source_name="Open-Meteo Forecast API",
            classification="forecast",
            prediction_safe=True,
        )
        return _as_weather_dict(record)

    if when >= date(2018, 1, 1):
        dataset_kind = "previous_run_day1_jma_gsm"
        cached = _from_cache(db, _cache_key(latitude_value, longitude_value, when, dataset_kind), dataset_kind)
        if cached is not None and cached.available:
            return _as_weather_dict(cached, cache_hit=True)
        if cached is None:
            try:
                values = _previous_run_values(latitude_value, longitude_value, when, timezone_name)
            except WeatherProviderError:
                values = None
                _logger.info("Open-Meteo previous-run history is unavailable for %s", when.isoformat())
        else:
            values = None
        if values and any(value is not None for value in values.values()):
            record = _cache_weather(
                db,
                latitude=latitude_value,
                longitude=longitude_value,
                when=when,
                dataset_kind=dataset_kind,
                timezone_name=timezone_name,
                location_name=location_name,
                country=country,
                values=values,
                source_name="Open-Meteo Previous Runs API (JMA GSM, 24-hour lead)",
                classification="historical_forecast",
                prediction_safe=True,
            )
            return _as_weather_dict(record)
        if cached is None:
            _cache_weather(
                db,
                latitude=latitude_value,
                longitude=longitude_value,
                when=when,
                dataset_kind=dataset_kind,
                timezone_name=timezone_name,
                location_name=location_name,
                country=country,
                values=None,
                source_name="Open-Meteo Previous Runs API (JMA GSM, 24-hour lead)",
                classification="historical_forecast_unavailable",
                prediction_safe=False,
            )

    dataset_kind = "archive_observed"
    cached = _from_cache(db, _cache_key(latitude_value, longitude_value, when, dataset_kind), dataset_kind)
    if cached is not None:
        return _as_weather_dict(cached, cache_hit=True)
    try:
        values = _archive_values(latitude_value, longitude_value, when, timezone_name)
    except WeatherProviderError:
        values = None
        _logger.info("Open-Meteo archive data is unavailable for %s", when.isoformat())
    record = _cache_weather(
        db,
        latitude=latitude_value,
        longitude=longitude_value,
        when=when,
        dataset_kind=dataset_kind,
        timezone_name=timezone_name,
        location_name=location_name,
        country=country,
        values=values,
        source_name="Open-Meteo Historical Weather API (observed/reanalysis)",
        classification="historical_observed",
        prediction_safe=False,
    )
    return _as_weather_dict(record)


def _parse_race_date(value: str | None) -> date | None:
    if not value:
        return None
    try:
        return date.fromisoformat(value[:10])
    except (TypeError, ValueError):
        return None


def enrich_race_weather(
    db: Session,
    *,
    from_year: int,
    to_year: int,
    limit: int = 25,
    offset: int = 0,
) -> dict[str, Any]:
    """Fetch weather for a bounded page of RaceData races and persist links."""
    if from_year < 2018 or to_year < from_year or to_year > datetime.now(timezone.utc).year:
        raise ValueError("Weather enrichment supports RaceData seasons from 2018 through the current year.")
    if to_year - from_year > 8:
        raise ValueError("Choose a weather enrichment range of at most nine seasons per request.")
    if not 1 <= limit <= 50:
        raise ValueError("Weather enrichment limit must be between 1 and 50 races.")
    if not 0 <= offset <= 10_000:
        raise ValueError("Weather enrichment offset is outside the allowed range.")

    rows = db.execute(
        select(HistoricalRace, HistoricalCircuit)
        .join(HistoricalCircuit, HistoricalCircuit.circuit_id == HistoricalRace.circuit_id)
        .where(HistoricalRace.year.between(from_year, to_year))
        .order_by(HistoricalRace.year, HistoricalRace.round, HistoricalRace.race_id)
        .offset(offset)
        .limit(limit)
    ).all()
    results: list[dict[str, Any]] = []
    for race, circuit in rows:
        race_date = _parse_race_date(race.date)
        if race_date is None:
            results.append({"race_id": race.race_id, "available": False, "message": "Race has no valid ISO date."})
            continue
        location_query = ", ".join(
            part for part in (circuit.location, circuit.country) if part
        ) or circuit.name
        try:
            locations = search_locations(db, location_query)
            if not locations:
                results.append({"race_id": race.race_id, "available": False, "message": "Race location could not be geocoded."})
                continue
            preferred = normalize_event_name(circuit.location)
            location = next(
                (
                    item for item in locations
                    if preferred and normalize_event_name(item.get("name")) == preferred
                ),
                locations[0],
            )
            weather = get_daily_weather(
                db,
                latitude=location["latitude"],
                longitude=location["longitude"],
                when=race_date,
                timezone_name=location.get("timezone"),
                location_name=location.get("name"),
                country=location.get("country"),
            )
            association = db.get(HistoricalRaceWeather, race.race_id)
            if association is None:
                association = HistoricalRaceWeather(race_id=race.race_id)
                db.add(association)
            association.weather_cache_key = _cache_key(
                location["latitude"],
                location["longitude"],
                race_date,
                weather["dataset_kind"],
            )
            association.location_query = location_query[:200]
            association.associated_at = datetime.now(timezone.utc)
            db.commit()
            results.append(
                {
                    "race_id": race.race_id,
                    "year": race.year,
                    "name": race.name,
                    "weather_available": weather["available"],
                    "prediction_safe": weather["prediction_safe"],
                    "source_name": weather["source_name"],
                    "cache_hit": weather["cache_hit"],
                }
            )
        except (WeatherProviderError, ValueError) as error:
            db.rollback()
            results.append({"race_id": race.race_id, "available": False, "message": str(error)[:200]})

    total_in_year_range = db.scalar(
        select(func.count(HistoricalRace.race_id)).where(
            HistoricalRace.year.between(from_year, to_year)
        )
    ) or 0
    next_offset = offset + len(rows) if offset + len(rows) < total_in_year_range else None
    return {
        "from_year": from_year,
        "to_year": to_year,
        "offset": offset,
        "limit": limit,
        "processed": len(results),
        "total_in_year_range": total_in_year_range,
        "next_offset": next_offset if len(rows) == limit else None,
        "available_count": sum(1 for row in results if row.get("weather_available")),
        "prediction_safe_count": sum(1 for row in results if row.get("prediction_safe")),
        "results": results,
    }
