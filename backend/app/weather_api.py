from __future__ import annotations

import logging
from datetime import date
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import select
from sqlalchemy.orm import Session, joinedload

from app.db import get_db
from app.models import HistoricalRaceWeather
from app.services.weather_sources import (
    WeatherProviderError,
    enrich_race_weather,
    get_daily_weather,
    search_locations,
)


router = APIRouter(prefix="/api/weather", tags=["weather"])
logger = logging.getLogger(__name__)


@router.get("/locations")
def find_locations(
    q: str = Query(min_length=2, max_length=100),
    db: Session = Depends(get_db),
) -> dict[str, list[dict[str, Any]]]:
    try:
        return {"locations": search_locations(db, q)}
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except WeatherProviderError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.get("/conditions")
def daily_conditions(
    latitude: float = Query(ge=-90, le=90),
    longitude: float = Query(ge=-180, le=180),
    date_value: str = Query(alias="date", min_length=10, max_length=10),
    timezone_name: str | None = Query(default=None, alias="timezone", max_length=80),
    location_name: str | None = Query(default=None, max_length=120),
    country: str | None = Query(default=None, max_length=100),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        weather_date = date.fromisoformat(date_value)
    except ValueError as error:
        raise HTTPException(status_code=422, detail="Weather date must use YYYY-MM-DD format.") from error
    try:
        return get_daily_weather(
            db,
            latitude=latitude,
            longitude=longitude,
            when=weather_date,
            timezone_name=timezone_name,
            location_name=location_name,
            country=country,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except WeatherProviderError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/races/enrich")
def enrich_historical_races(
    from_year: int = Query(default=2018, ge=2018, le=2100),
    to_year: int = Query(ge=2018, le=2100),
    limit: int = Query(default=25, ge=1, le=50),
    offset: int = Query(default=0, ge=0, le=10_000),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    try:
        return enrich_race_weather(
            db,
            from_year=from_year,
            to_year=to_year,
            limit=limit,
            offset=offset,
        )
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except WeatherProviderError as error:
        logger.exception("Open-Meteo RaceData enrichment failed")
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("Unexpected Open-Meteo RaceData enrichment failure")
        raise HTTPException(status_code=500, detail="Weather enrichment failed. Check the backend log.") from error


@router.get("/races/{race_id}")
def get_historical_race_weather(
    race_id: int,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    association = db.scalar(
        select(HistoricalRaceWeather)
        .where(HistoricalRaceWeather.race_id == race_id)
        .options(joinedload(HistoricalRaceWeather.weather))
    )
    if association is None:
        raise HTTPException(
            status_code=404,
            detail="No cached weather is associated with this race yet. Use POST /api/weather/races/enrich.",
        )
    weather = association.weather
    return {
        "race_id": association.race_id,
        "location_query": association.location_query,
        "associated_at": association.associated_at.isoformat(),
        "available": weather.available,
        "date": weather.date,
        "source_name": weather.source_name,
        "classification": weather.classification,
        "prediction_safe": weather.prediction_safe,
        "weather_code": weather.weather_code,
        "temperature_2m_min_c": weather.temperature_2m_min_c,
        "temperature_2m_max_c": weather.temperature_2m_max_c,
        "relative_humidity_2m_mean_pct": weather.relative_humidity_2m_mean_pct,
        "precipitation_sum_mm": weather.precipitation_sum_mm,
        "wind_speed_10m_max_kmh": weather.wind_speed_10m_max_kmh,
        "location": {
            "name": weather.location_name,
            "country": weather.country,
            "latitude": weather.latitude,
            "longitude": weather.longitude,
            "timezone": weather.timezone_name,
        },
    }
