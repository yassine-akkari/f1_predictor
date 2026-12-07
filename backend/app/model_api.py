from __future__ import annotations

import logging
import re
from datetime import date, datetime, timezone
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import HistoricalRace
from app.services.lap_time_model import (
    ModelServiceError,
    get_model_status,
    predict_next_lap,
    train_model,
)
from app.services.weather_sources import enrich_race_weather


router = APIRouter(prefix="/api/model", tags=["lap-time prediction"])
logger = logging.getLogger(__name__)


class WeatherAwareLapPredictionRequest(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False, str_strip_whitespace=True)

    circuit_name: str = Field(min_length=1, max_length=160)
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    race_date: date = Field(ge=date(2018, 1, 1), le=date(2100, 12, 31))
    session_name: Literal["Race"] = "Race"
    weather_code: int | None = Field(default=None, ge=0, le=99)
    temperature_2m_min_c: float | None = Field(default=None, ge=-80, le=65)
    temperature_2m_max_c: float | None = Field(default=None, ge=-80, le=65)
    relative_humidity_2m_mean_pct: float | None = Field(default=None, ge=0, le=100)
    precipitation_sum_mm: float | None = Field(default=None, ge=0, le=2500)
    wind_speed_10m_max_kmh: float | None = Field(default=None, ge=0, le=400)
    weather_prediction_safe: bool = False
    weather_source_name: str | None = Field(default=None, max_length=100)
    compound: str = Field(min_length=1, max_length=24)
    tyre_age_laps: int = Field(ge=0, le=100)
    lap_number: int = Field(ge=1, le=200)
    total_laps: int = Field(ge=5, le=200)
    previous_lap_time_seconds: float = Field(ge=50, le=200)
    previous_3_lap_mean_seconds: float | None = Field(default=None, ge=50, le=200)
    position: int | None = Field(default=None, ge=1, le=30)

    @model_validator(mode="after")
    def validate_prediction_inputs(self) -> "WeatherAwareLapPredictionRequest":
        if not self.weather_prediction_safe:
            raise ValueError("Use Open-Meteo forecast-safe weather or enter a pre-race forecast.")
        if self.lap_number >= self.total_laps:
            raise ValueError("lap_number must be before the final lap to predict a following lap.")
        if (
            self.temperature_2m_min_c is not None
            and self.temperature_2m_max_c is not None
            and self.temperature_2m_min_c > self.temperature_2m_max_c
        ):
            raise ValueError("Minimum air temperature cannot exceed maximum air temperature.")
        normalized_compound = self.compound.upper()
        if not re.fullmatch(r"[A-Z0-9 _-]{1,24}", normalized_compound):
            raise ValueError("compound contains unsupported characters.")
        self.compound = normalized_compound
        return self


@router.get("/status")
def model_status() -> dict[str, Any]:
    status = dict(get_model_status())
    status.setdefault("source_name", "RaceData archive + FastF1/OpenF1 measured laps")
    status.setdefault("training_rows", 0)
    status.setdefault("source_sessions", 0)
    status.setdefault("archive_races", 0)
    status.setdefault("gpu_available", False)
    status.setdefault("trained", False)
    status.setdefault("device", "GPU")
    status.setdefault("message", "Train the lap-time model to create a prediction artifact.")
    status.setdefault("trained_at", None)
    status.setdefault("validation_mae_seconds", None)
    status.setdefault("model_version", None)
    status.setdefault("weather_coverage_pct", 0.0)
    return status


@router.post("/train")
def train_lap_time_model(db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
        last_year = datetime.now(timezone.utc).year
        race_total = int(
            db.scalar(
                select(func.count(HistoricalRace.race_id)).where(
                    HistoricalRace.year.between(2018, last_year)
                )
            )
            or 0
        )
        weather_processed = weather_safe = 0
        offset = 0
        while offset < race_total:
            page = enrich_race_weather(
                db, from_year=2018, to_year=last_year, limit=50, offset=offset
            )
            count = int(page.get("processed", 0))
            if count <= 0:
                break
            weather_processed += count
            weather_safe += int(page.get("prediction_safe_count", 0))
            offset += count
        logger.info(
            "Prepared Open-Meteo forecasts for %d/%d historical races (%d forecast-safe)",
            weather_processed,
            race_total,
            weather_safe,
        )
        result = train_model(db)
    except ModelServiceError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except Exception as error:
        logger.exception("Lap-time model training failed")
        raise HTTPException(status_code=500, detail="Model training failed. Check the backend log for details.") from error
    status = dict(result or get_model_status())
    status.setdefault("source_name", "RaceData archive + FastF1/OpenF1 measured laps")
    return status


@router.post("/predict")
def predict_next_lap_endpoint(request: WeatherAwareLapPredictionRequest) -> dict[str, Any]:
    safe_weather = request.weather_prediction_safe
    features = {
        "year": request.race_date.year,
        "circuit_name": request.circuit_name,
        "session_name": request.session_name,
        "lap_number": request.lap_number,
        "total_laps": request.total_laps,
        "race_progress": request.lap_number / request.total_laps,
        "position": request.position,
        "compound": request.compound,
        "tyre_age": request.tyre_age_laps,
        "previous_lap_time_seconds": request.previous_lap_time_seconds,
        "previous_3_lap_mean_seconds": request.previous_3_lap_mean_seconds,
        "weather_prediction_safe": safe_weather,
        "weather_available": any(
            value is not None
            for value in (
                request.weather_code,
                request.temperature_2m_min_c,
                request.temperature_2m_max_c,
                request.relative_humidity_2m_mean_pct,
                request.precipitation_sum_mm,
                request.wind_speed_10m_max_kmh,
            )
        ),
        "weather_source_name": request.weather_source_name or "User-supplied forecast",
        "weather_code": request.weather_code,
        "temperature_2m_min_c": request.temperature_2m_min_c,
        "temperature_2m_max_c": request.temperature_2m_max_c,
        "relative_humidity_2m_mean_pct": request.relative_humidity_2m_mean_pct,
        "precipitation_sum_mm": request.precipitation_sum_mm,
        "wind_speed_10m_max_kmh": request.wind_speed_10m_max_kmh,
    }
    try:
        prediction = predict_next_lap(features)
    except ModelServiceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("Lap-time prediction failed")
        raise HTTPException(status_code=500, detail="Lap-time prediction failed. Check the backend log for details.") from error

    status = get_model_status()
    return {
        "predicted_lap_time_seconds": prediction["predicted_lap_time_seconds"],
        "estimated_error_seconds": prediction.get("estimated_error_seconds"),
        "model_version": prediction.get("model_version", status.get("model_version")),
        "device": prediction.get("device", status.get("device", "GPU")),
        "weather_prediction_safe": safe_weather,
        "weather_source_name": request.weather_source_name or "User-supplied forecast",
        "circuit_name": request.circuit_name,
        "race_date": request.race_date.isoformat(),
        "latitude": request.latitude,
        "longitude": request.longitude,
        "session_name": request.session_name,
        "weather_code": request.weather_code if safe_weather else None,
        "temperature_2m_min_c": request.temperature_2m_min_c if safe_weather else None,
        "temperature_2m_max_c": request.temperature_2m_max_c if safe_weather else None,
        "relative_humidity_2m_mean_pct": (
            request.relative_humidity_2m_mean_pct if safe_weather else None
        ),
        "precipitation_sum_mm": request.precipitation_sum_mm if safe_weather else None,
        "wind_speed_10m_max_kmh": request.wind_speed_10m_max_kmh if safe_weather else None,
        "compound": request.compound,
        "tyre_age_laps": request.tyre_age_laps,
        "lap_number": request.lap_number,
        "target_lap": request.lap_number + 1,
        "total_laps": request.total_laps,
        "race_progress": round(request.lap_number / request.total_laps, 4),
        "previous_lap_time_seconds": request.previous_lap_time_seconds,
        "previous_3_lap_mean_seconds": request.previous_3_lap_mean_seconds,
        "position": request.position,
    }
