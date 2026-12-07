from __future__ import annotations

import logging
from statistics import mean
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import ProviderLap, ProviderSession
from app.services.lap_time_model import (
    ModelServiceError,
    get_model_status,
    predict_next_lap,
    train_model,
)


router = APIRouter(prefix="/api/model", tags=["lap-time prediction"])
logger = logging.getLogger(__name__)


class NextLapPredictionRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    session_id: int = Field(gt=0)
    driver_code: str = Field(min_length=1, max_length=12)
    based_on_lap: int | None = Field(default=None, ge=1)


@router.get("/status")
def model_status() -> dict[str, Any]:
    status = dict(get_model_status())
    status.setdefault("source_name", "RaceData archive + FastF1/OpenF1 measured laps")
    status.setdefault("training_rows", 0)
    status.setdefault("source_sessions", 0)
    status.setdefault("gpu_available", False)
    status.setdefault("trained", False)
    status.setdefault("device", "GPU")
    status.setdefault("message", "Train the lap-time model to create a prediction artifact.")
    status.setdefault("trained_at", None)
    status.setdefault("validation_mae_seconds", None)
    status.setdefault("model_version", None)
    return status


@router.post("/train")
def train_lap_time_model(db: Session = Depends(get_db)) -> dict[str, Any]:
    try:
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
def predict_session_next_lap(
    request: NextLapPredictionRequest,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    session = db.scalar(
        select(ProviderSession).where(ProviderSession.id == request.session_id)
    )
    if session is None:
        raise HTTPException(status_code=404, detail="Imported measured session not found.")

    laps = db.scalars(
        select(ProviderLap)
        .where(
            ProviderLap.session_id == request.session_id,
            or_(
                ProviderLap.driver_code == request.driver_code,
                ProviderLap.driver_number == request.driver_code,
            ),
        )
        .order_by(ProviderLap.lap_number)
    ).all()
    usable_laps = [
        lap
        for lap in laps
        if not lap.is_pit_out_lap and lap.lap_time_seconds > 0 and lap.compound
    ]
    if not usable_laps:
        raise HTTPException(
            status_code=422,
            detail="This driver has no clean laps with tire compound data in the selected session.",
        )

    if request.based_on_lap is not None:
        candidate_laps = [
            lap for lap in usable_laps if lap.lap_number <= request.based_on_lap
        ]
        if not candidate_laps:
            raise HTTPException(
                status_code=422,
                detail="No clean lap is available at or before the selected checkpoint.",
            )
    else:
        lap_by_number = {lap.lap_number: lap for lap in laps}
        candidate_laps = [
            lap
            for lap in usable_laps
            if (target := lap_by_number.get(lap.lap_number + 1)) is not None
            and not target.is_pit_out_lap
            and target.lap_time_seconds > 0
            and target.compound
        ] or usable_laps

    source_lap = candidate_laps[-1]
    recent_laps = [lap for lap in usable_laps if lap.lap_number <= source_lap.lap_number][-3:]
    features = {
        "year": session.year,
        "meeting_name": session.meeting_name,
        "session_name": session.session_name,
        "driver_code": source_lap.driver_code or source_lap.driver_number,
        "lap_number": source_lap.lap_number,
        "position": source_lap.position,
        "compound": source_lap.compound,
        "tyre_age": source_lap.tyre_age,
        "previous_lap_time_seconds": source_lap.lap_time_seconds,
        "previous_3_lap_mean_seconds": mean(
            lap.lap_time_seconds for lap in recent_laps
        ),
    }
    try:
        prediction = predict_next_lap(features)
    except ModelServiceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:
        logger.exception("Lap-time prediction failed")
        raise HTTPException(status_code=500, detail="Lap-time prediction failed. Check the backend log for details.") from error

    result = dict(prediction) if isinstance(prediction, dict) else {
        "predicted_lap_time_seconds": float(prediction)
    }
    predicted_seconds = result.get("predicted_lap_time_seconds")
    if predicted_seconds is None:
        predicted_seconds = result.get("prediction_seconds", result.get("prediction"))
    if predicted_seconds is None:
        raise HTTPException(status_code=500, detail="The model returned no lap-time estimate.")

    status = get_model_status()
    actual_target = next(
        (lap for lap in laps if lap.lap_number == source_lap.lap_number + 1),
        None,
    )
    actual_target_seconds = (
        actual_target.lap_time_seconds
        if actual_target is not None
        and not actual_target.is_pit_out_lap
        and actual_target.lap_time_seconds > 0
        and actual_target.compound
        else None
    )
    absolute_error_seconds = (
        abs(actual_target_seconds - float(predicted_seconds))
        if actual_target_seconds is not None
        else None
    )
    return {
        "predicted_lap_time_seconds": float(predicted_seconds),
        "estimated_error_seconds": result.get("estimated_error_seconds"),
        "previous_lap_time_seconds": source_lap.lap_time_seconds,
        "based_on_lap": source_lap.lap_number,
        "target_lap": source_lap.lap_number + 1,
        "actual_target_lap_time_seconds": actual_target_seconds,
        "absolute_error_seconds": (
            round(absolute_error_seconds, 3)
            if absolute_error_seconds is not None
            else None
        ),
        "model_version": result.get("model_version", status.get("model_version")),
        "device": result.get("device", status.get("device", "GPU")),
        "source_session": session.meeting_name,
        "driver_code": source_lap.driver_code or source_lap.driver_number,
    }
