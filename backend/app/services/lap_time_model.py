"""Train and serve a leakage-safe next-lap-time model.

RaceData supplies broad historical lap coverage. FastF1 and OpenF1 laps are
included where imported so the model can learn from the richer recent fields.
Every training example uses a completed source lap to predict the immediately
following lap for that same driver and race/session.
"""

from __future__ import annotations

import json
import logging
import math
import os
import threading
from collections import deque
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models import (
    HistoricalDriver,
    HistoricalLap,
    HistoricalPitStop,
    HistoricalRace,
    ProviderLap,
    ProviderSession,
)

MODEL_VERSION = "next-lap-catboost-1"
FEATURE_COLUMNS = [
    "year",
    "meeting_name",
    "session_name",
    "driver_code",
    "lap_number",
    "position",
    "compound",
    "tyre_age",
    "previous_lap_time_seconds",
    "previous_3_lap_mean_seconds",
]
CATEGORICAL_COLUMNS = ["meeting_name", "session_name", "driver_code", "compound"]
MIN_TRAINING_ROWS = 1_000
MAX_TRAINING_EXAMPLES = 600_000
MIN_LAP_SECONDS = 50.0
MAX_LAP_SECONDS = 200.0
MIN_TRAINING_YEAR = 2000

_lock = threading.RLock()
_model = None
_metadata: dict[str, Any] | None = None
_logger = logging.getLogger(__name__)


class ModelServiceError(RuntimeError):
    """An actionable model setup, training, or prediction error."""


def _append_training_example(
    examples: list[dict[str, Any]],
    targets: list[float],
    features: dict[str, Any],
    target: float,
) -> None:
    if len(examples) >= MAX_TRAINING_EXAMPLES:
        raise ModelServiceError(
            f"More than {MAX_TRAINING_EXAMPLES:,} usable lap examples were found. "
            "Reduce the archive or import a smaller year range before training."
        )
    examples.append(features)
    targets.append(target)


def _backend_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _model_path() -> Path:
    configured = Path(os.getenv("F1_MODEL_PATH", "./artifacts/lap_time_model.cbm"))
    artifact_root = (_backend_root() / "artifacts").resolve()
    candidate = configured if configured.is_absolute() else _backend_root() / configured
    resolved = candidate.resolve()
    if not resolved.is_relative_to(artifact_root):
        raise ModelServiceError("F1_MODEL_PATH must point to a file inside backend/artifacts.")
    return resolved


def _metadata_path() -> Path:
    return _model_path().with_suffix(".json")


def _requested_device() -> str:
    return os.getenv("F1_MODEL_DEVICE", "GPU").strip().upper() or "GPU"


@lru_cache(maxsize=1)
def _gpu_available() -> bool:
    """Ask CatBoost's own runtime whether it can enumerate a CUDA device."""
    try:
        from catboost.utils import get_gpu_device_count

        return get_gpu_device_count() > 0
    except Exception:
        return False


def _catboost_regressor():
    try:
        from catboost import CatBoostRegressor
    except ImportError as error:
        raise ModelServiceError(
            "CatBoost is not installed. Install the backend requirements and restart the API."
        ) from error
    return CatBoostRegressor


def _read_metadata() -> dict[str, Any] | None:
    path = _metadata_path()
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def get_model_status() -> dict[str, Any]:
    """Return model and local GPU readiness without starting a training job."""
    global _metadata
    with _lock:
        try:
            model_path = _model_path()
            if _metadata is None:
                _metadata = _read_metadata()
            path_exists = model_path.is_file()
            path_error = None
        except ModelServiceError as error:
            path_exists = False
            path_error = str(error)
        requested = _requested_device()
        gpu_ready = _gpu_available()
        trained = path_exists and _metadata is not None
        if path_error:
            message = path_error
        elif trained:
            message = "Model is trained and ready for next-lap predictions."
        elif requested == "GPU" and not gpu_ready:
            message = "GPU training is configured, but CatBoost cannot access a CUDA GPU."
        elif not path_exists:
            message = "No trained model is saved yet. Train the model after importing historical lap data."
        else:
            message = "Model metadata is missing or unreadable; retrain the model."
        status = {
            "trained": trained,
            "device": (_metadata or {}).get("device", requested),
            "gpu_available": gpu_ready,
            "message": message,
            "training_rows": (_metadata or {}).get("training_rows", 0),
            "source_sessions": (_metadata or {}).get("source_sessions", 0),
            "source_name": (_metadata or {}).get("source_name", "Not trained yet"),
            "archive_races": (_metadata or {}).get("archive_races", 0),
            "trained_at": (_metadata or {}).get("trained_at"),
            "validation_mae_seconds": (_metadata or {}).get("validation_mae_seconds"),
            "model_version": (_metadata or {}).get("model_version", MODEL_VERSION),
            "holdout_year": (_metadata or {}).get("holdout_year"),
        }
        return status


def _valid_lap_time(value: Any) -> float | None:
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(seconds) or not MIN_LAP_SECONDS <= seconds <= MAX_LAP_SECONDS:
        return None
    return seconds


def _is_routine_lap(seconds: float, recent_times: deque[float]) -> bool:
    """Drop large pace discontinuities that usually signal a pit or neutralized lap."""
    if not recent_times:
        return True
    baseline = float(np.median(recent_times))
    ratio = seconds / baseline if baseline > 0 else 1.0
    return 0.75 <= ratio <= 1.25


def _make_features(source: Mapping[str, Any], recent_times: deque[float]) -> dict[str, Any]:
    mean_recent = float(np.mean(recent_times)) if recent_times else np.nan
    previous_lap = _valid_lap_time(source.get("lap_time_seconds"))
    return {
        "year": int(source.get("year") or 0),
        "meeting_name": str(source.get("meeting_name") or "Unknown meeting"),
        "session_name": str(source.get("session_name") or "Race"),
        "driver_code": str(source.get("driver_code") or "Unknown"),
        "lap_number": int(source.get("lap_number") or 0),
        "position": float(source.get("position")) if source.get("position") is not None else np.nan,
        "compound": str(source.get("compound") or "UNKNOWN").upper(),
        "tyre_age": float(source.get("tyre_age")) if source.get("tyre_age") is not None else np.nan,
        "previous_lap_time_seconds": previous_lap if previous_lap is not None else np.nan,
        "previous_3_lap_mean_seconds": mean_recent,
    }


def _collect_examples(
    db: Session,
) -> tuple[
    list[dict[str, Any]],
    list[float],
    set[tuple[str, str]],
    set[tuple[str, str]],
]:
    """Build source-lap features and next-lap targets, grouped by race/session."""
    examples: list[dict[str, Any]] = []
    targets: list[float] = []
    archive_races: set[tuple[str, str]] = set()
    provider_sessions: set[tuple[str, str]] = set()

    pit_stop_laps: dict[tuple[int, int], set[int]] = {}
    pit_stop_rows = db.execute(
        select(HistoricalPitStop.race_id, HistoricalPitStop.driver_id, HistoricalPitStop.lap_number)
    )
    for stop in pit_stop_rows:
        key = (int(stop.race_id), int(stop.driver_id))
        pit_lap = int(stop.lap_number)
        pit_stop_laps.setdefault(key, set()).update({pit_lap, pit_lap + 1})

    historical_stmt = (
        select(
            HistoricalLap.race_id,
            HistoricalLap.driver_id,
            HistoricalLap.lap_number,
            HistoricalLap.position,
            HistoricalLap.milliseconds,
            HistoricalRace.year,
            HistoricalRace.name,
            HistoricalDriver.code,
        )
        .join(HistoricalRace, HistoricalRace.race_id == HistoricalLap.race_id)
        .outerjoin(HistoricalDriver, HistoricalDriver.driver_id == HistoricalLap.driver_id)
        .where(HistoricalRace.year >= MIN_TRAINING_YEAR)
        .order_by(HistoricalLap.race_id, HistoricalLap.driver_id, HistoricalLap.lap_number)
        .execution_options(yield_per=25_000)
    )

    current_group: tuple[int, int] | None = None
    previous: dict[str, Any] | None = None
    recent_times: deque[float] = deque(maxlen=3)
    result = db.execute(historical_stmt)
    for row in result:
        group = (int(row.race_id), int(row.driver_id))
        if group != current_group:
            current_group = group
            previous = None
            recent_times.clear()

        target = _valid_lap_time((row.milliseconds / 1000.0) if row.milliseconds is not None else None)
        lap_number = int(row.lap_number)
        if target is None or not _is_routine_lap(target, recent_times):
            previous = None
            recent_times.clear()
            continue
        if lap_number in pit_stop_laps.get(group, set()):
            # Exclude historical pit-in and out-laps as either targets or source features.
            previous = None
            recent_times.clear()
            continue

        if previous is not None and lap_number == previous["lap_number"] + 1:
            features = _make_features(previous, recent_times)
            _append_training_example(examples, targets, features, target)
            archive_races.add(("RaceData", str(row.race_id)))

        previous = {
            "year": int(row.year),
            "meeting_name": str(row.name or "Unknown meeting"),
            "session_name": "Race",
            "driver_code": str(row.code or f"driver-{row.driver_id}"),
            "lap_number": lap_number,
            "position": row.position,
            "compound": "UNKNOWN",
            "tyre_age": None,
            "lap_time_seconds": target,
        }
        recent_times.append(target)

    provider_stmt = (
        select(
            ProviderSession.id.label("session_id"),
            ProviderSession.year,
            ProviderSession.meeting_name,
            ProviderSession.session_name,
            ProviderSession.provider,
            ProviderLap.driver_number,
            ProviderLap.driver_code,
            ProviderLap.lap_number,
            ProviderLap.lap_time_seconds,
            ProviderLap.position,
            ProviderLap.compound,
            ProviderLap.tyre_age,
            ProviderLap.is_pit_out_lap,
        )
        .join(ProviderLap, ProviderLap.session_id == ProviderSession.id)
        .where(ProviderSession.year >= MIN_TRAINING_YEAR)
        .order_by(ProviderSession.id, ProviderLap.driver_number, ProviderLap.lap_number)
        .execution_options(yield_per=25_000)
    )

    current_group = None
    previous = None
    recent_times.clear()
    result = db.execute(provider_stmt)
    for row in result:
        group = (int(row.session_id), str(row.driver_number))
        if group != current_group:
            current_group = group
            previous = None
            recent_times.clear()

        target = _valid_lap_time(row.lap_time_seconds)
        if target is None or bool(row.is_pit_out_lap) or not _is_routine_lap(target, recent_times):
            # Pit-out laps are excluded as labels and as source features.
            previous = None
            recent_times.clear()
            continue

        lap_number = int(row.lap_number)
        same_stint = previous is not None and (
            not previous.get("compound")
            or not row.compound
            or str(previous.get("compound")).upper() == str(row.compound).upper()
        )
        tyre_age_continues = previous is not None and (
            previous.get("tyre_age") is None
            or row.tyre_age is None
            or int(row.tyre_age) >= int(previous["tyre_age"])
        )
        if previous is not None and (not same_stint or not tyre_age_continues):
            # Skip the first lap after a tyre change/reset as both target and source.
            previous = None
            recent_times.clear()
            continue
        if previous is not None and lap_number == previous["lap_number"] + 1:
            features = _make_features(previous, recent_times)
            _append_training_example(examples, targets, features, target)
            provider_sessions.add((str(row.provider or "provider").upper(), str(row.session_id)))

        previous = {
            "year": int(row.year),
            "meeting_name": str(row.meeting_name or "Unknown meeting"),
            "session_name": str(row.session_name or "Session"),
            "driver_code": str(row.driver_code or row.driver_number or "Unknown"),
            "lap_number": lap_number,
            "position": row.position,
            "compound": str(row.compound or "UNKNOWN"),
            "tyre_age": row.tyre_age,
            "lap_time_seconds": target,
        }
        recent_times.append(target)

    return examples, targets, archive_races, provider_sessions


def _prepare_frame(rows: list[dict[str, Any]]):
    try:
        import pandas as pd
    except ImportError as error:
        raise ModelServiceError("Pandas is required by the model; install the backend requirements.") from error
    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS)
    for column in CATEGORICAL_COLUMNS:
        frame[column] = frame[column].fillna("UNKNOWN").astype(str)
    return frame


def _resolve_training_device() -> str:
    configured = _requested_device()
    if configured not in {"GPU", "CPU", "AUTO"}:
        raise ModelServiceError("F1_MODEL_DEVICE must be GPU, CPU, or AUTO.")
    if configured == "GPU":
        if not _gpu_available():
            raise ModelServiceError(
                "GPU training is configured, but CatBoost cannot access a CUDA GPU. "
                "Check the NVIDIA driver and CatBoost installation; set F1_MODEL_DEVICE=CPU only to opt into CPU training."
            )
        return "GPU"
    if configured == "AUTO":
        return "GPU" if _gpu_available() else "CPU"
    return "CPU"


def train_model(db: Session) -> dict[str, Any]:
    """Fit the model using prior-lap data and a latest-season holdout."""
    global _model, _metadata
    with _lock:
        examples, targets, archive_races, provider_sessions = _collect_examples(db)
        if len(examples) < MIN_TRAINING_ROWS:
            raise ModelServiceError(
                f"Only {len(examples):,} consecutive-lap examples are available; "
                f"at least {MIN_TRAINING_ROWS:,} are required. Import more historical or provider sessions."
            )

        years = np.asarray([int(row["year"]) for row in examples], dtype=np.int32)
        holdout_year = int(years.max())
        train_mask = years < holdout_year
        valid_mask = years == holdout_year
        training_rows = int(train_mask.sum())
        validation_rows = int(valid_mask.sum())
        if training_rows < MIN_TRAINING_ROWS or validation_rows < 100:
            raise ModelServiceError(
                "A season-based holdout needs at least 1,000 training laps from earlier years "
                "and 100 validation laps in the latest year. Import more seasons."
            )

        device = _resolve_training_device()
        CatBoostRegressor = _catboost_regressor()
        frame = _prepare_frame(examples)
        targets_array = np.asarray(targets, dtype=np.float32)
        model_parameters: dict[str, Any] = {
            "iterations": 900,
            "depth": 8,
            "learning_rate": 0.055,
            "loss_function": "MAE",
            "eval_metric": "MAE",
            "l2_leaf_reg": 6.0,
            "random_seed": 42,
            "task_type": device,
            "allow_writing_files": False,
            "verbose": False,
        }
        if device == "GPU":
            model_parameters.update(devices="0", gpu_ram_part=0.72)
        model = CatBoostRegressor(**model_parameters)
        try:
            model.fit(
                frame.loc[train_mask],
                targets_array[train_mask],
                cat_features=CATEGORICAL_COLUMNS,
                eval_set=(frame.loc[valid_mask], targets_array[valid_mask]),
                early_stopping_rounds=60,
                verbose=False,
            )
            predictions = np.asarray(model.predict(frame.loc[valid_mask]), dtype=np.float64)
        except Exception as error:
            _logger.exception("CatBoost %s training failed", device)
            if device == "GPU":
                raise ModelServiceError(
                    "CatBoost GPU training failed. Confirm the NVIDIA GPU driver and CUDA-compatible "
                    "CatBoost runtime, then retry. The model was not silently switched to CPU."
                ) from error
            raise ModelServiceError("CatBoost CPU training failed. Check the API logs and retry.") from error

        absolute_errors = np.abs(predictions - targets_array[valid_mask])
        mae = float(np.mean(absolute_errors))
        p90_error = float(np.quantile(absolute_errors, 0.90))
        metadata = {
            "model_version": MODEL_VERSION,
            "device": device,
            "training_rows": training_rows,
            "validation_rows": validation_rows,
            "source_sessions": len(provider_sessions),
            "source_name": ", ".join(
                name
                for name, present in (
                    ("RaceData", bool(archive_races)),
                    ("FastF1", any(provider == "FASTF1" for provider, _ in provider_sessions)),
                    ("OpenF1", any(provider == "OPENF1" for provider, _ in provider_sessions)),
                )
                if present
            ),
            "archive_races": len(archive_races),
            "year_min": int(years.min()),
            "year_max": int(years.max()),
            "holdout_year": holdout_year,
            "validation_mae_seconds": round(mae, 4),
            "validation_p90_absolute_error_seconds": round(p90_error, 4),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }

        path = _model_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_model_path = path.with_name(path.stem + ".tmp" + path.suffix)
        temp_metadata_path = _metadata_path().with_name(_metadata_path().stem + ".tmp.json")
        try:
            model.save_model(str(temp_model_path), format="cbm")
            temp_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            temp_model_path.replace(path)
            temp_metadata_path.replace(_metadata_path())
        except OSError as error:
            _logger.exception("Could not save the trained lap-time model")
            temp_model_path.unlink(missing_ok=True)
            temp_metadata_path.unlink(missing_ok=True)
            raise ModelServiceError("Could not save the trained model. Check backend artifact-folder permissions.") from error

        _model = model
        _metadata = metadata
        return get_model_status()


def _load_model():
    global _model, _metadata
    if _model is not None:
        return _model
    path = _model_path()
    metadata = _read_metadata()
    if not path.is_file() or metadata is None:
        raise ModelServiceError("No trained next-lap model is available. Train the model first.")
    CatBoostRegressor = _catboost_regressor()
    model = CatBoostRegressor()
    try:
        model.load_model(str(path), format="cbm")
    except Exception as error:
        raise ModelServiceError("The saved model could not be loaded. Retrain the model.") from error
    _model = model
    _metadata = metadata
    return model


def predict_next_lap(features: Mapping[str, Any]) -> dict[str, Any]:
    """Predict the lap after the supplied latest completed lap."""
    if not isinstance(features, Mapping):
        raise ModelServiceError("Prediction features must be an object.")
    try:
        row = {
            "year": int(features.get("year") or 0),
            "meeting_name": str(features.get("meeting_name") or "Unknown meeting"),
            "session_name": str(features.get("session_name") or "Session"),
            "driver_code": str(features.get("driver_code") or "Unknown"),
            "lap_number": int(features.get("lap_number") or 0),
            "position": float(features.get("position")) if features.get("position") is not None else np.nan,
            "compound": str(features.get("compound") or "UNKNOWN").upper(),
            "tyre_age": float(features.get("tyre_age")) if features.get("tyre_age") is not None else np.nan,
            "previous_lap_time_seconds": _valid_lap_time(
                features.get("previous_lap_time_seconds")
            ) or np.nan,
            "previous_3_lap_mean_seconds": (
                float(features.get("previous_3_lap_mean_seconds"))
                if features.get("previous_3_lap_mean_seconds") is not None
                else np.nan
            ),
        }
    except (TypeError, ValueError) as error:
        raise ModelServiceError("One or more prediction features have an invalid value.") from error
    if row["year"] < MIN_TRAINING_YEAR or row["lap_number"] < 1:
        raise ModelServiceError("Prediction requires a year from 2000 onward and a completed lap number.")
    if math.isnan(row["previous_lap_time_seconds"]):
        raise ModelServiceError("Prediction requires the latest completed lap time in seconds.")

    with _lock:
        model = _load_model()
        frame = _prepare_frame([row])
        prediction = float(model.predict(frame)[0])
        metadata = _metadata or {}
    if not math.isfinite(prediction):
        raise ModelServiceError("The trained model returned an invalid lap-time estimate.")
    error_estimate = metadata.get("validation_p90_absolute_error_seconds")
    return {
        "predicted_lap_time_seconds": round(prediction, 3),
        "estimated_error_seconds": round(float(error_estimate), 3) if error_estimate is not None else None,
        "model_version": metadata.get("model_version", MODEL_VERSION),
        "device": metadata.get("device", _requested_device()),
    }
