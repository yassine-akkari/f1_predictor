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
import re
import threading
from collections import defaultdict, deque
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models import (
    HistoricalLap,
    HistoricalPitStop,
    HistoricalRace,
    HistoricalRaceWeather,
    HistoricalResult,
    OpenMeteoDailyCache,
    ProviderLap,
    ProviderSession,
)

MODEL_VERSION = "next-lap-catboost-4-weather-residual-rolling-cv"
FEATURE_COLUMNS = [
    "year",
    "session_name",
    "lap_number",
    "race_progress",
    "position",
    "compound",
    "tyre_age",
    "previous_lap_time_seconds",
    "previous_3_lap_mean_seconds",
    "weather_code",
    "temperature_2m_min_c",
    "temperature_2m_max_c",
    "relative_humidity_2m_mean_pct",
    "precipitation_sum_mm",
    "wind_speed_10m_max_kmh",
]
CATEGORICAL_COLUMNS = ["session_name", "compound", "weather_code"]
WEATHER_NUMERIC_COLUMNS = [
    "temperature_2m_min_c",
    "temperature_2m_max_c",
    "relative_humidity_2m_mean_pct",
    "precipitation_sum_mm",
    "wind_speed_10m_max_kmh",
]
MIN_TRAINING_ROWS = 1_000
MAX_TRAINING_EXAMPLES = 600_000
MIN_LAP_SECONDS = 50.0
MAX_LAP_SECONDS = 200.0
MIN_TRAINING_YEAR = 2018
MAX_ITERATIONS = 900
EARLY_STOPPING_ROUNDS = 60
MIN_SAFE_WEATHER_COVERAGE = 0.50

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
        current_artifact = (
            path_exists
            and _metadata is not None
            and _metadata.get("model_version") == MODEL_VERSION
        )
        beats_baseline = bool((_metadata or {}).get("beats_baseline", False))
        trained = current_artifact and beats_baseline
        if path_error:
            message = path_error
        elif trained:
            message = (
                f"Passed rolling CV ({', '.join(map(str, (_metadata or {}).get('rolling_cv_years', [])))}): "
                f"{(_metadata or {}).get('rolling_cv_mae_seconds'):.3f}s vs "
                f"{(_metadata or {}).get('rolling_cv_baseline_name')} "
                f"{(_metadata or {}).get('rolling_cv_baseline_mae_seconds'):.3f}s; "
                f"final {(_metadata or {}).get('holdout_year')} holdout: "
                f"{(_metadata or {}).get('validation_mae_seconds'):.3f}s vs "
                f"{(_metadata or {}).get('baseline_name')} "
                f"{(_metadata or {}).get('baseline_mae_seconds'):.3f}s; "
                f"iteration count {(_metadata or {}).get('iteration_count')}, "
                f"generalization gap {(_metadata or {}).get('generalization_gap_seconds'):.3f}s."
            )
        elif current_artifact and not beats_baseline:
            message = (
                "Validation gate failed; predictions are disabled. Rolling CV: "
                f"{(_metadata or {}).get('rolling_cv_mae_seconds', float('nan')):.3f}s vs best baseline "
                f"{(_metadata or {}).get('rolling_cv_baseline_mae_seconds', float('nan')):.3f}s; "
                f"{(_metadata or {}).get('holdout_year')} holdout: "
                f"{(_metadata or {}).get('validation_mae_seconds', float('nan')):.3f}s vs best baseline "
                f"{(_metadata or {}).get('baseline_mae_seconds', float('nan')):.3f}s; "
                f"generalization gap "
                f"{(_metadata or {}).get('generalization_gap_seconds', float('nan')):.3f}s."
            )
        elif path_exists and _metadata is not None and _metadata.get("model_version") != MODEL_VERSION:
            message = "The saved model uses an older feature set. Retrain it before requesting predictions."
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
            "training_mae_seconds": (_metadata or {}).get("training_mae_seconds"),
            "baseline_mae_seconds": (_metadata or {}).get("baseline_mae_seconds"),
            "baseline_name": (_metadata or {}).get("baseline_name"),
            "previous_lap_baseline_mae_seconds": (_metadata or {}).get("previous_lap_baseline_mae_seconds"),
            "rolling_three_lap_baseline_mae_seconds": (_metadata or {}).get("rolling_three_lap_baseline_mae_seconds"),
            "rolling_cv_mae_seconds": (_metadata or {}).get("rolling_cv_mae_seconds"),
            "rolling_cv_baseline_mae_seconds": (_metadata or {}).get("rolling_cv_baseline_mae_seconds"),
            "rolling_cv_baseline_name": (_metadata or {}).get("rolling_cv_baseline_name"),
            "rolling_cv_previous_lap_baseline_mae_seconds": (_metadata or {}).get("rolling_cv_previous_lap_baseline_mae_seconds"),
            "rolling_cv_rolling_three_lap_baseline_mae_seconds": (_metadata or {}).get("rolling_cv_rolling_three_lap_baseline_mae_seconds"),
            "rolling_cv_improvement_over_baseline_percent": (_metadata or {}).get("rolling_cv_improvement_over_baseline_percent"),
            "rolling_cv_years": (_metadata or {}).get("rolling_cv_years", []),
            "fold_metrics": (_metadata or {}).get("fold_metrics", []),
            "iteration_count": (_metadata or {}).get("iteration_count"),
            "cv_beats_baseline": (_metadata or {}).get("cv_beats_baseline", False),
            "holdout_beats_baseline": (_metadata or {}).get("holdout_beats_baseline", False),
            "beats_baseline": beats_baseline,
            "improvement_over_baseline_percent": (_metadata or {}).get("improvement_over_baseline_percent"),
            "generalization_gap_seconds": (_metadata or {}).get("generalization_gap_seconds"),
            "validation_policy": (_metadata or {}).get("validation_policy"),
            "model_version": (_metadata or {}).get("model_version", MODEL_VERSION),
            "holdout_year": (_metadata or {}).get("holdout_year"),
            "safe_weather_examples": (_metadata or {}).get("safe_weather_examples", 0),
            "safe_weather_groups": (_metadata or {}).get("safe_weather_groups", 0),
            "weather_coverage_pct": (_metadata or {}).get("weather_coverage_pct"),
            "weather_coverage_by_year": (_metadata or {}).get("weather_coverage_by_year", []),
            "identity_features_excluded": True,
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


def _normalize_event_name(value: str | None) -> str:
    """Match the weather service's strict normalized event-name rule."""
    return re.sub(r"[^a-z0-9]+", " ", str(value or "").casefold()).strip()


def _optional_finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _weather_features(source: Mapping[str, Any]) -> dict[str, Any]:
    weather_fields = (
        "weather_code",
        *WEATHER_NUMERIC_COLUMNS,
    )
    safe = bool(source.get("weather_prediction_safe", source.get("prediction_safe", False)))
    available = bool(source.get("weather_available", source.get("available", True)))
    has_values = any(source.get(name) is not None for name in weather_fields)
    safe = safe and available and has_values
    if not safe:
        values: dict[str, Any] = {
            "weather_code": "UNKNOWN",
            **{name: np.nan for name in WEATHER_NUMERIC_COLUMNS},
        }
    else:
        code = source.get("weather_code")
        code_number = _optional_finite_float(code)
        code_value = str(int(code_number)) if code_number is not None else "UNKNOWN"
        values = {"weather_code": code_value}
        for name in WEATHER_NUMERIC_COLUMNS:
            number = _optional_finite_float(source.get(name))
            values[name] = number if number is not None else np.nan
    values["_weather_safe"] = safe
    values["_weather_linked"] = bool(source.get("weather_linked", safe))
    values["_weather_source_name"] = source.get("weather_source_name")
    values["_weather_dataset_kind"] = source.get("weather_dataset_kind")
    values["_weather_group"] = source.get("weather_group")
    return values


def _make_features(source: Mapping[str, Any], recent_times: deque[float]) -> dict[str, Any]:
    mean_recent = float(np.mean(recent_times)) if recent_times else np.nan
    previous_lap = _valid_lap_time(source.get("lap_time_seconds"))
    lap_number = int(source.get("lap_number") or 0)
    progress = _optional_finite_float(source.get("race_progress"))
    if progress is None:
        total_laps = _optional_finite_float(source.get("total_laps"))
        progress = lap_number / total_laps if total_laps and total_laps > 0 else np.nan
    if not math.isnan(progress):
        progress = min(max(progress, 0.0), 1.0)
    features = {
        "year": int(source.get("year") or 0),
        "session_name": str(source.get("session_name") or "Race"),
        "lap_number": lap_number,
        "race_progress": progress,
        "position": float(source.get("position")) if source.get("position") is not None else np.nan,
        "compound": str(source.get("compound") or "UNKNOWN").upper(),
        "tyre_age": float(source.get("tyre_age")) if source.get("tyre_age") is not None else np.nan,
        "previous_lap_time_seconds": previous_lap if previous_lap is not None else np.nan,
        "previous_3_lap_mean_seconds": mean_recent,
    }
    features.update(_weather_features(source))
    return features


def _weather_coverage_summary(examples: list[dict[str, Any]]) -> dict[str, Any]:
    by_year: dict[int, dict[str, Any]] = {}
    by_source: dict[tuple[str, str], dict[str, Any]] = {}
    for example in examples:
        year = int(example["year"])
        year_entry = by_year.setdefault(
            year,
            {
                "year": year,
                "examples": 0,
                "safe_examples": 0,
                "linked_examples": 0,
                "unsafe_or_missing_examples": 0,
                "safe_groups": set(),
                "linked_groups": set(),
                "source_counts": defaultdict(int),
                "dataset_counts": defaultdict(int),
            },
        )
        year_entry["examples"] += 1
        group = example.get("_weather_group")
        if example.get("_weather_linked"):
            year_entry["linked_examples"] += 1
            if group is not None:
                year_entry["linked_groups"].add(group)
        if example.get("_weather_safe"):
            year_entry["safe_examples"] += 1
            if group is not None:
                year_entry["safe_groups"].add(group)
        else:
            year_entry["unsafe_or_missing_examples"] += 1
        source_name = str(example.get("_weather_source_name") or "unmatched")
        dataset_kind = str(example.get("_weather_dataset_kind") or "unmatched")
        source_entry = by_source.setdefault(
            (source_name, dataset_kind),
            {"source_name": source_name, "dataset_kind": dataset_kind, "examples": 0, "safe_examples": 0},
        )
        source_entry["examples"] += 1
        if example.get("_weather_safe"):
            source_entry["safe_examples"] += 1
        year_entry["source_counts"][source_name] += 1
        year_entry["dataset_counts"][dataset_kind] += 1

    by_year_rows = []
    for year in sorted(by_year):
        entry = by_year[year]
        total = entry["examples"]
        by_year_rows.append(
            {
                "year": year,
                "examples": total,
                "safe_weather_examples": entry["safe_examples"],
                "linked_weather_examples": entry["linked_examples"],
                "unsafe_or_missing_examples": entry["unsafe_or_missing_examples"],
                "safe_weather_groups": len(entry["safe_groups"]),
                "linked_weather_groups": len(entry["linked_groups"]),
                "safe_coverage_pct": round(entry["safe_examples"] / total * 100, 2) if total else 0.0,
                "source_counts": dict(sorted(entry["source_counts"].items())),
                "dataset_kind_counts": dict(sorted(entry["dataset_counts"].items())),
            }
        )

    total_examples = len(examples)
    safe_examples = sum(row["safe_weather_examples"] for row in by_year_rows)
    safe_groups = {
        example.get("_weather_group")
        for example in examples
        if example.get("_weather_safe") and example.get("_weather_group") is not None
    }
    linked_groups = {
        example.get("_weather_group")
        for example in examples
        if example.get("_weather_linked") and example.get("_weather_group") is not None
    }
    return {
        "total_examples": total_examples,
        "safe_weather_examples": safe_examples,
        "safe_coverage_pct": round(safe_examples / total_examples * 100, 2) if total_examples else 0.0,
        "safe_weather_groups": len(safe_groups),
        "linked_weather_groups": len(linked_groups),
        "by_year": by_year_rows,
        "by_source_and_dataset_kind": sorted(
            by_source.values(), key=lambda row: (row["source_name"], row["dataset_kind"])
        ),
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

    weather_stmt = (
        select(
            HistoricalRace.race_id,
            HistoricalRace.year,
            HistoricalRace.name,
            HistoricalRaceWeather.weather_cache_key,
            OpenMeteoDailyCache.dataset_kind,
            OpenMeteoDailyCache.weather_code,
            OpenMeteoDailyCache.temperature_2m_min_c,
            OpenMeteoDailyCache.temperature_2m_max_c,
            OpenMeteoDailyCache.relative_humidity_2m_mean_pct,
            OpenMeteoDailyCache.precipitation_sum_mm,
            OpenMeteoDailyCache.wind_speed_10m_max_kmh,
            OpenMeteoDailyCache.available,
            OpenMeteoDailyCache.prediction_safe,
            OpenMeteoDailyCache.source_name,
        )
        .select_from(HistoricalRace)
        .outerjoin(HistoricalRaceWeather, HistoricalRaceWeather.race_id == HistoricalRace.race_id)
        .outerjoin(
            OpenMeteoDailyCache,
            HistoricalRaceWeather.weather_cache_key == OpenMeteoDailyCache.cache_key,
        )
        .where(HistoricalRace.year >= MIN_TRAINING_YEAR)
    )
    weather_by_race_id: dict[int, dict[str, Any]] = {}
    event_races: dict[tuple[int, str], list[int]] = defaultdict(list)
    for row in db.execute(weather_stmt):
        race_id = int(row.race_id)
        year = int(row.year)
        cache_linked = row.weather_cache_key is not None
        weather_by_race_id[race_id] = {
            "weather_code": row.weather_code,
            "temperature_2m_min_c": row.temperature_2m_min_c,
            "temperature_2m_max_c": row.temperature_2m_max_c,
            "relative_humidity_2m_mean_pct": row.relative_humidity_2m_mean_pct,
            "precipitation_sum_mm": row.precipitation_sum_mm,
            "wind_speed_10m_max_kmh": row.wind_speed_10m_max_kmh,
            "weather_prediction_safe": bool(row.available and row.prediction_safe),
            "weather_available": bool(row.available),
            "weather_linked": cache_linked,
            "weather_source_name": row.source_name,
            "weather_dataset_kind": row.dataset_kind,
        }
        normalized_name = _normalize_event_name(row.name)
        if normalized_name:
            event_races[(year, normalized_name)].append(race_id)

    historical_race_laps = {
        int(row.race_id): int(row.total_laps)
        for row in db.execute(
            select(
                HistoricalResult.race_id,
                func.max(HistoricalResult.laps).label("total_laps"),
            )
            .where(HistoricalResult.laps > 0)
            .group_by(HistoricalResult.race_id)
        )
        if row.total_laps is not None
    }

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
        )
        .join(HistoricalRace, HistoricalRace.race_id == HistoricalLap.race_id)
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
            "session_name": "Race",
            "lap_number": lap_number,
            "position": row.position,
            "compound": "UNKNOWN",
            "tyre_age": None,
            "lap_time_seconds": target,
            "total_laps": historical_race_laps.get(group[0]),
            "weather_group": ("RaceData", str(group[0])),
            **weather_by_race_id.get(group[0], {}),
        }
        recent_times.append(target)

    provider_weather: dict[int, dict[str, Any]] = {}
    for session in db.execute(
        select(
            ProviderSession.id,
            ProviderSession.year,
            ProviderSession.meeting_name,
            ProviderSession.session_name,
        )
    ):
        # RaceData weather is for the race date; avoid applying Sunday's forecast
        # to practice or qualifying sessions held on other days.
        if _normalize_event_name(session.session_name) != "race":
            continue
        normalized_name = _normalize_event_name(session.meeting_name)
        matches = event_races.get((int(session.year), normalized_name), [])
        if len(matches) == 1:
            provider_weather[int(session.id)] = dict(weather_by_race_id.get(matches[0], {}))
        else:
            provider_weather[int(session.id)] = {}

    provider_session_laps = {
        int(row.session_id): int(row.total_laps)
        for row in db.execute(
            select(
                ProviderLap.session_id,
                func.max(ProviderLap.lap_number).label("total_laps"),
            ).group_by(ProviderLap.session_id)
        )
        if row.total_laps is not None
    }

    provider_stmt = (
        select(
            ProviderSession.id.label("session_id"),
            ProviderSession.year,
            ProviderSession.session_name,
            ProviderSession.provider,
            ProviderLap.driver_number,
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
            "session_name": str(row.session_name or "Session"),
            "lap_number": lap_number,
            "position": row.position,
            "compound": str(row.compound or "UNKNOWN"),
            "tyre_age": row.tyre_age,
            "lap_time_seconds": target,
            "total_laps": provider_session_laps.get(group[0]),
            "weather_group": ("provider", str(group[0])),
            **provider_weather.get(group[0], {}),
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


def _new_model(CatBoostRegressor, device: str, iterations: int):
    parameters: dict[str, Any] = {
        "iterations": iterations,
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
        parameters.update(devices="0", gpu_ram_part=0.72)
    return CatBoostRegressor(**parameters)


def _mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    return float(np.mean(np.abs(predicted - actual)))


def _predict_absolute_lap_times(model, frame) -> np.ndarray:
    previous_times = frame["previous_lap_time_seconds"].to_numpy(dtype=np.float64)
    residual_predictions = np.asarray(model.predict(frame), dtype=np.float64)
    return previous_times + residual_predictions


def train_model(db: Session) -> dict[str, Any]:
    """Select iterations on rolling seasons, then evaluate the newest season once."""
    global _model, _metadata
    with _lock:
        examples, targets, archive_races, provider_sessions = _collect_examples(db)
        weather_coverage = _weather_coverage_summary(examples)
        if len(examples) < MIN_TRAINING_ROWS:
            raise ModelServiceError(
                f"Only {len(examples):,} consecutive-lap examples are available; "
                f"at least {MIN_TRAINING_ROWS:,} are required. Import more historical or provider sessions."
            )
        if weather_coverage["safe_coverage_pct"] < MIN_SAFE_WEATHER_COVERAGE * 100:
            raise ModelServiceError(
                "Forecast-safe Open-Meteo weather is linked to only "
                f"{weather_coverage['safe_weather_examples']:,} of {weather_coverage['total_examples']:,} "
                f"training examples ({weather_coverage['safe_coverage_pct']:.1f}%). "
                "Enrich the historical race forecasts before training; observed weather is excluded "
                "to prevent future information from leaking into lap predictions."
            )

        years = np.asarray([int(row["year"]) for row in examples], dtype=np.int32)
        available_years = sorted(int(year) for year in np.unique(years))
        if len(available_years) < 4:
            raise ModelServiceError(
                "Training needs at least four modern seasons: three rolling validation seasons "
                "plus a final holdout season. Import more data from 2018 onward."
            )
        holdout_year = available_years[-1]
        rolling_cv_years = available_years[-4:-1]
        coverage_by_year = {row["year"]: row for row in weather_coverage["by_year"]}
        for validation_year in [*rolling_cv_years, holdout_year]:
            year_coverage = coverage_by_year.get(validation_year, {})
            if year_coverage.get("safe_coverage_pct", 0.0) < 25.0:
                raise ModelServiceError(
                    f"Only {year_coverage.get('safe_coverage_pct', 0.0):.1f}% of {validation_year} "
                    "validation examples have forecast-safe weather. Add forecast coverage for every "
                    "validation season before training."
                )
        final_train_mask = years < holdout_year
        final_valid_mask = years == holdout_year
        training_rows = int(final_train_mask.sum())
        validation_rows = int(final_valid_mask.sum())
        if training_rows < MIN_TRAINING_ROWS or validation_rows < 100:
            raise ModelServiceError(
                "The newest season needs at least 100 holdout laps and earlier seasons need "
                "at least 1,000 training laps. Import more data before training."
            )

        device = _resolve_training_device()
        CatBoostRegressor = _catboost_regressor()
        frame = _prepare_frame(examples)
        lap_targets = np.asarray(targets, dtype=np.float32)
        previous_times = frame["previous_lap_time_seconds"].to_numpy(dtype=np.float32)
        residual_targets = lap_targets - previous_times
        all_previous_times = previous_times.astype(np.float64)
        rolling_means = frame["previous_3_lap_mean_seconds"].to_numpy(dtype=np.float64)

        fold_metrics: list[dict[str, Any]] = []
        fold_iterations: list[int] = []
        try:
            for fold_year in rolling_cv_years:
                fold_train_mask = years < fold_year
                fold_valid_mask = years == fold_year
                fold_training_rows = int(fold_train_mask.sum())
                fold_validation_rows = int(fold_valid_mask.sum())
                if fold_training_rows < MIN_TRAINING_ROWS or fold_validation_rows < 100:
                    raise ModelServiceError(
                        f"The {fold_year} rolling fold needs at least 1,000 earlier training laps "
                        "and 100 validation laps. Import more modern seasons."
                    )

                fold_model = _new_model(CatBoostRegressor, device, MAX_ITERATIONS)
                fold_model.fit(
                    frame.loc[fold_train_mask],
                    residual_targets[fold_train_mask],
                    cat_features=CATEGORICAL_COLUMNS,
                    eval_set=(frame.loc[fold_valid_mask], residual_targets[fold_valid_mask]),
                    early_stopping_rounds=EARLY_STOPPING_ROUNDS,
                    verbose=False,
                )
                best_iteration = fold_model.get_best_iteration()
                if best_iteration is None or int(best_iteration) < 0:
                    selected_iterations = int(getattr(fold_model, "tree_count_", MAX_ITERATIONS))
                else:
                    selected_iterations = int(best_iteration) + 1
                selected_iterations = max(1, min(selected_iterations, MAX_ITERATIONS))
                fold_iterations.append(selected_iterations)

                fold_actual = lap_targets[fold_valid_mask].astype(np.float64)
                fold_previous = all_previous_times[fold_valid_mask]
                fold_predictions = _predict_absolute_lap_times(
                    fold_model, frame.loc[fold_valid_mask]
                )
                fold_model_mae = _mae(fold_actual, fold_predictions)
                fold_previous_mae = _mae(fold_actual, fold_previous)
                fold_rolling_mae = _mae(fold_actual, rolling_means[fold_valid_mask])
                if fold_previous_mae <= fold_rolling_mae:
                    fold_baseline_mae = fold_previous_mae
                    fold_baseline_name = "previous-lap"
                else:
                    fold_baseline_mae = fold_rolling_mae
                    fold_baseline_name = "rolling-three-lap-mean"
                fold_metrics.append(
                    {
                        "year": fold_year,
                        "training_rows": fold_training_rows,
                        "validation_rows": fold_validation_rows,
                        "selected_iterations": selected_iterations,
                        "model_mae_seconds": round(fold_model_mae, 4),
                        "previous_lap_baseline_mae_seconds": round(fold_previous_mae, 4),
                        "rolling_three_lap_baseline_mae_seconds": round(fold_rolling_mae, 4),
                        "best_baseline_mae_seconds": round(fold_baseline_mae, 4),
                        "best_baseline_name": fold_baseline_name,
                        "beats_baseline": fold_model_mae < fold_baseline_mae,
                    }
                )
                del fold_model

            iteration_count = max(1, int(round(float(np.median(fold_iterations)))))
            final_model = _new_model(CatBoostRegressor, device, iteration_count)
            # No eval_set and no early stopping here: the latest season stays untouched
            # until the final model has a fixed iteration count.
            final_model.fit(
                frame.loc[final_train_mask],
                residual_targets[final_train_mask],
                cat_features=CATEGORICAL_COLUMNS,
                verbose=False,
            )
            final_valid_frame = frame.loc[final_valid_mask]
            final_predictions = _predict_absolute_lap_times(final_model, final_valid_frame)
            training_predictions = _predict_absolute_lap_times(
                final_model, frame.loc[final_train_mask]
            )
        except ModelServiceError:
            raise
        except Exception as error:
            _logger.exception("CatBoost %s rolling training failed", device)
            if device == "GPU":
                raise ModelServiceError(
                    "CatBoost GPU training failed. Confirm the NVIDIA GPU driver and CUDA-compatible "
                    "CatBoost runtime, then retry. The model was not silently switched to CPU."
                ) from error
            raise ModelServiceError("CatBoost CPU training failed. Check the API logs and retry.") from error

        final_actual = lap_targets[final_valid_mask].astype(np.float64)
        final_mae = _mae(final_actual, final_predictions)
        training_mae = _mae(
            lap_targets[final_train_mask].astype(np.float64), training_predictions
        )
        final_previous_mae = _mae(final_actual, all_previous_times[final_valid_mask])
        final_rolling_mae = _mae(final_actual, rolling_means[final_valid_mask])
        if final_previous_mae <= final_rolling_mae:
            baseline_mae = final_previous_mae
            baseline_name = "previous-lap"
        else:
            baseline_mae = final_rolling_mae
            baseline_name = "rolling-three-lap-mean"

        rolling_cv_mae = float(np.mean([fold["model_mae_seconds"] for fold in fold_metrics]))
        rolling_cv_previous_mae = float(
            np.mean([fold["previous_lap_baseline_mae_seconds"] for fold in fold_metrics])
        )
        rolling_cv_rolling_mae = float(
            np.mean([fold["rolling_three_lap_baseline_mae_seconds"] for fold in fold_metrics])
        )
        if rolling_cv_previous_mae <= rolling_cv_rolling_mae:
            rolling_cv_baseline_mae = rolling_cv_previous_mae
            rolling_cv_baseline_name = "previous-lap"
        else:
            rolling_cv_baseline_mae = rolling_cv_rolling_mae
            rolling_cv_baseline_name = "rolling-three-lap-mean"

        cv_beats_baseline = rolling_cv_mae < rolling_cv_baseline_mae
        holdout_beats_baseline = final_mae < baseline_mae
        beats_baseline = cv_beats_baseline and holdout_beats_baseline
        improvement = (baseline_mae - final_mae) / baseline_mae * 100 if baseline_mae else 0.0
        cv_improvement = (
            (rolling_cv_baseline_mae - rolling_cv_mae) / rolling_cv_baseline_mae * 100
            if rolling_cv_baseline_mae
            else 0.0
        )
        p90_error = float(np.quantile(np.abs(final_predictions - final_actual), 0.90))
        metadata = {
            "model_version": MODEL_VERSION,
            "device": device,
            "training_rows": training_rows,
            "validation_rows": validation_rows,
            "source_sessions": len(provider_sessions),
            "safe_weather_examples": weather_coverage["safe_weather_examples"],
            "safe_weather_groups": weather_coverage["safe_weather_groups"],
            "weather_coverage_pct": weather_coverage["safe_coverage_pct"],
            "weather_coverage_by_year": weather_coverage["by_year"],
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
            "rolling_cv_years": rolling_cv_years,
            "fold_metrics": fold_metrics,
            "iteration_count": iteration_count,
            "rolling_cv_mae_seconds": round(rolling_cv_mae, 4),
            "rolling_cv_previous_lap_baseline_mae_seconds": round(rolling_cv_previous_mae, 4),
            "rolling_cv_rolling_three_lap_baseline_mae_seconds": round(rolling_cv_rolling_mae, 4),
            "rolling_cv_baseline_mae_seconds": round(rolling_cv_baseline_mae, 4),
            "rolling_cv_baseline_name": rolling_cv_baseline_name,
            "rolling_cv_improvement_over_baseline_percent": round(cv_improvement, 2),
            "cv_beats_baseline": cv_beats_baseline,
            "validation_mae_seconds": round(final_mae, 4),
            "training_mae_seconds": round(training_mae, 4),
            "previous_lap_baseline_mae_seconds": round(final_previous_mae, 4),
            "rolling_three_lap_baseline_mae_seconds": round(final_rolling_mae, 4),
            "baseline_mae_seconds": round(baseline_mae, 4),
            "baseline_name": baseline_name,
            "holdout_beats_baseline": holdout_beats_baseline,
            "beats_baseline": beats_baseline,
            "improvement_over_baseline_percent": round(improvement, 2),
            "generalization_gap_seconds": round(final_mae - training_mae, 4),
            "validation_p90_absolute_error_seconds": round(p90_error, 4),
            "validation_policy": (
                "Modern-era rows from 2018 onward; the three seasons preceding the newest available "
                "season select iterations with whole-season rolling-origin folds. The newest season "
                "is evaluated once after final fitting; driver and event identifiers are excluded."
            ),
            "identity_features_excluded": True,
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }

        path = _model_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        temp_model_path = path.with_name(path.stem + ".tmp" + path.suffix)
        temp_metadata_path = _metadata_path().with_name(_metadata_path().stem + ".tmp.json")
        try:
            final_model.save_model(str(temp_model_path), format="cbm")
            temp_metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
            temp_model_path.replace(path)
            temp_metadata_path.replace(_metadata_path())
        except OSError as error:
            _logger.exception("Could not save the trained lap-time model")
            temp_model_path.unlink(missing_ok=True)
            temp_metadata_path.unlink(missing_ok=True)
            raise ModelServiceError("Could not save the trained model. Check backend artifact-folder permissions.") from error

        _model = final_model if beats_baseline else None
        _metadata = metadata
        return get_model_status()


def _load_model():
    global _model, _metadata
    if _model is not None:
        if _metadata is None or _metadata.get("model_version") != MODEL_VERSION:
            raise ModelServiceError("The cached model uses an older feature set. Retrain the model first.")
        if not _metadata.get("beats_baseline", False):
            raise ModelServiceError(
                "The model did not beat both the rolling-season and final-holdout baselines; "
                "predictions are disabled."
            )
        return _model
    path = _model_path()
    metadata = _read_metadata()
    if not path.is_file() or metadata is None:
        raise ModelServiceError("No trained next-lap model is available. Train the model first.")
    if metadata.get("model_version") != MODEL_VERSION:
        raise ModelServiceError("The saved model uses an older feature set. Retrain the model first.")
    if not metadata.get("beats_baseline", False):
        raise ModelServiceError(
            "The model did not beat both the rolling-season and final-holdout baselines; "
            "predictions are disabled."
        )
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
    """Predict one lap from the supplied pre-lap scenario and forecast-safe weather."""
    if not isinstance(features, Mapping):
        raise ModelServiceError("Prediction features must be an object.")
    try:
        year = int(features.get("year") or 0)
        lap_number = int(features.get("lap_number") or 0)
        total_laps = int(features.get("total_laps") or 0)
        if total_laps < 1 or lap_number > total_laps:
            raise ValueError("Race lap must be between 1 and total laps.")
        progress = min(max(lap_number / total_laps, 0.0), 1.0)
        previous_lap = _valid_lap_time(features.get("previous_lap_time_seconds"))
        recent_mean = _valid_lap_time(features.get("previous_3_lap_mean_seconds"))
        weather = _weather_features(features)
        row = {
            "year": year,
            "session_name": str(features.get("session_name") or "Race"),
            "lap_number": lap_number,
            "race_progress": progress,
            "position": float(features.get("position")) if features.get("position") is not None else np.nan,
            "compound": str(features.get("compound") or "UNKNOWN").upper(),
            "tyre_age": float(features.get("tyre_age")) if features.get("tyre_age") is not None else np.nan,
            "previous_lap_time_seconds": previous_lap if previous_lap is not None else np.nan,
            "previous_3_lap_mean_seconds": recent_mean if recent_mean is not None else np.nan,
            "weather_code": weather["weather_code"],
            **{name: weather[name] for name in WEATHER_NUMERIC_COLUMNS},
        }
    except (TypeError, ValueError) as error:
        raise ModelServiceError("One or more prediction features have an invalid value.") from error
    if year < MIN_TRAINING_YEAR or lap_number < 1:
        raise ModelServiceError("Prediction requires a race date from 2018 onward and a valid race lap.")
    if math.isnan(row["previous_lap_time_seconds"]):
        raise ModelServiceError("Prediction requires the latest completed lap time in seconds.")
    if not weather["_weather_safe"]:
        raise ModelServiceError("Prediction requires forecast-safe weather or a user-supplied pre-race forecast.")

    with _lock:
        model = _load_model()
        frame = _prepare_frame([row])
        residual = float(model.predict(frame)[0])
        prediction = float(row["previous_lap_time_seconds"]) + residual
        metadata = _metadata or {}
    if not math.isfinite(prediction):
        raise ModelServiceError("The trained model returned an invalid lap-time estimate.")
    error_estimate = metadata.get("validation_p90_absolute_error_seconds")
    return {
        "predicted_lap_time_seconds": round(prediction, 3),
        "estimated_error_seconds": round(float(error_estimate), 3) if error_estimate is not None else None,
        "model_version": metadata.get("model_version", MODEL_VERSION),
        "device": metadata.get("device", _requested_device()),
        "weather_prediction_safe": weather["_weather_safe"],
        "weather_source_name": features.get("weather_source_name") or "User-supplied forecast",
        "race_progress": round(progress, 4),
    }
