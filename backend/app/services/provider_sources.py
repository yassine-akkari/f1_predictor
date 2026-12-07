from __future__ import annotations

import json
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from sqlalchemy import delete, insert, select
from sqlalchemy.orm import Session

from app.models import DataImport, ProviderLap, ProviderSession

OPENF1_BASE = "https://api.openf1.org/v1"
_openf1_lock = threading.Lock()
_openf1_last_call = 0.0
_openf1_cache: dict[str, tuple[float, Any]] = {}
_OPENF1_MIN_INTERVAL_SECONDS = 2.4  # Stay below the public 30-requests/minute limit.
_MAX_RESPONSE_BYTES = 10 * 1024 * 1024


class ProviderError(RuntimeError):
    pass


def _openf1_get(endpoint: str, params: dict[str, Any]) -> Any:
    global _openf1_last_call
    query = urlencode(params)
    cache_key = endpoint + "?" + query
    now = time.monotonic()
    cached = _openf1_cache.get(cache_key)
    if cached and now - cached[0] < 60:
        return cached[1]

    with _openf1_lock:
        elapsed = time.monotonic() - _openf1_last_call
        if elapsed < _OPENF1_MIN_INTERVAL_SECONDS:
            time.sleep(_OPENF1_MIN_INTERVAL_SECONDS - elapsed)
        request = Request(
            f"{OPENF1_BASE}/{endpoint}?{query}",
            headers={"Accept": "application/json", "User-Agent": "F1-Strategy-Lab/0.1"},
        )
        try:
            with urlopen(request, timeout=12) as response:
                payload = response.read(_MAX_RESPONSE_BYTES + 1)
                _openf1_last_call = time.monotonic()
        except HTTPError as error:
            _openf1_last_call = time.monotonic()
            if error.code == 429:
                raise ProviderError("OpenF1 rate limit reached; wait before fetching another session.") from error
            raise ProviderError(f"OpenF1 returned HTTP {error.code}.") from error
        except (URLError, TimeoutError) as error:
            _openf1_last_call = time.monotonic()
            raise ProviderError("OpenF1 could not be reached from the API server.") from error
        if len(payload) > _MAX_RESPONSE_BYTES:
            raise ProviderError("OpenF1 returned more data than this importer accepts.")
        try:
            result = json.loads(payload)
        except json.JSONDecodeError as error:
            raise ProviderError("OpenF1 returned an invalid JSON response.") from error
        _openf1_cache[cache_key] = (time.monotonic(), result)
        return result


def list_openf1_sessions(year: int, current_year: int) -> list[dict]:
    if year < 2023 or year > current_year:
        raise ValueError("OpenF1 historical sessions are available here for 2023 through the current year.")
    sessions = _openf1_get("sessions", {"year": year})
    if not isinstance(sessions, list):
        raise ProviderError("OpenF1 returned an unexpected sessions response.")
    return sessions[:250]


def import_openf1_session(session_key: int, db: Session) -> dict:
    session_rows = _openf1_get("sessions", {"session_key": session_key})
    if not isinstance(session_rows, list) or not session_rows:
        raise ValueError("OpenF1 did not find that session. Historical sessions start in 2023.")
    source_session = session_rows[0]
    year = int(source_session.get("year") or 0)
    if year < 2023:
        raise ValueError("Only historical OpenF1 sessions from 2023 onward are supported.")

    meeting_key = source_session.get("meeting_key")
    meeting_rows = (
        _openf1_get("meetings", {"meeting_key": meeting_key})
        if meeting_key is not None
        else []
    )
    meeting = meeting_rows[0] if isinstance(meeting_rows, list) and meeting_rows else {}

    laps = _openf1_get("laps", {"session_key": session_key})
    drivers = _openf1_get("drivers", {"session_key": session_key})
    stints = _openf1_get("stints", {"session_key": session_key})
    if not isinstance(laps, list) or not isinstance(drivers, list) or not isinstance(stints, list):
        raise ProviderError("OpenF1 returned an unexpected session detail response.")

    driver_by_number = {str(item.get("driver_number")): item for item in drivers}
    stints_by_number: dict[str, list[dict]] = {}
    for stint in stints:
        stints_by_number.setdefault(str(stint.get("driver_number")), []).append(stint)

    normalized: list[dict] = []
    for lap in laps:
        duration = lap.get("lap_duration")
        lap_number = lap.get("lap_number")
        driver_number = str(lap.get("driver_number", ""))
        if duration is None or lap_number is None or not driver_number:
            continue
        try:
            duration = float(duration)
            lap_number = int(lap_number)
        except (TypeError, ValueError):
            continue
        if not 40 < duration < 300 or lap_number < 1:
            continue
        driver = driver_by_number.get(driver_number, {})
        tyre = next(
            (
                stint
                for stint in stints_by_number.get(driver_number, [])
                if int(stint.get("lap_start") or 0) <= lap_number <= int(stint.get("lap_end") or 0)
            ),
            {},
        )
        tyre_age_at_stint_start = _optional_int(tyre.get("tyre_age_at_start"))
        stint_lap_start = _optional_int(tyre.get("lap_start"))
        normalized.append(
            {
                "driver_number": driver_number,
                "driver_code": driver.get("name_acronym"),
                "driver_name": driver.get("full_name"),
                "lap_number": lap_number,
                "lap_time_seconds": duration,
                "position": _optional_int(lap.get("position")),
                "compound": tyre.get("compound"),
                "tyre_age": (
                    tyre_age_at_stint_start + lap_number - stint_lap_start
                    if tyre_age_at_stint_start is not None and stint_lap_start is not None
                    else None
                ),
                "is_pit_out_lap": bool(lap.get("is_pit_out_lap", False)),
            }
        )

    external_key = str(session_key)
    meeting_name = str(
        meeting.get("meeting_name")
        or source_session.get("meeting_name")
        or " · ".join(
            part for part in [source_session.get("country_name"), source_session.get("circuit_short_name")]
            if part
        )
        or "OpenF1 session"
    )
    session_name = str(source_session.get("session_name") or "Session")
    _replace_provider_session(
        db,
        provider="openf1",
        external_key=external_key,
        year=year,
        meeting_name=meeting_name,
        session_name=session_name,
        session_date=source_session.get("date_start"),
        laps=normalized,
    )
    return {
        "provider": "openf1",
        "external_key": external_key,
        "year": year,
        "meeting_name": meeting_name,
        "session_name": session_name,
        "lap_count": len(normalized),
        "classification": "historical measured data",
    }


def _optional_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def list_fastf1_schedule(year: int, current_year: int) -> list[dict]:
    if year < 2018 or year > current_year:
        raise ValueError("FastF1 detailed session data is supported here from 2018 through the current year.")
    fastf1 = _fastf1_module()
    try:
        _enable_fastf1_cache(fastf1)
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    except Exception as error:
        raise ProviderError("FastF1 could not load the event schedule. Check network access and F1TV authentication.") from error

    session_keys = {"Practice 1": "FP1", "Practice 2": "FP2", "Practice 3": "FP3", "Qualifying": "Q", "Sprint": "S", "Sprint Shootout": "SQ", "Race": "R"}
    events: list[dict] = []
    for _, event in schedule.iterrows():
        sessions = []
        for index in range(1, 6):
            label = event.get(f"Session{index}")
            if label and str(label) != "nan":
                label = str(label)
                sessions.append({"name": label, "identifier": session_keys.get(label, label)})
        events.append(
            {
                "round": int(event.get("RoundNumber") or 0),
                "event_name": str(event.get("EventName") or "Grand Prix"),
                "country": str(event.get("Country") or ""),
                "location": str(event.get("Location") or ""),
                "sessions": sessions,
            }
        )
    return events


def import_fastf1_session(year: int, round_number: int, identifier: str, db: Session) -> dict:
    fastf1 = _fastf1_module()
    try:
        _enable_fastf1_cache(fastf1)
        session = fastf1.get_session(year, round_number, identifier)
        session.load(laps=True, telemetry=False, weather=True, messages=False)
    except Exception as error:
        raise ProviderError(
            "FastF1 could not load this session. Recent data may require an active F1TV Access, Pro, or Premium account."
        ) from error

    drivers: dict[str, str] = {}
    try:
        for code, row in session.results.iterrows():
            drivers[str(code)] = str(row.get("FullName") or code)
    except Exception:
        pass

    normalized: list[dict] = []
    for _, lap in session.laps.iterrows():
        try:
            lap_time = lap.get("LapTime")
            if lap_time is None or str(lap_time) == "NaT":
                continue
            seconds = float(lap_time.total_seconds())
            lap_number = int(lap.get("LapNumber"))
            driver_code = str(lap.get("Driver") or "")
            driver_number = str(lap.get("DriverNumber") or "")
            if not 40 < seconds < 300 or lap_number < 1 or not driver_number:
                continue
            normalized.append(
                {
                    "driver_number": driver_number,
                    "driver_code": driver_code or None,
                    "driver_name": drivers.get(driver_code),
                    "lap_number": lap_number,
                    "lap_time_seconds": seconds,
                    "position": _optional_int(lap.get("Position")),
                    "compound": _optional_text(lap.get("Compound")),
                    "tyre_age": _optional_int(lap.get("TyreLife")),
                    "is_pit_out_lap": bool(lap.get("IsPitOutLap")) if lap.get("IsPitOutLap") is not None else False,
                }
            )
        except (TypeError, ValueError, AttributeError):
            continue

    event_name = str(session.event.get("EventName") or "Grand Prix")
    session_name = str(session.name or identifier)
    session_date = None
    try:
        session_date = session.date.isoformat()
    except (AttributeError, TypeError):
        pass
    external_key = f"{year}:{round_number}:{identifier}"
    _replace_provider_session(
        db,
        provider="fastf1",
        external_key=external_key,
        year=year,
        meeting_name=event_name,
        session_name=session_name,
        session_date=session_date,
        laps=normalized,
    )
    return {
        "provider": "fastf1",
        "external_key": external_key,
        "year": year,
        "meeting_name": event_name,
        "session_name": session_name,
        "lap_count": len(normalized),
        "classification": "historical measured data",
    }


def _optional_text(value: Any) -> str | None:
    if value is None or str(value) in {"nan", "NaT", "<NA>"}:
        return None
    return str(value)


def _fastf1_module():
    try:
        import fastf1
    except ImportError as error:
        raise ProviderError("FastF1 is not installed. Install the backend requirements and restart the API.") from error
    return fastf1


def _enable_fastf1_cache(fastf1) -> None:
    cache_dir = Path(__file__).resolve().parents[2] / ".cache" / "fastf1"
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))


def _replace_provider_session(
    db: Session,
    *,
    provider: str,
    external_key: str,
    year: int,
    meeting_name: str,
    session_name: str,
    session_date: str | None,
    laps: list[dict],
) -> None:
    try:
        with db.begin():
            existing = db.scalar(
                select(ProviderSession).where(
                    ProviderSession.provider == provider,
                    ProviderSession.external_key == external_key,
                )
            )
            if existing is not None:
                db.delete(existing)
                db.flush()
            record = ProviderSession(
                provider=provider,
                external_key=external_key,
                year=year,
                meeting_name=meeting_name[:160],
                session_name=session_name[:80],
                session_date=session_date,
                lap_count=len(laps),
                imported_at=datetime.now(timezone.utc),
            )
            db.add(record)
            db.flush()
            for start in range(0, len(laps), 2_000):
                rows = [{"session_id": record.id, **item} for item in laps[start : start + 2_000]]
                db.execute(insert(ProviderLap), rows)

            db.merge(
                DataImport(
                    provider=provider,
                    source_name="FastF1" if provider == "fastf1" else "OpenF1",
                    source_reference=(
                        "https://docs.fastf1.dev/" if provider == "fastf1" else "https://openf1.org/docs/"
                    ),
                    row_count=len(laps),
                    earliest_year=year,
                    latest_year=year,
                    imported_at=datetime.now(timezone.utc),
                )
            )
    except Exception:
        db.rollback()
        raise
