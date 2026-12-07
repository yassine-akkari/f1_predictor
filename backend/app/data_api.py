from __future__ import annotations

import io
from datetime import datetime, timezone
from pathlib import PurePosixPath
from types import SimpleNamespace

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import (
    DataImport,
    HistoricalCircuit,
    HistoricalConstructor,
    HistoricalDriver,
    HistoricalLap,
    HistoricalPitStop,
    HistoricalRace,
    HistoricalResult,
    ProviderLap,
    ProviderSession,
)
from app.services.archive_importer import import_racedata_archive
from app.services.provider_sources import (
    ProviderError,
    import_fastf1_session,
    import_openf1_session,
    list_fastf1_schedule,
    list_openf1_sessions,
)

router = APIRouter(prefix="/api/data", tags=["historical data"])


class FastF1ImportRequest(BaseModel):
    year: int = Field(ge=2018, le=2100)
    round: int = Field(ge=1, le=30)
    session: str = Field(min_length=1, max_length=20)


@router.get("/sources")
def list_sources(db: Session = Depends(get_db)) -> dict:
    imports = db.scalars(select(DataImport).order_by(DataImport.provider)).all()
    import_state = {
        item.provider: {
            "source_name": item.source_name,
            "source_reference": item.source_reference,
            "source_filename": item.source_filename,
            "row_count": item.row_count,
            "earliest_year": item.earliest_year,
            "latest_year": item.latest_year,
            "imported_at": item.imported_at.isoformat(),
        }
        for item in imports
    }
    return {
        "sources": [
            {
                "key": "racedata_csv",
                "name": "RaceData CSV archive",
                "reference": "https://github.com/TracingInsights/RaceData",
                "available": True,
                "classification": "historical results and timing tables",
                "description": "Upload a RaceData or compatible Ergast/Jolpica ZIP containing races, drivers, results, lap times, pit stops, circuits, and constructors.",
                "authentication": "none",
            },
            {
                "key": "openf1",
                "name": "OpenF1",
                "reference": "https://openf1.org/docs/",
                "available": True,
                "classification": "historical measured session data",
                "description": "Historical sessions from 2023 onward; this connector fetches lap times, driver names, and tire stint data from the public API.",
                "authentication": "none for historical data; provider rate limits apply",
            },
            {
                "key": "fastf1",
                "name": "FastF1",
                "reference": "https://docs.fastf1.dev/",
                "available": True,
                "classification": "historical measured session data",
                "description": "Detailed session lap times, driver, position, tire compound, and tire age; detailed sessions are supported from 2018 onward.",
                "authentication": "Recent data may require an active F1TV Access, Pro, or Premium account configured through FastF1.",
            },
        ],
        "imports": import_state,
    }


@router.post("/archive/import")
async def import_archive(
    request: Request,
    filename: str = Query(default="racedata.zip", max_length=255),
    db: Session = Depends(get_db),
) -> dict:
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type not in {"application/zip", "application/octet-stream"}:
        raise HTTPException(status_code=415, detail="Send the ZIP file as application/zip.")
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > 32 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="The ZIP must be smaller than 32 MB.")
    payload = bytearray()
    async for chunk in request.stream():
        payload.extend(chunk)
        if len(payload) > 32 * 1024 * 1024:
            raise HTTPException(status_code=413, detail="The ZIP must be smaller than 32 MB.")
    file = SimpleNamespace(file=io.BytesIO(payload), filename=filename)
    filename = PurePosixPath(file.filename or "").name
    if not filename.lower().endswith(".zip"):
        file.file.close()
        raise HTTPException(status_code=415, detail="Upload a ZIP file containing the RaceData CSV tables.")
    try:
        return import_racedata_archive(file, db)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    finally:
        file.file.close()


@router.get("/archive/races")
def list_historical_races(
    year: int | None = Query(default=None, ge=1950, le=2100),
    limit: int = Query(default=50, ge=1, le=100),
    offset: int = Query(default=0, ge=0, le=100_000),
    db: Session = Depends(get_db),
) -> dict:
    lap_counts = (
        select(HistoricalLap.race_id, func.count(HistoricalLap.id).label("lap_count"))
        .group_by(HistoricalLap.race_id)
        .subquery()
    )
    result_counts = (
        select(HistoricalResult.race_id, func.count(HistoricalResult.result_id).label("result_count"))
        .group_by(HistoricalResult.race_id)
        .subquery()
    )
    statement = (
        select(
            HistoricalRace,
            HistoricalCircuit.country,
            func.coalesce(result_counts.c.result_count, 0),
            func.coalesce(lap_counts.c.lap_count, 0),
        )
        .outerjoin(HistoricalCircuit, HistoricalCircuit.circuit_id == HistoricalRace.circuit_id)
        .outerjoin(result_counts, result_counts.c.race_id == HistoricalRace.race_id)
        .outerjoin(lap_counts, lap_counts.c.race_id == HistoricalRace.race_id)
    )
    count_statement = select(func.count(HistoricalRace.race_id))
    if year is not None:
        statement = statement.where(HistoricalRace.year == year)
        count_statement = count_statement.where(HistoricalRace.year == year)
    rows = db.execute(
        statement.order_by(HistoricalRace.year.desc(), HistoricalRace.round.desc())
        .offset(offset)
        .limit(limit)
    ).all()
    return {
        "classification": "historical",
        "source": "RaceData CSV archive",
        "total": db.scalar(count_statement) or 0,
        "races": [
            {
                "race_id": race.race_id,
                "year": race.year,
                "round": race.round,
                "name": race.name,
                "date": race.date,
                "country": country,
                "result_count": result_count,
                "lap_count": lap_count,
            }
            for race, country, result_count, lap_count in rows
        ],
    }


@router.get("/archive/races/{race_id}")
def historical_race_detail(race_id: int, db: Session = Depends(get_db)) -> dict:
    race = db.scalar(select(HistoricalRace).where(HistoricalRace.race_id == race_id))
    if race is None:
        raise HTTPException(status_code=404, detail="Historical race not found. Import a RaceData archive first.")
    circuit = db.scalar(
        select(HistoricalCircuit).where(HistoricalCircuit.circuit_id == race.circuit_id)
    )
    results = db.execute(
        select(HistoricalResult, HistoricalDriver, HistoricalConstructor)
        .join(HistoricalDriver, HistoricalDriver.driver_id == HistoricalResult.driver_id)
        .join(
            HistoricalConstructor,
            HistoricalConstructor.constructor_id == HistoricalResult.constructor_id,
        )
        .where(HistoricalResult.race_id == race_id)
        .order_by(HistoricalResult.position_order)
    ).all()
    laps = db.execute(
        select(HistoricalLap, HistoricalDriver)
        .join(HistoricalDriver, HistoricalDriver.driver_id == HistoricalLap.driver_id)
        .where(HistoricalLap.race_id == race_id)
        .order_by(HistoricalLap.lap_number, HistoricalLap.position)
        .limit(2_500)
    ).all()
    pit_stops = db.execute(
        select(HistoricalPitStop, HistoricalDriver)
        .join(HistoricalDriver, HistoricalDriver.driver_id == HistoricalPitStop.driver_id)
        .where(HistoricalPitStop.race_id == race_id)
        .order_by(HistoricalPitStop.lap_number)
        .limit(500)
    ).all()
    import_record = db.get(DataImport, "racedata_csv")
    return {
        "classification": "historical",
        "source": import_record.source_name if import_record else "RaceData CSV archive",
        "source_reference": import_record.source_reference if import_record else "https://github.com/TracingInsights/RaceData",
        "race": {
            "race_id": race.race_id,
            "year": race.year,
            "round": race.round,
            "name": race.name,
            "date": race.date,
            "circuit": circuit.name if circuit else None,
            "country": circuit.country if circuit else None,
        },
        "results": [
            {
                "position": result.position_order,
                "driver": f"{driver.forename} {driver.surname}",
                "driver_code": driver.code,
                "constructor": constructor.name,
                "grid": result.grid,
                "points": result.points,
                "laps": result.laps,
                "total_time": result.total_time,
                "fastest_lap_time": result.fastest_lap_time,
            }
            for result, driver, constructor in results
        ],
        "lap_times": [
            {
                "driver": f"{driver.forename} {driver.surname}",
                "driver_code": driver.code,
                "lap": lap.lap_number,
                "position": lap.position,
                "time": lap.lap_time,
                "milliseconds": lap.milliseconds,
            }
            for lap, driver in laps
        ],
        "pit_stops": [
            {
                "driver": f"{driver.forename} {driver.surname}",
                "driver_code": driver.code,
                "stop": stop.stop_number,
                "lap": stop.lap_number,
                "duration_seconds": stop.duration_seconds,
            }
            for stop, driver in pit_stops
        ],
        "limits": {"lap_times": "First 2,500 rows by lap and position", "pit_stops": "First 500 rows by lap"},
    }


@router.get("/sessions")
def list_imported_sessions(db: Session = Depends(get_db)) -> list[dict]:
    sessions = db.scalars(
        select(ProviderSession).order_by(ProviderSession.year.desc(), ProviderSession.id.desc()).limit(50)
    ).all()
    return [
        {
            "id": item.id,
            "provider": item.provider,
            "external_key": item.external_key,
            "year": item.year,
            "meeting_name": item.meeting_name,
            "session_name": item.session_name,
            "session_date": item.session_date,
            "lap_count": item.lap_count,
            "classification": "historical measured data",
            "imported_at": item.imported_at.isoformat(),
        }
        for item in sessions
    ]


@router.get("/sessions/{session_id}")
def imported_session_detail(session_id: int, db: Session = Depends(get_db)) -> dict:
    session = db.scalar(select(ProviderSession).where(ProviderSession.id == session_id))
    if session is None:
        raise HTTPException(status_code=404, detail="Imported provider session not found.")
    laps = db.scalars(
        select(ProviderLap)
        .where(ProviderLap.session_id == session_id)
        .order_by(ProviderLap.lap_number, ProviderLap.driver_number)
        .limit(5_000)
    ).all()
    return {
        "id": session.id,
        "provider": session.provider,
        "external_key": session.external_key,
        "year": session.year,
        "meeting_name": session.meeting_name,
        "session_name": session.session_name,
        "session_date": session.session_date,
        "lap_count": session.lap_count,
        "classification": "historical measured data",
        "laps": [
            {
                "driver_number": lap.driver_number,
                "driver_code": lap.driver_code,
                "driver_name": lap.driver_name,
                "lap_number": lap.lap_number,
                "lap_time_seconds": lap.lap_time_seconds,
                "position": lap.position,
                "compound": lap.compound,
                "tyre_age": lap.tyre_age,
                "is_pit_out_lap": lap.is_pit_out_lap,
            }
            for lap in laps
        ],
    }


@router.get("/openf1/sessions")
def openf1_sessions(
    year: int = Query(ge=2023, le=2100), db: Session = Depends(get_db)
) -> list[dict]:
    try:
        return list_openf1_sessions(year, datetime.now(timezone.utc).year)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ProviderError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/openf1/sessions/{session_key}/import")
def import_openf1(
    session_key: int, db: Session = Depends(get_db)
) -> dict:
    try:
        return import_openf1_session(session_key, db)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ProviderError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.get("/fastf1/schedule")
def fastf1_schedule(year: int = Query(ge=2018, le=2100)) -> list[dict]:
    try:
        return list_fastf1_schedule(year, datetime.now(timezone.utc).year)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ProviderError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error


@router.post("/fastf1/import")
def import_fastf1(
    request: FastF1ImportRequest, db: Session = Depends(get_db)
) -> dict:
    try:
        return import_fastf1_session(request.year, request.round, request.session, db)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except ProviderError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
