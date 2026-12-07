from __future__ import annotations

import csv
import io
import zipfile
from datetime import datetime, timezone
from pathlib import PurePosixPath
from typing import Callable

from sqlalchemy import delete, insert
from sqlalchemy.orm import Session

from app.models import (
    DataImport,
    HistoricalCircuit,
    HistoricalConstructor,
    HistoricalDriver,
    HistoricalLap,
    HistoricalPitStop,
    HistoricalRace,
    HistoricalResult,
)

MAX_ARCHIVE_BYTES = 32 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 300 * 1024 * 1024
MAX_ROWS_PER_TABLE = 5_000_000
BATCH_SIZE = 2_000

TABLES: dict[str, tuple[type, set[str], Callable[[dict[str, str | None]], dict]]] = {
    "circuits.csv": (
        HistoricalCircuit,
        {"circuitId", "name", "location", "country"},
        lambda row: {
            "circuit_id": _int(row, "circuitId"),
            "name": _required(row, "name"),
            "location": row.get("location"),
            "country": row.get("country"),
        },
    ),
    "constructors.csv": (
        HistoricalConstructor,
        {"constructorId", "name", "nationality"},
        lambda row: {
            "constructor_id": _int(row, "constructorId"),
            "name": _required(row, "name"),
            "nationality": row.get("nationality"),
        },
    ),
    "drivers.csv": (
        HistoricalDriver,
        {"driverId", "code", "forename", "surname", "nationality"},
        lambda row: {
            "driver_id": _int(row, "driverId"),
            "code": row.get("code"),
            "forename": _required(row, "forename"),
            "surname": _required(row, "surname"),
            "nationality": row.get("nationality"),
        },
    ),
    "races.csv": (
        HistoricalRace,
        {"raceId", "year", "round", "circuitId", "name", "date"},
        lambda row: {
            "race_id": _int(row, "raceId"),
            "year": _int(row, "year"),
            "round": _int(row, "round"),
            "circuit_id": _int(row, "circuitId"),
            "name": _required(row, "name"),
            "date": row.get("date"),
        },
    ),
    "results.csv": (
        HistoricalResult,
        {
            "resultId", "raceId", "driverId", "constructorId", "grid", "position",
            "positionOrder", "points", "laps", "time", "milliseconds", "fastestLap",
            "fastestLapTime",
        },
        lambda row: {
            "result_id": _int(row, "resultId"),
            "race_id": _int(row, "raceId"),
            "driver_id": _int(row, "driverId"),
            "constructor_id": _int(row, "constructorId"),
            "grid": _int_or_none(row, "grid"),
            "position": row.get("position"),
            "position_order": _int(row, "positionOrder"),
            "points": _float(row, "points"),
            "laps": _int(row, "laps"),
            "total_time": row.get("time"),
            "milliseconds": _int_or_none(row, "milliseconds"),
            "fastest_lap": _int_or_none(row, "fastestLap"),
            "fastest_lap_time": row.get("fastestLapTime"),
        },
    ),
    "lap_times.csv": (
        HistoricalLap,
        {"raceId", "driverId", "lap", "position", "time", "milliseconds"},
        lambda row: {
            "race_id": _int(row, "raceId"),
            "driver_id": _int(row, "driverId"),
            "lap_number": _int(row, "lap"),
            "position": _int_or_none(row, "position"),
            "lap_time": row.get("time"),
            "milliseconds": _int_or_none(row, "milliseconds"),
        },
    ),
    "pit_stops.csv": (
        HistoricalPitStop,
        {"raceId", "driverId", "stop", "lap", "duration", "milliseconds"},
        lambda row: {
            "race_id": _int(row, "raceId"),
            "driver_id": _int(row, "driverId"),
            "stop_number": _int(row, "stop"),
            "lap_number": _int(row, "lap"),
            "duration_seconds": _duration_seconds(row, "duration"),
            "duration_milliseconds": _int_or_none(row, "milliseconds"),
        },
    ),
}


def _clean(value: str | None) -> str | None:
    if value is None:
        return None
    value = value.strip()
    return None if value in {"", r"\N", "NULL", "null"} else value


def _required(row: dict[str, str | None], key: str) -> str:
    value = _clean(row.get(key))
    if value is None:
        raise ValueError(f"Required CSV value '{key}' is empty.")
    return value


def _int(row: dict[str, str | None], key: str) -> int:
    return int(_required(row, key))


def _int_or_none(row: dict[str, str | None], key: str) -> int | None:
    value = _clean(row.get(key))
    return int(value) if value is not None else None


def _float(row: dict[str, str | None], key: str) -> float:
    return float(_required(row, key))


def _float_or_none(row: dict[str, str | None], key: str) -> float | None:
    value = _clean(row.get(key))
    return float(value) if value is not None else None


def _duration_seconds(row: dict[str, str | None], key: str) -> float | None:
    value = _clean(row.get(key))
    if value is None:
        return None
    try:
        return float(value)
    except ValueError:
        # A small portion of legacy archives encode a duration as m:ss.sss.
        parts = value.split(":")
        if len(parts) in {2, 3}:
            try:
                seconds = float(parts[-1]) + 60 * int(parts[-2])
                if len(parts) == 3:
                    seconds += 3_600 * int(parts[0])
                return seconds
            except ValueError:
                pass
        raise ValueError(f"Invalid duration value for '{key}'.")


def _csv_members(archive: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
    members: dict[str, zipfile.ZipInfo] = {}
    for info in archive.infolist():
        if info.is_dir():
            continue
        path = PurePosixPath(info.filename)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError("The archive contains an unsafe file path.")
        if path.name in TABLES:
            if path.name in members:
                raise ValueError(f"The archive contains more than one {path.name} file.")
            members[path.name] = info

    missing = set(TABLES) - set(members)
    if missing:
        raise ValueError("Archive is missing required CSV tables: " + ", ".join(sorted(missing)))
    return members


def _read_headers(archive: zipfile.ZipFile, members: dict[str, zipfile.ZipInfo]) -> None:
    for filename, (_, required, _) in TABLES.items():
        with archive.open(members[filename]) as raw:
            reader = csv.reader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            try:
                headers = set(next(reader))
            except StopIteration as error:
                raise ValueError(f"{filename} is empty.") from error
        absent = required - headers
        if absent:
            raise ValueError(
                f"{filename} does not match the expected RaceData/Ergast format; missing: "
                + ", ".join(sorted(absent))
            )


def import_racedata_archive(upload, db: Session) -> dict:
    upload.file.seek(0, io.SEEK_END)
    compressed_size = upload.file.tell()
    upload.file.seek(0)
    if compressed_size > MAX_ARCHIVE_BYTES:
        raise ValueError("The ZIP must be smaller than 32 MB.")

    try:
        archive = zipfile.ZipFile(upload.file)
    except zipfile.BadZipFile as error:
        raise ValueError("The uploaded file is not a valid ZIP archive.") from error

    with archive:
        if sum(info.file_size for info in archive.infolist()) > MAX_UNCOMPRESSED_BYTES:
            raise ValueError("The archive expands beyond the 300 MB import limit.")
        members = _csv_members(archive)
        _read_headers(archive, members)

        counts: dict[str, int] = {}
        years: list[int] = []
        try:
            with db.begin():
                for model, _, _ in TABLES.values():
                    db.execute(delete(model))

                for filename, (model, _, convert) in TABLES.items():
                    count = 0
                    batch: list[dict] = []
                    with archive.open(members[filename]) as raw:
                        text = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
                        reader = csv.DictReader(text)
                        for line_number, raw_row in enumerate(reader, start=2):
                            if line_number > MAX_ROWS_PER_TABLE + 1:
                                raise ValueError(f"{filename} has too many rows to import.")
                            row = {key: _clean(value) for key, value in raw_row.items() if key}
                            try:
                                converted = convert(row)
                            except (TypeError, ValueError) as error:
                                raise ValueError(
                                    f"Invalid value in {filename} at CSV line {line_number}: {error}"
                                ) from error
                            batch.append(converted)
                            count += 1
                            if filename == "races.csv":
                                years.append(converted["year"])
                            if len(batch) >= BATCH_SIZE:
                                db.execute(insert(model), batch)
                                batch.clear()
                        if batch:
                            db.execute(insert(model), batch)
                    counts[filename.removesuffix(".csv")] = count

                total_rows = sum(counts.values())
                db.merge(
                    DataImport(
                        provider="racedata_csv",
                        source_name="RaceData / Ergast-compatible CSV archive",
                        source_reference="https://github.com/TracingInsights/RaceData",
                        source_filename=PurePosixPath(upload.filename or "uploaded.zip").name[:255],
                        row_count=total_rows,
                        earliest_year=min(years) if years else None,
                        latest_year=max(years) if years else None,
                        imported_at=datetime.now(timezone.utc),
                    )
                )
        except Exception:
            db.rollback()
            raise

    return {
        "provider": "racedata_csv",
        "source_name": "RaceData / Ergast-compatible CSV archive",
        "classification": "historical",
        "row_count": sum(counts.values()),
        "earliest_year": min(years) if years else None,
        "latest_year": max(years) if years else None,
        "table_counts": counts,
        "imported_at": datetime.now(timezone.utc).isoformat(),
    }
